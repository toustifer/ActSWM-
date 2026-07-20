#!/usr/bin/env python3
"""???????? rollout drift?

?????? H5 ?????????????? latent?
?? AR predictor rollout?????? latent ??? latent ????
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
for path in (str(HERE), str(PROJECT_ROOT)):
    if path not in __import__("sys").path:
        __import__("sys").path.insert(0, path)

from model.module import ARPredictor, Embedder, MLP  # noqa: E402
from model.jepa import JEPA  # noqa: E402
import stable_pretraining as spt  # noqa: E402


DEFAULT_ACTION_DIM = 25
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=PROJECT_ROOT / "train/config/train.yaml",
                   help="Training config used to infer data/model eval defaults.")
    p.add_argument("--lewm-ckpt", type=Path, required=True)
    p.add_argument("--data-h5", type=Path, default=None,
                   help="H5 with /pixels + /action. Overrides --config/--data-cache-dir/--data-name.")
    p.add_argument("--data-cache-dir", type=Path, default=None,
                   help="Directory containing <data-name>.h5. Overrides config data.dataset.cache_dir.")
    p.add_argument("--data-name", type=str, default=None,
                   help="Dataset name without .h5. Overrides config data.dataset.name.")
    p.add_argument("--action-stats-h5", type=Path, default=None,
                   help="H5 with precomputed action mean/std (.summary.json auto-detected)")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-samples", type=int, default=5000, help="Max windows to evaluate")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--img-size", type=int, default=None)
    p.add_argument("--frameskip", type=int, default=None)
    p.add_argument("--action-dim", type=int, default=0,
                   help="Raw per-frame action dim. Default: infer from --data-h5 /action.")
    p.add_argument("--action-stats-max-rows", type=int, default=0,
                   help="Max raw action rows used for normalization stats; 0 uses all rows.")
    p.add_argument("--zero-action-mode", choices=("normalized_zero", "raw_zero"), default="normalized_zero",
                   help=(
                       "Zero-action baseline. normalized_zero matches training/TensorBoard "
                       "by appending zeros in normalized chunk space; raw_zero normalizes "
                       "literal raw all-zero actions."
                   ))
    p.add_argument("--history-size", type=int, default=None)
    p.add_argument("--horizon", type=int, default=None)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--max-batches", type=int, default=0)
    p.add_argument("--action-mode", type=str, default=None,
                   help="Override action_mode detection: concat|cross_attn|adaln_random|interleave|adaln")
    return p.parse_args()


def _load_training_config(config_path: Path):
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(config_path)
    defaults = cfg.get("defaults", [])
    data_name = None
    for item in defaults:
        if isinstance(item, dict) and "data" in item:
            data_name = str(item["data"])
            break
    if data_name:
        data_cfg_path = config_path.parent / "data" / f"{data_name}.yaml"
        if data_cfg_path.exists():
            cfg = OmegaConf.merge({"data": OmegaConf.load(data_cfg_path)}, cfg)
    return cfg


def _configure_from_train_config(args):
    cfg = _load_training_config(args.config)
    data_dataset = cfg.get("data", {}).get("dataset", {})

    if args.frameskip is None:
        args.frameskip = int(data_dataset.get("frameskip", 4))
    if args.history_size is None:
        args.history_size = int(cfg.get("wm", {}).get("history_size", 32))
    if args.horizon is None:
        args.horizon = int(cfg.get("wm", {}).get("rollout_steps", 12))
    if args.seed is None:
        args.seed = int(cfg.get("seed", 1234))
    if args.img_size is None:
        args.img_size = int(cfg.get("img_size", 128))

    if args.data_h5 is None:
        data_name = args.data_name or data_dataset.get("name")
        cache_dir = args.data_cache_dir or data_dataset.get("cache_dir")
        if not data_name or not cache_dir:
            raise ValueError(
                "Could not resolve data path. Provide --data-h5 or use "
                "--data-cache-dir plus --data-name."
            )
        args.data_h5 = Path(cache_dir) / f"{data_name}.h5"

    if args.action_stats_h5 is None:
        args.action_stats_h5 = args.data_h5

    return cfg


def _infer_ckpt_action_input_dim(state_dict: dict) -> int | None:
    for key in (
        "model.action_encoder.patch_embed.weight",
        "action_encoder.patch_embed.weight",
    ):
        weight = state_dict.get(key)
        if weight is not None and getattr(weight, "ndim", 0) >= 2:
            return int(weight.shape[1])
    return None


def _infer_model_action_input_dim(model) -> int | None:
    patch_embed = getattr(getattr(model, "action_encoder", None), "patch_embed", None)
    return int(getattr(patch_embed, "in_channels", 0)) or None


def _build_lewm(state_dict: dict, device):
    """Build JEPA model matching training config."""
    patch_size = 16
    encoder_scale, embed_dim = "tiny", 192
    hs, fs = args.history_size, args.frameskip
    raw_action_dim = int(args.action_dim) if int(args.action_dim) > 0 else DEFAULT_ACTION_DIM

    pos_shape = None
    for key in (
        "model.encoder.embeddings.position_embeddings",
        "encoder.embeddings.position_embeddings",
    ):
        if key in state_dict:
            pos_shape = tuple(state_dict[key].shape)
            break

    img_size = 128
    if pos_shape is not None and len(pos_shape) == 3:
        num_tokens = pos_shape[1]
        num_patches = max(0, num_tokens - 1)  # subtract cls token
        grid = int(round(num_patches ** 0.5))
        if grid > 0 and grid * grid == num_patches:
            img_size = grid * patch_size
            print(f"  Inferred image_size={img_size} from position_embeddings shape={pos_shape}")
        else:
            print(
                f"  Could not infer square patch grid from position_embeddings shape={pos_shape}; "
                f"falling back to image_size={img_size}"
            )

    encoder = spt.backbone.utils.vit_hf(encoder_scale, patch_size=patch_size,
                                        image_size=img_size, pretrained=False,
                                        use_mask_token=False)
    hd = encoder.config.hidden_size
    ckpt_eff_act = _infer_ckpt_action_input_dim(state_dict)
    eff_act = fs * raw_action_dim
    if ckpt_eff_act is not None:
        if ckpt_eff_act != eff_act:
            print(
                f"  [WARN] Checkpoint action_encoder expects chunk_dim={ckpt_eff_act}, "
                f"but args/data imply {eff_act}. Building from checkpoint shape."
            )
        eff_act = ckpt_eff_act

    # Detect action_mode from state_dict keys
    action_mode = "adaln"  # default
    sd_keys = set(state_dict.keys())
    # concat mode: predictor has input_proj (not in transformer)
    if any("predictor.input_proj" in k for k in sd_keys):
        action_mode = "concat"
    # cross_attn mode: predictor has cross_attn in transformer layers
    elif any("cross_attn" in k for k in sd_keys):
        action_mode = "cross_attn"
    # adaln_random: same structure as adaln but no way to distinguish from keys alone
    # interleave: predictor has act_proj
    elif any("predictor.act_proj" in k for k in sd_keys):
        action_mode = "interleave"

    # Check for adaln_random via config if available
    if hasattr(args, 'action_mode') and args.action_mode:
        action_mode = args.action_mode

    print(f"  Detected action_mode: {action_mode}")

    pred = ARPredictor(num_frames=hs, input_dim=embed_dim, hidden_dim=hd,
                        output_dim=hd, depth=6, heads=16, mlp_dim=2048,
                        dim_head=64, dropout=0.1, emb_dropout=0.0,
                        action_mode=action_mode, action_dim=embed_dim)
    act_enc = Embedder(input_dim=eff_act, emb_dim=embed_dim)
    proj = MLP(input_dim=hd, output_dim=embed_dim, hidden_dim=2048,
               norm_fn=torch.nn.BatchNorm1d)
    pred_proj = MLP(input_dim=hd, output_dim=embed_dim, hidden_dim=2048,
                    norm_fn=torch.nn.BatchNorm1d)

    model = JEPA(encoder=encoder, predictor=pred, action_encoder=act_enc,
                 projector=proj, pred_proj=pred_proj)

    sd = {k.removeprefix("model."): v for k, v in state_dict.items() if k.startswith("model.")}
    sd = sd or state_dict
    miss, unexp = model.load_state_dict(sd, strict=False)
    if not miss and not unexp:
        print(f"  [OK] All keys loaded ({len(sd)} params)")
    else:
        print(f"  [WARN] Missing={len(miss)}, Unexpected={len(unexp)}")
        if miss: print(f"    Missing: {miss[:5]}")
        if unexp: print(f"    Unexpected: {unexp[:5]}")

    return model.to(device).eval()


def _load_lewm(path, device):
    obj = torch.load(path, map_location=device, weights_only=False)

    # Case 1: Direct JEPA object (has predict + action_encoder)
    if hasattr(obj, "predict") and hasattr(obj, "action_encoder"):
        print(f"  Detected direct JEPA object")
        model = obj
    # Case 2: Lightning full checkpoint (nested state_dict key)
    elif isinstance(obj, dict) and "state_dict" in obj:
        inner = obj["state_dict"]
        if isinstance(inner, dict) and any(k.startswith("model.") for k in list(inner.keys())[:5]):
            print(f"  Detected Lightning step ckpt ({len(inner)} keys)")
            model = _build_lewm(inner, device)
        else:
            raise TypeError(f"Unexpected state_dict format in Lightning ckpt")
    # Case 3: dict with model key containing JEPA object (spt.Module dump_object)
    elif isinstance(obj, dict):
        for key in ("model", "world_model", "module"):
            candidate = obj.get(key)
            if candidate is not None and hasattr(candidate, "predict") and hasattr(candidate, "action_encoder"):
                print(f"  Detected spt.Module dump_object (key='{key}')")
                model = candidate
                break
        else:
            raise TypeError(
                f"Could not load a JEPA-like LeWM object from {path}. "
                f"Keys: {list(obj.keys())[:20]}"
            )
    else:
        raise TypeError(f"Unsupported ckpt format in {path}")

    # Backward compatibility: older direct JEPA object checkpoints predate
    # ARPredictor.action_mode. Those models correspond to the original adaLN path.
    if hasattr(model, "predictor") and not hasattr(model.predictor, "action_mode"):
        model.predictor.action_mode = "adaln"
        print("  [compat] predictor.action_mode missing; defaulting to 'adaln'")

    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _normalize_pixels(frames_uint8, img_size, device):
    f = torch.from_numpy(frames_uint8).to(device, dtype=torch.float32) / 255.0
    f = f.permute(0, 3, 1, 2)  # T,H,W,C -> T,C,H,W
    if f.shape[-1] != img_size or f.shape[-2] != img_size:
        f = F.interpolate(f, size=(img_size, img_size), mode="bilinear", align_corners=False)
    return (f - IMAGENET_MEAN.to(device)) / IMAGENET_STD.to(device)


def _sample_windows(h5, num_samples, hs, horizon, fs, rng):
    """Sample random valid windows using stable_worldmodel Dataset semantics."""
    total_steps = hs + horizon
    span = total_steps * fs
    windows = []
    if "ep_offset" not in h5 or "ep_len" not in h5:
        length = int(h5["pixels"].shape[0])
        n_avail = max(0, length - span + 1)
        if n_avail <= 0:
            return windows
        picks = rng.choice(n_avail, size=min(num_samples, n_avail), replace=False)
        return [{"episode": 0, "start": int(p), "offset": 0} for p in sorted(picks)]

    ep_off = h5["ep_offset"][:]
    ep_len = h5["ep_len"][:]
    for ei in range(len(ep_len)):
        el = int(ep_len[ei])
        eo = int(ep_off[ei])
        n_avail = el - span + 1
        if n_avail <= 0:
            continue
        picks = rng.choice(n_avail, size=min(n_avail, max(1, num_samples)), replace=False)
        for p in picks:
            windows.append({"episode": ei, "start": int(p), "offset": eo})
        if len(windows) >= num_samples:
            break
    if len(windows) > num_samples:
        idx = rng.choice(len(windows), size=num_samples, replace=False)
        windows = [windows[i] for i in sorted(idx)]
    return windows


def _load_action_stats(data_h5: Path, action_dim: int, max_rows: int, seed: int):
    """Load or compute raw action mean/std matching the training transform.

    In stable_worldmodel.HDF5Dataset the transform runs before
    ``action.reshape(num_steps, -1)``, so training normalizes each raw action row
    and only then flattens frameskip rows into one LeWM action chunk.
    """
    summary_path = data_h5.with_suffix(data_h5.suffix + ".summary.json")
    summary_data = {}
    mean_key = f"action_raw_mean_dim{action_dim}"
    std_key = f"action_raw_std_dim{action_dim}"
    if summary_path.exists():
        import json as _json
        summary_data = _json.loads(summary_path.read_text(encoding="utf-8"))
        if mean_key in summary_data and std_key in summary_data:
            m = np.array(summary_data[mean_key], dtype=np.float32)
            s = np.array(summary_data[std_key], dtype=np.float32)
            if len(m) == action_dim and len(s) == action_dim:
                print(f"  Loaded raw action stats from {summary_path.name} ({action_dim} dims)")
                return m, np.where(s < 1e-6, 1.0, s).astype(np.float32)
        # Backward-compatible summary keys from older helper scripts.
        if "action_mean" in summary_data and "action_std" in summary_data:
            m = np.array(summary_data["action_mean"], dtype=np.float32)
            s = np.array(summary_data["action_std"], dtype=np.float32)
            if len(m) == action_dim and len(s) == action_dim:
                print(f"  Loaded raw action stats from legacy summary keys ({action_dim} dims)")
                return m, np.where(s < 1e-6, 1.0, s).astype(np.float32)

    rng = np.random.default_rng(seed)
    with h5py.File(str(data_h5), "r") as f:
        action = f["action"]
        if max_rows > 0 and int(action.shape[0]) > max_rows:
            idx = np.sort(rng.choice(int(action.shape[0]), size=max_rows, replace=False))
            rows = np.asarray(action[idx], dtype=np.float32)
        else:
            rows = np.asarray(action[:], dtype=np.float32)
    if rows.ndim != 2 or rows.shape[-1] != action_dim:
        raise ValueError(f"Expected action rows with dim={action_dim}, got shape={rows.shape}")
    mean = rows.mean(axis=0).astype(np.float32)
    std = np.where(rows.std(axis=0) < 1e-6, 1.0, rows.std(axis=0)).astype(np.float32)
    del rows
    try:
        import json as _json
        summary_data[mean_key] = mean.tolist()
        summary_data[std_key] = std.tolist()
        summary_path.write_text(_json.dumps(summary_data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  Computed raw action stats from h5 ({len(mean)} dims) and cached to {summary_path.name}")
    except Exception as exc:
        print(f"  Computed raw action stats from h5 ({len(mean)} dims) but failed to cache summary: {exc}")
    return mean, std


def main():
    global args
    args = parse_args()
    cfg = _configure_from_train_config(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device if __import__("torch").cuda.is_available() else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")
    hs, hor, fs = args.history_size, args.horizon, args.frameskip
    total = hs + hor

    print(f"Loading data H5: {args.data_h5}")
    with h5py.File(args.data_h5, "r") as h5:
        h5_action_dim = int(h5["action"].shape[-1])
        if int(args.action_dim) <= 0:
            args.action_dim = h5_action_dim
        elif int(args.action_dim) != h5_action_dim:
            raise ValueError(
                f"--action-dim={args.action_dim} does not match {args.data_h5} /action dim={h5_action_dim}"
            )
        px_shape = h5["pixels"].shape[1:]  # (H, W, C)
    chunk_dim = fs * int(args.action_dim)

    print(f"Loading LeWM: {args.lewm_ckpt}")
    wm = _load_lewm(args.lewm_ckpt, device)

    # Load global action normalization stats (must match training)
    stats_h5 = args.action_stats_h5 or args.data_h5
    act_mean, act_std = _load_action_stats(
        stats_h5,
        action_dim=int(args.action_dim),
        max_rows=int(args.action_stats_max_rows),
        seed=int(args.seed),
    )
    model_action_dim = _infer_model_action_input_dim(wm)
    if model_action_dim is not None and model_action_dim != chunk_dim:
        raise ValueError(
            f"Model action_encoder expects chunk_dim={model_action_dim}, "
            f"but data/config gives chunk_dim={chunk_dim} "
            f"(frameskip={args.frameskip}, action_dim={args.action_dim})."
        )

    # Sample windows
    with h5py.File(args.data_h5, "r") as h5:
        windows = _sample_windows(h5, args.num_samples, hs, hor, fs, rng)

    print(f"\nLeWM Raw Drift Eval"
          f"\n  samples:   {len(windows)}"
          f"\n  config:    {args.config}"
          f"\n  data_h5:   {args.data_h5}"
          f"\n  hs={hs}, horizon={hor}, fs={fs}, action_dim={args.action_dim}, chunk_dim={chunk_dim}"
          f"\n  batch={args.batch_size}, amp={use_amp}"
          f"\n  device={device}")

    gt_l2, gt_cos, gt_cnt = defaultdict(float), defaultdict(float), defaultdict(int)
    z_l2, z_cos, z_cnt = defaultdict(float), defaultdict(float), defaultdict(int)

    t0 = time.time()
    with h5py.File(args.data_h5, "r") as h5:

        # Process in batches
        bs = args.batch_size
        it = tqdm(range(0, len(windows), bs), desc="raw-drift", dynamic_ncols=True, mininterval=5.0)

        for bi, start_i in enumerate(it):
            if args.max_batches > 0 and bi >= args.max_batches:
                break
            batch_w = windows[start_i:start_i + bs]
            bsz = len(batch_w)

            # Read pixels: each window needs (hs + horizon) frames, each frame = fs raw rows
            all_px = np.empty((bsz, total, *px_shape), dtype=np.uint8)
            all_act_raw = np.empty((bsz, total * fs, int(args.action_dim)), dtype=np.float32)
            valid_mask = np.ones((bsz, hor), dtype=bool)

            for i, w in enumerate(batch_w):
                r_start = int(w.get("offset", 0)) + int(w["start"])
                r_end = r_start + total * fs
                clipped_end = min(r_end, h5["pixels"].shape[0])
                n_valid_rows = max(0, clipped_end - r_start)

                # Pixels
                px = np.asarray(h5["pixels"][r_start:clipped_end], dtype=np.uint8)
                if len(px) < total * fs:
                    pad = np.zeros(tuple([total * fs - len(px)]) + tuple(px_shape), dtype=np.uint8)
                    px = np.concatenate([px, pad], axis=0) if len(px) > 0 else pad
                # Match HDF5Dataset semantics: one LeWM step per frameskip raw rows.
                px_chunked = px[::fs][:total]  # (total, H, W, C)
                if len(px_chunked) < total:
                    pad = np.zeros(tuple([total - len(px_chunked)]) + tuple(px_shape), dtype=np.uint8)
                    px_chunked = np.concatenate([px_chunked, pad], axis=0)
                all_px[i] = px_chunked[:total]

                # Actions
                act = np.asarray(h5["action"][r_start:clipped_end], dtype=np.float32)
                if len(act) < total * fs:
                    pad = np.zeros((total * fs - len(act), int(args.action_dim)), dtype=np.float32)
                    act = np.concatenate([act, pad], axis=0) if len(act) > 0 else pad
                all_act_raw[i] = act[:total * fs]

                # Mark invalid if near boundary
                valid_steps = n_valid_rows // fs
                valid_future = max(0, valid_steps - hs)
                if valid_future < hor:
                    valid_mask[i, valid_future:] = False

            # Encode ALL frames at once: [B*total, C, H, W]
            flat_px = _normalize_pixels(all_px.reshape(-1, *px_shape), int(args.img_size), device)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                encoded = wm.encode({"pixels": flat_px.reshape(bsz, total, *flat_px.shape[1:])})
                emb = encoded["emb"]  # [B, total, D]

            # Split into context and future
            ctx_emb = emb[:, :hs].clone()  # [B, hs, D]
            fut_emb = emb[:, hs:hs + hor]  # [B, hor, D]

            # Build action sequences. Training normalizes raw action rows in the
            # transform, then HDF5Dataset reshapes fs rows into one chunk.
            all_act_norm_raw = ((all_act_raw - act_mean.reshape(1, 1, -1)) /
                            (act_std.reshape(1, 1, -1) + 1e-8)).astype(np.float32)
            all_act_norm = all_act_norm_raw.reshape(bsz, total, chunk_dim)
            ctx_act_norm = torch.from_numpy(all_act_norm[:, :hs]).to(device, torch.float32)
            fut_gt_norm = torch.from_numpy(all_act_norm[:, hs:hs + hor, None]).transpose(1, 2).to(device, torch.float32)

            if args.zero_action_mode == "normalized_zero":
                # Match training/TensorBoard: zero in normalized chunk space.
                # This is the baseline used by ActionEffectEvalCallback.
                zero_norm_np = np.zeros((bsz, hor, chunk_dim), dtype=np.float32)
            else:
                # Physical no-op baseline: raw all-zero actions, then the same
                # raw-row normalizer and chunk reshape as GT actions.
                zero_raw = np.zeros((bsz, hor * fs, int(args.action_dim)), dtype=np.float32)
                zero_norm_np = ((zero_raw - act_mean.reshape(1, 1, -1)) /
                                (act_std.reshape(1, 1, -1) + 1e-8)).astype(np.float32)
                zero_norm_np = zero_norm_np.reshape(bsz, hor, chunk_dim)
            zero_norm = torch.from_numpy(zero_norm_np[:, None]).to(device, torch.float32)

            # Rollouts
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):

                # --- Diagnostic: print action conditioning stats before rollout ---
                if bi == 0:
                    print(f"\n  [DIAG] ctx_act_norm stats: mean={ctx_act_norm.mean():.6f}, std={ctx_act_norm.std():.6f}, "
                          f"min={ctx_act_norm.min():.6f}, max={ctx_act_norm.max():.6f}")
                    print(f"  [DIAG] fut_gt_norm stats: mean={fut_gt_norm.mean():.6f}, std={fut_gt_norm.std():.6f}")
                    print(f"  [DIAG] zero_future_norm stats: mean={zero_norm.mean():.6f}, std={zero_norm.std():.6f}")
                    # Print action conditioning module stats (mode-dependent)
                    action_mode = getattr(wm.predictor, 'action_mode', 'adaln')
                    print(f"  [DIAG] action_mode={action_mode}")
                    if action_mode in ("adaln", "adaln_random"):
                        for name, param in wm.predictor.transformer.layers[0].adaLN_modulation.named_parameters():
                            print(f"  [DIAG] layer0.adaLN.{name}: mean={param.data.mean():.8f}, absmean={param.data.abs().mean():.8f}")
                    elif action_mode == "cross_attn":
                        for name, param in wm.predictor.transformer.layers[0].cross_attn.named_parameters():
                            print(f"  [DIAG] layer0.cross_attn.{name}: absmean={param.data.abs().mean():.8f}")
                        if hasattr(wm.predictor.transformer.layers[0], 'cross_gate'):
                            print(f"  [DIAG] layer0.cross_gate: {wm.predictor.transformer.layers[0].cross_gate.data.item():.8f}")
                    elif action_mode == "concat":
                        for name, param in wm.predictor.input_proj.named_parameters():
                            print(f"  [DIAG] input_proj.{name}: absmean={param.data.abs().mean():.8f}")
                    elif action_mode == "interleave":
                        for name, param in wm.predictor.act_proj.named_parameters():
                            print(f"  [DIAG] act_proj.{name}: absmean={param.data.abs().mean():.8f}")

                # --- GT-action rollout ---
                emb_g = ctx_emb.clone()
                act_g = ctx_act_norm.clone()
                fut_g = fut_gt_norm.squeeze(1)  # [B, hor, D]
                gt_preds = []
                for t in range(hor):
                    ae = wm.action_encoder(act_g[:, -hs:])
                    pr = wm.predict(emb_g[:, -hs:], ae)[:, -1:]
                    emb_g = torch.cat([emb_g, pr], dim=1)
                    act_g = torch.cat([act_g, fut_g[:, t:t+1]], dim=1)
                    gt_preds.append(pr.squeeze(1))

                # --- Zero-action rollout ---
                # Keep the same observed history and only replace planned
                # future chunks with the configured zero-action baseline.
                emb_z = ctx_emb.clone()
                act_z = ctx_act_norm.clone()
                fut_z = zero_norm.squeeze(1)
                zero_preds = []
                for t in range(hor):
                    ae = wm.action_encoder(act_z[:, -hs:])
                    pr = wm.predict(emb_z[:, -hs:], ae)[:, -1:]
                    emb_z = torch.cat([emb_z, pr], dim=1)
                    act_z = torch.cat([act_z, fut_z[:, t:t+1]], dim=1)
                    zero_preds.append(pr.squeeze(1))

                # --- Compare first-step predictions ---
                if bi == 0:
                    diff = (gt_preds[0] - zero_preds[0]).abs().mean().item()
                    cos_sim = F.cosine_similarity(gt_preds[0], zero_preds[0], dim=-1).mean().item()
                    print(f"  [DIAG] Step 0: |gt-zero|_mean={diff:.8f}, cosine_sim={cos_sim:.8f}")

            # Accumulate drift
            vm = torch.from_numpy(valid_mask).to(device)
            for t in range(hor):
                m = vm[:, t]
                if m.sum() == 0:
                    continue
                nv = int(m.sum().item())
                real_t = fut_emb[:, t][m]

                gp = gt_preds[t][m]
                gt_l2[t] += (real_t - gp).norm(dim=-1).sum().item()
                gt_cos[t] += F.cosine_similarity(real_t, gp, dim=-1).sum().item()
                gt_cnt[t] += nv

                zp = zero_preds[t][m]
                z_l2[t] += (real_t - zp).norm(dim=-1).sum().item()
                z_cos[t] += F.cosine_similarity(real_t, zp, dim=-1).sum().item()
                z_cnt[t] += nv

    # Print results
    mx = max(max(gt_cnt.keys()), max(z_cnt.keys()))
    print("\n" + "=" * 76)
    print("  PER-STEP DRIFT: LeWM predictor rollout vs real encoder latents (RAW)")
    print("=" * 76)
    print(f"  {'step':<6} {'GT_L2':>10} {'GT_Cos':>10} {'Zero_L2':>10} {'Zero_Cos':>10} {'count':>8}")
    print("-" * 76)

    data = {}
    for t in range(mx + 1):
        gn, zn = max(1, gt_cnt.get(t, 0)), max(1, z_cnt.get(t, 0))
        row = {
            "gt_l2": round(gt_l2.get(t, 0)/gn, 4),
            "gt_cos": round(gt_cos.get(t, 0)/gn, 6),
            "zero_l2": round(z_l2.get(t, 0)/zn, 4),
            "zero_cos": round(z_cos.get(t, 0)/zn, 6),
            "count": gt_cnt.get(t, 0),
        }
        data[str(t)] = row
        print(f"  {t:<6} {row['gt_l2']:>10.4f} {row['gt_cos']:>10.6f} "
              f"{row['zero_l2']:>10.4f} {row['zero_cos']:>10.6f} {row['count']:>8}")

    out = {"per_step": data, "history_size": hs, "horizon": hor, "frameskip": fs,
           "zero_action_mode": args.zero_action_mode,
           "elapsed_sec": round(time.time()-t0, 2)}
    jp = args.output_dir / "step_drift.json"
    jp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    cp = args.output_dir / "step_drift.csv"
    with open(cp, "w") as f:
        f.write("step,gt_l2,gt_cosine,zero_l2,zero_cosine,count\n")
        for t in range(mx+1):
            d=data[str(t)]; f.write(f"{t},{d['gt_l2']},{d['gt_cos']},{d['zero_l2']},{d['zero_cos']},{d['count']}\n")
    print(f"\nJSON: {jp}\nCSV:  {cp}")


if __name__ == "__main__":
    main()
