import numpy as np
import torch
import torch.nn.functional as F
import time
from pathlib import Path
from stable_pretraining import data as dt
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.loggers import TensorBoardLogger

def preprocess_pixels_tensor(x: torch.Tensor, img_size: int = 224) -> torch.Tensor:
    imagenet_stats = dt.dataset_stats.ImageNet
    mean = torch.tensor(imagenet_stats["mean"], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(imagenet_stats["std"], dtype=torch.float32).view(1, 3, 1, 1)

    x = torch.as_tensor(x)
    if x.ndim != 4:
        raise ValueError(f"Expected pixels with 4 dims, got {tuple(x.shape)}")

    # Support both [T, H, W, C] and [T, C, H, W].
    if x.shape[-1] in (1, 3):
        x = x.permute(0, 3, 1, 2).contiguous()
    elif x.shape[1] in (1, 3):
        x = x.contiguous()
    else:
        raise ValueError(
            f"Expected pixels in THWC or TCHW format, got shape {tuple(x.shape)}"
        )

    x = x.float() / 255.0
    if img_size > 0 and (x.shape[-2] != img_size or x.shape[-1] != img_size):
        x = F.interpolate(x, size=(img_size, img_size), mode="bilinear", align_corners=False)
    x = (x - mean.to(x.device)) / std.to(x.device)
    return x


def get_img_preprocessor(source: str, target: str, img_size: int = 224):
    def preprocess_fn(x):
        return preprocess_pixels_tensor(x, img_size=img_size)

    return dt.transforms.WrapTorchTransform(preprocess_fn, source=source, target=target)


def get_column_normalizer(dataset, source: str, target: str):
    """Get normalizer for a specific column in the dataset."""
    col_data = dataset.get_col_data(source)
    data = torch.from_numpy(np.array(col_data))
    data = data.float()
    data = data[~torch.isnan(data).any(dim=1)]
    mean = data.mean(0, keepdim=True).clone()
    std = data.std(0, keepdim=True).clone()

    def norm_fn(x):
        return ((x - mean) / std).float()

    normalizer = dt.transforms.WrapTorchTransform(norm_fn, source=source, target=target)
    return normalizer

class ModelObjectCallBack(Callback):
    """Callback to pickle model object after each epoch."""

    def __init__(self, dirpath, filename="model_object", epoch_interval: int = 1):
        super().__init__()
        self.dirpath = Path(dirpath)
        self.filename = filename
        self.epoch_interval = epoch_interval

    def on_train_epoch_end(self, trainer, pl_module):
        super().on_train_epoch_end(trainer, pl_module)

        output_path = (
            self.dirpath
            / f"{self.filename}_epoch_{trainer.current_epoch + 1}_object.ckpt"
        )

        if trainer.is_global_zero:
            if (trainer.current_epoch + 1) % self.epoch_interval == 0:
                self._dump_model(pl_module.model, output_path)

            # save final epoch
            if (trainer.current_epoch + 1) == trainer.max_epochs:
                self._dump_model(pl_module.model, output_path)

    def _dump_model(self, model, path):
        try:
            torch.save(model, path)
        except Exception as e:
            print(f"Error saving model object: {e}")


class TensorBoardEmbeddingCallback(Callback):
    """Periodically log validation embeddings to TensorBoard projector."""

    def __init__(self, val_dataset, every_n_epochs: int = 5, num_samples: int = 256):
        super().__init__()
        self.val_dataset = val_dataset
        self.every_n_epochs = max(1, int(every_n_epochs))
        self.num_samples = max(1, int(num_samples))

    @staticmethod
    def _pick_indices(total: int, num_samples: int) -> list[int]:
        if total <= num_samples:
            return list(range(total))
        return sorted(
            {
                int(round(i * (total - 1) / (num_samples - 1)))
                for i in range(num_samples)
            }
        )

    @staticmethod
    def _denorm_images(x: torch.Tensor) -> torch.Tensor:
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
        return (x * std + mean).clamp(0, 1)

    @staticmethod
    def _get_tb_logger(trainer) -> TensorBoardLogger | None:
        logger = getattr(trainer, "logger", None)
        if isinstance(logger, TensorBoardLogger):
            return logger
        if isinstance(logger, list):
            for item in logger:
                if isinstance(item, TensorBoardLogger):
                    return item
        if hasattr(trainer, "loggers"):
            for item in trainer.loggers:
                if isinstance(item, TensorBoardLogger):
                    return item
        return None

    def on_train_epoch_end(self, trainer, pl_module):
        super().on_train_epoch_end(trainer, pl_module)
        epoch = trainer.current_epoch + 1
        if epoch % self.every_n_epochs != 0 or not trainer.is_global_zero:
            return

        tb_logger = self._get_tb_logger(trainer)
        if tb_logger is None:
            return

        subset = self.val_dataset
        if len(subset) == 0:
            return

        picked = self._pick_indices(len(subset), self.num_samples)
        samples = [subset[i] for i in picked]
        batch = {
            key: torch.stack([sample[key] for sample in samples], dim=0)
            for key in samples[0].keys()
            if torch.is_tensor(samples[0][key])
        }
        if "pixels" not in batch:
            return

        global_clip_indices = [subset.indices[i] for i in picked]
        base_dataset = subset.dataset
        metadata = []
        for clip_idx in global_clip_indices:
            ep_idx, start = base_dataset.clip_indices[clip_idx]
            step_idx = start + (base_dataset.num_steps - 1) * base_dataset.frameskip
            metadata.append(f"ep={ep_idx} step={step_idx}")

        device = pl_module.device
        batch = {k: v.to(device) for k, v in batch.items()}

        was_training = pl_module.model.training
        pl_module.model.eval()
        with torch.no_grad():
            encoded = pl_module.model.encode(batch)
            emb = encoded["emb"][:, -1].detach().cpu()
            label_img = self._denorm_images(batch["pixels"][:, -1]).detach().cpu()
        if was_training:
            pl_module.model.train()

        tb_logger.experiment.add_embedding(
            mat=emb,
            metadata=metadata,
            label_img=label_img,
            global_step=epoch,
            tag=f"val_last_frame_emb/epoch_{epoch:04d}",
        )


class TensorBoardSampleCallback(Callback):
    """Log a tiny visual sanity check sample to TensorBoard."""

    def __init__(self, dataset, sample_index: int = 0, every_n_epochs: int = 0):
        super().__init__()
        self.dataset = dataset
        self.sample_index = max(0, int(sample_index))
        self.every_n_epochs = int(every_n_epochs)
        self._logged_start = False

    @staticmethod
    def _denorm_images(x: torch.Tensor) -> torch.Tensor:
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
        return (x * std + mean).clamp(0, 1)

    @staticmethod
    def _get_tb_logger(trainer) -> TensorBoardLogger | None:
        return TensorBoardEmbeddingCallback._get_tb_logger(trainer)

    @staticmethod
    def _format_action_stats(action: torch.Tensor) -> str:
        flat = action.detach().float().reshape(-1)
        if flat.numel() == 0:
            return "empty action tensor"
        nonzero = int((flat.abs() > 1e-6).sum().item())
        return (
            f"shape={tuple(action.shape)}  "
            f"mean={flat.mean().item():.4f}  std={flat.std(unbiased=False).item():.4f}  "
            f"min={flat.min().item():.4f}  max={flat.max().item():.4f}  "
            f"nonzero={nonzero}/{flat.numel()}"
        )

    def _log_sample(self, trainer, step: int, tag_suffix: str) -> None:
        if not trainer.is_global_zero:
            return
        tb_logger = self._get_tb_logger(trainer)
        if tb_logger is None or len(self.dataset) == 0:
            return

        idx = min(self.sample_index, len(self.dataset) - 1)
        sample = self.dataset[idx]
        pixels = sample.get("pixels")
        if pixels is None or not torch.is_tensor(pixels):
            return

        # pixels is expected to be [T, C, H, W] after the training transform.
        if pixels.ndim != 4:
            return
        frames = self._denorm_images(pixels.detach().cpu())
        grid = torch.cat([frames[t] for t in range(frames.shape[0])], dim=2)
        tb_logger.experiment.add_image(f"sample/pixels_{tag_suffix}", grid, global_step=step)

        action = sample.get("action")
        if torch.is_tensor(action):
            tb_logger.experiment.add_text(
                f"sample/action_{tag_suffix}",
                self._format_action_stats(action.detach().cpu()),
                global_step=step,
            )

        base_dataset = getattr(self.dataset, "dataset", None)
        subset_indices = getattr(self.dataset, "indices", None)
        if base_dataset is not None and subset_indices is not None:
            clip_idx = subset_indices[idx]
            ep_idx, start = base_dataset.clip_indices[clip_idx]
            text = (
                f"subset_idx={idx}  global_clip_idx={clip_idx}  "
                f"episode={ep_idx}  start={start}  "
                f"frameskip={base_dataset.frameskip}  num_steps={base_dataset.num_steps}"
            )
            tb_logger.experiment.add_text(f"sample/meta_{tag_suffix}", text, global_step=step)

    def on_fit_start(self, trainer, pl_module):
        super().on_fit_start(trainer, pl_module)
        if not self._logged_start:
            self._log_sample(trainer, step=0, tag_suffix="fit_start")
            self._logged_start = True

    def on_train_epoch_end(self, trainer, pl_module):
        super().on_train_epoch_end(trainer, pl_module)
        if self.every_n_epochs <= 0:
            return
        epoch = trainer.current_epoch + 1
        if epoch % self.every_n_epochs == 0:
            self._log_sample(trainer, step=epoch, tag_suffix=f"epoch_{epoch:04d}")


class TrainingHeartbeatCallback(Callback):
    """Print lightweight progress around train batch loading and stepping."""

    def __init__(self, first_n_batches: int = 5, every_n_batches: int = 100):
        super().__init__()
        self.first_n_batches = max(0, int(first_n_batches))
        self.every_n_batches = max(0, int(every_n_batches))
        self._last_batch_start = None
        self._fit_start = None

    @staticmethod
    def _is_global_zero(trainer) -> bool:
        return bool(getattr(trainer, "is_global_zero", True))

    @staticmethod
    def _log(message: str) -> None:
        print(f"[train-heartbeat] {message}", flush=True)

    def _should_log_batch(self, batch_idx: int) -> bool:
        if batch_idx < self.first_n_batches:
            return True
        return self.every_n_batches > 0 and batch_idx % self.every_n_batches == 0

    def on_fit_start(self, trainer, pl_module):
        super().on_fit_start(trainer, pl_module)
        self._fit_start = time.perf_counter()
        if self._is_global_zero(trainer):
            self._log("fit_start")

    def on_train_start(self, trainer, pl_module):
        super().on_train_start(trainer, pl_module)
        if self._is_global_zero(trainer):
            elapsed = time.perf_counter() - self._fit_start if self._fit_start is not None else 0.0
            self._log(f"train_start after_fit_start={elapsed:.2f}s global_step={trainer.global_step}")

    def on_train_epoch_start(self, trainer, pl_module):
        super().on_train_epoch_start(trainer, pl_module)
        if self._is_global_zero(trainer):
            self._log(f"train_epoch_start epoch={trainer.current_epoch} global_step={trainer.global_step}")

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        super().on_train_batch_start(trainer, pl_module, batch, batch_idx)
        if not self._is_global_zero(trainer) or not self._should_log_batch(batch_idx):
            return
        self._last_batch_start = time.perf_counter()
        shapes = {
            key: tuple(value.shape)
            for key, value in batch.items()
            if torch.is_tensor(value)
        } if isinstance(batch, dict) else {}
        self._log(
            f"batch_start epoch={trainer.current_epoch} batch_idx={batch_idx} "
            f"global_step={trainer.global_step} shapes={shapes}"
        )

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)
        if not self._is_global_zero(trainer) or not self._should_log_batch(batch_idx):
            return
        elapsed = time.perf_counter() - self._last_batch_start if self._last_batch_start is not None else 0.0
        self._log(
            f"batch_end epoch={trainer.current_epoch} batch_idx={batch_idx} "
            f"global_step={trainer.global_step} step_time={elapsed:.2f}s"
        )


class ActionEffectEvalCallback(Callback):
    """Every N steps, rollout with GT actions vs Zero actions and log the comparison to TensorBoard.

    This allows you to directly observe whether action conditioning affects predictions
    during training, without needing a separate eval script.

    Metrics logged:
      - action_effect/cosine_sim_step{t}: cosine similarity between GT-action and Zero-action predictions
      - action_effect/l2_diff_step{t}: |pred_gt - pred_zero| L2 norm at each rollout step
      - action_effect/gt_l2_step{t}: L2 distance from GT-action prediction to ground truth
      - action_effect/zero_l2_step{t}: L2 distance from Zero-action prediction to ground truth
      - action_effect/gt_cos_step{t}: cosine sim of GT-action prediction vs ground truth
      - action_effect/zero_cos_step{t}: cosine sim of Zero-action prediction vs ground truth
      - action_effect/mean_cosine_sim: average cosine_sim across all rollout steps (key indicator)
      - action_effect/action_gap: (zero_l2 - gt_l2) averaged — positive means action helps
    """

    def __init__(self, every_n_steps: int = 2000, history_size: int = 32, rollout_steps: int = 12):
        super().__init__()
        self.every_n_steps = max(1, int(every_n_steps))
        self.history_size = history_size
        self.rollout_steps = rollout_steps

    @staticmethod
    def _get_tb_logger(trainer) -> TensorBoardLogger | None:
        return TensorBoardEmbeddingCallback._get_tb_logger(trainer)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)
        global_step = trainer.global_step
        if global_step <= 0 or global_step % self.every_n_steps != 0:
            return
        if not trainer.is_global_zero:
            return

        tb_logger = self._get_tb_logger(trainer)
        if tb_logger is None:
            return

        model = pl_module.model
        hs = self.history_size
        rollout_steps = self.rollout_steps

        # Need enough frames in the batch
        # batch has shape (B, T, ...) where T = hs + rollout_steps
        if batch.get("pixels") is None or batch.get("action") is None:
            return
        pixels = batch["pixels"]
        actions = batch["action"]
        if pixels.dim() < 2 or actions.dim() < 2:
            return

        B = pixels.size(0)
        T = pixels.size(1)
        available_future = T - hs
        actual_rollout = min(rollout_steps, available_future)
        if actual_rollout <= 0:
            return

        # Replace NaN actions
        actions = torch.nan_to_num(actions, 0.0)

        try:
            was_training = model.training
            model.eval()

            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=True):
                # Encode all frames
                encoded = model.encode(batch)
                emb = encoded["emb"]       # (B, T, D)
                act_emb = encoded["act_emb"]  # (B, T, A)

                ctx_emb = emb[:, :hs]          # (B, hs, D)
                tgt_emb = emb[:, hs:hs + actual_rollout]  # (B, rollout, D)
                raw_act = actions              # (B, T, action_dim_raw)
                ctx_act_raw = raw_act[:, :hs]
                fut_act_raw = raw_act[:, hs:hs + actual_rollout]

                # --- GT-action rollout ---
                emb_g = ctx_emb.clone()
                act_g = ctx_act_raw.clone()
                gt_preds = []
                for t in range(actual_rollout):
                    ae = model.action_encoder(act_g[:, -hs:])
                    pr = model.predict(emb_g[:, -hs:], ae)[:, -1:]
                    emb_g = torch.cat([emb_g, pr], dim=1)
                    act_g = torch.cat([act_g, fut_act_raw[:, t:t+1]], dim=1)
                    gt_preds.append(pr.squeeze(1))

                # --- Zero-action rollout ---
                # Keep the same observed history and only zero the planned
                # future actions, matching the training action-effect loss.
                emb_z = ctx_emb.clone()
                act_z = ctx_act_raw.clone()
                zero_preds = []
                for t in range(actual_rollout):
                    ae = model.action_encoder(act_z[:, -hs:])
                    pr = model.predict(emb_z[:, -hs:], ae)[:, -1:]
                    emb_z = torch.cat([emb_z, pr], dim=1)
                    act_z = torch.cat([act_z, torch.zeros(B, 1, act_z.size(-1), device=act_z.device)], dim=1)
                    zero_preds.append(pr.squeeze(1))

            if was_training:
                model.train()

            # Compute metrics
            cos_sims = []
            action_gap = 0.0
            for t in range(actual_rollout):
                gt_p = gt_preds[t]    # (B, D)
                z_p = zero_preds[t]   # (B, D)
                real = tgt_emb[:, t]  # (B, D)

                # Cosine sim between GT and Zero predictions (low = action matters)
                cos_sim = F.cosine_similarity(gt_p, z_p, dim=-1).mean().item()
                cos_sims.append(cos_sim)

                # L2 diff between GT and Zero predictions
                l2_diff = (gt_p - z_p).norm(dim=-1).mean().item()

                # L2 to ground truth
                gt_l2 = (real - gt_p).norm(dim=-1).mean().item()
                zero_l2 = (real - z_p).norm(dim=-1).mean().item()

                # Cosine sim to ground truth
                gt_cos = F.cosine_similarity(real, gt_p, dim=-1).mean().item()
                zero_cos = F.cosine_similarity(real, z_p, dim=-1).mean().item()

                tb_logger.experiment.add_scalar(
                    f"action_effect/cosine_sim_step{t}", cos_sim, global_step)
                tb_logger.experiment.add_scalar(
                    f"action_effect/l2_diff_step{t}", l2_diff, global_step)
                tb_logger.experiment.add_scalar(
                    f"action_effect/gt_l2_step{t}", gt_l2, global_step)
                tb_logger.experiment.add_scalar(
                    f"action_effect/zero_l2_step{t}", zero_l2, global_step)
                tb_logger.experiment.add_scalar(
                    f"action_effect/gt_cos_step{t}", gt_cos, global_step)
                tb_logger.experiment.add_scalar(
                    f"action_effect/zero_cos_step{t}", zero_cos, global_step)

                action_gap += (zero_l2 - gt_l2)

            # Summary metrics (key indicators)
            mean_cos_sim = sum(cos_sims) / len(cos_sims)
            mean_action_gap = action_gap / actual_rollout

            tb_logger.experiment.add_scalar(
                "action_effect/mean_cosine_sim", mean_cos_sim, global_step)
            tb_logger.experiment.add_scalar(
                "action_effect/action_gap", mean_action_gap, global_step)

            # Also log action conditioning weight stats
            pred_module = model.predictor
            action_mode = getattr(pred_module, 'action_mode', 'adaln')
            if action_mode in ("adaln", "adaln_random"):
                adaLN_absmeans = []
                for li, layer in enumerate(pred_module.transformer.layers):
                    if hasattr(layer, 'adaLN_modulation'):
                        w = layer.adaLN_modulation[-1].weight.data
                        adaLN_absmeans.append(w.abs().mean().item())
                if adaLN_absmeans:
                    tb_logger.experiment.add_scalar(
                        "action_effect/adaLN_weight_absmean_avg",
                        sum(adaLN_absmeans) / len(adaLN_absmeans), global_step)
            elif action_mode == "cross_attn":
                gates = []
                for li, layer in enumerate(pred_module.transformer.layers):
                    if hasattr(layer, 'cross_gate'):
                        gates.append(layer.cross_gate.data.item())
                if gates:
                    tb_logger.experiment.add_scalar(
                        "action_effect/cross_gate_avg",
                        sum(gates) / len(gates), global_step)

            print(f"[action-effect] step={global_step} mean_cos_sim={mean_cos_sim:.6f} "
                  f"action_gap={mean_action_gap:.6f} mode={action_mode}", flush=True)

        except Exception as e:
            print(f"[action-effect] Error at step {global_step}: {e}", flush=True)
            if was_training:
                model.train()
