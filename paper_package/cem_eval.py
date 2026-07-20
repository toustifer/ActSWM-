"""CEM v4: GT分布初始化 + 批量并行 + 按键准确率"""
import sys, argparse, json
sys.path.insert(0, "/root")
import numpy as np, torch, h5py, torch.nn.functional as F
from torch import nn
import stable_pretraining as spt
from jepa import JEPA
from module import ARPredictor, Embedder, MLP, InverseDynamicsModel

KEY_NAMES = ['w','s','a','d','shift','ctrl','fire','aim','reload','jump','turn_L','turn_R','look_U','look_D']

MODEL_CONFIGS = {
    "lewm":   {"patch_size": 14, "image_size": 224, "num_frames": 3, "frameskip": 4},
    "actswm": {"patch_size": 16, "image_size": 128, "num_frames": 2, "frameskip": 4},
}

def rollout_cost(model, ctx_emb, goal_z, actions_56, hs, horizon):
    emb = ctx_emb.clone()
    for t in range(horizon):
        ae = model.action_encoder(actions_56[:, t:t+1].repeat(1, hs, 1))
        pr = model.predict(emb[:, -hs:], ae)
        emb = torch.cat([emb[:, 1:], pr[:, -1:]], dim=1)
    return (emb[:, -1] - goal_z).pow(2).sum(-1).item()


@torch.no_grad()
def cem_plan_step(model, ctx_emb, goal_z, raw_act_dim, model_act_dim, horizon, candidates, top_k, iterations, action_pool, pool_weights, zero_init=False, gt_mean=None, gt_std=None):
    """逐步闭环 CEM: zero_init=N(0,1), 否则从离散按键池采样"""
    hs = ctx_emb.shape[1]
    goal = goal_z.squeeze(0)  # (D,)
    emb = ctx_emb.clone()
    all_actions = []
    repeat = model_act_dim // raw_act_dim
    pool = action_pool.to(ctx_emb.device)
    weights = pool_weights.to(ctx_emb.device)

    for t_step in range(horizon):
        if zero_init or gt_mean is not None:
            mean_1 = (torch.zeros(1, raw_act_dim, device=ctx_emb.device) if zero_init
                      else gt_mean[:1].clone().to(ctx_emb.device))
            std_1 = (torch.ones(1, raw_act_dim, device=ctx_emb.device) if zero_init
                     else gt_std[:1].clone().to(ctx_emb.device))
            for it in range(iterations):
                eps = torch.randn(candidates, 1, raw_act_dim, device=ctx_emb.device)
                act_seqs = mean_1.unsqueeze(0) + std_1.unsqueeze(0) * eps
                act_expanded = act_seqs.repeat(1, 1, repeat)
                emb_all = emb.expand(candidates, -1, -1).clone()
                ae = model.action_encoder(act_expanded.repeat(1, hs, 1))
                pr = model.predict(emb_all[:, -hs:], ae)
                emb_all = torch.cat([emb_all[:, 1:], pr[:, -1:]], dim=1)
                costs = (emb_all[:, -1] - goal).pow(2).sum(-1)
                _, top_idx = torch.topk(costs, top_k, largest=False)
                top_actions = act_seqs[top_idx].squeeze(1)
                mean_1 = top_actions.mean(dim=0, keepdim=True)
                std_1 = top_actions.std(dim=0, keepdim=True).clamp(min=1e-6)
            best_a = mean_1
        else:
            samp_weights = weights.clone()
            for it in range(iterations):
                idx = torch.multinomial(samp_weights, candidates, replacement=True)
                act_seqs = pool[idx].unsqueeze(1)
                act_expanded = act_seqs.repeat(1, 1, repeat)
                emb_all = emb.expand(candidates, -1, -1).clone()
                ae = model.action_encoder(act_expanded.repeat(1, hs, 1))
                pr = model.predict(emb_all[:, -hs:], ae)
                emb_all = torch.cat([emb_all[:, 1:], pr[:, -1:]], dim=1)
                costs = (emb_all[:, -1] - goal).pow(2).sum(-1)
                _, top_idx = torch.topk(costs, top_k, largest=False)
                top_actions = act_seqs[top_idx].squeeze(1)
                elite_mean = top_actions.mean(dim=0)
                dist_to_elite = (pool - elite_mean.unsqueeze(0)).abs().mean(dim=-1)
                samp_weights = torch.exp(-dist_to_elite * 5.0)
                samp_weights = samp_weights / samp_weights.sum()
            best_a = (pool * samp_weights.unsqueeze(-1)).sum(0, keepdim=True)

        best_a_exp = best_a.repeat(1, repeat).unsqueeze(0)
        ae = model.action_encoder(best_a_exp.repeat(1, hs, 1))
        pr = model.predict(emb[:, -hs:], ae)
        emb = torch.cat([emb[:, 1:], pr[:, -1:]], dim=1)
        all_actions.append(best_a)

    all_actions = torch.stack(all_actions, dim=0).squeeze(1)
    return all_actions, 0.0

def load_model(ckpt_path, model_type, device):
    cfg = MODEL_CONFIGS[model_type]
    ckpt = torch.load(ckpt_path, map_location="cpu")
    sd = {k.replace("model.", "").replace("_orig_mod.", ""): v for k, v in ckpt["state_dict"].items()}
    act_dim = sd["action_encoder.patch_embed.weight"].shape[1]
    num_frames = cfg["num_frames"]
    for k, v in sd.items():
        if "predictor.pos_embedding" in k:
            num_frames = v.shape[1]; break
    encoder = spt.backbone.utils.vit_hf("tiny", patch_size=cfg["patch_size"],
                                         image_size=cfg["image_size"], pretrained=False, use_mask_token=False)
    hdim = encoder.config.hidden_size; edim = 192
    predictor = ARPredictor(num_frames=num_frames, input_dim=edim, hidden_dim=hdim,
                            output_dim=hdim, depth=6, heads=16, mlp_dim=2048,
                            dim_head=64, dropout=0.1, emb_dropout=0.0)
    action_encoder = Embedder(input_dim=act_dim, emb_dim=edim)
    projector = MLP(input_dim=hdim, output_dim=edim, hidden_dim=2048, norm_fn=nn.BatchNorm1d)
    pred_proj = MLP(input_dim=hdim, output_dim=edim, hidden_dim=2048, norm_fn=nn.BatchNorm1d)
    model = JEPA(encoder=encoder, predictor=predictor, action_encoder=action_encoder,
                 projector=projector, pred_proj=pred_proj).to(device).eval()
    model_sd = model.state_dict()
    for k, v in sd.items():
        if k in model_sd and model_sd[k].shape == v.shape:
            model_sd[k] = v
    model.load_state_dict(model_sd, strict=False)

    has_idm = any("idm." in k for k in sd)
    idm = None
    if has_idm:
        idm = InverseDynamicsModel(z_dim=edim, action_dim=act_dim, hidden_dim=512).to(device).eval()
        idm_sd = idm.state_dict()
        for k, v in sd.items():
            if k in idm_sd and idm_sd[k].shape == v.shape:
                idm_sd[k] = v
        idm.load_state_dict(idm_sd, strict=False)

    return model, act_dim, num_frames, idm

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True); p.add_argument("--h5", required=True)
    p.add_argument("--output", default="cem_results.json")
    p.add_argument("--model", choices=["lewm","actswm"], default="lewm")
    p.add_argument("--device", default="cuda")
    p.add_argument("--num-episodes", type=int, default=15)
    p.add_argument("--horizon", type=int, default=16)
    p.add_argument("--history-size", type=int, default=3)
    p.add_argument("--goal-offset", type=int, default=32)
    p.add_argument("--candidates", type=int, default=512)
    p.add_argument("--top-k", type=int, default=64)
    p.add_argument("--iterations", type=int, default=5)
    p.add_argument("--img-size", type=int, default=0)
    p.add_argument("--zero-init", action="store_true", help="Use N(0,1) init instead of action pool")
    p.add_argument("--gt-dist", action="store_true", help="Use N(GT_mean, GT_std) Gaussian instead of action pool")
    p.add_argument("--idm-warm", action="store_true", help="IDM warm-start: predict a_init from (ctx, goal)")
    args = p.parse_args()

    model, act_dim, num_frames, idm = load_model(args.ckpt, args.model, args.device)
    cfg = MODEL_CONFIGS[args.model]
    raw_act_dim = act_dim // cfg["frameskip"]
    repeat = cfg["frameskip"]
    hs = args.history_size
    print(f"act_dim={act_dim} raw={raw_act_dim} num_frames={num_frames} hs={hs}")

    h5 = h5py.File(args.h5, "r")
    acts_all = h5["action"][:]
    n_sample = min(50000, len(acts_all))
    rng_np = np.random.RandomState(42)
    idx = rng_np.choice(len(acts_all), n_sample, replace=False); idx.sort()
    act_sample = acts_all[idx].astype(np.int32)  # 二值按键

    # 统计真实按键组合频率，作为 CEM 采样池
    act_tuples = [tuple(row) for row in act_sample]
    from collections import Counter
    combo_counts = Counter(act_tuples)
    action_pool = torch.tensor([list(c) for c in combo_counts.keys()], dtype=torch.float32)  # (N_unique, 14)
    action_weights = torch.tensor(list(combo_counts.values()), dtype=torch.float32)
    action_weights = action_weights / action_weights.sum()
    # 高斯分布 (for GT-dist mode)
    gt_mean = torch.from_numpy(act_sample[:n_sample].mean(0, keepdims=True)).float()
    gt_std = torch.from_numpy(act_sample[:n_sample].std(0, keepdims=True).clip(min=1e-6)).float()
    gt_mean = gt_mean.repeat(args.horizon, 1)
    gt_std = gt_std.repeat(args.horizon, 1)

    print(f"GT action pool: {len(action_pool)} unique combos, top5:")
    for i in torch.topk(action_weights, 5).indices:
        combo = action_pool[i].int().tolist()
        print(f"  [{','.join(str(int(x)) for x in combo)}] w={action_weights[i]:.4f}")

    n_frames = h5["pixels"].shape[0]
    rng = np.random.RandomState(42)
    starts = rng.choice(n_frames - args.goal_offset - args.horizon,
                        size=min(args.num_episodes * 3, n_frames - 200), replace=False)
    starts = sorted(starts)[:args.num_episodes]

    cem_costs, rand_costs, gt_costs = [], [], []
    all_cem_keys, all_gt_keys = [], []

    for si, start_idx in enumerate(starts):
        raw = torch.from_numpy(h5["pixels"][start_idx:start_idx+hs]).float()
        ctx_imgs = raw.permute(0, 3, 1, 2).to(args.device) / 255.0
        goal_raw = torch.from_numpy(h5["pixels"][start_idx+args.goal_offset]).float()
        goal_img = goal_raw.permute(2,0,1).unsqueeze(0).to(args.device) / 255.0
        if args.img_size > 0:
            ctx_imgs = F.interpolate(ctx_imgs, size=(args.img_size, args.img_size), mode='bilinear')
            goal_img = F.interpolate(goal_img, size=(args.img_size, args.img_size), mode='bilinear')

        with torch.no_grad():
            ctx_z = []
            for t in range(hs):
                z = model.encoder(ctx_imgs[t:t+1], interpolate_pos_encoding=True).last_hidden_state[:,0]
                ctx_z.append(model.projector(z).squeeze(0))
            ctx_emb = torch.stack(ctx_z, dim=0).unsqueeze(0)
            goal_z = model.projector(model.encoder(goal_img, interpolate_pos_encoding=True).last_hidden_state[:,0])

        # IDM warm-start
        use_mean, use_std = None, None
        if args.idm_warm and idm is not None:
            with torch.no_grad():
                a_init = torch.sigmoid(idm(ctx_emb[0, -2], ctx_emb[0, -1]))
                a_init = a_init[:raw_act_dim].reshape(1, raw_act_dim).repeat(args.horizon, 1)
                use_mean = a_init
                use_std = gt_std[:args.horizon] * 0.5
        elif args.gt_dist:
            use_mean, use_std = gt_mean, gt_std

        # CEM (逐步闭环, 从离散按键池采样)
        cem_act, cem_cost = cem_plan_step(model, ctx_emb, goal_z, raw_act_dim, act_dim, args.horizon,
                                           args.candidates, args.top_k, args.iterations,
                                           action_pool, action_weights, args.zero_init,
                                           use_mean, use_std)
        cem_act_56 = cem_act.repeat(1, repeat).unsqueeze(0)
        cem_costs.append(rollout_cost(model, ctx_emb, goal_z, cem_act_56, hs, args.horizon))

        # Random baseline
        if args.idm_warm:
            rand_act_raw = gt_mean[:args.horizon].unsqueeze(0).to(args.device) + gt_std[:args.horizon].unsqueeze(0).to(args.device) * torch.randn(1, args.horizon, raw_act_dim, device=args.device)
            rand_act = rand_act_raw.repeat(1, 1, repeat)
        elif args.zero_init:
            rand_act_raw = torch.randn(1, args.horizon, raw_act_dim, device=args.device)
            rand_act = rand_act_raw.repeat(1, 1, repeat)  # (1, H, 56)
        elif args.gt_dist:
            rand_act_raw = gt_mean[:args.horizon].unsqueeze(0).to(args.device) + gt_std[:args.horizon].unsqueeze(0).to(args.device) * torch.randn(1, args.horizon, raw_act_dim, device=args.device)
            rand_act = rand_act_raw.repeat(1, 1, repeat)  # (1, H, 56)
        else:
            rand_idx = torch.multinomial(action_weights, args.horizon, replacement=True)
            rand_act_raw = action_pool[rand_idx].unsqueeze(0).to(args.device)  # (1, H, 14)
            rand_act = rand_act_raw.repeat(1, 1, repeat)  # (1, H, 56)
        with torch.no_grad():
            emb = ctx_emb.clone()
            for t in range(args.horizon):
                ae = model.action_encoder(rand_act[:, t:t+1].repeat(1, hs, 1))
                pr = model.predict(emb[:, -hs:], ae)
                emb = torch.cat([emb[:, 1:], pr[:, -1:]], dim=1)
            rand_costs.append((emb[:,-1] - goal_z).pow(2).sum(-1).item())

        # GT (逐帧14维采样, 扩到56维)
        gt_raw_raw = torch.from_numpy(h5["action"][start_idx:start_idx + args.horizon]).float()
        gt_act_expanded = gt_raw_raw.repeat(1, repeat).unsqueeze(0).to(args.device)  # (1, H, act_dim)
        with torch.no_grad():
            emb = ctx_emb.clone()
            for t in range(args.horizon):
                ae = model.action_encoder(gt_act_expanded[:, t:t+1].repeat(1, hs, 1))
                pr = model.predict(emb[:, -hs:], ae)
                emb = torch.cat([emb[:, 1:], pr[:, -1:]], dim=1)
            gt_costs.append((emb[:,-1] - goal_z).pow(2).sum(-1).item())

        cem_14 = cem_act.cpu().numpy()  # (H, 14) 已经是逐帧
        gt_14 = gt_raw_raw.numpy()  # (H, 14)
        all_cem_keys.append((cem_14 > 0.5).astype(int))
        all_gt_keys.append((gt_14 > 0.5).astype(int))

        if (si+1) % 5 == 0:
            print(f"  [{si+1}/{args.num_episodes}] CEM={cem_costs[-1]:.4f}  Random={rand_costs[-1]:.4f}  GT={gt_costs[-1]:.4f}")

    h5.close()
    cem_m = np.mean(cem_costs); rand_m = np.mean(rand_costs); gt_m = np.mean(gt_costs)

    cem_keys_arr = np.vstack([c for c in all_cem_keys if c.ndim==2 and c.shape[1]==raw_act_dim])
    gt_keys_arr = np.vstack([g for g in all_gt_keys if g.ndim==2 and g.shape[1]==raw_act_dim])
    key_acc = float((cem_keys_arr == gt_keys_arr).mean()) if len(cem_keys_arr) > 0 else 0.0

    print(f"\n=== CEM v4 ===\n  Gap={rand_m-cem_m:.4f}  KeyAcc={key_acc:.4f}")
    if len(cem_keys_arr) > 0 and len(gt_keys_arr) > 0 and cem_keys_arr.ndim == 2:
        for i, k in enumerate(KEY_NAMES):
            if i < cem_keys_arr.shape[1]:
                acc = (cem_keys_arr[:,i] == gt_keys_arr[:,i]).mean()
                print(f"  {k:>8s}: {acc:.3f}")

    json.dump({
        "cem_mean": cem_m, "random_mean": rand_m, "gt_mean": gt_m,
        "action_gap": rand_m - cem_m, "n_episodes": args.num_episodes,
        "key_accuracy": key_acc,
        "per_key_accuracy": {k: float((cem_keys_arr[:,i]==gt_keys_arr[:,i]).mean()) for i, k in enumerate(KEY_NAMES) if i < cem_keys_arr.shape[1]},
        "pred_keys": cem_keys_arr.tolist(), "gt_keys": gt_keys_arr.tolist(),
        "cem_costs": cem_costs, "random_costs": rand_costs, "gt_costs": gt_costs,
    }, open(args.output, "w"), indent=2)
    print(f"Saved: {args.output}")

if __name__ == "__main__":
    main()
