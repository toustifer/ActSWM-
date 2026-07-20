"""ActWM rollout training entrypoint."""

import os
import sys
import json
import time
from functools import partial
from pathlib import Path

import hydra
import lightning as pl
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
import torch.nn.functional as F
from loguru import logger
from lightning.pytorch.loggers import TensorBoardLogger, WandbLogger
from lightning.pytorch.strategies import DDPStrategy
from omegaconf import OmegaConf, open_dict

_HERE = Path(__file__).resolve().parent
_PROJECT_ROOT = _HERE.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from model.utils import (
    ModelObjectCallBack,
    TensorBoardEmbeddingCallback,
    TensorBoardSampleCallback,
    TrainingHeartbeatCallback,
    ActionEffectEvalCallback,
)
from data.build import build_data
from model.build import build_training_module


def _camera_button_indices(action_dim: int, frameskip: int) -> tuple[torch.Tensor, torch.Tensor]:
    raw_dim = action_dim // frameskip
    if raw_dim * frameskip != action_dim:
        raise ValueError(f"action_dim={action_dim} is not divisible by frameskip={frameskip}")
    cam_idx = []
    btn_idx = []
    for t in range(frameskip):
        base = t * raw_dim
        cam_idx.extend([base + 0, base + 1])
        btn_idx.extend(range(base + 2, base + raw_dim))
    return torch.tensor(cam_idx, dtype=torch.long), torch.tensor(btn_idx, dtype=torch.long)


def _idm_det_loss(pred_actions: torch.Tensor, gt_actions: torch.Tensor, cfg):
    idm_cfg = cfg.loss.get("idm", {})
    loss_mode = idm_cfg.get("loss_mode", "mse")
    metrics = {}

    if loss_mode == "mse":
        loss = F.mse_loss(pred_actions, gt_actions)
        metrics["idm_loss_camera"] = loss.detach()
        metrics["idm_loss_buttons"] = loss.detach()
        return loss, metrics

    cam_idx, btn_idx = _camera_button_indices(gt_actions.size(-1), int(cfg.data.dataset.frameskip))
    cam_idx = cam_idx.to(gt_actions.device)
    btn_idx = btn_idx.to(gt_actions.device)

    pred_cam = pred_actions.index_select(-1, cam_idx)
    gt_cam = gt_actions.index_select(-1, cam_idx)
    pred_btn = pred_actions.index_select(-1, btn_idx)
    gt_btn = gt_actions.index_select(-1, btn_idx)

    cam_loss = F.mse_loss(pred_cam, gt_cam)
    btn_loss = F.mse_loss(pred_btn, gt_btn)
    camera_weight = float(idm_cfg.get("camera_weight", 1.0))
    button_weight = float(idm_cfg.get("button_weight", 1.0))
    loss = camera_weight * cam_loss + button_weight * btn_loss
    metrics["idm_loss_camera"] = cam_loss.detach()
    metrics["idm_loss_buttons"] = btn_loss.detach()

    if loss_mode in {"factorized_residual", "factorized_residual_strong"}:
        residual = pred_actions - gt_actions
        res_cam = residual.index_select(-1, cam_idx)
        res_btn = residual.index_select(-1, btn_idx)
        target_var = float(idm_cfg.get("residual_var_target", 1.0))
        reg_weight = float(idm_cfg.get("residual_reg_weight", 0.0))

        def _gauss_reg(x: torch.Tensor) -> torch.Tensor:
            mean = x.mean(dim=0)
            var = x.var(dim=0, unbiased=False)
            return mean.pow(2).mean() + (var - target_var).pow(2).mean()

        reg_cam = _gauss_reg(res_cam)
        reg_btn = _gauss_reg(res_btn)
        reg_total = camera_weight * reg_cam + button_weight * reg_btn
        loss = loss + reg_weight * reg_total
        metrics["idm_residual_reg_camera"] = reg_cam.detach()
        metrics["idm_residual_reg_buttons"] = reg_btn.detach()
        metrics["idm_residual_reg_total"] = reg_total.detach()

    return loss, metrics


def _idm_loss(pred_or_model, z_t, z_tp1, gt_actions, cfg):
    idm_cfg = cfg.loss.get("idm", {})
    idm_mode = idm_cfg.get("mode", "deterministic")
    if idm_mode == "structured":
        loss, pred_actions, metrics = pred_or_model.compute_loss(
            z_t,
            z_tp1,
            gt_actions,
            button_loss_type=idm_cfg.get("button_loss_type", "smooth_l1"),
            camera_weight=idm_cfg.get("camera_weight", 1.0),
            button_weight=idm_cfg.get("button_weight", 1.0),
            residual_reg_weight=idm_cfg.get("residual_reg_weight", 0.0),
            residual_var_target=idm_cfg.get("residual_var_target", 1.0),
        )
        return loss, pred_actions, metrics
    if idm_mode == "family_stepwise":
        loss, pred_actions, metrics = pred_or_model.compute_loss(
            z_t,
            z_tp1,
            gt_actions,
            camera_weight=idm_cfg.get("camera_weight", 1.5),
            move_weight=idm_cfg.get("move_weight", 1.0),
            interact_weight=idm_cfg.get("interact_weight", 1.0),
            misc_weight=idm_cfg.get("misc_weight", 1.0),
            gate_weight=idm_cfg.get("gate_weight", 0.2),
            button_loss_type=idm_cfg.get("button_loss_type", "smooth_l1"),
        )
        return loss, pred_actions, metrics

    pred_actions = pred_or_model(z_t, z_tp1)
    loss, metrics = _idm_det_loss(pred_actions, gt_actions, cfg)
    return loss, pred_actions, metrics


def lejepa_rollout_v2_forward(self, batch, stage, cfg):
    """Encode observations, rollout predictor for N steps, compute losses.

    Supports:
    - Action Effect Loss (L2 or Cosine hinge)
    - IDM Loss (normal or stop-grad)
    - Contrastive Next-State Loss
    """

    hs = cfg.wm.history_size
    requested_rollout = cfg.wm.get("rollout_steps", 12)
    lambd = cfg.loss.sigreg.weight
    ae_weight = cfg.loss.get("action_effect", {}).get("weight", 0.0)
    ae_margin = cfg.loss.get("action_effect", {}).get("margin", 1.0)
    ae_mode = cfg.loss.get("action_effect", {}).get("mode", "l2")  # "l2" or "cosine"
    idm_weight = cfg.loss.get("idm", {}).get("weight", 0.0)
    idm_stop_grad = cfg.loss.get("idm", {}).get("stop_grad", False)
    idm_freeze_after_steps = int(cfg.loss.get("idm", {}).get("freeze_after_steps", 0))
    idm_pred_weight = float(cfg.loss.get("idm", {}).get("pred_weight", 1.0 if idm_stop_grad else 0.0))
    contrastive_weight = cfg.loss.get("contrastive", {}).get("weight", 0.0)
    contrastive_margin = cfg.loss.get("contrastive", {}).get("margin", 0.5)
    contrastive_negatives = cfg.loss.get("contrastive", {}).get("num_negatives", 4)

    # Replace NaN values with 0 (occurs at sequence boundaries)
    batch["action"] = torch.nan_to_num(batch["action"], 0.0)

    output = self.model.encode(batch)

    emb = output["emb"]       # (B, T, D)
    act_emb = output["act_emb"]  # (B, T, A_emb)

    total_t = emb.size(1)
    available_future = total_t - hs
    rollout_steps = min(requested_rollout, available_future)

    if rollout_steps <= 0:
        raise ValueError(
            f"Not enough data for rollout: total_t={total_t}, "
            f"history_size={hs}, need at least {hs+1} chunks"
        )

    # Ground truth targets
    ctx_emb = emb[:, :hs]                          # (B, hs, D)
    tgt_emb = emb[:, hs:hs + rollout_steps]        # (B, rollout_steps, D)

    # Raw actions for rollout
    raw_act = batch["action"]                          # (B, T, action_dim)
    ctx_act_raw = raw_act[:, :hs]                      # (B, hs, action_dim)
    fut_act_raw = raw_act[:, hs:hs + rollout_steps]     # (B, rollout_steps, action_dim)

    if stage == "train" and not getattr(self, "_rollout_v2_warned", False):
        self._rollout_v2_warned = True
        logger.info(
            "RolloutV2: total_t={}, hs={}, rollout={}, ae_weight={}, ae_mode={}, "
            "idm_weight={}, idm_stop_grad={}, contrastive_weight={}",
            total_t, hs, rollout_steps, ae_weight, ae_mode,
            idm_weight, idm_stop_grad, contrastive_weight
        )

    # ----- Autoregressive rollout with GT actions -----
    model = self.model
    cur_emb = ctx_emb.clone()
    cur_act_raw = ctx_act_raw.clone()

    rollout_preds = []
    for t in range(rollout_steps):
        act_emb_t = model.action_encoder(cur_act_raw[:, -hs:])
        pred = model.predict(cur_emb[:, -hs:], act_emb_t)
        next_emb = pred[:, -1:]
        rollout_preds.append(next_emb.squeeze(1))
        cur_emb = torch.cat([cur_emb, next_emb], dim=1)
        cur_act_raw = torch.cat([cur_act_raw, fut_act_raw[:, t:t+1]], dim=1)

    rollout_pred_emb = torch.stack(rollout_preds, dim=1)  # (B, rollout_steps, D)

    # ===== Loss 1: Multi-step prediction loss =====
    pred_loss = (rollout_pred_emb - tgt_emb).pow(2).mean()

    # Per-step loss logging
    per_step_losses = {}
    for t in range(rollout_steps):
        step_loss = (rollout_pred_emb[:, t] - tgt_emb[:, t]).pow(2).mean()
        per_step_losses[f"{stage}/pred_loss_step{t}"] = step_loss.detach()

    # ===== Loss 2: Action Effect Loss (L2 or Cosine) =====
    ae_loss = torch.tensor(0.0, device=emb.device)
    if ae_weight > 0:
        # Run a parallel rollout from the same observed history, but with zero
        # future actions. This isolates action sensitivity at the planned steps.
        zr_emb = ctx_emb.clone()
        zr_act_raw = ctx_act_raw.clone()

        zero_preds = []
        for t in range(rollout_steps):
            act_emb_z = model.action_encoder(zr_act_raw[:, -hs:])
            pred_z = model.predict(zr_emb[:, -hs:], act_emb_z)
            next_emb_z = pred_z[:, -1:]
            zero_preds.append(next_emb_z.squeeze(1))
            zr_emb = torch.cat([zr_emb, next_emb_z], dim=1)
            zr_act_raw = torch.cat(
                [zr_act_raw, torch.zeros(zr_act_raw.size(0), 1, zr_act_raw.size(-1), device=zr_act_raw.device)],
                dim=1,
            )

        zero_pred_emb = torch.stack(zero_preds, dim=1)  # (B, rollout_steps, D)

        if ae_mode == "cosine":
            # Cosine hinge: force cos_sim(pred_real, pred_zero) <= 1 - margin
            # i.e., force 1 - cos_sim >= margin
            cos_sim = F.cosine_similarity(rollout_pred_emb, zero_pred_emb, dim=-1)  # (B, rollout_steps)
            ae_loss = F.relu(cos_sim - (1.0 - ae_margin)).mean()

            # Log per-step cosine similarity
            for t in range(rollout_steps):
                per_step_losses[f"{stage}/action_effect_cos_step{t}"] = cos_sim[:, t].mean().detach()
        else:
            # Original L2 hinge: force ||pred_real - pred_zero|| >= margin
            l2_diff = (rollout_pred_emb - zero_pred_emb).norm(dim=-1)  # (B, rollout_steps)
            ae_loss = F.relu(ae_margin - l2_diff).mean()

            # Log per-step L2 diff
            for t in range(rollout_steps):
                per_step_losses[f"{stage}/action_effect_l2_step{t}"] = l2_diff[:, t].mean().detach()

        per_step_losses[f"{stage}/action_effect_hinge"] = ae_loss.detach()

    # ===== Loss 3: IDM (Inverse Dynamics Model) Loss =====
    idm_loss = torch.tensor(0.0, device=emb.device)
    if idm_weight > 0:
        # From GT embeddings, predict action from (z_t, z_{t+1}) transition
        z_t = emb[:, hs-1:hs-1+rollout_steps]           # (B, rollout_steps, D)
        z_tp1 = emb[:, hs:hs+rollout_steps]              # (B, rollout_steps, D)
        gt_actions = raw_act[:, hs-1:hs-1+rollout_steps] # (B, rollout_steps, action_dim)

        # Flatten for IDM
        z_t_flat = z_t.reshape(-1, z_t.size(-1))
        z_tp1_flat = z_tp1.reshape(-1, z_tp1.size(-1))
        gt_act_flat = gt_actions.reshape(-1, gt_actions.size(-1))

        idm_mode = cfg.loss.get("idm", {}).get("mode", "deterministic")  # "deterministic" or "variational"

        if idm_mode == "variational":
            # Variational IDM: NLL + beta * KL + Action Sensitivity metrics
            idm_loss, idm_nll, idm_kl, as_metrics = self.idm.compute_loss(z_t_flat, z_tp1_flat, gt_act_flat)
            per_step_losses[f"{stage}/idm_nll"] = idm_nll
            per_step_losses[f"{stage}/idm_kl"] = idm_kl

            # Action Sensitivity monitoring (from same forward pass, no extra cost)
            per_step_losses[f"{stage}/action_sensitivity"] = as_metrics["action_sensitivity"]
            per_step_losses[f"{stage}/idm_nll_per_dim"] = as_metrics["nll_per_dim"]
            per_step_losses[f"{stage}/idm_kl_per_dim"] = as_metrics["kl_per_dim"]
            per_step_losses[f"{stage}/idm_captured_mi_upper"] = as_metrics["captured_mi_upper"]
            per_step_losses[f"{stage}/action_entropy"] = as_metrics["action_entropy"]
        else:
            # Deterministic / structured IDM
            idm_loss, pred_actions, idm_metrics = _idm_loss(self.idm, z_t_flat, z_tp1_flat, gt_act_flat, cfg)
            for k, v in idm_metrics.items():
                per_step_losses[f"{stage}/{k}"] = v

            # Deterministic IDM: use -MSE as a proxy for action sensitivity
            # (higher -MSE means better action prediction → more action info in transitions)
            per_step_losses[f"{stage}/action_sensitivity_proxy"] = (-idm_loss).detach()

        idm_loss_gt = idm_loss

        # Also constrain rollout-predicted transitions. The GT-embedding IDM loss
        # only trains the encoder/projector; this term gives the predictor a
        # direct action-information gradient.
        if rollout_steps >= 1:
            pred_z_t = torch.cat([ctx_emb[:, -1:], rollout_pred_emb[:, :-1]], dim=1)
            pred_z_tp1 = rollout_pred_emb
            pred_act_for = raw_act[:, hs-1:hs-1+rollout_steps]

            pred_z_t_flat = pred_z_t.reshape(-1, pred_z_t.size(-1))
            pred_z_tp1_flat = pred_z_tp1.reshape(-1, pred_z_tp1.size(-1))
            pred_act_flat = pred_act_for.reshape(-1, pred_act_for.size(-1))

            if idm_mode == "variational":
                idm_loss_on_pred, idm_nll_on_pred, idm_kl_on_pred, as_metrics_pred = self.idm.compute_loss(
                    pred_z_t_flat, pred_z_tp1_flat, pred_act_flat
                )
                per_step_losses[f"{stage}/idm_nll_on_pred"] = idm_nll_on_pred
                per_step_losses[f"{stage}/idm_kl_on_pred"] = idm_kl_on_pred

                # Action Sensitivity on rollout predictions
                per_step_losses[f"{stage}/action_sensitivity_on_pred"] = as_metrics_pred["action_sensitivity"]
            else:
                idm_loss_on_pred, _, _ = _idm_loss(self.idm, pred_z_t_flat, pred_z_tp1_flat, pred_act_flat, cfg)

            per_step_losses[f"{stage}/idm_loss_on_pred"] = idm_loss_on_pred.detach()
            idm_loss = idm_loss + idm_pred_weight * idm_loss_on_pred
            per_step_losses[f"{stage}/idm_pred_weight"] = torch.tensor(idm_pred_weight, device=emb.device)

        per_step_losses[f"{stage}/idm_loss_gt"] = idm_loss_gt.detach()

    # ===== Loss 4: Contrastive Next-State Loss =====
    contrastive_loss = torch.tensor(0.0, device=emb.device)
    if contrastive_weight > 0:
        # For each rollout step, sample WRONG actions from other batch elements
        # and enforce: ||pred(z_t, a_correct) - z_{t+1}|| < ||pred(z_t, a_wrong) - z_{t+1}|| - margin

        B = emb.size(0)
        total_contrastive = 0.0
        n_contrast_steps = 0

        for t in range(rollout_steps):
            # Current context: we need to rollout from step t
            # For efficiency, we use the GT-action rollout's context up to step t-1
            # and then branch: one with correct action, one with wrong action
            if t == 0:
                # For step 0, context is just ctx_emb
                base_emb = ctx_emb.clone()
                base_act = ctx_act_raw.clone()
            else:
                # Use the GT rollout up to step t-1 as context
                base_emb = torch.cat([ctx_emb, rollout_pred_emb[:, :t]], dim=1)
                base_act = torch.cat([ctx_act_raw, fut_act_raw[:, :t]], dim=1)

            # Ground truth next state
            z_tp1 = tgt_emb[:, t]  # (B, D)

            # Correct action prediction (already computed in rollout)
            pred_correct = rollout_pred_emb[:, t]  # (B, D)
            dist_correct = (pred_correct - z_tp1).norm(dim=-1)  # (B,)

            # Sample wrong actions from other batch elements
            for _ in range(min(contrastive_negatives, B - 1)):
                # Random permutation to get wrong actions
                perm = torch.randperm(B, device=emb.device)
                # Make sure perm[i] != i for each element
                # Simple approach: shift by 1
                wrong_idx = (torch.arange(B, device=emb.device) + 1) % B

                wrong_act = fut_act_raw[wrong_idx, t:t+1]  # (B, 1, action_dim)

                # Rollout one step with wrong action from base context
                # Clone to avoid modifying the original
                wrong_emb = base_emb.clone()
                wrong_act_raw_full = torch.cat([base_act, wrong_act], dim=1)

                act_emb_w = model.action_encoder(wrong_act_raw_full[:, -hs:])
                pred_w = model.predict(wrong_emb[:, -hs:], act_emb_w)
                pred_wrong = pred_w[:, -1]  # (B, D)

                dist_wrong = (pred_wrong - z_tp1).norm(dim=-1)  # (B,)

                # Hinge: dist_correct + margin < dist_wrong
                # i.e., wrong action prediction must be at least `margin` farther from GT
                step_contrastive = F.relu(dist_correct + contrastive_margin - dist_wrong).mean()
                total_contrastive += step_contrastive
                n_contrast_steps += 1

        if n_contrast_steps > 0:
            contrastive_loss = total_contrastive / n_contrast_steps

        per_step_losses[f"{stage}/contrastive_loss"] = contrastive_loss.detach()

    # ===== Loss 5: SigReg =====
    sigreg_loss = self.sigreg(emb.transpose(0, 1))

    # ===== Total loss =====
    output["pred_loss"] = pred_loss
    output["sigreg_loss"] = sigreg_loss
    output["action_effect_loss"] = ae_loss
    output["idm_loss"] = idm_loss
    output["contrastive_loss"] = contrastive_loss
    output["loss"] = (
        pred_loss
        + lambd * sigreg_loss
        + ae_weight * ae_loss
        + idm_weight * idm_loss
        + contrastive_weight * contrastive_loss
    )

    # ----- Action conditioning monitoring -----
    action_stats = {}
    pred_module = model.predictor
    action_mode = getattr(pred_module, 'action_mode', 'adaln')

    for li, layer in enumerate(pred_module.transformer.layers):
        if hasattr(layer, 'adaLN_modulation'):
            for name, param in layer.adaLN_modulation.named_parameters():
                full_name = f"layer{li}.adaLN.{name}"
                if param.grad is not None:
                    action_stats[f"{stage}/adaLN_grad_norm/{full_name}"] = param.grad.norm().detach()
                    action_stats[f"{stage}/adaLN_weight_absmean/{full_name}"] = param.data.abs().mean().detach()

        if hasattr(layer, 'cross_attn'):
            for name, param in layer.cross_attn.named_parameters():
                full_name = f"layer{li}.cross_attn.{name}"
                if param.grad is not None:
                    action_stats[f"{stage}/cross_attn_grad_norm/{full_name}"] = param.grad.norm().detach()

        if hasattr(layer, 'cross_gate'):
            action_stats[f"{stage}/cross_gate/layer{li}"] = layer.cross_gate.data.detach()

    # ----- Staged IDM freeze -----
    if idm_weight > 0 and hasattr(self, 'idm') and idm_stop_grad and idm_freeze_after_steps > 0:
        should_freeze = int(self.global_step) >= idm_freeze_after_steps
        is_frozen = getattr(self, "_idm_frozen", False)
        if should_freeze and not is_frozen:
            for p in self.idm.parameters():
                p.requires_grad_(False)
            self._idm_frozen = True
            logger.info("IDM frozen at global_step={} (freeze_after_steps={})", int(self.global_step), idm_freeze_after_steps)
        elif (not should_freeze) and is_frozen:
            for p in self.idm.parameters():
                p.requires_grad_(True)
            self._idm_frozen = False
        action_stats[f"{stage}/idm_frozen_flag"] = torch.tensor(
            1.0 if getattr(self, "_idm_frozen", False) else 0.0, device=emb.device
        )

    # IDM param monitoring
    if idm_weight > 0 and hasattr(self, 'idm'):
        for name, param in self.idm.named_parameters():
            if param.grad is not None:
                action_stats[f"{stage}/idm_grad_norm/{name}"] = param.grad.norm().detach()
        # Variational IDM: log mu and log_var head statistics
        if hasattr(self.idm, 'log_var_head'):
            action_stats[f"{stage}/idm/log_var_mean"] = self.idm.log_var_head.weight.data.mean().detach()
            action_stats[f"{stage}/idm/log_var_bias_mean"] = self.idm.log_var_head.bias.data.mean().detach()
            # Additional: log_var output statistics (how certain IDM is)
            # Sample a forward pass to get actual log_var values
            with torch.no_grad():
                sample_z_t = emb[:, 0]  # (B, D)
                sample_z_tp1 = emb[:, 1]  # (B, D)
                _, sample_log_var = self.idm(sample_z_t, sample_z_tp1)
                action_stats[f"{stage}/idm/log_var_output_mean"] = sample_log_var.mean().detach()
                action_stats[f"{stage}/idm/log_var_output_std"] = sample_log_var.std().detach()
                action_stats[f"{stage}/idm/sigma_output_mean"] = sample_log_var.exp().sqrt().mean().detach()
        elif hasattr(self.idm, 'camera_logvar_head') and self.idm.camera_logvar_head is not None:
            action_stats[f"{stage}/idm/camera_logvar_mean"] = self.idm.camera_logvar_head.weight.data.mean().detach()
            action_stats[f"{stage}/idm/camera_logvar_bias_mean"] = self.idm.camera_logvar_head.bias.data.mean().detach()
            with torch.no_grad():
                sample_z_t = emb[:, 0]
                sample_z_tp1 = emb[:, 1]
                sample_out = self.idm(sample_z_t, sample_z_tp1)
                if isinstance(sample_out, tuple) and len(sample_out) == 3:
                    _, _, sample_log_var = sample_out
                elif isinstance(sample_out, tuple) and len(sample_out) == 6:
                    _, _, _, sample_log_var, _, _ = sample_out
                else:
                    sample_log_var = None
                if sample_log_var is not None:
                    action_stats[f"{stage}/idm/camera_logvar_output_mean"] = sample_log_var.mean().detach()
                    action_stats[f"{stage}/idm/camera_logvar_output_std"] = sample_log_var.std().detach()
                    action_stats[f"{stage}/idm/camera_sigma_output_mean"] = sample_log_var.exp().sqrt().mean().detach()

    losses_dict = {f"{stage}/{k}": v.detach() for k, v in output.items() if "loss" in k}
    losses_dict.update(per_step_losses)
    losses_dict.update(action_stats)
    self.log_dict(losses_dict, on_step=True, sync_dist=True)
    return output


@hydra.main(version_base=None, config_path=str(_HERE / "config"), config_name="train")
def run(cfg):
    built_data = build_data(cfg)
    dataset = built_data["dataset"]
    dataset_len = built_data["dataset_len"]
    train_set = built_data["train_set"]
    val_set = built_data["val_set"]
    test_set = built_data["test_set"]
    train = built_data["train_loader"]
    val = built_data["val_loader"]

    data_module = spt.data.DataModule(train=train, val=val)
    world_model = build_training_module(cfg, lejepa_rollout_v2_forward)

    ##########################
    ##       training       ##
    ##########################

    run_id = cfg.get("subdir") or ""
    run_dir = Path(cfg.get("run_dir") or Path(swm.data.utils.get_cache_dir(), run_id)).resolve()

    loggers = []
    if "tensorboard" in cfg and cfg.tensorboard.enabled:
        save_dir = cfg.tensorboard.get("save_dir") or str(
            Path(swm.data.utils.get_cache_dir(), "tensorboard")
        )
        tb_logger = TensorBoardLogger(
            save_dir=save_dir,
            name=cfg.tensorboard.get("name", cfg.output_model_name),
            version=cfg.tensorboard.get("version", run_id or None),
            default_hp_metric=False,
        )
        tb_logger.log_hyperparams(OmegaConf.to_container(cfg))
        loggers.append(tb_logger)

    if cfg.wandb.enabled:
        wb_logger = WandbLogger(**cfg.wandb.config)
        wb_logger.log_hyperparams(OmegaConf.to_container(cfg))
        loggers.append(wb_logger)

    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w") as f:
        OmegaConf.save(cfg, f)

    split_meta = {
        "seed": cfg.seed,
        "dataset_len": dataset_len,
        "train_size": len(train_set),
        "val_size": len(val_set),
        "test_size": len(test_set),
        "train_split": float(cfg.train_split),
        "val_split": float(cfg.get("val_split", 0.0)),
        "test_split": float(cfg.get("test_split", 0.0)),
    }
    with open(run_dir / "split_meta.json", "w", encoding="utf-8") as f:
        json.dump(split_meta, f, indent=2, ensure_ascii=False)
    torch.save(
        {
            "train_indices": list(train_set.indices),
            "val_indices": list(val_set.indices),
            "test_indices": list(test_set.indices),
        },
        run_dir / "split_indices.pt",
    )
    logger.info(
        "Dataset split prepared: train={} val={} test={}",
        len(train_set), len(val_set), len(test_set),
    )

    callbacks = []

    if "progress_log" in cfg and cfg.progress_log.enabled:
        callbacks.append(
            TrainingHeartbeatCallback(
                first_n_batches=cfg.progress_log.get("first_n_batches", 5),
                every_n_batches=cfg.progress_log.get("every_n_batches", 100),
            )
        )

    object_dump_callback = ModelObjectCallBack(
        dirpath=run_dir, filename=cfg.output_model_name, epoch_interval=1,
    )
    callbacks.append(object_dump_callback)

    _ckpt_every_steps = cfg.trainer.get("checkpoint_every_steps", 10000)
    with open_dict(cfg.trainer):
        if "checkpoint_every_steps" in cfg.trainer:
            del cfg.trainer.checkpoint_every_steps
    if _ckpt_every_steps > 0:
        from lightning.pytorch.callbacks import ModelCheckpoint as PlModelCheckpoint, EarlyStopping
        step_ckpt = PlModelCheckpoint(
            dirpath=run_dir,
            filename=f"{cfg.output_model_name}_step_{{step}}",
            every_n_train_steps=_ckpt_every_steps,
            save_last=True,
            save_top_k=-1,
        )
        callbacks.append(step_ckpt)

    if "sample_viz" in cfg and cfg.sample_viz.enabled:
        callbacks.append(
            TensorBoardSampleCallback(
                dataset=val_set,
                sample_index=cfg.sample_viz.get("sample_index", 0),
                every_n_epochs=cfg.sample_viz.get("every_n_epochs", 0),
            )
        )

    if "embedding_viz" in cfg and cfg.embedding_viz.enabled:
        callbacks.append(
            TensorBoardEmbeddingCallback(
                val_dataset=val_set,
                every_n_epochs=cfg.embedding_viz.every_n_epochs,
                num_samples=cfg.embedding_viz.num_samples,
            )
        )

    # Action effect evaluation callback
    action_eval_interval = cfg.get("action_eval_every_steps", 2000)
    callbacks.append(
        ActionEffectEvalCallback(
            every_n_steps=action_eval_interval,
            history_size=cfg.wm.history_size,
            rollout_steps=cfg.wm.get("rollout_steps", 12),
        )
    )
    logger.info("ActionEffectEvalCallback registered: every {} steps", action_eval_interval)

    trainer_kwargs = dict(cfg.trainer)
    find_unused = trainer_kwargs.pop("find_unused_parameters", False)
    if find_unused and trainer_kwargs.get("strategy", "auto") == "ddp":
        trainer_kwargs["strategy"] = DDPStrategy(find_unused_parameters=True)

    early_stop_cfg = cfg.get("early_stopping", {})
    if early_stop_cfg.get("enabled", False):
        callbacks.append(
            EarlyStopping(
                monitor=early_stop_cfg.get("monitor", "validate/pred_loss_epoch"),
                patience=early_stop_cfg.get("patience", 8),
                min_delta=early_stop_cfg.get("min_delta", 1e-4),
                mode=early_stop_cfg.get("mode", "min"),
                verbose=True,
            )
        )

    trainer = pl.Trainer(
        **trainer_kwargs,
        callbacks=callbacks,
        num_sanity_val_steps=cfg.get("num_sanity_val_steps", 0),
        logger=loggers if loggers else None,
        enable_checkpointing=True,
    )

    manager = spt.Manager(
        trainer=trainer,
        module=world_model,
        data=data_module,
        ckpt_path=(
            run_dir / f"{cfg.output_model_name}_weights.ckpt" if (run_dir / f"{cfg.output_model_name}_weights.ckpt").exists()
            else Path(str(cfg.get("resume_ckpt", ""))) if cfg.get("resume_ckpt", "") and Path(str(cfg.get("resume_ckpt", ""))).exists()
            else None
        ),
    )

    logger.info("Calling stable_pretraining Manager; training loop should start now.")
    logger.info(">>> ROLLOUT V2 MODE: rollout_steps={}, ae_weight={}, ae_mode={}, "
                "idm_weight={}, idm_stop_grad={}, contrastive_weight={}",
                cfg.wm.get("rollout_steps", 12),
                cfg.loss.get("action_effect", {}).get("weight", 0.0),
                cfg.loss.get("action_effect", {}).get("mode", "l2"),
                cfg.loss.get("idm", {}).get("weight", 0.0),
                cfg.loss.get("idm", {}).get("stop_grad", False),
                cfg.loss.get("contrastive", {}).get("weight", 0.0))
    manager()
    return


if __name__ == "__main__":
    run()
