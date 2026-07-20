from functools import partial

import stable_pretraining as spt
import torch
from loguru import logger

from model.jepa import JEPA
from model.module import (
    ARPredictor,
    Embedder,
    MLP,
    SIGReg,
    InverseDynamicsModel,
    StructuredInverseDynamicsModel,
    FamilyAwareInverseDynamicsModel,
    VariationalInverseDynamicsModel,
)


def build_training_module(cfg, forward_fn):
    encoder = spt.backbone.utils.vit_hf(
        cfg.encoder_scale,
        patch_size=cfg.patch_size,
        image_size=cfg.img_size,
        pretrained=False,
        use_mask_token=False,
    )

    hidden_dim = encoder.config.hidden_size
    embed_dim = cfg.wm.get("embed_dim", hidden_dim)
    effective_act_dim = cfg.data.dataset.frameskip * cfg.wm.action_dim

    action_mode = cfg.predictor.get("action_mode", "adaln")
    predictor = ARPredictor(
        num_frames=cfg.wm.history_size,
        input_dim=embed_dim,
        hidden_dim=hidden_dim,
        output_dim=hidden_dim,
        action_mode=action_mode,
        action_dim=embed_dim,
        **{k: v for k, v in cfg.predictor.items() if k != "action_mode"},
    )
    action_encoder = Embedder(input_dim=effective_act_dim, emb_dim=embed_dim)
    projector = MLP(
        input_dim=hidden_dim,
        output_dim=embed_dim,
        hidden_dim=2048,
        norm_fn=torch.nn.BatchNorm1d,
    )
    predictor_proj = MLP(
        input_dim=hidden_dim,
        output_dim=embed_dim,
        hidden_dim=2048,
        norm_fn=torch.nn.BatchNorm1d,
    )

    model = JEPA(
        encoder=encoder,
        predictor=predictor,
        action_encoder=action_encoder,
        projector=projector,
        pred_proj=predictor_proj,
    )

    idm_mode = cfg.loss.get("idm", {}).get("mode", "deterministic")
    if idm_mode == "variational":
        idm_module = VariationalInverseDynamicsModel(
            z_dim=embed_dim,
            action_dim=effective_act_dim,
            hidden_dim=cfg.loss.get("idm", {}).get("hidden_dim", 512),
            beta=cfg.loss.get("idm", {}).get("beta", 1e-3),
            min_log_var=cfg.loss.get("idm", {}).get("min_log_var", -10.0),
            max_log_var=cfg.loss.get("idm", {}).get("max_log_var", 4.0),
        )
    elif idm_mode == "structured":
        idm_module = StructuredInverseDynamicsModel(
            z_dim=embed_dim,
            action_dim=effective_act_dim,
            hidden_dim=cfg.loss.get("idm", {}).get("hidden_dim", 512),
            frameskip=cfg.data.dataset.frameskip,
            camera_nll=cfg.loss.get("idm", {}).get("camera_nll", True),
            min_log_var=cfg.loss.get("idm", {}).get("min_log_var", -6.0),
            max_log_var=cfg.loss.get("idm", {}).get("max_log_var", 2.0),
            init_scale=cfg.loss.get("idm", {}).get("init_scale", 1e-3),
        )
    elif idm_mode == "family_stepwise":
        idm_module = FamilyAwareInverseDynamicsModel(
            z_dim=embed_dim,
            action_dim=effective_act_dim,
            hidden_dim=cfg.loss.get("idm", {}).get("hidden_dim", 512),
            frameskip=cfg.data.dataset.frameskip,
            camera_nll=cfg.loss.get("idm", {}).get("camera_nll", True),
            min_log_var=cfg.loss.get("idm", {}).get("min_log_var", -6.0),
            max_log_var=cfg.loss.get("idm", {}).get("max_log_var", 2.0),
            init_scale=cfg.loss.get("idm", {}).get("init_scale", 1e-3),
        )
    else:
        idm_module = InverseDynamicsModel(
            z_dim=embed_dim,
            action_dim=effective_act_dim,
            hidden_dim=cfg.loss.get("idm", {}).get("hidden_dim", 512),
        )

    idm_weight = cfg.loss.get("idm", {}).get("weight", 0.0)
    idm_stop_grad = cfg.loss.get("idm", {}).get("stop_grad", False)
    idm_freeze_after_steps = int(cfg.loss.get("idm", {}).get("freeze_after_steps", 0))

    optimizers = {
        "model_opt": {
            "modules": "model",
            "optimizer": dict(cfg.optimizer),
            "scheduler": {"type": "LinearWarmupCosineAnnealingLR"},
            "interval": "step",
        },
    }

    if idm_weight > 0:
        if idm_stop_grad and idm_mode != "variational" and idm_freeze_after_steps <= 0:
            for p in idm_module.parameters():
                p.requires_grad_(False)
            logger.info("IDM stop_grad=True (deterministic): IDM params will NOT be updated by optimizer")
        else:
            if idm_mode == "variational":
                logger.info(
                    "Variational IDM: IDM params WILL be updated (beta={})",
                    cfg.loss.get("idm", {}).get("beta", 1e-3),
                )
            elif idm_stop_grad and idm_freeze_after_steps > 0:
                logger.info(
                    "Staged stop-grad IDM: IDM params WILL be updated until step {}, then frozen",
                    idm_freeze_after_steps,
                )
            else:
                logger.info("Deterministic IDM: IDM params WILL be updated")
            optimizers["idm_opt"] = {
                "modules": "idm",
                "optimizer": dict(cfg.optimizer),
                "scheduler": {"type": "LinearWarmupCosineAnnealingLR"},
                "interval": "step",
            }

    return spt.Module(
        model=model,
        idm=idm_module,
        sigreg=SIGReg(**cfg.loss.sigreg.kwargs),
        forward=partial(forward_fn, cfg=cfg),
        optim=optimizers,
    )
