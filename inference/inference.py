#!/usr/bin/env python3
"""ActsWM ? CEM ???????

?????
  - ?? sub-step ? 25 ????????????
  - ??????????????????????
  - ????????????????
  - ???????????????? chunk?MPC?
  - ??????????????????
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
import torch.nn.functional as F

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
for p in (str(HERE), str(PROJECT_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from run_inference import (
    _load_lewm,
    _normalize_pixels,
    _extract_frame,
    _raw_to_env_action,
    _RAW_KEY_TO_IDX,
    _compute_chunk_action_stats,
    ACTION_DIM,
    TASK_CONFIGS,
    create_env,
)


DEMO_TASK_CONFIGS = dict(TASK_CONFIGS)
DEMO_TASK_CONFIGS.update({
    "mine_iron_ore": {
        "instruction": "mine_block:iron_ore",
        "env_instruction": "mine_block:iron_ore",
        "biome": "plains",
        "reward_conf": [{"event": "mine_block", "max_reward_times": 1, "reward": 1.0,
                         "objects": ["iron_ore"], "identity": "mine iron ore"}],
        "init_inventory": [{"slot": 0, "type": "stone_pickaxe", "quantity": 1}],
        "commands": ["/time set day"],
    },
    "place_torch": {
        "instruction": "use_item:torch",
        "env_instruction": "use_item:torch",
        "biome": "plains",
        "reward_conf": [{"event": "use_item", "max_reward_times": 1, "reward": 1.0,
                         "objects": ["torch"], "identity": "place torch"}],
        "init_inventory": [{"slot": 0, "type": "torch", "quantity": 16}],
        "commands": ["/time set night"],
    },
    "chop_tree": {
        "instruction": "mine_block:oak_log",
        "env_instruction": "mine_block:oak_log",
        "biome": "forest",
        "reward_conf": [{"event": "mine_block", "max_reward_times": 1, "reward": 1.0,
                         "objects": ["oak_log"], "identity": "chop tree"}],
        "init_inventory": [{"slot": 0, "type": "wooden_axe", "quantity": 1}],
        "commands": ["/time set day"],
    },
    "pillar_up": {
        "instruction": "use_item:dirt",
        "env_instruction": "use_item:dirt",
        "biome": "plains",
        "reward_conf": [{"event": "use_item", "max_reward_times": 1, "reward": 1.0,
                         "objects": ["dirt"], "identity": "pillar up"}],
        "init_inventory": [{"slot": 0, "type": "dirt", "quantity": 64}],
        "commands": ["/time set day"],
    },
    "place_t_shape": {
        "instruction": "use_item:gold_block",
        "env_instruction": "use_item:gold_block",
        "biome": "plains",
        "reward_conf": [{"event": "use_item", "max_reward_times": 2, "reward": 1.0,
                         "objects": ["gold_block"], "identity": "place stack"}],
        "init_inventory": [{"slot": 0, "type": "gold_block", "quantity": 64}],
        "commands": ["/time set day"],
    },
    "dig_fill_stack": {
        "instruction": "dig fill and stack cobblestone",
        "env_instruction": "use_item:cobblestone",
        "biome": "plains",
        "reward_conf": [{"event": "use_item", "max_reward_times": 3, "reward": 1.0,
                         "objects": ["cobblestone"], "identity": "dig fill stack"}],
        "init_inventory": [{"slot": 0, "type": "cobblestone", "quantity": 64}],
        "commands": ["/time set day"],
    },
})


# ── Fixed actions ──

def make_forward_action():
    raw = np.zeros(ACTION_DIM, dtype=np.float32)
    raw[_RAW_KEY_TO_IDX["forward"]] = 1.0
    return raw

def make_forward_attack_down_action(camera_scale=2.0):
    """Forward + attack + pitch down, using STEVE-scale camera values.
    
    NOTE: This is used for the REFERENCE TRAJECTORY only (actions go directly 
    to env, NOT through action_encoder). So OOD values are fine here.
    raw[0]=0.5 with camera_scale=2.0 → env gets 1.0°/step → slow look-down.
    """
    raw = np.zeros(ACTION_DIM, dtype=np.float32)
    raw[_RAW_KEY_TO_IDX["forward"]] = 1.0
    raw[_RAW_KEY_TO_IDX["attack"]] = 1.0
    raw[0] = 0.5  # pitch down — OK for env, NOT for action_encoder
    raw[1] = 0.0
    return raw

def make_back_action():
    raw = np.zeros(ACTION_DIM, dtype=np.float32)
    raw[_RAW_KEY_TO_IDX["back"]] = 1.0
    return raw

def make_noop_action():
    return np.zeros(ACTION_DIM, dtype=np.float32)


def make_forward_use_down_action(camera_scale=2.0):
    raw = np.zeros(ACTION_DIM, dtype=np.float32)
    raw[_RAW_KEY_TO_IDX["forward"]] = 1.0
    raw[_RAW_KEY_TO_IDX["use"]] = 1.0
    raw[0] = 0.25
    raw[1] = 0.0
    return raw


def make_jump_use_down_action(camera_scale=2.0):
    raw = np.zeros(ACTION_DIM, dtype=np.float32)
    raw[_RAW_KEY_TO_IDX["jump"]] = 1.0
    raw[_RAW_KEY_TO_IDX["use"]] = 1.0
    raw[0] = 0.45
    raw[1] = 0.0
    return raw


def make_turn_action(yaw_deg: float = 12.0, pitch_deg: float = 0.0, forward: bool = False):
    raw = np.zeros(ACTION_DIM, dtype=np.float32)
    if forward:
        raw[_RAW_KEY_TO_IDX["forward"]] = 1.0
    raw[0] = np.float32(pitch_deg / 2.0)
    raw[1] = np.float32(yaw_deg / 2.0)
    return raw


def make_attack_down_action(pitch_deg: float = 45.0, forward: bool = False):
    raw = np.zeros(ACTION_DIM, dtype=np.float32)
    if forward:
        raw[_RAW_KEY_TO_IDX["forward"]] = 1.0
    raw[_RAW_KEY_TO_IDX["attack"]] = 1.0
    raw[0] = np.float32(pitch_deg / 2.0)
    raw[1] = 0.0
    return raw


def make_attack_down_yaw_action(pitch_deg: float = 82.0, yaw_deg: float = 0.0, forward: bool = False):
    raw = np.zeros(ACTION_DIM, dtype=np.float32)
    if forward:
        raw[_RAW_KEY_TO_IDX["forward"]] = 1.0
    raw[_RAW_KEY_TO_IDX["attack"]] = 1.0
    raw[0] = np.float32(pitch_deg / 2.0)
    raw[1] = np.float32(yaw_deg / 2.0)
    return raw


def make_use_down_action(pitch_deg: float = 35.0, forward: bool = False):
    raw = np.zeros(ACTION_DIM, dtype=np.float32)
    if forward:
        raw[_RAW_KEY_TO_IDX["forward"]] = 1.0
    raw[_RAW_KEY_TO_IDX["use"]] = 1.0
    raw[0] = np.float32(pitch_deg / 2.0)
    raw[1] = 0.0
    return raw


def make_back_step_action():
    raw = np.zeros(ACTION_DIM, dtype=np.float32)
    raw[_RAW_KEY_TO_IDX["back"]] = 1.0
    return raw


def _make_back_look_down_action(pitch_deg: float = 8.0):
    raw = np.zeros(ACTION_DIM, dtype=np.float32)
    raw[_RAW_KEY_TO_IDX["back"]] = 1.0
    raw[0] = np.float32(pitch_deg / 2.0)
    return raw


def make_forward_step_action():
    raw = np.zeros(ACTION_DIM, dtype=np.float32)
    raw[_RAW_KEY_TO_IDX["forward"]] = 1.0
    return raw


def _build_demo_reference_script(task_name: str, camera_scale: float) -> tuple[list[np.ndarray], dict]:
    if task_name in ("mine_stone", "mine_iron_ore"):
        mine_cycle = (
            [make_attack_down_action(pitch_deg=82.0, forward=False)] * 24
            + [make_attack_down_action(pitch_deg=82.0, forward=True)] * 4
            + [make_attack_down_action(pitch_deg=82.0, forward=False)] * 24
            + [make_back_step_action()] * 4
        )
        seq = (
            [make_turn_action(yaw_deg=4.0, pitch_deg=6.0, forward=False)] * 8
            + [make_turn_action(yaw_deg=4.0, pitch_deg=6.0, forward=False)] * 8
            + [make_turn_action(yaw_deg=0.0, pitch_deg=10.0, forward=True)] * 12
            + [make_forward_step_action()] * 4
            + mine_cycle * 5
        )
        meta = {"type": "slow_turn_down_walk_forward_then_forward_back_mine", "phase_lengths": [8, 8, 12, 4, len(mine_cycle) * 5], "mine_sweep_repeats": 5}
        return seq, meta
    if task_name in ("mine_oak_log", "chop_tree"):
        seq = (
            [make_forward_action()] * 10
            + [make_turn_action(yaw_deg=3.0, pitch_deg=0.0, forward=False)] * 6
            + [make_turn_action(yaw_deg=3.0, pitch_deg=0.0, forward=False)] * 6
            + [make_attack_down_action(pitch_deg=0.0, forward=False)] * 70
            + [make_noop_action()] * 20
        )
        meta = {"type": "walk_slow_turn_chop_stop", "phase_lengths": [10, 6, 6, 70, 20]}
        return seq, meta
    if task_name == "place_torch":
        seq = (
            [make_turn_action(yaw_deg=3.0, pitch_deg=0.0, forward=False)] * 8
            + [make_turn_action(yaw_deg=3.0, pitch_deg=0.0, forward=False)] * 8
            + [make_forward_action()] * 18
            + [make_turn_action(yaw_deg=0.0, pitch_deg=6.0, forward=False)] * 6
            + [make_turn_action(yaw_deg=0.0, pitch_deg=6.0, forward=False)] * 6
            + [make_noop_action()] * 20
            + [make_use_down_action(pitch_deg=28.0, forward=False)] * 28
        )
        meta = {"type": "slow_turn_walk_slow_pitch_wait_place_torch", "phase_lengths": [8, 8, 18, 6, 6, 20, 28]}
        return seq, meta
    if task_name == "pillar_up":
        seq = [make_noop_action()] * 10
        seq += [make_turn_action(yaw_deg=0.0, pitch_deg=9.0, forward=False)] * 5
        seq += [make_turn_action(yaw_deg=0.0, pitch_deg=9.0, forward=False)] * 5
        seq += [make_noop_action()] * 10
        for _ in range(6):
            a = make_jump_use_down_action(camera_scale)
            a[0] = np.float32(45.0 / camera_scale)
            seq.extend([make_noop_action(), a.copy(), make_noop_action(), make_noop_action(), a.copy()] + [make_noop_action()] * 10)
        meta = {"type": "pillar_face_forward_then_pitch_down_wait_then_build", "phase_lengths": [10, 5, 5, 10, 90], "target_pitch_deg": 90.0, "target_stack_count": 6, "pause_per_layer_steps": 10}
        return seq, meta
    if task_name == "place_t_shape":
        # Stack 3 blocks: jump×4 then use×4 per chunk, minimize noop
        seq = [make_turn_action(yaw_deg=0.0, pitch_deg=5.0, forward=False)] * 6
        seq += [make_noop_action()] * 2
        jump_act = np.zeros(ACTION_DIM, dtype=np.float32)
        jump_act[_RAW_KEY_TO_IDX["jump"]] = 1.0
        use_act = np.zeros(ACTION_DIM, dtype=np.float32)
        use_act[_RAW_KEY_TO_IDX["use"]] = 1.0
        use_act[0] = np.float32(45.0 / camera_scale)
        for _ in range(3):
            # jump chunk + use chunk + short wait
            seq.extend([jump_act.copy()] * 4 + [use_act.copy()] * 4 + [make_noop_action()] * 4)
        meta = {
            "type": "place_stack_3_jump_use",
            "phase_lengths": [6, 6, 4, len(seq) - 16],
            "num_blocks": 3,
        }
        return seq, meta
    if task_name == "dig_fill_stack":
        # Phase 1: look down ~70° to aim at ground
        look_down1  = [make_turn_action(yaw_deg=0.0, pitch_deg=5.0, forward=False)] * 14
        # Phase 2: dig one block (attack ~20 frames, dirt takes ~15 hits)
        dig         = [make_attack_down_action(pitch_deg=0.0, forward=False)] * 20
        noop1       = [make_noop_action()] * 10  # wait for block to disappear
        # Phase 3: fill the hole (use cobblestone)
        fill        = [make_use_down_action(pitch_deg=0.0, forward=False)] * 4
        noop2       = [make_noop_action()] * 6   # wait for block to appear
        # Phase 4: look up slightly to aim at top of filled block
        look_up1    = [make_turn_action(yaw_deg=0.0, pitch_deg=-5.0, forward=False)] * 4
        # Phase 5: stack block 2
        stack1      = [make_use_down_action(pitch_deg=0.0, forward=False)] * 4
        noop3       = [make_noop_action()] * 6   # wait for block to appear
        # Phase 6: look up again to aim at top of block 2
        look_up2    = [make_turn_action(yaw_deg=0.0, pitch_deg=-5.0, forward=False)] * 4
        # Phase 7: stack block 3
        stack2      = [make_use_down_action(pitch_deg=0.0, forward=False)] * 4
        noop4       = [make_noop_action()] * 4
        seq = look_down1 + dig + noop1 + fill + noop2 + look_up1 + stack1 + noop3 + look_up2 + stack2 + noop4
        meta = {
            "type": "dig_fill_stack_3",
            "phase_lengths": [len(look_down1), len(dig)+len(noop1),
                               len(fill)+len(noop2),
                               len(look_up1)+len(stack1)+len(noop3)+len(look_up2)+len(stack2)+len(noop4)],
            "num_blocks_placed": 3,
        }
        return seq, meta
    seq = [make_forward_action()] * 60 + [make_forward_attack_down_action(camera_scale)] * 140
    meta = {"type": "default_forward_attack_down", "phase_lengths": [60, 140]}
    return seq, meta


def _compute_bernoulli_probs(
    h5_path: str | Path,
    frameskip: int,
    max_chunks: int,
    seed: int,
) -> np.ndarray:
    """Compute per-dim Bernoulli probabilities for boolean action dims (2..24).

    Returns array of shape (ACTION_DIM,) where:
      - dims 0,1 (camera): 0.0 (not used for Bernoulli)
      - dims 2..24 (boolean keys): probability of being 1.0 in training data
    """
    h5_path = Path(h5_path)
    rng = np.random.default_rng(seed)
    with h5py.File(h5_path, "r") as f:
        ep_offsets = f["ep_offset"][:]
        ep_lens = f["ep_len"][:]
        starts: list[np.ndarray] = []
        for off, length in zip(ep_offsets, ep_lens):
            n = int(length) // frameskip
            if n > 0:
                starts.append(int(off) + np.arange(n, dtype=np.int64) * frameskip)
        if not starts:
            raise ValueError(f"No complete {frameskip}-step action chunks in {h5_path}")
        starts_arr = np.concatenate(starts)
        if max_chunks > 0 and len(starts_arr) > max_chunks:
            starts_arr = np.sort(rng.choice(starts_arr, size=max_chunks, replace=False))
        # Sample individual steps instead of full chunks for Bernoulli stats
        all_step_indices = np.concatenate([
            np.arange(int(s), int(s) + frameskip) for s in starts_arr
        ])
        if max_chunks > 0:
            sample_idx = rng.choice(all_step_indices, size=min(len(all_step_indices), max_chunks * frameskip), replace=False)
            sample_idx.sort()
        else:
            sample_idx = all_step_indices
        actions = f["action"][sample_idx]  # (N, ACTION_DIM)

    probs = np.zeros(ACTION_DIM, dtype=np.float32)
    for d in range(2, ACTION_DIM):
        probs[d] = float((actions[:, d] > 0.5).mean())
        # Clamp to [0.01, 0.99] to avoid degenerate Bernoulli
        probs[d] = np.clip(probs[d], 0.01, 0.99)
    return probs


def _classify_action(raw: np.ndarray) -> str:
    """Classify a single 25-dim raw action into a short name for diagnostics."""
    has = {name: raw[idx] > 0.5 for name, idx in _RAW_KEY_TO_IDX.items()}
    parts = []
    if has.get("forward"):
        parts.append("fwd")
    if has.get("back"):
        parts.append("back")
    if has.get("attack"):
        parts.append("atk")
    if has.get("use"):
        parts.append("use")
    if has.get("jump"):
        parts.append("jump")
    if has.get("sneak"):
        parts.append("sneak")
    if has.get("left"):
        parts.append("left")
    if has.get("right"):
        parts.append("right")
    pitch = raw[0]
    yaw = raw[1]
    # Use a lower raw threshold so planner-space camera alignment actions
    # (e.g. raw pitch ~= 0.0444 => 8 deg effective) are not mislabeled as noop.
    if abs(pitch) > 0.02:
        parts.append(f"p{pitch:+.1f}")
    if abs(yaw) > 0.02:
        parts.append(f"y{yaw:+.1f}")
    if not parts:
        return "noop"
    return "+".join(parts)


def _coarse_action_type_from_raw(raw: np.ndarray, camera_exec_mult: float, camera_scale: float) -> str:
    has_forward = raw[_RAW_KEY_TO_IDX["forward"]] > 0.5
    has_attack = raw[_RAW_KEY_TO_IDX["attack"]] > 0.5
    pitch_deg_effective = float(raw[0] * camera_exec_mult * camera_scale)
    yaw_deg_effective = float(raw[1] * camera_exec_mult * camera_scale)
    if has_forward and has_attack and abs(pitch_deg_effective) > 5:
        return "fwd+atk+cam"
    if has_forward and has_attack:
        return "fwd+atk"
    if has_forward and abs(pitch_deg_effective) > 5:
        return "fwd+cam"
    if has_attack and abs(pitch_deg_effective) > 5:
        return "atk+cam"
    if has_forward:
        return "forward"
    if has_attack:
        return "attack"
    if abs(pitch_deg_effective) > 5 or abs(yaw_deg_effective) > 5:
        return "cam_only"
    if abs(pitch_deg_effective) < 0.5 and abs(yaw_deg_effective) < 0.5 and not has_forward and not has_attack:
        return "noop"
    return "other"


PRIMITIVE_V1_ACTION_PROTOTYPES = [
    ("noop", {"weight": 0.02, "spec": {}}),
    ("fwd", {"weight": 0.20, "spec": {"forward": 1.0}}),
    ("left", {"weight": 0.08, "spec": {"left": 1.0}}),
    ("right", {"weight": 0.08, "spec": {"right": 1.0}}),
    ("jump", {"weight": 0.10, "spec": {"jump": 1.0}}),
    ("atk", {"weight": 0.06, "spec": {"attack": 1.0}}),
    ("fwd+jump", {"weight": 0.12, "spec": {"forward": 1.0, "jump": 1.0}}),
    ("fwd+atk", {"weight": 0.12, "spec": {"forward": 1.0, "attack": 1.0}}),
    ("yaw_left_small", {"weight": 0.07, "spec": {"camera_yaw": -0.25}}),
    ("yaw_right_small", {"weight": 0.07, "spec": {"camera_yaw": 0.25}}),
    ("pitch_down_small", {"weight": 0.08, "spec": {"camera_pitch": 0.25}}),
    ("fwd+atk+pitch_down_small", {"weight": 0.10, "spec": {"forward": 1.0, "attack": 1.0, "camera_pitch": 0.25}}),
]


def _chunk_from_substeps(substeps: list[np.ndarray], frameskip: int) -> np.ndarray:
    if len(substeps) <= 0:
        raise ValueError("substeps must be non-empty")
    if len(substeps) == frameskip:
        seq = substeps
    elif len(substeps) == 1:
        seq = substeps * frameskip
    else:
        # Repeat the last action to fill the chunk, preserving the prefix pattern.
        seq = list(substeps)
        while len(seq) < frameskip:
            seq.append(substeps[-1].copy())
        seq = seq[:frameskip]
    return np.stack(seq, axis=0).reshape(-1).astype(np.float32)


def _plannerize_camera_substeps(substeps: list[np.ndarray], camera_exec_mult: float) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    inv = np.float32(1.0 / camera_exec_mult)
    for raw in substeps:
        a = raw.astype(np.float32, copy=True)
        a[0] *= inv
        a[1] *= inv
        out.append(a)
    return out


def _task_macro_library(task_name: str, frameskip: int, camera_exec_mult: float) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Task-specific macro library to reduce planner jitter.

    These are hand-designed chunk-level primitives. They are deliberately small
    and semantically aligned with the scripted references rather than sampled
    from a noisy continuous/bernoulli space.
    """
    prototypes: list[tuple[str, float, list[np.ndarray]]] = []

    if task_name in ("mine_stone", "mine_iron_ore"):
        prototypes = [
            ("look_down_hold",    0.15, [make_turn_action(yaw_deg=0.0, pitch_deg=8.0, forward=False)] * frameskip),
            ("mine_down_hold",    0.55, [make_attack_down_action(pitch_deg=82.0, forward=False)] * frameskip),
            ("forward",           0.20, [make_forward_action()] * frameskip),
            ("back",              0.10, [make_back_step_action()] * frameskip),
        ]
    elif task_name in ("mine_oak_log", "chop_tree"):
        prototypes = [
            ("forward",           0.20, [make_forward_action()] * frameskip),
            ("turn_right_small",  0.20, [make_turn_action(yaw_deg=3.0, pitch_deg=0.0, forward=False)] * frameskip),
            ("chop",              0.40, [make_attack_down_action(pitch_deg=0.0, forward=False)] * frameskip),
            ("turn_left_small",   0.10, [make_turn_action(yaw_deg=-3.0, pitch_deg=0.0, forward=False)] * frameskip),
            ("pause",             0.10, [make_noop_action()] * frameskip),
        ]
    elif task_name == "place_torch":
        prototypes = [
            ("turn_right_small",  0.20, [make_turn_action(yaw_deg=3.0, pitch_deg=0.0, forward=False)] * frameskip),
            ("forward",           0.20, [make_forward_action()] * frameskip),
            ("look_down_slow",    0.20, [make_turn_action(yaw_deg=0.0, pitch_deg=6.0, forward=False)] * frameskip),
            ("wait",              0.15, [make_noop_action()] * frameskip),
            ("place",             0.25, [make_use_down_action(pitch_deg=28.0, forward=False)] * frameskip),
        ]
    elif task_name == "pillar_up":
        prototypes = [
            ("look_down",      0.20, [make_turn_action(yaw_deg=0.0, pitch_deg=9.0, forward=False)] * frameskip),
            ("wait",           0.20, [make_noop_action()] * frameskip),
            ("place_down",     0.60, [make_use_down_action(pitch_deg=45.0, forward=False)] * frameskip),
        ]
    elif task_name == "place_t_shape":
        _look = make_turn_action(yaw_deg=0.0, pitch_deg=5.0, forward=False)
        _jump = np.zeros(ACTION_DIM, dtype=np.float32)
        _jump[_RAW_KEY_TO_IDX["jump"]] = 1.0
        _use = np.zeros(ACTION_DIM, dtype=np.float32)
        _use[_RAW_KEY_TO_IDX["use"]] = 1.0
        _use[0] = np.float32(45.0 / 2.0)
        # Composite: look_down, look_down, jump, use — one full stack action per chunk
        _stack = [_look.copy(), _look.copy(), _jump.copy(), _use.copy()]
        prototypes = [
            ("stack_action", 0.60, _stack),
            ("forward",      0.20, [make_forward_action()] * frameskip),
            ("back",         0.20, [make_back_step_action()] * frameskip),
        ]
    elif task_name == "dig_fill_stack":
        prototypes = [
            ("look_down",    0.15, [make_turn_action(yaw_deg=0.0, pitch_deg=5.0, forward=False)] * frameskip),
            ("look_up",      0.15, [make_turn_action(yaw_deg=0.0, pitch_deg=-5.0, forward=False)] * frameskip),
            ("dig",          0.35, [make_attack_down_action(pitch_deg=82.0, forward=False)] * frameskip),
            ("place_level",  0.20, [make_use_down_action(pitch_deg=45.0, forward=False)] * frameskip),
            ("place_up",     0.15, [make_use_down_action(pitch_deg=20.0, forward=False)] * frameskip),
        ]
    else:
        prototypes = [
            ("forward", 0.25, [make_forward_action()]),
            ("forward_attack_down", 0.25, [make_forward_attack_down_action()]),
            ("attack_down", 0.20, [make_attack_down_action(pitch_deg=45.0, forward=False)]),
            ("turn_right_small", 0.10, [make_turn_action(yaw_deg=3.0, pitch_deg=0.0, forward=False)]),
            ("pause", 0.20, [make_noop_action()]),
        ]

    names: list[str] = []
    chunks: list[np.ndarray] = []
    weights: list[float] = []
    for name, weight, substeps in prototypes:
        names.append(name)
        planner_substeps = _plannerize_camera_substeps(substeps, camera_exec_mult)
        chunks.append(_chunk_from_substeps(planner_substeps, frameskip))
        weights.append(float(weight))
    probs = np.asarray(weights, dtype=np.float32)
    probs = probs / probs.sum()
    return names, np.stack(chunks, axis=0), probs


def _benchmark_macro_library(task_name: str, frameskip: int, camera_exec_mult: float) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Fixed benchmark macro library for model comparison.

    Design goals:
      - fixed across models
      - small enough to avoid search jitter
      - not so small that planning degenerates into a hard-coded script
      - macros should reflect the task's coarse phases
    """
    prototypes: list[tuple[str, float, list[np.ndarray]]] = []

    if task_name in ("mine_stone", "mine_iron_ore"):
        prototypes = [
            # Mining benchmark library:
            # keep the agent near the start point so environment quirks
            # (water, cliffs, small terrain differences) do not dominate results.
            ("align_down", 0.24, [make_turn_action(yaw_deg=0.0, pitch_deg=8.0, forward=False)]),
            ("align_down_yaw_right", 0.16, [make_turn_action(yaw_deg=2.0, pitch_deg=8.0, forward=False)]),
            ("align_down_yaw_left", 0.10, [make_turn_action(yaw_deg=-2.0, pitch_deg=8.0, forward=False)]),
            ("mine_down_hold", 0.34, [make_attack_down_action(pitch_deg=82.0, forward=False)]),
            ("mine_down_yaw_right", 0.10, [make_attack_down_yaw_action(pitch_deg=82.0, yaw_deg=2.0, forward=False)]),
            ("mine_down_yaw_left", 0.06, [make_attack_down_yaw_action(pitch_deg=82.0, yaw_deg=-2.0, forward=False)]),
        ]
    elif task_name in ("mine_oak_log", "chop_tree"):
        prototypes = [
            ("forward", 0.24, [make_forward_action()]),
            ("turn_right_small", 0.18, [make_turn_action(yaw_deg=3.0, pitch_deg=0.0, forward=False)]),
            ("chop_hold", 0.30, [make_attack_down_action(pitch_deg=0.0, forward=False)]),
            ("forward_chop", 0.18, [make_attack_down_action(pitch_deg=0.0, forward=True)]),
            ("micro_adjust_left", 0.10, [make_turn_action(yaw_deg=-2.0, pitch_deg=0.0, forward=False)]),
        ]
    elif task_name == "place_torch":
        prototypes = [
            ("forward", 0.24, [make_forward_action()]),
            ("turn_right_small", 0.18, [make_turn_action(yaw_deg=3.0, pitch_deg=0.0, forward=False)]),
            ("look_down_slow", 0.18, [make_turn_action(yaw_deg=0.0, pitch_deg=6.0, forward=False)]),
            ("place_hold", 0.24, [make_use_down_action(pitch_deg=28.0, forward=False)]),
            ("forward_place", 0.16, [make_forward_use_down_action()]),
        ]
    elif task_name == "pillar_up":
        a = make_jump_use_down_action()
        a[0] = np.float32(45.0)
        prototypes = [
            ("look_down", 0.24, [make_turn_action(yaw_deg=0.0, pitch_deg=9.0, forward=False)]),
            ("wait", 0.16, [make_noop_action()]),
            ("jump_use", 0.36, [a.copy()]),
            ("jump_use_pulse", 0.24, [make_noop_action(), a.copy(), make_noop_action(), a.copy()]),
        ]
    else:
        prototypes = [
            ("forward", 0.25, [make_forward_action()]),
            ("turn_right_small", 0.15, [make_turn_action(yaw_deg=3.0, pitch_deg=0.0, forward=False)]),
            ("forward_attack_down", 0.30, [make_forward_attack_down_action()]),
            ("attack_down", 0.20, [make_attack_down_action(pitch_deg=45.0, forward=False)]),
            ("look_down", 0.10, [make_turn_action(yaw_deg=0.0, pitch_deg=8.0, forward=False)]),
        ]

    names: list[str] = []
    chunks: list[np.ndarray] = []
    weights: list[float] = []
    for name, weight, substeps in prototypes:
        names.append(name)
        planner_substeps = _plannerize_camera_substeps(substeps, camera_exec_mult)
        chunks.append(_chunk_from_substeps(planner_substeps, frameskip))
        weights.append(float(weight))
    probs = np.asarray(weights, dtype=np.float32)
    probs = probs / probs.sum()
    return names, np.stack(chunks, axis=0), probs


def _filter_prototype_library(
    names: list[str],
    raw: np.ndarray,
    probs: np.ndarray,
    allowed_names: set[str],
) -> tuple[list[str], np.ndarray, np.ndarray]:
    keep_idx = [i for i, n in enumerate(names) if n in allowed_names]
    if not keep_idx:
        return names, raw, probs
    kept_names = [names[i] for i in keep_idx]
    kept_raw = raw[np.asarray(keep_idx, dtype=np.int64)]
    kept_probs = probs[np.asarray(keep_idx, dtype=np.int64)].astype(np.float32)
    kept_probs = kept_probs / max(float(kept_probs.sum()), 1e-8)
    return kept_names, kept_raw, kept_probs


def _build_fixed_action_library(
    action_prototypes: list[tuple[str, dict]],
    frameskip: int,
    camera_exec_mult: float = 1.0,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    names: list[str] = []
    chunks: list[np.ndarray] = []
    weights: list[float] = []
    for name, cfg in action_prototypes:
        raw = np.zeros(ACTION_DIM, dtype=np.float32)
        for key, val in cfg["spec"].items():
            if key == "camera_pitch":
                raw[0] = np.float32(val / camera_exec_mult) if camera_exec_mult > 1.0 else np.float32(val)
            elif key == "camera_yaw":
                raw[1] = np.float32(val / camera_exec_mult) if camera_exec_mult > 1.0 else np.float32(val)
            elif key in _RAW_KEY_TO_IDX:
                raw[_RAW_KEY_TO_IDX[key]] = np.float32(val)
        chunk = np.tile(raw[None, :], (frameskip, 1)).reshape(-1).astype(np.float32)
        names.append(name)
        chunks.append(chunk)
        weights.append(float(cfg["weight"]))
    probs = np.asarray(weights, dtype=np.float32)
    probs = probs / probs.sum()
    return names, np.stack(chunks, axis=0), probs


def _build_ref_support_stats(
    ref_raw_actions: list[np.ndarray],
    frameskip: int,
    action_mean: np.ndarray,
    action_std: np.ndarray,
    action_min: np.ndarray,
    action_max: np.ndarray,
    bernoulli_probs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    ref_arr = np.asarray(ref_raw_actions, dtype=np.float32)
    if ref_arr.ndim != 2 or ref_arr.shape[1] != ACTION_DIM:
        raise ValueError(f"Expected ref_raw_actions with shape (N, {ACTION_DIM}), got {ref_arr.shape}")

    step_mean = ref_arr.mean(axis=0).astype(np.float32)
    step_std = ref_arr.std(axis=0).astype(np.float32)
    step_min = ref_arr.min(axis=0).astype(np.float32)
    step_max = ref_arr.max(axis=0).astype(np.float32)

    # Keep camera search in a narrow ref-centered band.
    cam_eps = 0.05
    for d in (0, 1):
        step_std[d] = max(float(step_std[d]), 0.01)
        step_min[d] = float(step_min[d] - cam_eps)
        step_max[d] = float(step_max[d] + cam_eps)

    ref_probs = bernoulli_probs.copy().astype(np.float32)
    active_bool_dims = []
    for d in range(2, ACTION_DIM):
        p = float((ref_arr[:, d] > 0.5).mean())
        if p > 0.0:
            active_bool_dims.append(d)
            ref_probs[d] = np.clip(p, 0.05, 0.95)
        else:
            ref_probs[d] = 0.0
            step_mean[d] = 0.0
            step_std[d] = 0.0
            step_min[d] = 0.0
            step_max[d] = 0.0

    chunk_mean = np.tile(step_mean[None, :], (frameskip, 1)).reshape(-1).astype(np.float32)
    chunk_std = np.tile(step_std[None, :], (frameskip, 1)).reshape(-1).astype(np.float32)
    chunk_min = np.tile(step_min[None, :], (frameskip, 1)).reshape(-1).astype(np.float32)
    chunk_max = np.tile(step_max[None, :], (frameskip, 1)).reshape(-1).astype(np.float32)

    # Preserve defaults for any camera dimension if ref happens to be degenerate.
    for fs in range(frameskip):
        base = fs * ACTION_DIM
        for d in (0, 1):
            if chunk_std[base + d] <= 0:
                chunk_mean[base + d] = action_mean[base + d]
                chunk_std[base + d] = max(float(action_std[base + d]), 0.01)
                chunk_min[base + d] = action_min[base + d]
                chunk_max[base + d] = action_max[base + d]

    meta = {
        "active_bool_dims": active_bool_dims,
        "active_bool_keys": [k for k, v in sorted(_RAW_KEY_TO_IDX.items(), key=lambda x: x[1]) if v in active_bool_dims],
        "camera_pitch_mean": float(step_mean[0]),
        "camera_pitch_std": float(step_std[0]),
        "camera_yaw_mean": float(step_mean[1]),
        "camera_yaw_std": float(step_std[1]),
    }
    return chunk_mean, chunk_std, chunk_min, chunk_max, ref_probs, meta


def _build_ref_freq_prior_stats(
    ref_raw_actions: list[np.ndarray],
    frameskip: int,
    action_mean: np.ndarray,
    action_std: np.ndarray,
    action_min: np.ndarray,
    action_max: np.ndarray,
    bernoulli_probs: np.ndarray,
    camera_std_scale: float = 0.75,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    chunk_mean, chunk_std, chunk_min, chunk_max, ref_probs, meta = _build_ref_support_stats(
        ref_raw_actions,
        frameskip,
        action_mean,
        action_std,
        action_min,
        action_max,
        bernoulli_probs,
    )
    for fs in range(frameskip):
        base = fs * ACTION_DIM
        for d in (0, 1):
            chunk_std[base + d] = max(float(chunk_std[base + d]) * camera_std_scale, 0.005)
    meta["camera_std_scale"] = float(camera_std_scale)
    meta["mode"] = "ref_freq_prior"
    return chunk_mean, chunk_std, chunk_min, chunk_max, ref_probs, meta


def _build_ref_chunk_prototypes(
    ref_raw_actions: list[np.ndarray],
    frameskip: int,
) -> tuple[list[str], np.ndarray, np.ndarray, dict]:
    ref_arr = np.asarray(ref_raw_actions, dtype=np.float32)
    if ref_arr.ndim != 2 or ref_arr.shape[1] != ACTION_DIM:
        raise ValueError(f"Expected ref_raw_actions with shape (N, {ACTION_DIM}), got {ref_arr.shape}")

    n_chunks = len(ref_arr) // frameskip
    if n_chunks <= 0:
        raise ValueError("Reference trajectory is too short to build chunk prototypes")

    chunks = ref_arr[: n_chunks * frameskip].reshape(n_chunks, frameskip, ACTION_DIM)
    chunk_flat = chunks.reshape(n_chunks, -1)
    rounded = np.round(chunk_flat, decimals=4)
    unique_rows, inverse, counts = np.unique(rounded, axis=0, return_inverse=True, return_counts=True)

    names: list[str] = []
    proto_chunks: list[np.ndarray] = []
    probs: list[float] = []
    for proto_idx, count in enumerate(counts.tolist()):
        first_match = int(np.nonzero(inverse == proto_idx)[0][0])
        proto = chunk_flat[first_match].astype(np.float32)
        proto_name = _classify_action(proto[:ACTION_DIM])
        names.append(f"{proto_name}@x{count}")
        proto_chunks.append(proto)
        probs.append(float(count))

    prob_arr = np.asarray(probs, dtype=np.float32)
    prob_arr = prob_arr / prob_arr.sum()
    meta = {
        "num_reference_chunks": int(n_chunks),
        "num_unique_chunk_prototypes": int(len(proto_chunks)),
        "prototype_counts": [int(c) for c in counts.tolist()],
        "prototype_names": names,
    }
    return names, np.stack(proto_chunks, axis=0), prob_arr, meta


def _build_benchmark_macro_v2(
    ref_raw_actions: list[np.ndarray],
    frameskip: int,
    top_k: int = 5,
) -> tuple[list[str], np.ndarray, np.ndarray, dict]:
    """Build a small benchmark macro library directly from the task reference.

    This is intended for model comparison:
      - fixed extraction rule
      - small prototype set
      - closest to the actual reference behavior
    """
    names, proto_chunks, probs, meta = _build_ref_chunk_prototypes(ref_raw_actions, frameskip)
    counts = np.asarray(meta["prototype_counts"], dtype=np.int64)
    order = np.argsort(counts)[::-1]
    keep = order[: max(1, min(int(top_k), len(order)))]

    kept_names = [f"refproto_{i}_{names[idx]}" for i, idx in enumerate(keep.tolist())]
    kept_chunks = proto_chunks[keep]
    kept_probs = counts[keep].astype(np.float32)
    kept_probs = kept_probs / max(float(kept_probs.sum()), 1e-8)

    kept_meta = {
        "source": "benchmark_macro_v2",
        "top_k": int(len(keep)),
        "selected_indices": [int(x) for x in keep.tolist()],
        "selected_counts": [int(counts[idx]) for idx in keep.tolist()],
        "selected_names": kept_names,
        "num_reference_chunks": int(meta["num_reference_chunks"]),
        "num_unique_chunk_prototypes": int(meta["num_unique_chunk_prototypes"]),
    }
    return kept_names, kept_chunks, kept_probs, kept_meta


def _env_ref_actions_to_planner_space(
    ref_raw_actions: list[np.ndarray],
    camera_exec_mult: float,
) -> list[np.ndarray]:
    """Convert reference actions from env-script camera units back to planner/model units.

    Reference scripts are authored in env-facing camera units because they are sent
    directly through `_raw_to_env_action(raw, camera_scale=...)` during ref recording.
    Planner sampling, however, operates in model/action-encoder units and later
    multiplies camera dims by `camera_exec_mult` before env execution.

    Without this conversion, ref-conditioned priors treat env-scale camera values
    (e.g. 41.0) as planner-scale values, which then get multiplied again at
    execution time and explode into thousands of degrees.
    """
    if camera_exec_mult <= 0:
        raise ValueError(f"camera_exec_mult must be positive, got {camera_exec_mult}")
    planner_actions: list[np.ndarray] = []
    inv = np.float32(1.0 / camera_exec_mult)
    for raw in ref_raw_actions:
        a = raw.astype(np.float32, copy=True)
        a[0] *= inv
        a[1] *= inv
        planner_actions.append(a)
    return planner_actions


def _sample_chunk_prior(
    rng: np.random.Generator,
    action_mean: np.ndarray,
    action_std: np.ndarray,
    action_min: np.ndarray,
    action_max: np.ndarray,
    bernoulli_probs: np.ndarray,
    frameskip: int,
    masked_dims: set | None = None,
) -> np.ndarray:
    """Sample a single action chunk from the prior (Gaussian for camera, Bernoulli for boolean).
    
    masked_dims: set of per-step boolean dim indices (2..24) to force to 0.
    """
    if masked_dims is None:
        masked_dims = set()
    chunk_dim = ACTION_DIM * frameskip
    chunk = np.zeros(chunk_dim, dtype=np.float32)
    for fs in range(frameskip):
        base = fs * ACTION_DIM
        # Camera dims: Gaussian sampling
        for d in (0, 1):
            chunk[base + d] = rng.normal(action_mean[base + d], max(action_std[base + d], 0.01))
            chunk[base + d] = np.clip(chunk[base + d], action_min[base + d], action_max[base + d])
        # Boolean dims: Bernoulli sampling (skip masked dims, leave as 0)
        for d in range(2, ACTION_DIM):
            if d in masked_dims:
                continue
            chunk[base + d] = float(rng.binomial(1, bernoulli_probs[d]))
    return chunk


def _build_chunk_sequence_from_raw_actions(
    raw_actions: list[np.ndarray],
    start_step: int,
    horizon_chunks: int,
    frameskip: int,
) -> np.ndarray:
    """Build an (H, chunk_dim) chunk sequence from planner-space per-step raw actions."""
    chunk_dim = ACTION_DIM * frameskip
    if horizon_chunks <= 0:
        return np.zeros((0, chunk_dim), dtype=np.float32)
    if not raw_actions:
        return np.zeros((horizon_chunks, chunk_dim), dtype=np.float32)

    last = raw_actions[-1].astype(np.float32, copy=False)
    seq = np.zeros((horizon_chunks, chunk_dim), dtype=np.float32)
    for h in range(horizon_chunks):
        for fs in range(frameskip):
            step_idx = start_step + h * frameskip + fs
            raw = raw_actions[step_idx] if step_idx < len(raw_actions) else last
            seq[h, fs * ACTION_DIM : (fs + 1) * ACTION_DIM] = raw
    return seq


def _score_chunk_trajectories(
    lewm,
    context_pixels,
    context_actions_norm,
    cand_raw: np.ndarray,
    goal_future_latents,
    action_mean: np.ndarray,
    action_std: np.ndarray,
    hs: int,
    rollout_batch_size: int,
    device,
    use_amp: bool,
) -> np.ndarray:
    """Score chunk trajectories by rollout future-sequence distance to goal future latents."""
    N = cand_raw.shape[0]
    H = cand_raw.shape[1]
    all_scores = np.full(N, -1e9, dtype=np.float32)
    with torch.inference_mode():
        for i in range(0, N, rollout_batch_size):
            batch_raw = cand_raw[i:i + rollout_batch_size]
            B = batch_raw.shape[0]
            batch_norm = (batch_raw - action_mean[None, None, :]) / (action_std[None, None, :] + 1e-8)
            cand_norm_t = torch.from_numpy(batch_norm.astype(np.float32)).float().to(device)
            ctx_exp = context_actions_norm.expand(B, -1, -1)
            full_actions = torch.cat([ctx_exp, cand_norm_t], dim=1)
            full_actions_4d = full_actions.unsqueeze(0)
            pix_exp = context_pixels.unsqueeze(0).expand(1, B, -1, -1, -1, -1)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                out = lewm.rollout({"pixels": pix_exp}, full_actions_4d, history_size=hs)
            predicted = out["predicted_emb"]
            if predicted.ndim == 4:
                predicted = predicted[0]
            future = predicted[:, hs:hs + H, :]
            if future.shape[1] < H:
                pad = future[:, -1:, :].expand(-1, H - future.shape[1], -1)
                future = torch.cat([future, pad], dim=1)
            dist = (
                future.float() - goal_future_latents.unsqueeze(0).float()
            ).norm(dim=-1).mean(dim=-1)
            score_np = -dist.detach().float().cpu().numpy()
            finite_mask = np.isfinite(score_np)
            all_scores[i:i + B] = np.where(finite_mask, score_np, -1e9).astype(np.float32)
    return all_scores


# ── LeWM encoder ──

def encode_frame(lewm, frame, img_size, device, use_amp=True):
    px = _normalize_pixels(frame, img_size, device).unsqueeze(0).unsqueeze(0)
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
        info = lewm.encode({"pixels": px})
    emb = info["emb"]
    if emb.ndim == 3:
        return emb[0, -1].detach().float().cpu()
    return emb[0].detach().float().cpu()


# ── CEM planning (continuous: Gaussian for camera, Bernoulli for boolean) ──

# GUI-related boolean dim indices (within a single ACTION_DIM step) to mask during CEM
# dim layout: 0=pitch,1=yaw,2=ESC,3=attack,4=back,5=drop,6=forward,7-15=hotbar.1-9,
#             16=inventory,17=jump,18=left,19=pickItem,20=right,21=sneak,22=sprint,23=swapHands,24=use
_GUI_MASK_STRONG = {2, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 23}  # ESC + hotbar.1-9 + inventory + swapHands
_GUI_MASK_AGGRESSIVE = _GUI_MASK_STRONG | {5, 19, 24}  # + drop + pickItem + use
_GUI_MASK_MINING = _GUI_MASK_STRONG | {17, 21, 22}  # + jump + sneak + sprint (for mine tasks)


def _get_gui_mask_dims(mask_mode: str) -> set:
    """Return the set of per-step boolean dim indices to mask, based on mask mode."""
    if mask_mode == "aggressive":
        return _GUI_MASK_AGGRESSIVE
    elif mask_mode == "mining":
        return _GUI_MASK_MINING
    elif mask_mode == "strong":
        return _GUI_MASK_STRONG
    return set()


def cem_select_action(
    lewm,
    context_pixels,        # (1, hs, C, H, W)
    context_actions_norm,  # (1, hs-1, chunk_dim) — z-score NORMALIZED format
    goal_future_latents,   # (H, D) on device
    action_mean,           # (chunk_dim,)
    action_std,            # (chunk_dim,)
    action_min,            # (chunk_dim,)
    action_max,            # (chunk_dim,)
    bernoulli_probs,       # (ACTION_DIM,) prior Bernoulli probs for boolean dims 2..24
    planner_horizon=1,
    frameskip=4,
    num_candidates=2048,
    cem_steps=3,
    elite_frac=0.125,
    rollout_batch_size=2048,
    device=torch.device("cuda"),
    use_amp=True,
    mask_gui_actions="none",
    substep_repeat=None,
    candidate_source="raw",
    prototype_ratio=0.75,
    prototype_raw=None,
    prototype_probs=None,
    prototype_names=None,
    warm_start_chunk_seq=None,   # (H, chunk_dim) previous best; if given, seeds cam_mean
    frozen_zero_bool_dims=None,  # set of per-step bool dim indices (2..24) never seen in ref; locked to 0 always
    cem_init_cam_mean=None,      # (chunk_dim,) ref-derived mean for cam dims; overrides action_mean for CEM init only
    cem_init_cam_std=None,       # (chunk_dim,) ref-derived std for cam dims; overrides action_std for CEM init only
):
    """Continuous CEM over raw action space.

    Each candidate is a TRAJECTORY of H different chunks: shape (N, H, chunk_dim).
    Rollout predicts H future latent steps; score against the full goal future latent sequence.
    Return the first chunk of the best trajectory (MPC: plan H, execute 1).

    Key design:
      - Camera dims (pitch=0, yaw=1): Gaussian sampling, CEM updates mean/std
      - Boolean dims (2..24): Bernoulli sampling, CEM updates probability per dim
      - Prior: camera from action_mean/action_std, boolean from bernoulli_probs
    """
    H = planner_horizon
    chunk_dim = ACTION_DIM * frameskip
    elite_k = max(1, int(num_candidates * elite_frac))
    rng = np.random.default_rng(42)

    # ── Sub-step repeat: how many unique sub-steps to actually sample ──
    if substep_repeat is None or substep_repeat <= 0:
        substep_repeat = frameskip
    n_unique = substep_repeat                        # number of unique sub-steps sampled
    repeat_each = frameskip // substep_repeat        # how many times each unique sub-step is repeated
    if frameskip % n_unique != 0:
        raise ValueError(f"substep_repeat ({n_unique}) must divide frameskip ({frameskip}) evenly")

    # ── Identify camera vs boolean dims ──
    # Build indices for UNIQUE sub-steps only, then expand after sampling
    masked_per_step = _get_gui_mask_dims(mask_gui_actions)
    # Merge frozen-zero dims (ref-unseen dims) into the mask — treated identically
    if frozen_zero_bool_dims:
        masked_per_step = masked_per_step | set(frozen_zero_bool_dims)



    # Full-chunk indices (for writing into cand_raw after expand)
    full_camera_indices = []
    full_bool_indices = []
    full_masked_bool_indices = []
    for fs in range(frameskip):
        base = fs * ACTION_DIM
        full_camera_indices.extend([base + 0, base + 1])
        for d in range(2, ACTION_DIM):
            if d in masked_per_step:
                full_masked_bool_indices.append(base + d)
            else:
                full_bool_indices.append(base + d)

    # Unique sub-step indices (for CEM parameters & sampling)
    unique_camera_indices = []
    unique_bool_indices = []
    unique_masked_bool_indices = []
    for u in range(n_unique):
        base = u * ACTION_DIM
        unique_camera_indices.extend([base + 0, base + 1])
        for d in range(2, ACTION_DIM):
            if d in masked_per_step:
                unique_masked_bool_indices.append(base + d)
            else:
                unique_bool_indices.append(base + d)

    full_camera_indices = np.array(full_camera_indices, dtype=np.int64)
    full_bool_indices = np.array(full_bool_indices, dtype=np.int64)
    full_masked_bool_indices = np.array(full_masked_bool_indices, dtype=np.int64)
    unique_camera_indices = np.array(unique_camera_indices, dtype=np.int64)
    unique_bool_indices = np.array(unique_bool_indices, dtype=np.int64)
    unique_masked_bool_indices = np.array(unique_masked_bool_indices, dtype=np.int64)
    unique_dim = ACTION_DIM * n_unique

    n_unique_cam = len(unique_camera_indices)
    n_unique_bool = len(unique_bool_indices)
    n_masked = len(full_masked_bool_indices)

    if n_masked > 0 or n_unique < frameskip:
        logger.info(f"  CEM sampling: mask={mask_gui_actions}, substep_repeat={n_unique}/{frameskip}")
        logger.info(f"    Unique dims per chunk: {n_unique_cam} camera + {n_unique_bool} boolean "
                     f"(vs full {len(full_camera_indices)} + {len(full_bool_indices)})")

    # ── Build expand mapping: unique_idx → full_chunk indices ──
    # Each unique sub-step u (size ACTION_DIM) maps to chunk positions
    #   [u*repeat_each*ACTION_DIM + k*ACTION_DIM] for k in range(repeat_each)
    # We build arrays: unique_cam_src[i] → full_cam_dst[i] for camera,
    # similarly for boolean, so we can do fancy indexing to expand.
    cam_src_list, cam_dst_list = [], []
    bool_src_list, bool_dst_list = [], []
    for u in range(n_unique):
        for rep in range(repeat_each):
            fs = u * repeat_each + rep
            # Camera
            for local_d in (0, 1):
                cam_src_list.append(u * ACTION_DIM + local_d)
                cam_dst_list.append(fs * ACTION_DIM + local_d)
            # Boolean
            active_local = [d for d in range(2, ACTION_DIM) if d not in masked_per_step]
            for local_d in active_local:
                bool_src_list.append(u * ACTION_DIM + local_d)
                bool_dst_list.append(fs * ACTION_DIM + local_d)

    cam_src = np.array(cam_src_list, dtype=np.int64)
    cam_dst = np.array(cam_dst_list, dtype=np.int64)
    bool_src = np.array(bool_src_list, dtype=np.int64)
    bool_dst = np.array(bool_dst_list, dtype=np.int64)

    # ── Initialize CEM parameters per planning step (over UNIQUE sub-steps) ──
    # Camera: Gaussian params — initialized from action stats (unique sub-steps)
    cam_mean = np.tile(action_mean[unique_camera_indices], (H, 1)).astype(np.float64)   # (H, n_unique_cam)
    cam_std  = np.tile(action_std[unique_camera_indices],  (H, 1)).astype(np.float64)   # (H, n_unique_cam)
    cam_std  = np.maximum(cam_std, 0.01)

    # Override cam_mean/std with ref-derived values if provided (CEM init only, not normalization)
    if cem_init_cam_mean is not None:
        ref_cam_mean_tile = np.tile(cem_init_cam_mean[unique_camera_indices], (H, 1)).astype(np.float64)
        cam_mean = ref_cam_mean_tile
    if cem_init_cam_std is not None:
        ref_cam_std_tile = np.tile(cem_init_cam_std[unique_camera_indices], (H, 1)).astype(np.float64)
        cam_std = np.maximum(ref_cam_std_tile, 0.01)

    # Warm-start: seed cam_mean from previous best chunk sequence (shifted by 1 chunk)
    # prev best[1..H] → this step's cam_mean[0..H-1]; last slot keeps prior mean
    if warm_start_chunk_seq is not None and warm_start_chunk_seq.shape[0] == H:
        for h in range(H):
            src_h = min(h + 1, H - 1)  # shift by 1 chunk
            prev_cam = warm_start_chunk_seq[src_h, unique_camera_indices].astype(np.float64)
            cam_mean[h] = prev_cam

    # Boolean: Bernoulli probs (unique sub-steps)
    active_per_step_dims = sorted(d for d in range(2, ACTION_DIM) if d not in masked_per_step)
    active_bern_per_substep = bernoulli_probs[np.array(active_per_step_dims)].astype(np.float64)
    unique_bern_prior = np.tile(active_bern_per_substep, n_unique).astype(np.float64)  # (n_unique_bool,)
    bern_probs = np.tile(unique_bern_prior, (H, 1)).astype(np.float64)  # (H, n_unique_bool)

    best_chunk_seq = np.tile(action_mean[None, :], (H, 1)).astype(np.float32)  # (H, chunk_dim)
    if n_masked > 0:
        best_chunk_seq[:, full_masked_bool_indices] = 0.0
    invalid_score_value = -1e9
    best_score = invalid_score_value
    second_chunk_seq = best_chunk_seq.copy()
    second_score = invalid_score_value
    best_proto_indices = None

    hs = context_pixels.shape[1]
    cem_iter_diagnostics = []

    proto_count_used = 0
    for cem_iter in range(cem_steps):
        if candidate_source in ("primitive_v1", "task_macro_v1", "benchmark_macro_v1", "benchmark_macro_v2", "ref_chunk_proto") and prototype_raw is not None and len(prototype_raw) > 0:
            proto_count = int(round(num_candidates * prototype_ratio))
            proto_count = max(1, min(num_candidates, proto_count))
            proto_count_used = proto_count
            proto_idx = rng.choice(
                len(prototype_raw),
                size=(proto_count, H),
                replace=True,
                p=prototype_probs,
            )
            cand_raw = np.zeros((num_candidates, H, chunk_dim), dtype=np.float32)
            cand_raw[:proto_count] = prototype_raw[proto_idx]
            # Force masked dims to 0 even in prototype candidates
            if len(full_masked_bool_indices) > 0:
                cand_raw[:proto_count, :, full_masked_bool_indices] = 0.0
            if proto_count < num_candidates:
                cand_unique = np.zeros((num_candidates - proto_count, H, unique_dim), dtype=np.float32)
                for h in range(H):
                    cam_samples = rng.normal(cam_mean[h], cam_std[h],
                                             size=(num_candidates - proto_count, n_unique_cam)).astype(np.float32)
                    cam_min_vals = action_min[unique_camera_indices].astype(np.float64)
                    cam_max_vals = action_max[unique_camera_indices].astype(np.float64)
                    cam_samples = np.clip(cam_samples, cam_min_vals, cam_max_vals)
                    bool_samples = rng.binomial(1, bern_probs[h],
                                                size=(num_candidates - proto_count, n_unique_bool)).astype(np.float32)
                    cand_unique[:, h, unique_camera_indices] = cam_samples
                    cand_unique[:, h, unique_bool_indices] = bool_samples
                if len(unique_masked_bool_indices) > 0:
                    cand_unique[:, :, unique_masked_bool_indices] = 0.0
                cand_raw[proto_count:, :, cam_dst] = cand_unique[:, :, cam_src]
                cand_raw[proto_count:, :, bool_dst] = cand_unique[:, :, bool_src]
        else:
            # ── Sample candidates (over UNIQUE sub-steps only) ──
            cand_unique = np.zeros((num_candidates, H, unique_dim), dtype=np.float32)
            for h in range(H):
                # Camera dims: Gaussian sampling
                cam_samples = rng.normal(cam_mean[h], cam_std[h],
                                         size=(num_candidates, n_unique_cam)).astype(np.float32)
                cam_min_vals = action_min[unique_camera_indices].astype(np.float64)
                cam_max_vals = action_max[unique_camera_indices].astype(np.float64)
                cam_samples = np.clip(cam_samples, cam_min_vals, cam_max_vals)

                # Boolean dims: Bernoulli sampling
                bool_samples = rng.binomial(1, bern_probs[h],
                                            size=(num_candidates, n_unique_bool)).astype(np.float32)

                cand_unique[:, h, unique_camera_indices] = cam_samples
                cand_unique[:, h, unique_bool_indices] = bool_samples

            # Force masked GUI dims to 0 in unique space
            if len(unique_masked_bool_indices) > 0:
                cand_unique[:, :, unique_masked_bool_indices] = 0.0

            # ── Expand unique → full chunk by repeating sub-steps ──
            cand_raw = np.zeros((num_candidates, H, chunk_dim), dtype=np.float32)
            cand_raw[:, :, cam_dst] = cand_unique[:, :, cam_src]
            cand_raw[:, :, bool_dst] = cand_unique[:, :, bool_src]

        # ── Enforce mutually-exclusive action constraints across all candidates ──
        # Resolve forward+back conflict: keep forward, clear back
        _fwd_idx = [6 + fs * ACTION_DIM for fs in range(frameskip)]
        _back_idx = [4 + fs * ACTION_DIM for fs in range(frameskip)]
        for fi, bi in zip(_fwd_idx, _back_idx):
            conflict = (cand_raw[:, :, fi] > 0.5) & (cand_raw[:, :, bi] > 0.5)
            cand_raw[:, :, bi][conflict] = 0.0  # clear back when forward+back both set
        # Resolve left+right conflict: clear both
        _left_idx = [18 + fs * ACTION_DIM for fs in range(frameskip)]
        _right_idx = [20 + fs * ACTION_DIM for fs in range(frameskip)]
        for li, ri in zip(_left_idx, _right_idx):
            conflict = (cand_raw[:, :, li] > 0.5) & (cand_raw[:, :, ri] > 0.5)
            cand_raw[:, :, li][conflict] = 0.0
            cand_raw[:, :, ri][conflict] = 0.0

        # ── Rollout & score ──
        N = cand_raw.shape[0]
        all_scores = _score_chunk_trajectories(
            lewm=lewm,
            context_pixels=context_pixels,
            context_actions_norm=context_actions_norm,
            cand_raw=cand_raw,
            goal_future_latents=goal_future_latents,
            action_mean=action_mean,
            action_std=action_std,
            hs=hs,
            rollout_batch_size=rollout_batch_size,
            device=device,
            use_amp=use_amp,
        )
        invalid_count_iter = int((~np.isfinite(all_scores) | (all_scores <= invalid_score_value + 1.0)).sum())

        # ── Elite selection ──
        order = np.argsort(all_scores)[::-1]
        elite_indices = order[:elite_k]
        elite_scores = all_scores[elite_indices]
        elite_raw = cand_raw[elite_indices]  # (elite_k, H, chunk_dim)

        if all_scores[order[0]] > best_score:
            best_score = float(all_scores[order[0]])
            best_chunk_seq = cand_raw[order[0]].copy()
            if candidate_source in ("primitive_v1", "task_macro_v1", "benchmark_macro_v1", "benchmark_macro_v2", "ref_chunk_proto") and prototype_raw is not None and len(prototype_raw) > 0 and 'proto_idx' in locals() and order[0] < proto_count_used:
                best_proto_indices = proto_idx[order[0]].astype(np.int64).tolist()
            else:
                best_proto_indices = None
            if len(order) > 1:
                second_score = float(all_scores[order[1]])
                second_chunk_seq = cand_raw[order[1]].copy()

        # ── Update CEM parameters from elite (extract unique dims from full chunk) ──
        for h in range(H):
            elite_cam = elite_raw[:, h, unique_camera_indices].astype(np.float64)   # (elite_k, n_unique_cam)
            cam_mean[h] = elite_cam.mean(axis=0)
            cam_std[h] = np.maximum(elite_cam.std(axis=0), 0.005)

            elite_bool = elite_raw[:, h, unique_bool_indices].astype(np.float64)    # (elite_k, n_unique_bool)
            # Smoothed update: add prior * alpha to prevent degenerate probs
            alpha = 1.0
            bern_probs[h] = (elite_bool.sum(axis=0) + alpha * unique_bern_prior * elite_k) / (elite_k + alpha * elite_k)
            # Clip: allow 0.0 for dims with prior=0 (ref-unseen), max 0.99
            bern_probs[h] = np.where(unique_bern_prior == 0.0, 0.0,
                                     np.clip(bern_probs[h], 0.01, 0.99))

        # ── Iteration diagnostics ──
        bool_entropy = float(np.mean(
            -bern_probs[-1] * np.log(bern_probs[-1] + 1e-12)
            - (1 - bern_probs[-1]) * np.log(1 - bern_probs[-1] + 1e-12)
        ))
        iter_diag = {
            "cem_iter": cem_iter,
            "elite_mean_score": float(elite_scores.mean()),
            "elite_std_score": float(elite_scores.std()),
            "elite_min_score": float(elite_scores.min()),
            "elite_max_score": float(elite_scores.max()),
            "cam_std_mean": float(cam_std.mean()),
            "bern_entropy_mean": bool_entropy,
            "invalid_score_count": int(invalid_count_iter),
            "invalid_score_fraction": float(invalid_count_iter / max(1, N)),
        }
        cem_iter_diagnostics.append(iter_diag)

    # ── Final action diagnostics ──
    best_action_names = [_classify_action(best_chunk_seq[h, :ACTION_DIM]) for h in range(H)]

    # Action consistency: count fwd/back toggles in best sequence
    fwd_idx = _RAW_KEY_TO_IDX["forward"]
    back_idx = _RAW_KEY_TO_IDX["back"]
    action_toggles = 0
    prev_is_fwd = None
    prev_is_back = None
    for h in range(H):
        sub0 = best_chunk_seq[h, :ACTION_DIM]
        is_fwd = sub0[fwd_idx] > 0.5
        is_back = sub0[back_idx] > 0.5
        if prev_is_fwd is not None:
            if is_fwd != prev_is_fwd or is_back != prev_is_back:
                action_toggles += 1
        prev_is_fwd = is_fwd
        prev_is_back = is_back

    # ── Random baseline diagnostic ──
    rand_unique = np.zeros((64, H, unique_dim), dtype=np.float32)
    for h in range(H):
        rand_cam = rng.normal(cam_mean[h], cam_std[h],
                              size=(64, n_unique_cam)).astype(np.float32)
        rand_cam = np.clip(rand_cam, action_min[unique_camera_indices], action_max[unique_camera_indices])
        rand_bool = rng.binomial(1, bern_probs[h],
                                 size=(64, n_unique_bool)).astype(np.float32)
        rand_unique[:, h, unique_camera_indices] = rand_cam
        rand_unique[:, h, unique_bool_indices] = rand_bool
    if len(unique_masked_bool_indices) > 0:
        rand_unique[:, :, unique_masked_bool_indices] = 0.0

    # Expand unique → full chunk
    rand_raw = np.zeros((64, H, chunk_dim), dtype=np.float32)
    rand_raw[:, :, cam_dst] = rand_unique[:, :, cam_src]
    rand_raw[:, :, bool_dst] = rand_unique[:, :, bool_src]

    rand_scores_arr = _score_chunk_trajectories(
        lewm=lewm,
        context_pixels=context_pixels,
        context_actions_norm=context_actions_norm,
        cand_raw=rand_raw,
        goal_future_latents=goal_future_latents,
        action_mean=action_mean,
        action_std=action_std,
        hs=hs,
        rollout_batch_size=rollout_batch_size,
        device=device,
        use_amp=use_amp,
    )
    rand_invalid_count = int((~np.isfinite(rand_scores_arr) | (rand_scores_arr <= invalid_score_value + 1.0)).sum())
    rand_valid_mask = np.isfinite(rand_scores_arr) & (rand_scores_arr > invalid_score_value + 1.0)
    if rand_valid_mask.any():
        rand_mean_score = float(rand_scores_arr[rand_valid_mask].mean())
        rand_best_score = float(rand_scores_arr[rand_valid_mask].max())
        cem_improvement_over_random = float(best_score - rand_best_score)
    else:
        rand_mean_score = float("nan")
        rand_best_score = float("nan")
        cem_improvement_over_random = float("nan")

    diag = {
        "best_score": float(best_score),
        "second_score": float(second_score),
        "gap_top1_top2": float(best_score - second_score) if second_score > -1e8 else 0.0,
        "best_action_seq": best_action_names,
        "action_toggles_in_plan": action_toggles,
        "cem_convergence": {
            "elite_score_convergence": [d["elite_mean_score"] for d in cem_iter_diagnostics],
            "elite_std_convergence": [d["elite_std_score"] for d in cem_iter_diagnostics],
            "cam_std_convergence": [d["cam_std_mean"] for d in cem_iter_diagnostics],
            "bern_entropy_convergence": [d["bern_entropy_mean"] for d in cem_iter_diagnostics],
        },
        "random_baseline": {
            "mean_score": rand_mean_score,
            "best_score": rand_best_score,
            "cem_improvement_over_random": cem_improvement_over_random,
            "invalid_score_count": int(rand_invalid_count),
            "invalid_score_fraction": float(rand_invalid_count / max(1, len(rand_scores_arr))),
        },
        "sampling_method": "continuous_gaussian_bernoulli",
        "candidate_source": candidate_source,
        "prototype_ratio": float(prototype_ratio),
        "prototype_candidate_count": int(proto_count_used),
        "prototype_library_size": int(len(prototype_raw)) if prototype_raw is not None else 0,
        "prototype_names": list(prototype_names) if prototype_names is not None else [],
        "selected_prototype_indices": best_proto_indices if best_proto_indices is not None else [],
        "selected_prototype_names": (
            [prototype_names[i] for i in best_proto_indices]
            if (best_proto_indices is not None and prototype_names is not None)
            else []
        ),
        "substep_repeat": n_unique,
        "frameskip": frameskip,
        "mask_gui_actions": mask_gui_actions,
        "invalid_score_value": float(invalid_score_value),
    }

    # ── Final cleanup on best_chunk_seq before returning ──
    # Re-apply mask and mutually-exclusive constraints on the selected best sequence
    if len(full_masked_bool_indices) > 0:
        best_chunk_seq[:, full_masked_bool_indices] = 0.0
    for fs in range(frameskip):
        fi = 6 + fs * ACTION_DIM   # forward
        bi = 4 + fs * ACTION_DIM   # back
        li = 18 + fs * ACTION_DIM  # left
        ri = 20 + fs * ACTION_DIM  # right
        for h in range(H):
            if best_chunk_seq[h, fi] > 0.5 and best_chunk_seq[h, bi] > 0.5:
                best_chunk_seq[h, bi] = 0.0
            if best_chunk_seq[h, li] > 0.5 and best_chunk_seq[h, ri] > 0.5:
                best_chunk_seq[h, li] = 0.0
                best_chunk_seq[h, ri] = 0.0

    # Return full best trajectory (caller decides how many chunks to execute)
    return best_chunk_seq, best_score, diag


# ── Video writer with overlay ──

class VideoWriter:
    def __init__(self, path, fps=20, img_size=128):
        self.path = str(path)
        self.fps = fps
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(self.path, fourcc, fps, (img_size * 2, img_size))
        self.img_size = img_size

    def write(self, frame, info_text="", goal_frame=None):
        h, w = frame.shape[:2]
        if h != self.img_size or w != self.img_size:
            frame = cv2.resize(frame, (self.img_size, self.img_size))
        if goal_frame is not None:
            # Right panel: goal frame + info text overlay
            gf = cv2.resize(goal_frame, (self.img_size, self.img_size))
            panel = cv2.cvtColor(gf, cv2.COLOR_RGB2BGR) if gf.shape[2] == 3 else gf
            lines = info_text.strip().split("\n")
            y = 14
            for line in lines:
                cv2.putText(panel, line, (4, y), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 0), 1, cv2.LINE_AA)
                y += 13
        else:
            panel = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
            panel[:] = 30
            lines = info_text.strip().split("\n")
            y = 20
            for line in lines:
                cv2.putText(panel, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 220, 255), 1, cv2.LINE_AA)
                y += 16
        combined = np.concatenate([cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), panel], axis=1)
        self.writer.write(combined)

    def release(self):
        self.writer.release()


# ── Main ──

def main():
    parser = argparse.ArgumentParser(description="LeWM Planning Demo")
    parser.add_argument("--lewm-ckpt", type=str, required=True)
    parser.add_argument("--action-stats-h5", type=str, required=True)
    parser.add_argument("--task", type=str, default="mine_stone", choices=sorted(DEMO_TASK_CONFIGS.keys()))
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--frameskip", type=int, default=4)
    parser.add_argument("--history-size", type=int, default=32)
    parser.add_argument("--num-candidates", type=int, default=512)
    parser.add_argument("--cem-steps", type=int, default=6)
    parser.add_argument("--rollout-batch-size", type=int, default=512)
    parser.add_argument("--max-planning-steps", type=int, default=50)
    parser.add_argument("--warmup-steps", type=int, default=128,
                        help="Number of env steps to warm up before CEM planning. "
                             "Executes noop (all-zero) actions to fill the context window without moving the agent. "
                             "Set to hs*frameskip (e.g. 128 = 32 chunks * 4 frameskip) to fill the full context window. "
                             "Set to 0 to disable warmup (context window starts with repeated first frame).")
    parser.add_argument("--goal-offsets", type=str, default="4,12,40")
    parser.add_argument("--record-ref-only", action="store_true",
                        help="Only record and save the reference trajectory for the selected task; skip planning.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--camera-scale", type=float, default=2.0,
                        help="Base camera_scale passed to _raw_to_env_action. "
                             "raw[0] is degree/180, so env gets raw[0]*camera_scale degrees.")
    parser.add_argument("--camera-exec-mult", type=float, default=None,
                        help="Multiplier for camera dims at env execution (NOT in rollout). "
                             "Default: 180/camera_scale, which recovers the original degree values. "
                             "H5 stores raw[0]=degree/180; env needs raw[0]*exec_mult*camera_scale=degree. "
                             "So exec_mult=180/camera_scale. With camera_scale=2 → exec_mult=90. "
                             "Does NOT affect rollout/latent predictions — those stay in-distribution.")
    parser.add_argument("--mask-gui-actions", type=str, default="strong",
                        choices=["none", "strong", "aggressive", "mining"],
                        help="Mask GUI-related action dims during CEM sampling. "
                             "'none': no masking (25 dims). "
                             "'strong': mask ESC + hotbar.1-9 + inventory + swapHands (12 dims, 48%% reduction). "
                             "'aggressive': also mask drop + pickItem + use (15 dims, 60%% reduction). "
                             "'mining': strong + jump + sneak + sprint (15 dims; for mine tasks).")
    parser.add_argument("--substep-repeat", type=int, default=None,
                        help="Number of unique sub-steps to sample per chunk; each is repeated "
                        "to fill frameskip. E.g. frameskip=4, substep_repeat=1 → sample 1 "
                        "action, repeat 4 times (max reduction). substep_repeat=2 → sample "
                        "2 actions, repeat each 2 times. Default: equal to frameskip (no reduction). "
                        "Must divide frameskip evenly.")
    parser.add_argument("--candidate-source", choices=["raw", "primitive_v1", "task_macro_v1", "benchmark_macro_v1", "benchmark_macro_v2", "ref_support", "ref_freq_prior", "ref_chunk_proto"], default="raw",
                        help="Candidate source for planning. 'raw' keeps the original action space search. "
                             "'primitive_v1' injects a fixed small primitive library while keeping the raw space available. "
                             "'task_macro_v1' injects a task-specific macro library while keeping the raw space available. "
                             "'benchmark_macro_v1' uses a fixed task benchmark macro library intended for model comparison. "
                             "'benchmark_macro_v2' extracts a small top-K chunk prototype library directly from the current reference trajectory. "
                             "'ref_support' restricts raw sampling to the action support and camera statistics observed in the reference trajectory. "
                             "'ref_freq_prior' uses reference action frequencies as Bernoulli/camera priors. "
                             "'ref_chunk_proto' injects reference chunk prototypes while keeping the raw space available.")
    parser.add_argument("--prototype-ratio", type=float, default=0.75,
                        help="Fraction of candidates drawn from primitive_v1 when candidate-source=primitive_v1.")
    parser.add_argument("--exec-chunks", type=int, default=1,
                        help="Number of chunks to execute per CEM planning call. "
                        "CEM plans H chunks ahead; this controls how many are actually "
                        "executed before replanning. Higher values = smoother actions, "
                        "less frequent replanning. Must be <= planner horizon.")
    parser.add_argument("--attack-repeat", type=int, default=1,
                        help="When the first executed chunk is an attack action, repeat it this many "
                             "times before replanning. E.g. --attack-repeat 6 means once attack is chosen, "
                             "execute the same attack chunk 6 times (=24 env steps with frameskip=4) "
                             "without interruption. Non-attack chunks are executed only once. Default: 1 (no repeat).")
    parser.add_argument("--max-env-steps", type=int, default=None,
                        help="Maximum total env steps (across all executed chunks) per goal offset. "
                             "Fixes the total video length regardless of attack-repeat or model behavior. "
                             "E.g. 1200 steps = 1200/20fps = 60s video (frameskip does not affect fps here). "
                             "Default: None (no limit, controlled by --max-planning-steps).")
    args = parser.parse_args()

    # Default substep_repeat = frameskip (no reduction)
    if args.substep_repeat is None:
        args.substep_repeat = args.frameskip
    if args.frameskip % args.substep_repeat != 0:
        parser.error(f"--substep-repeat ({args.substep_repeat}) must divide --frameskip ({args.frameskip}) evenly")

    # Default camera_exec_mult = 180 / camera_scale (recovers original degree values)
    if args.camera_exec_mult is None:
        args.camera_exec_mult = 180.0 / args.camera_scale

    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    goal_offsets = [int(x) for x in args.goal_offsets.split(",")]

    # ── Load LeWM ──
    logger.info("Loading LeWM ...")
    lewm, lewm_img_size = _load_lewm(args.lewm_ckpt, device,
                       history_size=args.history_size,
                       frameskip=args.frameskip)
    lewm.eval()
    for p in lewm.parameters():
        p.requires_grad_(False)
    # Override img_size if checkpoint requires a different size
    if lewm_img_size != args.img_size:
        logger.info(f"Overriding img_size: {args.img_size} -> {lewm_img_size} (from checkpoint)")
        args.img_size = lewm_img_size

    # ── Load action stats ──
    logger.info("Computing chunk action stats ...")
    action_mean, action_std, action_min, action_max = _compute_chunk_action_stats(
        h5_path=args.action_stats_h5,
        frameskip=args.frameskip,
        max_chunks=50000,
        seed=args.seed,
    )
    chunk_dim = ACTION_DIM * args.frameskip

    # ── Compute Bernoulli priors for boolean dims ──
    logger.info("Computing Bernoulli priors for boolean action dims ...")
    bernoulli_probs = _compute_bernoulli_probs(
        h5_path=args.action_stats_h5,
        frameskip=args.frameskip,
        max_chunks=50000,
        seed=args.seed,
    )
    primitive_names = None
    primitive_raw = None
    primitive_probs = None
    if args.candidate_source == "primitive_v1":
        primitive_names, primitive_raw, primitive_probs = _build_fixed_action_library(
            PRIMITIVE_V1_ACTION_PROTOTYPES,
            args.frameskip,
            camera_exec_mult=args.camera_exec_mult,
        )
        logger.info("Primitive V1 library: %s", ", ".join(f"{n}:{p:.3f}" for n, p in zip(primitive_names, primitive_probs)))
    bool_key_names = [k for k, v in sorted(_RAW_KEY_TO_IDX.items(), key=lambda x: x[1]) if v >= 2]
    logger.info("  Bernoulli probs: %s",
                ", ".join(f"{k}={bernoulli_probs[_RAW_KEY_TO_IDX[k]]:.3f}" for k in bool_key_names))

    # ── Log GUI action masking ──
    masked_dims = _get_gui_mask_dims(args.mask_gui_actions)
    if masked_dims:
        masked_key_names = [k for k, v in sorted(_RAW_KEY_TO_IDX.items(), key=lambda x: x[1]) if v in masked_dims]
        active_key_names = [k for k, v in sorted(_RAW_KEY_TO_IDX.items(), key=lambda x: x[1]) if v >= 2 and v not in masked_dims]
        logger.info("  GUI action mask: mode=%s, %d dims forced to 0 [%s]",
                     args.mask_gui_actions, len(masked_dims), ", ".join(masked_key_names))
        logger.info("  Active boolean dims (%d): %s",
                     len(active_key_names), ", ".join(active_key_names))
    else:
        logger.info("  GUI action mask: none (all 23 boolean dims active)")

    # ── Log substep repeat info ──
    if args.substep_repeat < args.frameskip:
        n_active_bool = len([d for d in range(2, ACTION_DIM) if d not in masked_dims])
        logger.info("  Sub-step repeat: sample %d unique sub-steps, repeat each %d× "
                     "(boolean dims: %d per chunk instead of %d)",
                     args.substep_repeat, args.frameskip // args.substep_repeat,
                     n_active_bool * args.substep_repeat, n_active_bool * args.frameskip)

    # ── Log exec chunks info ──
    logger.info("  Exec chunks: %d chunk(s) per CEM planning call "
                 "(replan every %d env steps = %d frames)",
                 args.exec_chunks, args.exec_chunks * args.frameskip,
                 args.exec_chunks * args.frameskip)

    # Log camera dimension stats for debugging
    for offset in range(0, chunk_dim, ACTION_DIM):
        pitch_mean_deg = action_mean[offset] * 180
        yaw_mean_deg = action_mean[offset + 1] * 180
        pitch_min_deg = action_min[offset] * 180
        pitch_max_deg = action_max[offset] * 180
        yaw_min_deg = action_min[offset + 1] * 180
        yaw_max_deg = action_max[offset + 1] * 180
        logger.info(
            f"  Camera dim {offset//ACTION_DIM}: "
            f"pitch mean={pitch_mean_deg:.2f}° range=[{pitch_min_deg:.2f}°, {pitch_max_deg:.2f}°], "
            f"yaw mean={yaw_mean_deg:.2f}° range=[{yaw_min_deg:.2f}°, {yaw_max_deg:.2f}°]"
        )

    # ── Phase 0: Record reference trajectory ──
    task_config = DEMO_TASK_CONFIGS.get(args.task, {})
    env_instruction = task_config.get("env_instruction", task_config.get("instruction", "mine_block:stone"))
    biome = task_config.get("biome", "plains")

    if args.candidate_source == "task_macro_v1":
        primitive_names, primitive_raw, primitive_probs = _task_macro_library(
            args.task,
            args.frameskip,
            args.camera_exec_mult,
        )
        logger.info("Task macro V1 library (%s): %s", args.task,
                    ", ".join(f"{n}:{p:.3f}" for n, p in zip(primitive_names, primitive_probs)))
    if args.candidate_source == "benchmark_macro_v1":
        primitive_names, primitive_raw, primitive_probs = _benchmark_macro_library(
            args.task,
            args.frameskip,
            args.camera_exec_mult,
        )
        logger.info("Benchmark macro V1 library (%s): %s", args.task,
                    ", ".join(f"{n}:{p:.3f}" for n, p in zip(primitive_names, primitive_probs)))

    def reset_env(record_subdir):
        env = create_env(
            task_config=task_config,
            instruction=env_instruction,
            seed=args.seed,
            biome=biome,
            obs_size=(args.img_size, args.img_size),
            record_path=str(output_dir / record_subdir),
        )
        for attempt in range(10):
            try:
                obs, info = env.reset()
                frame = _extract_frame(obs, info, args.img_size)
                if frame is not None and frame.max() > 0:
                    return env, obs, info, frame
            except Exception as e:
                logger.warning(f"Reset attempt {attempt+1} failed: {e}")
            import time as _t
            _t.sleep(15)
        raise RuntimeError("Failed to reset environment")

    # Record reference
    logger.info("Creating env for reference trajectory ...")
    env, obs, info, frame = reset_env("recording_ref")
    env.action_type = "env"

    ref_script, ref_meta = _build_demo_reference_script(args.task, args.camera_scale)
    ref_total = len(ref_script)

    logger.info(f"Recording reference trajectory ({ref_total} steps) ...")
    ref_frames = []
    ref_latents = []
    ref_raw_actions = []  # Save raw actions for camera reference
    for step, raw_action in enumerate(ref_script):
        env_action = _raw_to_env_action(raw_action, camera_scale=args.camera_scale)
        obs, reward, terminated, truncated, info = env.step(env_action)
        frame = _extract_frame(obs, info, args.img_size)
        latent = encode_frame(lewm, frame, args.img_size, device)
        ref_frames.append(frame)
        ref_latents.append(latent)
        ref_raw_actions.append(raw_action.copy())
        if step % 20 == 0:
            logger.info(f"  Ref step {step}/{ref_total}")
        if terminated or truncated:
            logger.warning(f"Env terminated at step {step}")
            break

    env.close()
    logger.info(f"Recorded {len(ref_frames)} reference frames")

    # Save reference video
    ref_video_path = output_dir / "reference_trajectory.mp4"
    h, w = ref_frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    ref_writer = cv2.VideoWriter(str(ref_video_path), fourcc, 20, (w, h))
    for f in ref_frames:
        ref_writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    ref_writer.release()
    logger.info(f"Saved reference video to {ref_video_path}")

    ref_action_counts = {}
    for act in ref_raw_actions:
        name = _classify_action(act)
        ref_action_counts[name] = ref_action_counts.get(name, 0) + 1
    ref_summary = {
        "task": args.task,
        "env_instruction": env_instruction,
        "biome": biome,
        "num_ref_frames": len(ref_frames),
        "reference_script": ref_meta,
        "action_type_counts": dict(sorted(ref_action_counts.items(), key=lambda kv: -kv[1])),
    }
    with open(output_dir / "ref_summary.json", "w") as f:
        json.dump(ref_summary, f, indent=2)
    logger.info(f"Saved reference summary to {output_dir / 'ref_summary.json'}")

    if args.record_ref_only:
        logger.info("record-ref-only enabled; skipping planning.")
        return

    # Reference scripts are authored in env camera units. Convert them back to
    # planner/model action units before building any ref-conditioned priors.
    ref_planner_actions = _env_ref_actions_to_planner_space(
        ref_raw_actions,
        camera_exec_mult=args.camera_exec_mult,
    )

    plan_action_mean = action_mean
    plan_action_std = action_std
    plan_action_min = action_min
    plan_action_max = action_max
    plan_bernoulli_probs = bernoulli_probs
    plan_frozen_zero_bool_dims: set = set()  # dims locked to 0 (ref-unseen); populated below for ref_chunk_proto
    plan_ref_cam_mean = None  # ref-derived cam_mean for CEM init only (not for normalization)
    plan_ref_cam_std  = None
    if args.candidate_source == "ref_support":
        plan_action_mean, plan_action_std, plan_action_min, plan_action_max, plan_bernoulli_probs, ref_support_meta = _build_ref_support_stats(
            ref_planner_actions,
            args.frameskip,
            action_mean,
            action_std,
            action_min,
            action_max,
            bernoulli_probs,
        )
        logger.info(
            "Ref-support stats: active_bool_keys=%s, pitch_mean=%.4f pitch_std=%.4f, yaw_mean=%.4f yaw_std=%.4f",
            ", ".join(ref_support_meta["active_bool_keys"]) if ref_support_meta["active_bool_keys"] else "<none>",
            ref_support_meta["camera_pitch_mean"],
            ref_support_meta["camera_pitch_std"],
            ref_support_meta["camera_yaw_mean"],
            ref_support_meta["camera_yaw_std"],
        )
    elif args.candidate_source == "ref_freq_prior":
        plan_action_mean, plan_action_std, plan_action_min, plan_action_max, plan_bernoulli_probs, ref_support_meta = _build_ref_freq_prior_stats(
            ref_planner_actions,
            args.frameskip,
            action_mean,
            action_std,
            action_min,
            action_max,
            bernoulli_probs,
        )
        logger.info(
            "Ref-freq-prior stats: active_bool_keys=%s, pitch_mean=%.4f pitch_std=%.4f, yaw_mean=%.4f yaw_std=%.4f, camera_std_scale=%.2f",
            ", ".join(ref_support_meta["active_bool_keys"]) if ref_support_meta["active_bool_keys"] else "<none>",
            ref_support_meta["camera_pitch_mean"],
            ref_support_meta["camera_pitch_std"],
            ref_support_meta["camera_yaw_mean"],
            ref_support_meta["camera_yaw_std"],
            ref_support_meta["camera_std_scale"],
        )
    elif args.candidate_source == "ref_chunk_proto":
        primitive_names, primitive_raw, primitive_probs, ref_chunk_meta = _build_ref_chunk_prototypes(
            ref_planner_actions,
            args.frameskip,
        )
        logger.info(
            "Ref-chunk-proto library: %d unique chunks from %d reference chunks [%s]",
            ref_chunk_meta["num_unique_chunk_prototypes"],
            ref_chunk_meta["num_reference_chunks"],
            ", ".join(f"{n}:{p:.3f}" for n, p in zip(primitive_names, primitive_probs)),
        )
        # Also use ref frequency stats as CEM prior (cam_mean, bern_probs)
        # so random exploration half also draws from ref-like distribution.
        # IMPORTANT: plan_action_mean/std/min/max MUST stay global — they are used
        # for z-score normalization in rollout scoring. Only extract bern_probs and
        # ref_cam_mean/std separately for CEM initialization.
        ref_mean_tmp, ref_std_tmp, _, _, plan_bernoulli_probs, ref_freq_meta = _build_ref_freq_prior_stats(
            ref_planner_actions,
            args.frameskip,
            action_mean,
            action_std,
            action_min,
            action_max,
            bernoulli_probs,
        )
        # Store ref camera mean/std for CEM cam_mean initialization (not for normalization)
        plan_ref_cam_mean = ref_mean_tmp   # chunk-level, used only to seed cam_mean in CEM
        plan_ref_cam_std  = ref_std_tmp    # chunk-level, used only to seed cam_std in CEM
        # plan_action_mean/std/min/max stay as global (already set above)
        # Compute dims that never appeared in ref → frozen to 0 during CEM sampling & update
        ref_active_dims = set(ref_freq_meta["active_bool_dims"])
        all_bool_dims = set(range(2, ACTION_DIM))
        gui_mask_dims = _get_gui_mask_dims(args.mask_gui_actions)
        plan_frozen_zero_bool_dims = (all_bool_dims - ref_active_dims) - gui_mask_dims
        logger.info(
            "Ref-chunk-proto CEM prior: pitch_mean=%.4f pitch_std=%.4f, bern attack=%.3f",
            ref_freq_meta["camera_pitch_mean"],
            ref_freq_meta["camera_pitch_std"],
            plan_bernoulli_probs[_RAW_KEY_TO_IDX["attack"]],
        )
        logger.info(
            "  Frozen-zero dims (ref-unseen, not in gui-mask): %s",
            sorted(plan_frozen_zero_bool_dims),
        )
    elif args.candidate_source == "benchmark_macro_v2":
        primitive_names, primitive_raw, primitive_probs, ref_chunk_meta = _build_benchmark_macro_v2(
            ref_planner_actions,
            args.frameskip,
            top_k=5,
        )
        logger.info(
            "Benchmark-macro-v2 library: top-%d ref chunk prototypes from %d reference chunks [%s]",
            ref_chunk_meta["top_k"],
            ref_chunk_meta["num_reference_chunks"],
            ", ".join(f"{n}:{p:.3f}" for n, p in zip(primitive_names, primitive_probs)),
        )

    # ── Phase 1: CEM planning for each goal offset ──
    all_results = {}

    for goal_offset in goal_offsets:
        if goal_offset >= len(ref_latents):
            logger.warning(f"Goal offset {goal_offset} exceeds reference length, skipping")
            continue

        rollout_horizon = max(1, goal_offset // args.frameskip)
        logger.info(f"=== Goal offset = {goal_offset} (goal {goal_offset} steps ahead) ===")

        env, obs, info, frame = reset_env(f"recording_offset_{goal_offset}")
        env.action_type = "env"

        plan_frames = []
        warmup_frames = []  # warmup frames kept separate from planning frames
        plan_diagnostics = []
        history_frames = []
        history_action_chunks = []

        hs = args.history_size
        n_ctx_actions = max(0, hs - 1)

        # ── Warmup: fill context window with noop actions (agent stays in place) ──
        # Execute all-zero (noop) chunks to populate history_frames and history_action_chunks
        # without moving the agent or changing the scene state.
        warmup_steps = args.warmup_steps
        warmup_chunks_done = 0
        if warmup_steps > 0:
            n_warmup_chunks = (warmup_steps + args.frameskip - 1) // args.frameskip
            logger.info(f"  Warmup: executing {n_warmup_chunks} noop chunks to fill context window ...")

            noop_chunk = np.zeros(ACTION_DIM * args.frameskip, dtype=np.float32)
            noop_env_action = _raw_to_env_action(np.zeros(ACTION_DIM, dtype=np.float32),
                                                  camera_scale=args.camera_scale)
            warmup_terminated = False

            for ci in range(n_warmup_chunks):
                for fs in range(args.frameskip):
                    obs, reward, terminated, truncated, info = env.step(noop_env_action)
                    wframe = _extract_frame(obs, info, args.img_size)
                    if wframe is not None:
                        history_frames.append(wframe)
                        warmup_frames.append(wframe)
                    if terminated or truncated:
                        break

                history_action_chunks.append(noop_chunk.copy())
                warmup_chunks_done += 1

                if terminated or truncated:
                    logger.warning(f"  Warmup terminated at chunk {ci}")
                    warmup_terminated = True
                    break

            logger.info(f"  Warmup done: {warmup_chunks_done} noop chunks, "
                        f"{len(history_frames)} frames, terminated={warmup_terminated}")

            # After warmup, capture current frame as planning start
            frame = _extract_frame(obs, info, args.img_size) if not warmup_terminated else frame

        # Track env steps for goal alignment (warmup steps don't count toward goal)
        env_steps_elapsed = 0
        total_env_steps_executed = 0  # cumulative env steps for max-env-steps limit
        prev_best_chunk_seq = None  # warm-start: previous step's best trajectory
        total_reward = 0.0          # accumulated reward for success detection
        task_success = False        # set to True when reward >= 1.0

        for step in range(args.max_planning_steps):
            frame = _extract_frame(obs, info, args.img_size) if step > 0 or warmup_steps > 0 else frame
            current_latent = encode_frame(lewm, frame, args.img_size, device)

            # Goal latent from reference trajectory
            # warmup steps do NOT advance the goal — agent is back at origin
            goal_future_latents = torch.stack([
                ref_latents[min(env_steps_elapsed + (h + 1) * args.frameskip, len(ref_latents) - 1)].to(device)
                for h in range(rollout_horizon)
            ], dim=0)
            goal_latent = goal_future_latents[-1]

            cos_to_goal = F.cosine_similarity(
                current_latent.unsqueeze(0).to(device), goal_latent.unsqueeze(0), dim=-1
            ).item()

            # Build context pixels (hs frames)
            history_frames.append(frame)
            ctx_frames = history_frames[-hs:]
            while len(ctx_frames) < hs:
                ctx_frames.insert(0, ctx_frames[0])
            ctx_pixels_list = [_normalize_pixels(f, args.img_size, device) for f in ctx_frames]
            context_pixels = torch.stack(ctx_pixels_list[-hs:], dim=0).unsqueeze(0)

            # Build context actions (hs-1 chunks) — z-score NORMALIZED format
            if n_ctx_actions > 0:
                if len(history_action_chunks) >= n_ctx_actions:
                    ctx_acts = history_action_chunks[-n_ctx_actions:]
                else:
                    ctx_acts = [action_mean.copy()] * (n_ctx_actions - len(history_action_chunks)) + history_action_chunks
                raw_stack = np.stack(ctx_acts, axis=0).astype(np.float32)
                norm_stack = (raw_stack - action_mean[None, :]) / (action_std[None, :] + 1e-8)
                context_actions_norm = torch.from_numpy(norm_stack.astype(np.float32)).to(device).unsqueeze(0)
            else:
                context_actions_norm = torch.zeros(1, 0, chunk_dim, device=device)

            step_primitive_names = primitive_names
            step_primitive_raw = primitive_raw
            step_primitive_probs = primitive_probs

            # CEM search — continuous Gaussian + Bernoulli CEM
            best_chunk_seq, best_score, plan_meta = cem_select_action(
                lewm=lewm,
                context_pixels=context_pixels,
                context_actions_norm=context_actions_norm,
                goal_future_latents=goal_future_latents,
                action_mean=plan_action_mean,
                action_std=plan_action_std,
                action_min=plan_action_min,
                action_max=plan_action_max,
                bernoulli_probs=plan_bernoulli_probs,
                planner_horizon=rollout_horizon,
                frameskip=args.frameskip,
                num_candidates=args.num_candidates,
                cem_steps=args.cem_steps,
                rollout_batch_size=args.rollout_batch_size,
                device=device,
                mask_gui_actions=args.mask_gui_actions,
                substep_repeat=args.substep_repeat,
                candidate_source=args.candidate_source,
                prototype_ratio=args.prototype_ratio,
                prototype_raw=step_primitive_raw,
                prototype_probs=step_primitive_probs,
                prototype_names=step_primitive_names,
                # warm-start only helps when exec_chunks=1 (camera barely moves between steps)
                warm_start_chunk_seq=prev_best_chunk_seq if args.exec_chunks == 1 else None,
                frozen_zero_bool_dims=plan_frozen_zero_bool_dims,
                cem_init_cam_mean=plan_ref_cam_mean,
                cem_init_cam_std=plan_ref_cam_std,
            )
            prev_best_chunk_seq = best_chunk_seq.copy()  # save for next step warm-start

            # Debug: score the reference future action sequence under the same scorer.
            ref_chunk_seq = _build_chunk_sequence_from_raw_actions(
                ref_planner_actions,
                start_step=env_steps_elapsed,
                horizon_chunks=rollout_horizon,
                frameskip=args.frameskip,
            )
            ref_scores = _score_chunk_trajectories(
                lewm=lewm,
                context_pixels=context_pixels,
                context_actions_norm=context_actions_norm,
                cand_raw=ref_chunk_seq[None, ...],
                goal_future_latents=goal_future_latents,
                action_mean=plan_action_mean,
                action_std=plan_action_std,
                hs=hs,
                rollout_batch_size=args.rollout_batch_size,
                device=device,
                use_amp=True,
            )
            ref_rollout_score = float(ref_scores[0])
            ref_action_seq = [_classify_action(ref_chunk_seq[h, :ACTION_DIM]) for h in range(ref_chunk_seq.shape[0])]

            # Execute exec_chunks chunks from the planned sequence
            # If first chunk is attack and --attack-repeat > 1, repeat that chunk
            n_exec = min(args.exec_chunks, best_chunk_seq.shape[0])
            first_chunk_type = _coarse_action_type_from_raw(
                best_chunk_seq[0, :ACTION_DIM], args.camera_exec_mult, args.camera_scale
            )
            is_attack = "atk" in first_chunk_type
            if is_attack and args.attack_repeat > 1:
                # Repeat the first (attack) chunk N times, ignore the rest of exec_chunks
                exec_chunks_list = [best_chunk_seq[0]] * args.attack_repeat
            else:
                exec_chunks_list = [best_chunk_seq[i] for i in range(n_exec)]
            for exec_idx, best_chunk in enumerate(exec_chunks_list):
                executed_subaction_names = []
                executed_subaction_types = []
                executed_subactions = []


                # Execute best chunk in env
                for fs in range(args.frameskip):
                    start_idx = fs * ACTION_DIM
                    raw_action = best_chunk[start_idx:start_idx + ACTION_DIM].copy()
                    exec_raw = raw_action.copy()
                    # Amplify camera dims for env execution (rollout stays in-distribution)
                    exec_raw[0] *= args.camera_exec_mult
                    exec_raw[1] *= args.camera_exec_mult
                    env_action = _raw_to_env_action(exec_raw, camera_scale=args.camera_scale)
                    if exec_idx == 0 and fs == 0 and step % 5 == 0:
                        logger.info(f"    camera exec: raw_pitch={raw_action[0]:.4f}→"
                                    f"exec_pitch={exec_raw[0]:.2f} "
                                    f"env_cam_pitch={env_action['camera'][0]:.2f}°")
                    executed_subaction_names.append(_classify_action(raw_action))
                    executed_subaction_types.append(_coarse_action_type_from_raw(
                        raw_action, args.camera_exec_mult, args.camera_scale
                    ))
                    executed_subactions.append({
                        "substep": fs,
                        "name": executed_subaction_names[-1],
                        "type": executed_subaction_types[-1],
                        "pitch_raw": round(float(raw_action[0]), 4),
                        "yaw_raw": round(float(raw_action[1]), 4),
                        "pitch_deg_eff": round(float(raw_action[0] * args.camera_exec_mult * args.camera_scale), 2),
                        "yaw_deg_eff": round(float(raw_action[1] * args.camera_exec_mult * args.camera_scale), 2),
                    })
                    obs, reward, terminated, truncated, info = env.step(env_action)
                    total_reward += float(reward) if reward else 0.0
                    total_env_steps_executed += 1
                    if reward and float(reward) > 0:
                        logger.info(f"  *** REWARD={reward:.3f} at env_step={total_env_steps_executed} "
                                    f"(planning step={step}) ***")
                    if total_reward >= 1.0 and not task_success:
                        task_success = True
                        logger.info(f"  *** TASK SUCCESS! total_reward={total_reward:.3f} ***")
                    frame = _extract_frame(obs, info, args.img_size)
                    plan_frames.append(frame)
                    if terminated or truncated:
                        break
                    if args.max_env_steps and total_env_steps_executed >= args.max_env_steps:
                        break

                # Store the original chunk for context history
                history_action_chunks.append(best_chunk)
                env_steps_elapsed += args.frameskip

                # Check max_env_steps limit after each chunk
                if args.max_env_steps and total_env_steps_executed >= args.max_env_steps:
                    terminated = True  # force exit
                    break



                # Classify action (use in-distribution raw values for classification)
                first_action = best_chunk[:ACTION_DIM]
                pitch_raw = first_action[0]
                yaw_raw = first_action[1]
                pitch_deg_effective = pitch_raw * args.camera_exec_mult * args.camera_scale
                yaw_deg_effective = yaw_raw * args.camera_exec_mult * args.camera_scale
                action_type = _coarse_action_type_from_raw(
                    first_action, args.camera_exec_mult, args.camera_scale
                )

                diag = {
                    "step": step,
                    "exec_idx": exec_idx,
                    "cos_to_goal": round(cos_to_goal, 4),
                    "best_score": round(best_score, 4),
                    "gap_top1_top2": round(float(plan_meta.get("gap_top1_top2", 0.0)), 6),
                    "action_type": action_type,
                    "pitch_raw": round(float(pitch_raw), 4),
                    "yaw_raw": round(float(yaw_raw), 4),
                    "pitch_deg_eff": round(float(pitch_deg_effective), 2),
                    "yaw_deg_eff": round(float(yaw_deg_effective), 2),
                    "executed_subaction_names": executed_subaction_names,
                    "executed_subaction_types": executed_subaction_types,
                    "executed_subactions": executed_subactions,
                    "planner_horizon": rollout_horizon,
                    "best_action_seq": plan_meta.get("best_action_seq", []),
                    "ref_action_seq": ref_action_seq,
                    "action_toggles_in_plan": plan_meta.get("action_toggles_in_plan", 0),
                    "ref_rollout_score": round(ref_rollout_score, 4),
                    "planner_minus_ref_score": round(float(best_score - ref_rollout_score), 4),
                    "cem_convergence": plan_meta.get("cem_convergence", {}) if exec_idx == 0 else {},
                    "random_baseline": plan_meta.get("random_baseline", {}) if exec_idx == 0 else {},
                    "sampling_method": plan_meta.get("sampling_method", "continuous_gaussian_bernoulli"),
                    "candidate_source": plan_meta.get("candidate_source", args.candidate_source),
                    "prototype_ratio": plan_meta.get("prototype_ratio", args.prototype_ratio),
                    "prototype_candidate_count": plan_meta.get("prototype_candidate_count", 0),
                    "prototype_library_size": plan_meta.get("prototype_library_size", 0),
                    "prototype_names": plan_meta.get("prototype_names", []),
                    "selected_prototype_indices": plan_meta.get("selected_prototype_indices", []),
                    "selected_prototype_names": plan_meta.get("selected_prototype_names", []),
                    "executed_jump_count": int(sum(1 for t in executed_subaction_types if t == "jump")),
                    "exec_chunks": n_exec,
                }
                plan_diagnostics.append(diag)

                if step % 5 == 0 and exec_idx == 0:
                    logger.info(
                        f"  step={step} cos_goal={cos_to_goal:.4f} "
                        f"best={best_score:.4f} "
                        f"action={action_type} "
                        f"pitch_eff={pitch_deg_effective:.1f}° yaw_eff={yaw_deg_effective:.1f}°"
                    )

                if terminated or truncated:
                    break

            if terminated or truncated:
                logger.info(f"Env terminated at step {step}")
                break

        # Save video with overlay
        video_path = output_dir / f"plan_goal_offset_{goal_offset}.mp4"
        vw = VideoWriter(video_path, fps=20, img_size=args.img_size)
        # Write warmup frames with "WARMUP" label (no diagnostics available)
        for i, f in enumerate(warmup_frames):
            info_text = (
                f"Goal Offset: {goal_offset} (H={rollout_horizon} chunks)\n"
                f"[WARMUP {i+1}/{len(warmup_frames)}]\n"
                f"Step: -/{args.max_planning_steps}"
            )
            goal_idx = min(i, len(ref_frames) - 1)
            vw.write(f, info_text, goal_frame=ref_frames[goal_idx])
        # Write planning frames aligned to diagnostics
        for i, f in enumerate(plan_frames):
            plan_step = i // args.frameskip
            d = plan_diagnostics[min(plan_step, len(plan_diagnostics)-1)]
            info_text = (
                f"Goal Offset: {goal_offset} (H={rollout_horizon} chunks)\n"
                f"Step: {d['step']}/{args.max_planning_steps}\n"
                f"Cos Goal: {d['cos_to_goal']:.4f}\n"
                f"Best: {d['best_score']:.4f}\n"
                f"Action: {d['action_type']}\n"
                f"Pitch: {d['pitch_deg_eff']:.1f}°\n"
                f"Yaw: {d['yaw_deg_eff']:.1f}°"
            )
            # goal frame: env_steps_elapsed + goal_offset frames into ref
            env_step_for_frame = plan_step * args.frameskip
            goal_ref_idx = min(env_step_for_frame + goal_offset, len(ref_frames) - 1)
            vw.write(f, info_text, goal_frame=ref_frames[goal_ref_idx])
        vw.release()
        logger.info(f"Saved planning video to {video_path}")

        # Save diagnostics
        diag_path = output_dir / f"plan_diagnostics_offset_{goal_offset}.json"
        with open(diag_path, "w") as f:
            json.dump(plan_diagnostics, f, indent=2)

        # ── Aggregate results ──
        avg_cos = np.mean([d["cos_to_goal"] for d in plan_diagnostics])
        avg_gap = np.mean([d.get("gap_top1_top2", 0.0) for d in plan_diagnostics])
        action_counts = {}
        action_seq_counts = {}
        toggle_counts = []
        cem_entropy_reductions = []
        cem_improvements_over_random = []
        random_baseline_scores = []
        cem_score_convergences = []
        cem_std_convergences = []
        ref_rollout_scores = []
        planner_minus_ref_scores = []
        prototype_name_counts = {}
        executed_jump_total = 0
        for d in plan_diagnostics:
            action_counts[d["action_type"]] = action_counts.get(d["action_type"], 0) + 1
            for name in d.get("best_action_seq", []):
                action_seq_counts[name] = action_seq_counts.get(name, 0) + 1
            for name in d.get("prototype_names", []):
                prototype_name_counts[name] = prototype_name_counts.get(name, 0) + 1
            toggle_counts.append(d.get("action_toggles_in_plan", 0))
            executed_jump_total += int(d.get("executed_jump_count", 0))
            ref_rollout_scores.append(float(d.get("ref_rollout_score", 0.0)))
            planner_minus_ref_scores.append(float(d.get("planner_minus_ref_score", 0.0)))
            cem_conv = d.get("cem_convergence", {})
            # Bernoulli entropy reduction: first iter - last iter
            bern_ent = cem_conv.get("bern_entropy_convergence", [])
            if len(bern_ent) >= 2:
                cem_entropy_reductions.append(float(bern_ent[0] - bern_ent[-1]))
            rand_base = d.get("random_baseline", {})
            cem_improvements_over_random.append(rand_base.get("cem_improvement_over_random", 0.0))
            random_baseline_scores.append(rand_base.get("best_score", 0.0))
            score_conv = cem_conv.get("elite_score_convergence", [])
            if score_conv:
                cem_score_convergences.append(score_conv)
            std_conv = cem_conv.get("elite_std_convergence", [])
            if std_conv:
                cem_std_convergences.append(std_conv)

        executed_subaction_counts = {}
        executed_subaction_type_counts = {}
        for d in plan_diagnostics:
            for name in d.get("executed_subaction_names", []):
                executed_subaction_counts[name] = executed_subaction_counts.get(name, 0) + 1
            for t in d.get("executed_subaction_types", []):
                executed_subaction_type_counts[t] = executed_subaction_type_counts.get(t, 0) + 1

        # Aggregate CEM convergence: average score across iterations
        avg_cem_score_convergence = []
        if cem_score_convergences:
            max_iters = max(len(s) for s in cem_score_convergences)
            for i in range(max_iters):
                vals = [s[i] for s in cem_score_convergences if i < len(s)]
                avg_cem_score_convergence.append(round(float(np.mean(vals)), 4))
        avg_cem_std_convergence = []
        if cem_std_convergences:
            max_iters = max(len(s) for s in cem_std_convergences)
            for i in range(max_iters):
                vals = [s[i] for s in cem_std_convergences if i < len(s)]
                avg_cem_std_convergence.append(round(float(np.mean(vals)), 4))

        all_results[str(goal_offset)] = {
            "goal_offset": goal_offset,
            "planner_horizon": rollout_horizon,
            "total_steps": len(plan_diagnostics),
            "avg_cos_to_goal": round(avg_cos, 4),
            "final_cos_to_goal": round(plan_diagnostics[-1]["cos_to_goal"], 4),
            "avg_gap_top1_top2": round(float(avg_gap), 6),
            "action_distribution": action_counts,
            "action_seq_distribution": action_seq_counts,
            "executed_subaction_distribution": executed_subaction_counts,
            "executed_subaction_type_distribution": executed_subaction_type_counts,
            "prototype_name_observed_distribution": prototype_name_counts,
            "executed_jump_count_total": int(executed_jump_total),
            "camera_exec_mult": args.camera_exec_mult,
            "camera_scale": args.camera_scale,
            "exec_chunks": args.exec_chunks,
            "sampling_method": "continuous_gaussian_bernoulli",
            "candidate_source": args.candidate_source,
            "prototype_ratio": float(args.prototype_ratio),
            # ── Sampling quality diagnostics ──
            "avg_action_toggles_per_plan": round(float(np.mean(toggle_counts)) if toggle_counts else 0.0, 4),
            "avg_cem_entropy_reduction": round(float(np.mean(cem_entropy_reductions)) if cem_entropy_reductions else 0.0, 4),
            "avg_cem_improvement_over_random": round(float(np.mean(cem_improvements_over_random)) if cem_improvements_over_random else 0.0, 4),
            "avg_random_baseline_best_score": round(float(np.mean(random_baseline_scores)) if random_baseline_scores else 0.0, 4),
            "avg_ref_rollout_score": round(float(np.mean(ref_rollout_scores)) if ref_rollout_scores else 0.0, 4),
            "avg_planner_minus_ref_score": round(float(np.mean(planner_minus_ref_scores)) if planner_minus_ref_scores else 0.0, 4),
            "avg_cem_score_convergence": avg_cem_score_convergence,
            "avg_cem_std_convergence": avg_cem_std_convergence,
            "task_success": bool(task_success),
            "total_reward": round(float(total_reward), 4),
            "total_env_steps": int(total_env_steps_executed),
        }

    # ── Save overall summary ──
    summary_path = output_dir / "planning_summary.json"
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print("\n" + "=" * 100)
    print("LEWM PLANNING DEMO — SUMMARY")
    print("=" * 100)
    print(f"\n{'Offset':<8} {'Horizon':<8} {'AvgCosGoal':<12} {'FinalCos':<12} {'AvgGap':<10} {'Steps':<8} {'Actions'}")
    print("-" * 100)
    for offset_str, r in sorted(all_results.items(), key=lambda x: int(x[0])):
        actions_str = ", ".join(f"{k}:{v}" for k, v in sorted(r["action_distribution"].items()))
        print(
            f"{r['goal_offset']:<8} "
            f"{r['planner_horizon']:<8} "
            f"{r['avg_cos_to_goal']:<12.4f} "
            f"{r['final_cos_to_goal']:<12.4f} "
            f"{r['avg_gap_top1_top2']:<10.6f} "
            f"{r['total_steps']:<8} "
            f"{actions_str}"
        )

    table_lines = [
        "| offset | horizon | avg_cos | final_cos | avg_gap | avg_toggles | avg_cem_vs_random | dominant_action |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for offset_str, r in sorted(all_results.items(), key=lambda x: int(x[0])):
        action_dom = max(r["action_distribution"].items(), key=lambda kv: kv[1])[0] if r["action_distribution"] else ""
        table_lines.append(
            f"| {r['goal_offset']} | {r['planner_horizon']} | {r['avg_cos_to_goal']:.4f} | {r['final_cos_to_goal']:.4f} | {r['avg_gap_top1_top2']:.6f} | {r.get('avg_action_toggles_per_plan', 0):.3f} | {r.get('avg_cem_improvement_over_random', 0):.4f} | {action_dom} |"
        )
    (output_dir / "planning_summary.md").write_text("\n".join(table_lines) + "\n", encoding="utf-8")

    print(f"\nResults saved to {output_dir}")


if __name__ == "__main__":
    main()



