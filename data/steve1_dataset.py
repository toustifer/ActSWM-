#!/usr/bin/env python3
"""STEVE-1 EpisodeStorage folder dataset that loads data on-the-fly.

Drop-in replacement for swm.data.HDF5Dataset — reads STEVE-1 episode
directories (frames.mp4 + actions.pkl) directly without any preprocessing.

This avoids the 30+ hour HDF5 conversion step so you can start training
immediately.

Uses decord for fast random-access video decoding (only reads needed frames,
not the entire video).

Usage in training config (replace HDF5Dataset):

    dataset = STEVE1FolderDataset(
        input_dirs=["STEVE-1/data/dataset_6x_w00", ...],
        image_size=224,
        frameskip=5,
        num_steps=4,
        keys_to_load=["pixels", "action"],
        keys_to_cache=["action"],
    )

Compatible with the exact same training pipeline (normalizers, transforms,
DataLoader, etc.) as HDF5Dataset.
"""
from __future__ import annotations

import logging
import pickle
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from stable_worldmodel.data.dataset import Dataset

LOG = logging.getLogger("steve1_folder_dataset")

CAMERA_SCALE = 180.0
ACTION_KEYS = [
    "ESC", "attack", "back", "drop", "forward",
    "hotbar.1", "hotbar.2", "hotbar.3", "hotbar.4", "hotbar.5",
    "hotbar.6", "hotbar.7", "hotbar.8", "hotbar.9",
    "inventory", "jump", "left", "pickItem", "right",
    "sneak", "sprint", "swapHands", "use",
]
ACTION_DIM = 2 + len(ACTION_KEYS)

# Try decord first (fast random access), fall back to cv2
_USE_DECORD = False
try:
    import decord
    decord.bridge.set_bridge("torch")
    _USE_DECORD = True
    LOG.info("Using decord for video decoding (fast random access)")
except ImportError:
    LOG.warning("decord not available, using cv2 (slower). Install decord for speedup: pip install decord")


def _as_scalar(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    arr = np.asarray(value)
    if arr.size == 0:
        return default
    return float(arr.reshape(-1)[0])


def encode_minerl_action(action: Dict[str, Any]) -> np.ndarray:
    """Encode a MineRL env action dict into a flat float vector."""
    out = np.zeros(ACTION_DIM, dtype=np.float32)
    camera = np.asarray(action.get("camera", [0.0, 0.0]), dtype=np.float32).reshape(-1)
    if camera.size >= 2:
        out[0] = np.clip(float(camera[0]) / CAMERA_SCALE, -1.0, 1.0)
        out[1] = np.clip(float(camera[1]) / CAMERA_SCALE, -1.0, 1.0)
    for idx, key in enumerate(ACTION_KEYS, start=2):
        out[idx] = 1.0 if _as_scalar(action.get(key, 0.0)) > 0.5 else 0.0
    return out


def _load_actions(path: Path) -> List[Dict[str, Any]]:
    with path.open("rb") as f:
        actions = pickle.load(f)
    if not isinstance(actions, list):
        raise TypeError(f"{path} did not contain a list of actions")
    return actions


def _read_specific_frames_cv2(path: Path, frame_indices: List[int], image_size: int) -> np.ndarray:
    """Read specific frames from video using cv2 (slow, sequential seek)."""
    cap = cv2.VideoCapture(str(path))
    frames = []
    max_idx = max(frame_indices) if frame_indices else 0
    for i in range(max_idx + 1):
        ok, frame_bgr = cap.read()
        if not ok:
            break
        if i in frame_indices:
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            if image_size > 0 and frame_rgb.shape[:2] != (image_size, image_size):
                img = Image.fromarray(frame_rgb)
                img = img.resize((image_size, image_size), Image.BILINEAR)
                frame_rgb = np.asarray(img, dtype=np.uint8)
            else:
                frame_rgb = frame_rgb.astype(np.uint8, copy=False)
            frames.append(frame_rgb)
    cap.release()
    if not frames:
        return np.empty((0, image_size, image_size, 3), dtype=np.uint8)
    return np.stack(frames, axis=0)


def _read_specific_frames_decord(path: Path, frame_indices: List[int], image_size: int) -> np.ndarray:
    """Read specific frames from video using decord (fast random access)."""
    reader = decord.VideoReader(str(path), num_threads=1)
    # get_batch returns (T, H, W, C) uint8 tensor
    frames_torch = reader.get_batch(frame_indices)  # (T, H, W, C)
    frames_np = frames_torch.numpy()  # (T, H, W, C) uint8

    if image_size > 0 and frames_np.shape[1] != image_size:
        resized = []
        for i in range(frames_np.shape[0]):
            img = Image.fromarray(frames_np[i])
            img = img.resize((image_size, image_size), Image.BILINEAR)
            resized.append(np.asarray(img, dtype=np.uint8))
        frames_np = np.stack(resized, axis=0)

    return frames_np


def _read_specific_frames(path: Path, frame_indices: List[int], image_size: int) -> np.ndarray:
    """Read specific frames from video using the best available backend."""
    if _USE_DECORD:
        return _read_specific_frames_decord(path, frame_indices, image_size)
    return _read_specific_frames_cv2(path, frame_indices, image_size)


class STEVE1FolderDataset(Dataset):
    """Lazy-loading dataset from STEVE-1 EpisodeStorage directories.

    Args:
        input_dirs: List of directories containing episode folders.
        image_size: Resize frames to (image_size, image_size).
        frameskip: Number of frames to skip between samples.
        num_steps: Number of steps per sample sequence.
        transform: Optional transform callable.
        keys_to_load: Keys to provide (default: ['pixels', 'action']).
        keys_to_cache: Keys to eagerly load into memory (default: ['action']).
        min_episode_length: Minimum raw steps for an episode to be included.
    """

    def __init__(
        self,
        input_dirs: List[str | Path] | str | Path | None = None,
        image_size: int = 224,
        frameskip: int = 1,
        num_steps: int = 1,
        transform: Callable[[dict], dict] | None = None,
        keys_to_load: List[str] | None = None,
        keys_to_cache: List[str] | None = None,
        min_episode_length: int = 0,
        # HDF5Dataset compat — ignored
        name: str | None = None,
        cache_dir: str | Path | None = None,
        keys_to_merge: dict | None = None,
    ) -> None:
        self.image_size = image_size
        self._keys = keys_to_load or ["pixels", "action"]
        self._cache: Dict[str, np.ndarray] = {}

        # Resolve input directories
        if input_dirs is None:
            input_dirs = [Path("STEVE-1/data/dataset_contractor")]
        elif isinstance(input_dirs, (str, Path)):
            input_dirs = [Path(input_dirs)]
        else:
            input_dirs = [Path(p) for p in input_dirs]

        # Scan episodes
        self.episodes: List[Path] = []
        for root in input_dirs:
            if not root.exists():
                LOG.warning("Input dir does not exist: %s", root)
                continue
            for child in sorted(root.iterdir()):
                if not child.is_dir():
                    continue
                if (child / "frames.mp4").exists() and (child / "actions.pkl").exists():
                    self.episodes.append(child)

        if not self.episodes:
            raise FileNotFoundError(f"No STEVE-1 episodes found under: {input_dirs}")

        LOG.info("Found %d episode directories", len(self.episodes))

        # Load metadata (episode lengths, actions) — this is fast (no video decode)
        lengths_list: List[int] = []
        offsets_list: List[int] = []
        total_rows = 0

        # Pre-load all actions into a single contiguous array for fast indexing
        all_actions: List[np.ndarray] = []
        episode_frame_counts: List[int] = []

        LOG.info("Scanning episode metadata (actions + frame counts)...")
        for ep_dir in tqdm(self.episodes, desc="Scanning episodes"):
            try:
                actions_raw = _load_actions(ep_dir / "actions.pkl")
                n_actions = len(actions_raw)

                # Read actual frame count from len.txt or fall back to action count
                len_file = ep_dir / "len.txt"
                if len_file.exists():
                    try:
                        n_frames = int(len_file.read_text().strip())
                    except (ValueError, OSError):
                        n_frames = n_actions
                else:
                    n_frames = n_actions

                n = min(n_frames, n_actions)
                if n < min_episode_length:
                    continue

                # Encode actions
                actions_arr = np.stack(
                    [encode_minerl_action(a) for a in actions_raw[:n]], axis=0
                ).astype(np.float32)

                all_actions.append(actions_arr)
                episode_frame_counts.append(n)
                lengths_list.append(n)
                offsets_list.append(total_rows)
                total_rows += n
            except Exception as exc:
                LOG.warning("Skipping episode %s: %s", ep_dir.name, exc)
                continue

        if not lengths_list:
            raise RuntimeError("No valid episodes found after scanning")

        lengths = np.array(lengths_list, dtype=np.int64)
        offsets = np.array(offsets_list, dtype=np.int64)

        # Concatenate all actions into one big array for fast slicing
        self._all_actions = np.concatenate(all_actions, axis=0) if all_actions else np.empty((0, ACTION_DIM), dtype=np.float32)
        self._episode_frame_counts = episode_frame_counts

        # Cache action data (used by normalizer)
        if keys_to_cache is None or "action" in (keys_to_cache or []):
            self._cache["action"] = self._all_actions
            LOG.info("Cached 'action' array: shape=%s", self._all_actions.shape)

        # Store episode dirs for lazy pixel loading
        self._valid_episodes = [ep for ep, l in zip(self.episodes, lengths_list) if l > 0]

        super().__init__(lengths, offsets, frameskip, num_steps, transform)

        LOG.info(
            "STEVE1FolderDataset ready: %d episodes, %d total steps, action_dim=%d, backend=%s",
            len(lengths), total_rows, ACTION_DIM,
            "decord" if _USE_DECORD else "cv2",
        )

    @property
    def column_names(self) -> List[str]:
        return self._keys

    def _load_slice(self, ep_idx: int, start: int, end: int) -> dict:
        g_start = self.offsets[ep_idx] + start
        g_end = self.offsets[ep_idx] + end

        steps = {}

        for col in self._keys:
            if col == "action":
                data = self._cache.get("action", self._all_actions)[g_start:g_end]
                steps[col] = torch.from_numpy(data)
            elif col == "pixels":
                # Only read the specific frames we need (NOT the entire video)
                frame_indices = list(range(start, end, self.frameskip))
                ep_dir = self._valid_episodes[ep_idx]
                if frame_indices:
                    data = _read_specific_frames(ep_dir / "frames.mp4", frame_indices, self.image_size)
                else:
                    data = np.empty((0, self.image_size, self.image_size, 3), dtype=np.uint8)
                steps[col] = torch.from_numpy(data)
                if data.ndim == 4 and data.shape[-1] in (1, 3):
                    steps[col] = steps[col].permute(0, 3, 1, 2)
            else:
                pass

        return self.transform(steps) if self.transform else steps

    def get_col_data(self, col: str) -> np.ndarray:
        if col in self._cache:
            return self._cache[col]
        if col == "action":
            return self._all_actions
        if col == "pixels":
            raise KeyError(
                "'pixels' is too large to load entirely; "
                "use keys_to_cache or access per-episode via _load_slice"
            )
        raise KeyError(f"Unknown column: {col}")

    def get_dim(self, col: str) -> int:
        if col == "action":
            return ACTION_DIM
        if col == "pixels":
            return self.image_size * self.image_size * 3
        data = self.get_col_data(col)
        return np.prod(data.shape[1:]).item() if data.ndim > 1 else 1

    def get_row_data(self, row_idx: int | List[int]) -> dict:
        if isinstance(row_idx, int):
            ep_idx = int(np.searchsorted(self.offsets[1:], row_idx, side="right"))
            local_idx = row_idx - self.offsets[ep_idx]
            return self._load_slice(ep_idx, local_idx, local_idx + 1)
        results = {}
        for idx in row_idx:
            row = self.get_row_data(idx)
            for k, v in row.items():
                if k not in results:
                    results[k] = []
                results[k].append(v)
        return {k: np.stack(v) for k, v in results.items()}
