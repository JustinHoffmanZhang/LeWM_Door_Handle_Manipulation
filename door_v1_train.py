"""Train the multi-modal Door LeWM on episode-local HDF5 windows."""
import argparse
from bisect import bisect_left, bisect_right
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import cached_property
import hashlib
import inspect
from itertools import accumulate
import json
import math
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import uuid

import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Sampler, Subset, default_collate

from door_lewm import (
    CAMERA_MODES, EXPLORE_VERSION, HISTORY, IMAGE_SIZE, KIN_DIM, MODALITIES, PIXEL_MEAN, PIXEL_STD, ROLLOUT,
    STATE_COLUMNS, STATE_DIM, TASK_DIM, TOTAL_DIM, DoorJEPA, augment_rgb_triplet, build_robot_state,
    ensure_exploration_cache, episode_progress, mirror_door_action, mirror_robot_state, normalize_rgb,
    resize_depth, resize_fixed_crop, resize_wrist, valid_alignment_mask,
)
from door_v1 import (DATA, JAKA_DATA, JAKA_V2_DATA, GB, GIB, MULTI_DATA, PROJECT, SCENE_DATA, SCENE_VERSION, VERSION, available_ram,
                     pipeline_lock, records, require_space, setup, storage_options)
from lewm.module import ARPredictor, Embedder, MLP, SIGReg

WINDOW = HISTORY + ROLLOUT
CURRENT = HISTORY - 1
PROGRESS_BUCKETS = 25
NEARBY_BUCKETS = [sorted(range(PROGRESS_BUCKETS), key=lambda other: abs(bucket - other))
                  for bucket in range(PROGRESS_BUCKETS)]


def resources(args, ram):
    if ram < 3*GIB:
        raise ValueError("训练需要至少 3 GiB 可用内存。")
    device = "cuda" if args.device != "cpu" and torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and device == "cpu":
        raise ValueError("CUDA 不可用。请检查驱动，或使用 --device auto / cpu。")
    batch = 4
    if device == "cuda":
        free, total = torch.cuda.mem_get_info()
        budget = min(10*GIB, int(free * 0.88), free - GIB // 2)
        print(f"{torch.cuda.get_device_name()} | 显存空闲 {free/GIB:.1f}/{total/GIB:.1f} GiB")
        if budget < GIB:
            if args.device == "cuda":
                raise ValueError("空闲显存不足，无法在保留余量的同时训练。")
            device = "cpu"
        else:
            torch.cuda.set_per_process_memory_fraction(budget / total)
            if args.batch_size is not None:
                batch = min(128, args.batch_size)
            elif free >= 4*GIB and ram >= 8*GIB:
                batch = 64
            else:
                batch = 8 if budget >= 2*GIB else 2
            print(f"PyTorch 显存分配上限 {budget/GIB:.1f} GiB")
    if device == "cpu" and args.batch_size is not None:
        batch = min(batch, args.batch_size)
    print(f"训练设备 {device}，batch={batch}，{WINDOW} 帧窗口")
    return device, batch


def window_count(row):
    return max(0, int(row["steps"]) - WINDOW + 2)


def _preload_plan(groups, camera_mode, ram):
    frames = sum(int(row["steps"]) + 1 for group in groups for row in group)
    estimated_bytes = frames * IMAGE_SIZE * IMAGE_SIZE * {"dual": 6, "wrist_only": 3, "wrist_rgbd": 5}[camera_mode]
    return estimated_bytes, ram >= 20 * GIB and estimated_bytes <= int(ram * 0.60)


def exploration_rows(root, camera_mode=None):
    path = root / "explore_v1.h5"
    if not path.is_file():
        return [], None
    with h5py.File(path, "r") as cache:
        if cache.attrs.get("version") != EXPLORE_VERSION or not cache.attrs.get("complete"):
            return [], None
        if camera_mode == "dual" and cache.attrs.get("wrist_only", False):
            return [], None
        if camera_mode == "wrist_rgbd" and not cache.attrs.get("camera_depths", False):
            return [], None
        rows = []
        for key, episode in cache["episodes"].items():
            split, scene = str(episode.attrs["split"]), str(episode.attrs["scene"])
            if split not in ("train", "val"):
                continue
            allowed = ("",) if root.name == "door_v1" else (
                ("door01", "door02", "door03", "door04", "door05", "door06")
                if split == "train" else ("door07", "door08"))
            if scene not in allowed:
                raise ValueError(f"Exploration episode {key} has invalid {split} scene {scene!r}")
            rows.append(dict(path=path.name, group=key, steps=int(episode.attrs["steps"]),
                             split=split, scene=scene, success=bool(episode.attrs["success"]),
                             protocol="explore", robot=str(episode.attrs.get("robot", cache.attrs.get("robot", "Panda"))),
                             max_force_n=episode.attrs.get("max_force_n")))
            if "placement_xy_mm_yaw_deg_height_mm" in episode.attrs:
                rows[-1]["yaw_deg"] = float(episode.attrs["placement_xy_mm_yaw_deg_height_mm"][2])
        identity = [EXPLORE_VERSION, int(cache.attrs.get("seed", -1)), cache.attrs.get("state_modality", "full"), rows]
        door_hand = cache.attrs.get("door_hand", "left")
        wrist_gaze_init = bool(cache.attrs.get("wrist_gaze_init", False))
        if door_hand != "left" or wrist_gaze_init:
            identity.extend((door_hand, wrist_gaze_init))
    return rows, hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:16]


def load_real_rows(real_root):
    """Read split metadata directly from target-domain HDF5 episodes."""
    real_root = Path(real_root)
    rows = []
    for path in sorted((real_root / "episodes").glob("ep_*.h5")):
        with h5py.File(path, "r") as file:
            split = file.attrs.get("split", "train")
            protocol = file.attrs.get("protocol", "real")
            steps = file.attrs["steps"] if "steps" in file.attrs else len(file["action"])
            rows.append(dict(path=str(path.relative_to(real_root)),
                             steps=int(steps),
                             success=bool(file.attrs.get("success", False)),
                             split=split.decode() if isinstance(split, bytes) else str(split),
                             protocol=protocol.decode() if isinstance(protocol, bytes) else str(protocol)))
            if "robot" in file.attrs:
                rows[-1]["robot"] = str(file.attrs["robot"])
            if "max_force_n" in file.attrs:
                rows[-1]["max_force_n"] = float(file.attrs["max_force_n"])
    train_rows = [row for row in rows if row["split"] == "train"]
    if train_rows and not any(row["split"] == "val" for row in rows):
        if len(train_rows) >= 5:
            for row in train_rows[4::5]:
                row["split"] = "val"
        else:
            # Keep the tiny training set intact and use it for validation as well.
            rows.extend(dict(row, split="val") for row in train_rows)
    return rows


@contextmanager
def _open_episode(root, row):
    with h5py.File(Path(row.get("root", root)) / row["path"], "r") as file:
        yield file["episodes"][row["group"]] if "group" in row else file


def _pixels(episode, frames, fixed, camera_mode="dual"):
    fixed = fixed and camera_mode == "dual"
    cached = "crop_pixels" if fixed else "wrist_pixels"
    resized = cached in episode
    dataset = episode[cached if resized else ("obs/pixels" if fixed else "obs/pixels_wrist")]
    # For two nonadjacent reference frames, HDF5 fancy indexing spends most
    # of the read building a pixel selection while holding the h5py lock.
    if isinstance(frames, np.ndarray) and frames.size in (1, 2):
        pixels = np.stack([dataset[i] for i in frames])
    else:
        pixels = dataset[frames]
    if resized:
        return pixels
    resize = resize_fixed_crop if fixed else resize_wrist
    return resize(pixels).movedim(-3, -1).mul_(255).round_().to(torch.uint8).contiguous().numpy()


def _depth(file, frames):
    dataset = file["depth_m_wrist" if "depth_m_wrist" in file else "obs/depth_m_wrist"]
    depth = np.stack([dataset[i] for i in frames]) if isinstance(frames, np.ndarray) else dataset[frames]
    return resize_depth(depth).numpy()


@dataclass
class _Episode:
    state: np.ndarray
    action: np.ndarray
    expert_mask: np.ndarray
    progress: np.ndarray
    success: bool
    crop0: np.ndarray
    crop_pixels: np.ndarray | None
    wrist_pixels: np.ndarray | None
    depth: np.ndarray | None

    @cached_property
    def valid(self):
        mask = valid_alignment_mask(self.action, self.expert_mask)
        return np.append(mask, mask[-1])


def _read_episode(root, row, preload, modality="full", camera_mode="dual"):
    if camera_mode not in CAMERA_MODES:
        raise ValueError(f"Unknown camera mode {camera_mode!r}.")
    with _open_episode(root, row) as file:
        action = file["action"][:].astype(np.float32, copy=False)
        if "state" in file:
            state = file["state"][:]
            if state.shape[-1] == STATE_DIM and modality != "full":
                state = state[..., STATE_COLUMNS[modality]]
            elif state.shape[-1] != MODALITIES[modality]:
                raise ValueError(f"{row['path']} has {state.shape[-1]} state features; "
                                 f"{modality} requires {MODALITIES[modality]}.")
        else:
            obs = file["obs"]
            pad = obs.get("fingerpad_normal_force") if modality == "full" else None
            wrench = obs.get("wrist_wrench") if modality in ("full", "no_tactile") else None
            state = build_robot_state(obs["proprio"][:], pad[:] if pad is not None else None,
                                      wrench[:] if wrench is not None else None, modality=modality).numpy()
        if "expert_mask" in file:
            expert_mask = file["expert_mask"][:]
        else:
            expert_mask = file["stage"][:] != b"early_pull" if "stage" in file else np.ones(len(action), dtype=bool)
        crop = wrist = depth = None
        if preload:
            # Bound each worker's temporary raw RGB and float resizing buffers.
            images = []
            for fixed in ((False,) if camera_mode != "dual" else (True, False)):
                image = np.empty((len(state), IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
                for start in range(0, len(image), 32):
                    frames = slice(start, start + 32)
                    image[frames] = _pixels(file, frames, fixed, camera_mode)
                images.append(image)
            crop, wrist = images[0], images[-1]
            if camera_mode == "wrist_rgbd":
                depth = np.empty((len(state), 1, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float16)
                for start in range(0, len(depth), 32):
                    frames = slice(start, start + 32)
                    depth[frames] = _depth(file, frames)
        crop0 = crop[0] if preload else _pixels(file, 0, fixed=True, camera_mode=camera_mode)
    return _Episode(state, action, expert_mask, episode_progress(action, expert_mask), bool(row["success"]),
                    crop0, crop, wrist, depth)


class Windows:
    def __init__(self, root, rows, *, preload=False, align=False, modality="full", camera_mode="dual",
                 sim2real_lag=False, mirror_augment=False, multi_lookahead_paired=False, xyz_jitter=0.,
                 cross_embodiment_prob: float = 0.5):
        if camera_mode not in CAMERA_MODES:
            raise ValueError(f"Unknown camera mode {camera_mode!r}.")
        self.cross_embodiment_prob = cross_embodiment_prob
        self.root = root
        self.rows = rows
        self.preload = preload
        self.modality = modality
        self.state_dim = MODALITIES[modality]
        self.camera_mode = camera_mode
        self.mirror_augment = bool(mirror_augment)
        self.sim2real_lag = sim2real_lag
        self.offsets = (0, 1, 3, 5) if multi_lookahead_paired else (0, 5)
        self.xyz_jitter = xyz_jitter
        if xyz_jitter:
            self.translations = torch.empty(len(rows), 3).share_memory_()
            self.reset_jitter()
        self.ends = list(accumulate(map(window_count, rows)))
        if preload or len(rows) > 32:
            workers = 8 if preload else min(16, os.cpu_count() or 4)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                self.episodes = list(pool.map(lambda row: _read_episode(root, row, preload, modality, camera_mode),
                                              rows))
        else:
            # Keep compact metadata and sensor streams resident. Read RGB on demand.
            self.episodes = [_read_episode(root, row, False, modality, camera_mode) for row in rows]
        self.buckets = [dict() for _ in range(PROGRESS_BUCKETS)]
        self.alignment_episodes = set()
        if align or sum(r["success"] and r.get("protocol") in ("expert", "real") for r in rows) >= 2:
            for i, (row, episode) in enumerate(zip(rows, self.episodes)):
                if episode.success and row.get("protocol") in ("expert", "real"):
                    self.alignment_episodes.add(i)
                    buckets = np.minimum((episode.progress * PROGRESS_BUCKETS).astype(int), PROGRESS_BUCKETS - 1)
                    buckets[~episode.valid] = -1
                    for bucket in np.unique(buckets[episode.valid]):
                        self.buckets[bucket][i] = np.flatnonzero(buckets == bucket)
        # Precompute sorted choices to exclude the query without scanning a bucket per window.
        self.buckets_by_robot = {}
        for bucket, candidates in enumerate(self.buckets):
            for i in candidates:
                robot = rows[i].get("robot", "Panda")
                if robot not in self.buckets_by_robot:
                    self.buckets_by_robot[robot] = [[] for _ in self.buckets]
                self.buckets_by_robot[robot][bucket].append(i)

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def reset_jitter(self):
        if self.xyz_jitter:
            self.translations.uniform_(-self.xyz_jitter, self.xyz_jitter)

    def _location(self, index):
        episode = bisect_right(self.ends, index)
        start = index - (self.ends[episode - 1] if episode else 0)
        return episode, start

    def _observation(self, episode_idx, frames, image_lag=0):
        episode = self.episodes[episode_idx]
        image_frames = frames
        depth = None
        if image_lag:
            image_frames = slice(max(0, frames.start - image_lag), frames.stop - image_lag)
        if episode.crop_pixels is not None:
            crop, wrist = episode.crop_pixels[image_frames], episode.wrist_pixels[image_frames]
            if episode.depth is not None:
                depth = episode.depth[image_frames].astype(np.float32)
        else:
            with _open_episode(self.root, self.rows[episode_idx]) as file:
                wrist = _pixels(file, image_frames, fixed=False, camera_mode=self.camera_mode)
                crop = wrist if self.camera_mode != "dual" else _pixels(file, image_frames, fixed=True)
                if self.camera_mode == "wrist_rgbd":
                    depth = _depth(file, image_frames)
        if image_lag and frames.start < image_lag:
            pad = ((image_lag - frames.start, 0), (0, 0), (0, 0), (0, 0))
            wrist = np.pad(wrist, pad, mode="edge")
            crop = wrist if self.camera_mode != "dual" else np.pad(crop, pad, mode="edge")
            if depth is not None:
                depth = np.pad(depth, pad, mode="edge")
        result = dict(crop_seq=crop, crop0=episode.crop0, wrist_seq=wrist,
                      state_seq=episode.state[frames], state0=episode.state[0])
        if depth is not None:
            result["depth_seq"] = depth
        if self.xyz_jitter:
            start = STATE_COLUMNS[self.modality].index(14)
            for key in ("state_seq", "state0"):
                result[key] = result[key].copy()
                result[key][..., start:start + 3] += self.translations[episode_idx].numpy()
        return result

    def _mirror_observation(self, observation):
        if "depth_seq" in observation:
            observation["depth_seq"] = observation["depth_seq"][..., ::-1].copy()
        for key in ("crop_seq", "crop0", "wrist_seq"):
            observation[key] = np.ascontiguousarray(observation[key][..., ::-1, :])
        for key in ("state_seq", "state0"):
            observation[key] = mirror_robot_state(observation[key], self.modality)
        return observation

    def __getitem__(self, index):
        i, t = self._location(index)
        episode = self.episodes[i]
        actions = slice(t, t + WINDOW - 1)
        lag = 0
        if self.sim2real_lag:
            lag = 1 if torch.rand(()).item() < 0.25 else 0
        observation = self._observation(i, slice(t, t + WINDOW), image_lag=lag)
        action = episode.action[actions]
        mirrored = self.mirror_augment and torch.rand(()).item() < 0.5
        if mirrored:
            observation = self._mirror_observation(observation)
            action = mirror_door_action(action)
        return dict(**observation, index=index, action=action, expert_mask=episode.expert_mask[actions],
                    success=episode.success, mirrored=mirrored)

    @cached_property
    def _reference_pool(self):
        return ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4))

    def _reference(self, spec):
        _, _, reference_idx, frames, inverse, is_mirrored = spec
        reference = self._observation(reference_idx, frames)
        for key in reference:
            if key.endswith("_seq"):
                reference[key] = reference[key][inverse]
        return self._mirror_observation(reference) if is_mirrored else reference

    def aligned_batch(self, indices, rng, mirrored=None, cross_embodiment_prob=None):
        if cross_embodiment_prob is None:
            cross_embodiment_prob = self.cross_embodiment_prob
        if not self.buckets_by_robot:
            return None
        # Draw every match in query order before dispatching any reads.
        specs = []
        for query, index in enumerate(indices.tolist()):
            episode_idx, t = self._location(index)
            episode = self.episodes[episode_idx]
            if not episode.success or not bool(episode.expert_mask[t + CURRENT]):
                continue
            times = t + CURRENT + np.asarray(self.offsets)
            if not episode.valid[times].all():
                continue
            progress = episode.progress[times]
            bucket = min(int(progress[0] * PROGRESS_BUCKETS), PROGRESS_BUCKETS - 1)
            query_robot = self.rows[episode_idx].get("robot", "Panda")
            robot = query_robot
            if len(self.buckets_by_robot) > 1 and rng.random() < cross_embodiment_prob:
                others = [name for name in self.buckets_by_robot if name != robot]
                robot = others[rng.integers(len(others))]
            if robot not in self.buckets_by_robot:
                continue
            for nearby in NEARBY_BUCKETS[bucket]:
                episode_choices = self.buckets_by_robot[robot][nearby]
                includes_query = robot == query_robot and episode_idx in self.buckets[nearby]
                if len(episode_choices) > includes_query:
                    break
            else:
                continue
            choice = rng.integers(len(episode_choices) - includes_query)
            if includes_query and choice >= bisect_left(episode_choices, episode_idx):
                choice += 1
            reference_idx = episode_choices[choice]
            ref = self.episodes[reference_idx]
            ref_progress = ref.progress
            bucket_frames = self.buckets[nearby][reference_idx]
            first = bucket_frames[np.abs(ref_progress[bucket_frames] - progress[0]).argmin()]
            valid = np.flatnonzero(ref.valid)
            targets = [first] + [max(first, valid[np.abs(ref_progress[valid] - goal).argmin()])
                                 for goal in progress[1:]]
            frames, inverse = np.unique(targets, return_inverse=True)
            weight = 0.25 + 0.75 * (np.minimum(progress / 0.25, 1.0) ** 2)
            specs.append((query, weight, reference_idx, frames, inverse,
                          mirrored is not None and bool(mirrored[query])))
        if not specs:
            return None
        fetch = map if self.preload else self._reference_pool.map
        references = list(fetch(self._reference, specs))
        queries, weights = zip(*(spec[:2] for spec in specs))
        return torch.tensor(queries), torch.from_numpy(np.stack(weights)), default_collate(references)


class _WindowSampler(Sampler[int]):
    """Sample global Windows indices so alignment can still look up each query."""

    def __init__(self, windows, seed, explore_ratio=None, epoch_windows=None, balance_yaw=False, balance_robot=False):
        self.seed = seed
        self.epoch = 0
        self.size = len(windows)
        self.total = epoch_windows if epoch_windows is not None else self.size
        self.explore_count = None
        self.yaw = None
        self.robot = None
        if balance_robot:
            labels = [row.get("robot", "Panda") for row in windows.rows]
            self.robot = np.repeat(np.unique(labels, return_inverse=True)[1], np.diff(windows.ends, prepend=0))
        if balance_yaw or balance_robot:
            buckets = [round(float(row.get("yaw_deg", 0)) / 10) for row in windows.rows]
            self.yaw = np.repeat(buckets, np.diff(windows.ends, prepend=0))
        if explore_ratio is None:
            if self.yaw is None:
                self.total = min(self.total, self.size)
            return

        counts = np.diff(windows.ends, prepend=0)
        explore = np.repeat([row["protocol"] == "explore" for row in windows.rows], counts)
        self.explore_indices = np.flatnonzero(explore)
        self.main_indices = np.flatnonzero(~explore)
        if not len(self.explore_indices) or not len(self.main_indices):
            raise ValueError("--explore-ratio requires both exploration and main training windows.")
        self.explore_count = round(self.total * explore_ratio)

    def __len__(self):
        return self.total

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)

        def stratified(pool, labels, count, sample):
            groups = rng.permutation(np.unique(labels[pool]))
            size, remainder = divmod(count, len(groups))
            return np.concatenate([sample(pool[labels[pool] == key], size + (i < remainder))
                                   for i, key in enumerate(groups)])

        def draw(pool, count):
            if self.robot is not None:
                # Equal quotas implement inverse frequency per robot and yaw, even
                # when filtering removed a whole yaw from one robot's pool.
                indices = stratified(pool, self.robot, count,
                                     lambda group, n: stratified(group, self.yaw, n, rng.choice))
                rng.shuffle(indices)
                return indices
            if self.yaw is not None:
                _, inverse, freq = np.unique(self.yaw[pool], return_inverse=True, return_counts=True)
                weights = 1.0 / freq[inverse]
                return rng.choice(pool, size=count, p=weights / weights.sum())
            if count <= len(pool):
                return rng.choice(pool, size=count, replace=False)
            repeats, remainder = divmod(count, len(pool))
            return np.concatenate((np.tile(pool, repeats), rng.choice(pool, size=remainder, replace=False)))

        if self.explore_count is None:
            return map(int, draw(np.arange(self.size), self.total))
        indices = np.concatenate((draw(self.explore_indices, self.explore_count),
                                  draw(self.main_indices, self.total - self.explore_count)))
        rng.shuffle(indices)
        return map(int, indices)


class MixedWindows:
    """Use the simulated epoch size and draw a reproducible mix of both domains."""

    def __init__(self, sim_trainset, real_trainset, real_ratio=0.3, seed=1000):
        if not 0 <= real_ratio <= 1:
            raise ValueError("real_ratio must be between 0 and 1.")
        if not len(sim_trainset) or not len(real_trainset):
            raise ValueError("Mixed training requires complete windows in both domains.")
        if sim_trainset.state_dim != real_trainset.state_dim:
            raise ValueError("Mixed training requires the same state dimension in both domains.")
        if sim_trainset.camera_mode != real_trainset.camera_mode:
            raise ValueError("Mixed training requires the same camera mode in both domains.")
        self.sim, self.real = sim_trainset, real_trainset
        self.preload = self.sim.preload and self.real.preload
        self.rows = self.sim.rows + self.real.rows
        self.state_dim = self.sim.state_dim
        self.camera_mode = self.sim.camera_mode
        self.seed = seed
        epoch_size = len(self.real) if real_ratio == 1 else len(self.sim)
        self.real_count = round(epoch_size * real_ratio)
        self.sim_count = epoch_size - self.real_count
        self._indices = torch.empty(epoch_size, dtype=torch.int64)
        self.set_epoch(0)

    @property
    def index_map(self):
        return self._indices.numpy()

    def set_epoch(self, epoch):
        rng = np.random.default_rng(self.seed + epoch)
        sim = rng.choice(len(self.sim), size=self.sim_count, replace=False)
        repeats, remainder = divmod(self.real_count, len(self.real))
        real = np.concatenate((np.tile(np.arange(len(self.real)), repeats),
                               rng.choice(len(self.real), size=remainder, replace=False)))
        windows = np.concatenate((sim, real + len(self.sim)))
        # Update in place so persistent DataLoader workers see the new epoch.
        self.index_map[:] = rng.permutation(windows)

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, index):
        source = int(self.index_map[index])
        offset = len(self.sim)
        item = self.sim[source] if source < offset else self.real[source - offset]
        return dict(item, index=index)

    def aligned_batch(self, indices, rng, mirrored=None):
        source = torch.from_numpy(self.index_map[indices.tolist()])
        offset = len(self.sim)
        paired = []
        if mirrored is not None:
            mirrored = torch.as_tensor(mirrored)
        for data, positions, base in ((self.sim, torch.where(source < offset)[0], 0),
                                      (self.real, torch.where(source >= offset)[0], offset)):
            if not positions.numel():
                continue
            reference = data.aligned_batch(source[positions] - base, rng,
                                           mirrored=mirrored[positions] if mirrored is not None else None)
            if reference is not None:
                query, weight, batch = reference
                paired.append((positions[query], weight, batch))
        if not paired:
            return None
        if len(paired) == 1:
            return paired[0]
        queries, weights, batches = zip(*paired)
        queries = torch.cat(queries)
        order = queries.argsort()
        return queries[order], torch.cat(weights)[order], {
            key: torch.cat([batch[key] for batch in batches])[order] for key in batches[0]
        }


def _moments(data, name, dim):
    first, second, count = np.zeros(dim), np.zeros(dim), 0
    for episode in data.episodes:
        values = getattr(episode, name).astype(np.float64)
        first += values.sum(0)
        second += (values * values).sum(0)
        count += len(values)
    return first / count, second / count


def train_stats(data):
    domains = ((data, 1.0),)
    if isinstance(data, MixedWindows):
        domains = ((data.sim, data.sim_count / len(data)), (data.real, data.real_count / len(data)))
    stats = {}
    for name, dim in (("action", 7), ("state", data.state_dim)):
        mean, second = np.zeros(dim), np.zeros(dim)
        for domain, weight in domains:
            if weight:
                domain_mean, domain_second = _moments(domain, name, dim)
                if getattr(domain, "mirror_augment", False):
                    if name == "state":
                        domain_mean = 0.5 * (domain_mean + mirror_robot_state(domain_mean, domain.modality))
                        domain_second = 0.5 * (domain_second + np.abs(
                            mirror_robot_state(domain_second, domain.modality)))
                    else:
                        domain_mean = 0.5 * (domain_mean + mirror_door_action(domain_mean))
                mean += weight * domain_mean
                second += weight * domain_second
        std = np.sqrt(np.maximum(second - mean**2, 0)).clip(1e-3)
        stats[name + "_mean"] = mean.astype(np.float32).tolist()
        stats[name + "_std"] = std.astype(np.float32).tolist()
    return stats


def build_model(config=None):
    if config is None or config.get("version", 2) != 2:
        config = config or {}
        return DoorJEPA(state_dim=config.get("state_dim", STATE_DIM), camera_mode=config.get("camera_mode", "dual"))

    from transformers import ViTConfig, ViTModel
    from lewm.jepa import JEPA

    dim = 192
    encoder = ViTModel(ViTConfig(image_size=IMAGE_SIZE, patch_size=14, hidden_size=dim,
                                 num_hidden_layers=12, num_attention_heads=3, intermediate_size=768),
                       add_pooling_layer=False)
    predictor = ARPredictor(num_frames=HISTORY, depth=6, heads=16, mlp_dim=2048,
                            input_dim=dim, hidden_dim=dim, dim_head=64, dropout=0.1)
    return JEPA(encoder, predictor, Embedder(input_dim=7, emb_dim=dim),
                MLP(dim, 2048, dim, nn.BatchNorm1d), MLP(dim, 2048, dim, nn.BatchNorm1d))


def _model_inputs(batch, stats, training, sim2real=False, camera_mode="dual"):
    device = stats["state_mean"].device
    names = ("crop_seq", "crop0") if camera_mode != "dual" else ("crop_seq", "crop0", "wrist_seq")
    rgb = [batch[name].to(device=device, dtype=torch.float32, non_blocking=True).movedim(-1, -3).div_(255)
           for name in names]
    if camera_mode != "dual":
        rgb.append(rgb[0])
    depth_seq = batch["depth_seq"].to(device, non_blocking=True) if camera_mode == "wrist_rgbd" else None
    if training:
        augmented = augment_rgb_triplet(*rgb, sim2real=sim2real, wrist_only=camera_mode != "dual",
                                        depth_seq=depth_seq)
        rgb = augmented[:3]
        if depth_seq is not None:
            depth_seq = augmented[3]
    else:
        rgb = tuple(map(normalize_rgb, rgb))
    states = [(batch[name].to(device=device, non_blocking=True) - stats["state_mean"]) / stats["state_std"]
              for name in ("state_seq", "state0")]
    if training and sim2real:
        states[0] = states[0] + torch.randn_like(states[0]) * 0.015
    if depth_seq is not None:
        return (*rgb, *states, depth_seq)
    return (*rgb, *states)


def objective(model, reg, batch, stats, reference=None, *, sim2real=False, camera_mode="dual",
              paired_actor_weight=0.25, same_actor_weight=0.50, align_weight=0.5):
    device = stats["action_mean"].device
    inputs = _model_inputs(batch, stats, model.training, sim2real=sim2real, camera_mode=camera_mode)
    actions = batch["action"].to(device, non_blocking=True)
    z = model(*inputs).float()
    z_task, z_kin = z.split((TASK_DIM, KIN_DIM), dim=-1)
    z_curr = z[:, :HISTORY]
    history_actions = actions
    if model.training:
        # Simulate a stationary MPC reset for the predictor rollout.
        stationary = torch.rand(len(actions), device=device) < 0.5
        z_curr = torch.where(stationary[:, None, None], z[:, CURRENT:HISTORY].expand(-1, HISTORY, -1), z_curr)
        history_actions = actions.clone()
        history_actions[:, :CURRENT] = history_actions[:, :CURRENT].masked_fill(stationary[:, None, None], 0)
    norm_actions = (history_actions - stats["action_mean"]) / stats["action_std"]
    act_emb = model.action_encoder(norm_actions)

    predicted = []
    delta_errors = []
    for k in range(ROLLOUT):
        pred = model.predict(z_curr, act_emb[:, k:k + HISTORY])[:, -1:]
        true_delta = z[:, HISTORY + k] - z[:, HISTORY + k - 1]
        delta_errors.append(F.mse_loss(pred[:, 0] - z_curr[:, -1], true_delta))
        predicted.append(pred)
        z_curr = torch.cat((z_curr[:, 1:], pred), dim=1)
    predicted = torch.cat(predicted, dim=1)
    full_mse = F.mse_loss(predicted, z[:, HISTORY:])
    task_mse = F.mse_loss(predicted[..., :TASK_DIM], z_task[:, HISTORY:])
    loss_pred = full_mse + 2.0 * torch.stack(delta_errors).mean()

    with torch.autocast(device.type, enabled=False):
        delta = z_task[:, HISTORY:] - z_task[:, :-HISTORY]
        delta = delta / delta.std(dim=(0, 1), keepdim=True).clamp_min(1e-3)
        loss_sig = 0.09 * (reg(z_task.transpose(0, 1)) + 0.5 * reg(z_kin.transpose(0, 1)))
        loss_sig = loss_sig + 0.03 * reg(delta.transpose(0, 1))

    z_start, z_next = z[:, :-1], z[:, 1:]
    u_idm = model.idm_head(torch.cat((z_start, z_next, z_next - z_start), dim=-1)).float()
    u_target = actions.clamp(-0.95, 0.95).atanh()
    idm_mse = F.mse_loss(u_idm.tanh(), actions)
    loss_idm = F.smooth_l1_loss(u_idm, u_target) + idm_mse

    eligible = torch.where(batch["success"] & batch["expert_mask"][:, CURRENT])[0].to(device, non_blocking=True)
    loss_actor = actor_mse = z.new_zeros(())
    if eligible.numel():
        current = z[eligible, CURRENT][:, None].expand(-1, 3, -1)
        goals = z_task[eligible][:, (CURRENT + 1, CURRENT + 3, CURRENT + 5)].detach()
        u_act = model.propose_pre_tanh(current, goals).float()
        target = u_target[eligible, CURRENT][:, None].expand_as(u_act)
        action = actions[eligible, CURRENT][:, None].expand_as(u_act)
        actor_mse = F.mse_loss(u_act.tanh(), action)
        loss_actor = F.smooth_l1_loss(u_act, target) + actor_mse + 1e-4 * u_act.square().mean()

    loss_align = loss_actor_paired = paired_actor_mse = z.new_zeros(())
    paired_windows = 0
    if reference is not None:
        query, weight, ref_batch = reference
        query = query.to(device, non_blocking=True)
        inputs = _model_inputs(ref_batch, stats, model.training, sim2real=sim2real, camera_mode=camera_mode)
        z_paired = model(*inputs)[..., :TASK_DIM].float()
        z_query = z_task[query][:, (CURRENT, WINDOW - 1)]
        weight = weight.to(device, non_blocking=True)
        error = (z_query - z_paired[:, (0, -1)]).square().mean(dim=-1)
        loss_align = (error * weight[:, (0, -1)]).mean(dim=0).sum()

        paired_rows = torch.where(torch.isin(query, eligible))[0]
        if paired_rows.numel():
            paired_query = query[paired_rows]
            paired_windows = len(paired_query)
            current, goals = z[paired_query, CURRENT], z_paired[paired_rows, 1:].detach()
            target, action = u_target[paired_query, CURRENT], actions[paired_query, CURRENT]
            if goals.shape[1] == 1:
                goals = goals[:, 0]
            else:
                current = current[:, None].expand(-1, goals.shape[1], -1)
                target = target[:, None].expand(-1, goals.shape[1], -1)
                action = action[:, None].expand_as(target)
            u_paired = model.propose_pre_tanh(current, goals).float()
            paired_actor_mse = F.mse_loss(u_paired.tanh(), action)
            loss_actor_paired = F.smooth_l1_loss(u_paired, target) + paired_actor_mse

    loss = (loss_pred + loss_sig + align_weight * loss_align + 0.25 * loss_idm
            + same_actor_weight * loss_actor + paired_actor_weight * loss_actor_paired)
    return dict(loss=loss, prediction_mse=task_mse, full_rollout_mse=full_mse,
                actor_mse=actor_mse, idm_mse=idm_mse, sigreg_loss=loss_sig,
                loss_actor=loss_actor, loss_actor_paired=loss_actor_paired,
                paired_actor_mse=paired_actor_mse, align_loss=loss_align, paired_windows=paired_windows,
                actor_windows=eligible.numel())


def _autocast(device):
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def _loader(data, batch, device, num_workers=None, max_windows=None, *, sampler=None):
    if max_windows is not None and max_windows < len(data):
        indices = np.random.default_rng(37).choice(len(data), size=max_windows, replace=False)
        dataset = Subset(data, indices.tolist())
    else:
        dataset = data
    if num_workers is None:
        num_workers = (min(8, max(2, (os.cpu_count() or 4) // 2))
                       if not getattr(data, "preload", False) and len(dataset) >= 1000 else 0)
    if num_workers and isinstance(data, MixedWindows):
        data._indices.share_memory_()
    return DataLoader(dataset, batch_size=batch, shuffle=sampler is None, sampler=sampler, generator=torch.Generator(),
                      num_workers=num_workers, pin_memory=device == "cuda", persistent_workers=num_workers > 0,
                      prefetch_factor=2 if num_workers else None)


def _aligned_batches(loader, rng, pool):
    pending = None
    for inputs in loader:
        if pool is None:
            yield inputs, loader.dataset.aligned_batch(inputs["index"], rng, mirrored=inputs.get("mirrored"))
            continue
        # A single worker owns the RNG. Queue one batch ahead of the GPU.
        future = pool.submit(loader.dataset.aligned_batch, inputs["index"], rng, mirrored=inputs.get("mirrored"))
        if pending is not None:
            previous, result = pending
            yield previous, result.result()
        pending = inputs, future
    if pending is not None:
        inputs, result = pending
        yield inputs, result.result()


@torch.no_grad()
def evaluate(model, reg, data, batch, stats, max_eval_windows=None, num_workers=None, align_weight=0.5):
    model.eval()
    device = stats["action_mean"].device
    total = dict.fromkeys(("loss", "prediction_mse", "full_rollout_mse",
                           "actor_mse", "idm_mse", "sigreg_loss"), 0.0)
    actor_windows = paired_windows = 0
    paired = len(getattr(data, "alignment_episodes", ())) >= 2
    rng = np.random.default_rng(37)
    paired_total = dict(paired_actor_mse=0., align_loss=0.)
    loader = _loader(data, batch, device.type, num_workers, max_eval_windows)
    loader.generator.manual_seed(37)
    windows = len(loader.dataset)
    # Reuse the same projections and shuffled batches across validation epochs.
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(37)
        for inputs in loader:
            reference = data.aligned_batch(inputs["index"], rng) if paired else None
            with _autocast(device):
                metrics = objective(model, reg, inputs, stats, reference=reference,
                                    camera_mode=getattr(data, "camera_mode", "dual"), align_weight=align_weight)
            if reference is not None:
                paired_windows += metrics["paired_windows"]
                for key in paired_total:
                    paired_total[key] += metrics[key].double() * metrics["paired_windows"]
            count = metrics["actor_windows"]
            actor_windows += count
            for key in total:
                total[key] += metrics[key].double() * (count if key == "actor_mse" else len(inputs["action"]))
    result = {key: value.item() / (max(actor_windows, 1) if key == "actor_mse" else windows)
              for key, value in total.items()}
    if paired_windows:
        result.update({key: value.item() / paired_windows for key, value in paired_total.items()})
    if not all(map(math.isfinite, result.values())):
        raise ValueError("验证损失非有限，请检查轨迹与归一化。")
    result["windows"] = windows
    result["control_metric"] = 0.5 * result["prediction_mse"] + 3.0 * result["actor_mse"] + 0.5 * result["idm_mse"]
    if paired_windows:
        result["control_metric"] += 3.0 * result["paired_actor_mse"] + 0.05 * result["align_loss"]
    return result


def git(*args, input_text=None, check=True):
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    env.setdefault("GIT_SSH_COMMAND", "ssh -o BatchMode=yes -o ConnectTimeout=15")
    return subprocess.run(["git", *args], cwd=PROJECT, env=env, text=True, input=input_text,
                          stdout=subprocess.PIPE, check=check)


def sync_weights(args, run, run_id, epoch):
    if args.no_sync:
        return
    # An independent branch with an explicit three-file tree. Never use the working index.
    ref = f"refs/heads/models/door-v1/{run_id}"
    require_space(args, GB)
    entries = []
    for name in ("best.pt", "latest.pt", "metrics.json"):
        oid = git("hash-object", "-w", "--", str(run / name)).stdout.strip()
        entries.append(f"100644 blob {oid}\t{name}\n")
    tree = git("mktree", input_text="".join(entries)).stdout.strip()
    previous = git("rev-parse", "--verify", "--quiet", ref, check=False).stdout.strip()
    if previous and git("rev-parse", previous + "^{tree}").stdout.strip() == tree:
        commit = previous
    else:
        parents = ["-p", previous] if previous else []
        commit = git("commit-tree", tree, *parents, "-m", f"Door LeWM epoch {epoch}").stdout.strip()
        git("update-ref", ref, commit, previous)
    # Push this exact snapshot, never any unrelated commit or local branch. No force.
    git("-c", "pack.threads=1", "-c", "pack.window=0", "push", "origin", f"{commit}:{ref}")
    print(f"模型已同步 origin/models/door-v1/{run_id} @ {commit[:12]}")


def save_torch(obj, path):
    tmp = path.with_suffix(".pt.partial")
    with tmp.open("wb") as stream:
        torch.save(obj, stream)
    tmp.replace(path)


def save_metrics(report, path):
    tmp = path.with_suffix(".json.partial")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def publish(args, run, state, test=None):
    require_space(args, GB)
    history = state["history"]
    epoch, best_epoch = len(history), state["best_epoch"]
    latest, best = run / "latest.pt", run / "best.pt"

    report_path = run / "metrics.json"
    if report_path.exists() and latest.is_file() and best.is_file():
        report = json.loads(report_path.read_text())
        if report["run_id"] == state["run_id"] and report["epoch"] == epoch:
            sync_weights(args, run, state["run_id"], epoch)
            return

    def weights(model, number):
        return dict(model=model, config=state["config"], epoch=number,
                    validation=history[number-1]["validation"])

    save_torch(weights(state["model"], epoch), latest)
    if epoch == best_epoch:
        temp = best.with_suffix(".pt.partial")
        shutil.copyfile(latest, temp)
        temp.replace(best)
    else:
        save_torch(weights(state["best_model"], best_epoch), best)
    report = dict(run_id=state["run_id"], config=state["config"], epoch=epoch, best_epoch=best_epoch,
                  history=history, test=test)
    save_metrics(report, run / "metrics.json")
    sync_weights(args, run, state["run_id"], epoch)


def saved_test(run, state):
    path = run / "metrics.json"
    if path.exists():
        report = json.loads(path.read_text())
        if report["run_id"] == state["run_id"] and report["epoch"] == len(state["history"]):
            return report.get("test")
    return None


def dataset_id(rows):
    # Episode indices and seeds can be identical across embodiments.
    roots = list(dict.fromkeys(str(r.get("root", "")) for r in rows))
    robots = list(dict.fromkeys(r.get("robot", "Panda") for r in rows))
    identity = [(int(r["index"]), int(r["seed"]), str(r["split"]), str(r["protocol"]),
                 int(r["steps"]), bool(r["success"]), r.get("robot", "Panda"), str(r.get("root", "")),
                 r.get("version"), r.get("max_force_n"), str(r.get("quality_passed"))) for r in rows]
    version = VERSION
    if "scene" in rows[0]:
        version = rows[0].get("version", SCENE_VERSION)
        identity = [(*item, row["scene"]) for item, row in zip(identity, rows)]
    return hashlib.sha256(json.dumps([version, robots, roots, identity]).encode()).hexdigest()[:16]


def load_resume(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def _load_pretrained(model, path, modality):
    checkpoint = load_resume(path)
    config = checkpoint["config"]
    if config.get("version") != 3:
        raise ValueError(f"{path} must contain a v3 DoorJEPA checkpoint.")
    source_modality = config.get("modality", "full")
    source_columns = STATE_COLUMNS.get(source_modality)
    if source_columns is None or config.get("state_dim", STATE_DIM) != len(source_columns):
        raise ValueError(f"{path} has an incompatible modality or state dimension.")

    weights = checkpoint["model"]
    key = "state_tower.0.weight"
    source = weights[key]
    target = model.state_tower[0].weight.detach()
    if source.shape != (target.shape[0], len(source_columns) * 3):
        raise ValueError(f"{path} has an incompatible {key} shape {tuple(source.shape)}.")
    target_columns = STATE_COLUMNS[modality]
    if source_columns != target_columns:
        # The state tower receives current state, initial state, and their difference.
        shared = [column for column in target_columns if column in source_columns]
        source_idx = [source_columns.index(column) for column in shared]
        target_idx = [target_columns.index(column) for column in shared]
        adapted = target.reshape(target.shape[0], 3, -1).clone()
        adapted[:, :, target_idx] = source.reshape(source.shape[0], 3, -1)[:, :, source_idx]
        weights[key] = adapted.reshape_as(target)
        print(f"预训练状态塔 {source_modality} → {modality}，复用 {len(shared)} 个状态特征。")
    model.load_state_dict(weights)
    stats_keys = ("action_mean", "action_std", "state_mean", "state_std")
    if source_columns == target_columns:
        return {key: config[key] for key in stats_keys}
    return None


def _make_scheduler(optimizer, steps_per_epoch, epochs, last_epoch=-1):
    def lr_multiplier(step):
        if step < steps_per_epoch:
            return (step + 1) / steps_per_epoch
        decay_steps = max(1, (epochs - 1) * steps_per_epoch)
        progress = min(1.0, (step - steps_per_epoch + 1) / decay_steps)
        floor = 1e-5 / 3e-4
        return floor + (1.0 - floor) * (1.0 + math.cos(math.pi * progress)) / 2

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier, last_epoch=last_epoch)


def _model_state_dict(model):
    return getattr(model, "_orig_mod", model).state_dict()


def fit(args, datasets, device, batch, run, signature, exploration, *, test_rows=()):
    trainset, valset = datasets["train"], datasets["val"]
    sampler = None
    explore_ratio = epoch_windows = None
    if isinstance(trainset, Windows):
        explore_ratio = getattr(args, "explore_ratio", None)
        epoch_windows = getattr(args, "epoch_windows", None)
        if explore_ratio is not None or epoch_windows is not None or args.balance_yaw or args.balance_robot:
            sampler = _WindowSampler(trainset, args.seed, explore_ratio, epoch_windows,
                                     args.balance_yaw, args.balance_robot)
    epoch_len = len(sampler) if sampler is not None else len(trainset)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    settings = dict(
        modality=args.modality, state_dim=MODALITIES[args.modality], sim2real=args.sim2real,
        **args.env_options, align_weight=args.align_weight,
        paired_actor_weight=args.paired_actor_weight, same_actor_weight=args.same_actor_weight,
        robots=args.robots, data_roots=[str(root) for root in args.data_roots],
        balance_robot=args.balance_robot, cross_embodiment_prob=args.cross_embodiment_prob,
        max_force_filter=args.max_force_filter,
        balance_yaw=args.balance_yaw, xyz_jitter=args.xyz_jitter, multi_lookahead_paired=args.multi_lookahead_paired,
        camera_mode=args.camera_mode, mirror_augment=args.mirror_augment,
        success_only=bool(getattr(args, "success_only", False)),
        explore_ratio=explore_ratio, epoch_windows=epoch_windows,
        lr=args.lr, pretrained=str(args.pretrained.resolve()) if args.pretrained else None,
        real_data=str(args.real_data.resolve()) if args.real_data else None,
        real_ratio=args.real_ratio if args.real_data else None,
        validation_domain="real" if args.real_data else "sim",
    )
    if isinstance(trainset, MixedWindows):
        rows = [*trainset.real.rows, *valset.rows]
        settings["real_dataset"] = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()[:16]
    model = build_model(dict(version=3, **settings))
    resume = run / "resume.pt"
    pretrained_stats = None
    if args.pretrained and not resume.exists():
        pretrained_stats = _load_pretrained(model, args.pretrained, args.modality)
    model = model.to(device)
    reg = SIGReg().to(device)
    adam_options = {}
    if device == "cuda" and "fused" in inspect.signature(torch.optim.AdamW).parameters:
        adam_options["fused"] = True
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4, **adam_options)
    steps_per_epoch = math.ceil(epoch_len / batch)
    schedule = dict(steps_per_epoch=steps_per_epoch, epochs=args.epochs)
    scheduler = _make_scheduler(opt, **schedule)
    if resume.exists():
        state = load_resume(resume)
        saved_config = state["config"]
        if saved_config["exploration"] != exploration:
            raise ValueError("The exploration cache differs from the one recorded in this checkpoint.")
        legacy = dict(modality="full", state_dim=STATE_DIM, sim2real=False, lr=3e-4, validation_domain="sim",
                      camera_mode="dual", mirror_augment=False, success_only=False, **args.env_options,
                      align_weight=0.5, paired_actor_weight=0.25, same_actor_weight=0.5, multi_lookahead_paired=False,
                      balance_yaw=False, xyz_jitter=0.)
        changed = [key for key, value in settings.items() if saved_config.get(key, legacy.get(key)) != value]
        if saved_config["dataset"] != signature or changed:
            fields = ", ".join(changed or ["dataset"])
            raise ValueError(f"Resume settings differ ({fields}); use --finetune-out for a new run.")
        start = len(state["history"])
        if start > args.epochs:
            raise ValueError(f"已完成 {start} 轮，请将 --epochs 设为至少 {start}。")
        test = saved_test(run, state)
        # Retry publication if resume.pt was committed before weights or metrics.
        publish(args, run, state, test)
        if start == args.epochs and (test is not None or not test_rows):
            message = f"已完成 {start} 轮。"
            if test is not None:
                message += f"测试集 prediction MSE {test['prediction_mse']:.5f}。"
            print(message)
            return
        model.load_state_dict(state.pop("model"))
        optimizer_state = state.pop("optimizer")
        for group in optimizer_state["param_groups"]:
            group["fused"] = opt.defaults.get("fused")
        opt.load_state_dict(optimizer_state)
        del optimizer_state
        if state["schedule"] == schedule:
            scheduler.load_state_dict(state["scheduler"])
        else:
            # An OOM retry can change the batch size. Rebase the schedule at the
            # last completed epoch on the new number of steps per epoch.
            scheduler = _make_scheduler(opt, **schedule, last_epoch=start * steps_per_epoch - 1)
        print(f"从第 {start} 个完整 epoch 恢复 | {resume}")
    else:
        start = 0
        normalization = train_stats(trainset) if args.mirror_augment or pretrained_stats is None else pretrained_stats
        camera = ("obs/pixels_wrist+proprio" if args.camera_mode != "dual"
                  else "obs/pixels+obs/pixels_wrist+proprio_tactile")
        if args.camera_mode == "wrist_rgbd":
            camera = "obs/pixels_wrist+obs/depth_m_wrist+proprio"
        config = dict(
            version=3, dataset=signature, exploration=exploration, history=HISTORY,
            rollout=ROLLOUT, image_size=IMAGE_SIZE, task_dim=TASK_DIM, kin_dim=KIN_DIM,
            total_dim=TOTAL_DIM, action_dim=7,
            camera=camera,
            pixel_mean=PIXEL_MEAN, pixel_std=PIXEL_STD, seed=args.seed,
            episodes={key: len(data.rows) for key, data in datasets.items()},
            windows={key: len(data) for key, data in datasets.items()},
            **settings, **normalization,
        )
        if any("scene" in row for row in trainset.rows):
            config["scenes"] = {key: sorted({row["scene"] for row in data.rows if "scene" in row})
                                for key, data in datasets.items()}
        if test_rows:
            config["episodes"]["test"] = len(test_rows)
            config["windows"]["test"] = sum(map(window_count, test_rows))
            if "scenes" in config:
                config["scenes"]["test"] = sorted({row["scene"] for row in test_rows if "scene" in row})
        state = dict(run_id=f"{signature}-v3-s{args.seed}-{uuid.uuid4().hex[:8]}",
                     config=config, history=[], best_epoch=0)
    stats = {key: torch.tensor(state["config"][key], device=device) for key in
             ("action_mean", "action_std", "state_mean", "state_std")}
    if device == "cuda" and args.compile:
        model = torch.compile(model)
    loader = _loader(trainset, batch, device, args.num_workers, sampler=sampler)
    eval_options = dict(max_eval_windows=args.max_eval_windows, num_workers=args.num_workers,
                        align_weight=args.align_weight)
    for epoch in range(start + 1, args.epochs + 1):
        require_space(args, 2 * GB)
        model.train()
        torch.manual_seed(args.seed + epoch)
        rng = np.random.default_rng(args.seed + epoch)
        if isinstance(trainset, MixedWindows):
            trainset.set_epoch(epoch)
            trainset.sim.reset_jitter()
            trainset.real.reset_jitter()
        else:
            trainset.reset_jitter()
        if sampler is not None:
            sampler.epoch = epoch
        loader.generator.manual_seed(args.seed + epoch)
        if loader.persistent_workers and epoch > start + 1:
            # Match the worker base-seed draw made when a fresh iterator starts.
            torch.empty((), dtype=torch.int64).random_(generator=loader.generator)
        total, seen = 0., 0
        with ThreadPoolExecutor(max_workers=1) if device == "cuda" else nullcontext() as pool:
            for step, (inputs, paired) in enumerate(_aligned_batches(loader, rng, pool), start=1):
                if available_ram() < GIB:
                    raise ValueError("可用内存低于 1 GiB，已暂停训练。")
                opt.zero_grad(set_to_none=True)
                with _autocast(stats["state_mean"].device):
                    loss = objective(model, reg, inputs, stats, paired, sim2real=args.sim2real,
                                     camera_mode=trainset.camera_mode, same_actor_weight=args.same_actor_weight,
                                     paired_actor_weight=args.paired_actor_weight, align_weight=args.align_weight)["loss"]
                if not torch.isfinite(loss):
                    raise ValueError("训练损失非有限。")
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                scheduler.step()
                count = len(inputs["action"])
                total += count * loss.item()
                seen += count
                if step % 100 == 0:
                    print(f"epoch {epoch}/{args.epochs} | {seen}/{epoch_len} 训练窗口")
        if seen != epoch_len:
            raise RuntimeError("训练窗口数量不匹配。")

        val = evaluate(model, reg, valset, batch, stats, **eval_options)
        prev_best = state["best_epoch"]
        if not prev_best or val["control_metric"] < state["history"][prev_best - 1]["validation"]["control_metric"]:
            state["best_epoch"] = epoch
            state["best_model"] = {k: v.detach().to("cpu", copy=True) for k, v in _model_state_dict(model).items()}
        usage = dict(process_peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2)
        if device == "cuda":
            usage["pytorch_peak_reserved_gib"] = torch.cuda.max_memory_reserved() / GIB
        state["history"].append(dict(epoch=epoch, train_loss=total/seen, windows=seen,
                                     validation=val, device=device, batch=batch, resources=usage))
        state.update(model={k: v.detach().cpu() for k, v in _model_state_dict(model).items()},
                     optimizer=opt.state_dict(), scheduler=scheduler.state_dict(), schedule=schedule)
        require_space(args, 2 * GB)
        save_torch(state, resume)
        val_label = "real_val" if args.real_data else "val"
        print(f"epoch {epoch}/{args.epochs} | 全部 {seen} 个训练窗口 | "
              f"{val_label} {val['loss']:.4f} | control {val['control_metric']:.4f}")
        publish(args, run, state)

    if not test_rows:
        print(f"最优 epoch {state['best_epoch']} | {run}")
        return
    getattr(model, "_orig_mod", model).load_state_dict(state["best_model"])
    return model, reg, stats


def _evaluate_test(args, run, rows, batch, model, reg, stats):
    preload = _preload_plan([rows], args.camera_mode, available_ram())[1]
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        testset = Windows(args.out, rows, preload=preload, modality=args.modality, camera_mode=args.camera_mode,
                          multi_lookahead_paired=args.multi_lookahead_paired,
                          cross_embodiment_prob=args.cross_embodiment_prob)
    finally:
        torch.set_num_threads(threads)
    test = evaluate(model, reg, testset, batch, stats, max_eval_windows=args.max_eval_windows,
                    num_workers=args.num_workers, align_weight=args.align_weight)
    report = json.loads((run / "metrics.json").read_text())
    report["test"] = test
    save_metrics(report, run / "metrics.json")
    sync_weights(args, run, report["run_id"], report["epoch"])
    print(f"最优 epoch {report['best_epoch']}，{test['windows']} 个测试窗口，"
          f"prediction MSE {test['prediction_mse']:.5f} | {run}")


def _environment_options(root, row, camera_mode):
    jaka = root.name in ("door_jaka_v1", "door_jaka_v2")
    options = dict(robot=row.get("robot", "Panda"), door_hand="right" if jaka else "left", wrist_gaze_init=jaka,
                   right_base_layout="legacy", compliant_osc=False, camera_depths=camera_mode == "wrist_rgbd")
    if "path" in row:
        with _open_episode(root, row) as episode:
            for key, default in options.items():
                options[key] = type(default)(episode.attrs.get(key, default))
            if camera_mode == "wrist_rgbd" and not (options["camera_depths"] and "obs/depth_m_wrist" in episode):
                raise ValueError("wrist_rgbd requires obs/depth_m_wrist in the dataset.")
    return options


def train(args):
    import gc

    args.data_roots = [args.out, *(path.expanduser().resolve() for path in args.extra_data_root)]
    if len(set(args.data_roots)) != len(args.data_roots):
        raise ValueError("Each training data root must be unique.")
    rows = []
    environments = {}
    for root in args.data_roots:
        main_rows = records(root)
        if not main_rows:
            if args.plan:
                resources(args, available_ram())
                print(f"训练计划需要完整的训练、验证和测试轨迹：{root}")
                return
            raise ValueError(f"未找到完整轨迹：{root}")
        options = _environment_options(root, main_rows[0], args.camera_mode)
        environments[root] = options
        for row in main_rows:
            if row.get("robot", options["robot"]) != options["robot"]:
                raise ValueError(f"Expected one robot per data root: {root}")
            row.update(root=root, robot=options["robot"])
        rows.extend(main_rows)
    args.env_options = environments[args.out]
    args.robots = list(dict.fromkeys(options["robot"] for options in environments.values()))
    if args.modality != "eef_only" and any(robot != "Panda" for robot in args.robots):
        raise ValueError("JakaZu5 training requires --modality eef_only.")
    signature = dataset_id(rows)
    run_name = f"{signature}-v3-s{args.seed}"
    if args.modality != "full":
        run_name += f"-{args.modality}"
    if args.pretrained or args.real_data:
        run_name += "-finetune"
    if args.camera_mode != "dual":
        run_name += f"-{args.camera_mode}"
    run = args.finetune_out if args.finetune_out is not None else args.out / "full" / run_name
    if args.pretrained and args.pretrained.resolve().parent == run.resolve():
        raise ValueError("--finetune-out must be separate from the pretrained checkpoint directory.")
    resume = run / "resume.pt"
    print(f"本地训练目录 {run}")
    if args.sync_only:
        if not resume.exists():
            raise ValueError("当前数据集和训练种子尚无完整 epoch 检查点。")
        state = load_resume(resume)
        publish(args, run, state, saved_test(run, state))
        return
    if not args.plan and not resume.exists() and any((run / name).exists() for name in ("best.pt", "latest.pt")):
        raise ValueError(f"{run} already contains model weights; use --finetune-out for a new run.")

    splits = {split: [row for row in rows if row["split"] == split]
              for split in ("train", "val", "test")}
    if not args.plan and not args.real_data and not any(map(window_count, splits["test"])):
        raise ValueError("测试集需要至少一个完整窗口，请先运行 ./create_dataset.sh。")
    cache_ids = []
    for root, options in environments.items():
        if not args.plan and not args.no_explore_cache:
            storage = args if root == args.out else argparse.Namespace(**dict(vars(args), out=root, data_root=root))
            require_space(storage, 2 * GB)
            ensure_exploration_cache(root, workers=args.explore_workers, state_modality=args.modality,
                                     train_episodes=args.explore_train_episodes, val_episodes=args.explore_val_episodes,
                                     wrist_only=args.camera_mode != "dual", **options)
        extra_rows, cache_id = exploration_rows(root, args.camera_mode)
        cache_ids.append(cache_id)
        for row in extra_rows:
            if row.get("robot", options["robot"]) != options["robot"]:
                raise ValueError(f"Exploration cache robot mismatch: {root}")
            row.update(root=root, robot=options["robot"])
            splits[row["split"]].append(row)
    exploration = cache_ids[0] if len(cache_ids) == 1 else cache_ids

    real_splits = {}
    if args.real_data:
        real_rows = load_real_rows(args.real_data)
        real_splits = {split: [row for row in real_rows if row["split"] == split] for split in ("train", "val")}

    success_only = getattr(args, "success_only", False)

    def eligible(row):
        force = row.get("max_force_n")
        return ((not success_only or bool(row["success"]))
                and (row.get("quality_passed") is None or bool(row["quality_passed"]))
                and (args.max_force_filter is None or force is None or force <= args.max_force_filter))

    for domain_splits in (splits, real_splits):
        for split in ("train", "val"):
            if split in domain_splits:
                domain_splits[split] = [row for row in domain_splits[split] if eligible(row)]

    counts = {split: (len(group), sum(map(window_count, group))) for split, group in splits.items()}
    print("轨迹与窗口数", counts)
    if success_only and counts["train"][1] == 0:
        raise ValueError("--success-only requires at least one complete window in a successful training episode.")
    if real_splits:
        real_counts = {split: (len(group), sum(map(window_count, group))) for split, group in real_splits.items()}
        print("真机轨迹与窗口数", real_counts)
        if any(windows == 0 for _, windows in real_counts.values()):
            source = " from successful episodes (--success-only)" if success_only else ""
            raise ValueError(f"{args.real_data / 'episodes'} needs complete real train and validation windows{source}.")
    ram = available_ram()
    device, batch = resources(args, ram)
    loaded_splits = {split: group for split, group in splits.items()
                     if split != "test" and counts[split][1] and (split != "val" or not args.real_data)}
    estimated_bytes, preload = _preload_plan([*loaded_splits.values(), *real_splits.values()], args.camera_mode, ram)
    mode = "预加载到 RAM" if preload else "按需从 HDF5 读取"
    print(f"RGB 预加载估算 {estimated_bytes/GIB:.2f} GiB，{mode}", flush=True)
    if args.plan:
        print(f"目标 {args.epochs} 个完整 epoch，{'已有断点' if resume.exists() else '从头训练'}。")
        return
    if counts["train"][1] == 0 or (not args.real_data and any(windows == 0 for _, windows in counts.values())):
        raise ValueError("训练、验证和测试各需至少一个完整窗口。")

    threads = min(4, torch.get_num_threads())
    torch.set_num_threads(1)
    try:
        datasets = {split: Windows(args.out, group, preload=preload, align=split == "train",
                                   modality=args.modality, camera_mode=args.camera_mode,
                                   multi_lookahead_paired=args.multi_lookahead_paired,
                                   cross_embodiment_prob=args.cross_embodiment_prob,
                                   xyz_jitter=args.xyz_jitter if split == "train" else 0.,
                                   sim2real_lag=args.sim2real and split == "train",
                                   mirror_augment=args.mirror_augment and split == "train")
                    for split, group in loaded_splits.items()}
        if real_splits:
            real_trainset = Windows(args.real_data, real_splits["train"], preload=preload, align=True,
                                    modality=args.modality, camera_mode=args.camera_mode,
                                    multi_lookahead_paired=args.multi_lookahead_paired, xyz_jitter=args.xyz_jitter,
                                    sim2real_lag=args.sim2real, mirror_augment=args.mirror_augment)
            datasets["train"] = MixedWindows(datasets["train"], real_trainset, args.real_ratio, seed=args.seed)
            del real_trainset
            datasets["val"] = Windows(args.real_data, real_splits["val"], preload=preload,
                                      modality=args.modality, camera_mode=args.camera_mode,
                                      multi_lookahead_paired=args.multi_lookahead_paired)
    finally:
        torch.set_num_threads(threads)
    run.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            result = fit(args, datasets, device, batch, run, signature, exploration, test_rows=splits["test"])
            break
        except torch.cuda.OutOfMemoryError:
            if device != "cuda" or (batch == 2 and args.device == "cuda"):
                raise
        gc.collect()
        torch.cuda.empty_cache()
        if batch > 2:
            batch = max(2, batch // 2)
        else:
            device = "cpu"
        print(f"显存不足，从最近完整 epoch 重试：{device}，batch={batch}")

    # Release resident RGB-D arrays and training workers before loading held-out frames.
    del datasets
    gc.collect()
    if result is not None:
        _evaluate_test(args, run, splits["test"], batch, *result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    storage_options(parser)
    parser.add_argument("--extra-data-root", type=Path, action="append", default=[])
    parser.add_argument("--balance-robot", action="store_true")
    parser.add_argument("--cross-embodiment-prob", type=float, default=0.5)
    parser.add_argument("--max-force-filter", type=float)
    parser.add_argument("--epochs", type=int, default=20, help="目标总轮数，含已完成轮数")
    parser.add_argument("--seed", type=int, default=1000, help="训练种子")
    parser.add_argument("--batch-size", type=int, help="训练批量上限")
    parser.add_argument("--num-workers", type=int, help="DataLoader 进程数，默认根据数据量与加载模式自动选择")
    parser.add_argument("--compile", action="store_true", help="在 CUDA 上使用 torch.compile")
    parser.add_argument("--max-eval-windows", type=int, help="每次验证或测试的最大窗口数，默认全部")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--modality", choices=tuple(MODALITIES), default="full")
    parser.add_argument("--camera-mode", choices=CAMERA_MODES, default="dual")
    parser.add_argument("--align-weight", type=float, default=0.5)
    parser.add_argument("--paired-actor-weight", type=float, default=0.25)
    parser.add_argument("--same-actor-weight", type=float, default=0.50)
    parser.add_argument("--multi-lookahead-paired", action="store_true")
    parser.add_argument("--balance-yaw", action="store_true")
    parser.add_argument("--xyz-jitter", type=float, default=0.)
    parser.add_argument("--mirror-augment", action="store_true")
    parser.add_argument("--success-only", action="store_true", help="仅使用成功回合进行训练与验证，避免失败轨迹导致潜在空间分裂")
    parser.add_argument("--sim2real", action="store_true",
                        help="启用相机标定微扰、高光噪声、1-2步图像延迟和传感器噪声增强")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--pretrained", type=Path, default=None, help="加载仿真预训练 best.pt 权重进行微调")
    parser.add_argument("--real-data", type=Path, default=None, help="真机或目标域 HDF5 数据集目录，含 episodes/*.h5")
    parser.add_argument("--real-ratio", type=float, default=0.3, help="Sim+Real 混合微调时每个 epoch 中目标域样本占比")
    parser.add_argument("--finetune-out", type=Path, default=None, help="微调模型输出目录，避免覆盖预训练目录")
    parser.add_argument("--sync-only", action="store_true", help="重新推送已有本地模型")
    parser.add_argument("--no-sync", action="store_true", help="只在本地保存检查点")
    parser.add_argument("--no-explore-cache", action="store_true", help="跳过探索缓存采集，可复用已有缓存")
    parser.add_argument("--explore-workers", type=int, default=min(8, os.cpu_count() or 4),
                        help="探索缓存采集进程数")
    parser.add_argument("--explore-train-episodes", type=int, default=96, help="探索缓存训练轨迹数")
    parser.add_argument("--explore-val-episodes", type=int, default=24, help="探索缓存验证轨迹数")
    parser.add_argument("--explore-ratio", type=float, help="纯仿真训练每轮探索窗口的目标占比")
    parser.add_argument("--epoch-windows", type=int, help="纯仿真训练每轮采样窗口数，默认全部")
    args = parser.parse_args()
    if not 0 <= args.cross_embodiment_prob <= 1:
        parser.error("--cross-embodiment-prob must be in [0, 1].")
    if args.max_force_filter is not None and (not math.isfinite(args.max_force_filter) or args.max_force_filter < 0):
        parser.error("--max-force-filter must be finite and nonnegative.")
    if args.epochs < 1 or args.seed < 0 or (args.batch_size is not None and args.batch_size < 2):
        parser.error("轮数必须为正，种子非负，batch 至少为 2。")
    if args.num_workers is not None and args.num_workers < 0:
        parser.error("--num-workers 必须非负。")
    if args.max_eval_windows is not None and args.max_eval_windows < 1:
        parser.error("--max-eval-windows 必须为正。")
    if min(args.explore_train_episodes, args.explore_val_episodes) < 0:
        parser.error("--explore-train-episodes 和 --explore-val-episodes 必须非负。")
    if args.explore_ratio is not None and not 0 < args.explore_ratio < 1:
        parser.error("--explore-ratio 必须在 (0, 1) 内。")
    if args.epoch_windows is not None and args.epoch_windows < 1:
        parser.error("--epoch-windows 必须为正。")
    if args.plan and args.sync_only:
        parser.error("--plan 和 --sync-only 请分别运行。")
    if args.lr is None:
        args.lr = 1e-4 if args.pretrained else 3e-4
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr 必须为有限正数。")
    if not 0 <= args.real_ratio <= 1:
        parser.error("--real-ratio 必须在 [0, 1] 内。")
    if any(not math.isfinite(v) or v < 0 for v in
           (args.align_weight, args.paired_actor_weight, args.same_actor_weight, args.xyz_jitter)):
        parser.error("Loss weights and XYZ jitter must be finite and nonnegative.")
    if args.data_root and not any((args.multi_handle, args.legacy, args.jaka_preset, args.jaka_v2)):
        root = args.data_root.expanduser().resolve()
        args.multi_handle, args.legacy = root == MULTI_DATA, root == DATA
        args.jaka_preset, args.jaka_v2 = root == JAKA_DATA, root == JAKA_V2_DATA
    if (not args.data_root and not args.jaka_v2 and not args.multi_handle and not args.legacy and not args.jaka_preset
            and not any((SCENE_DATA / "episodes").glob("ep_*.h5"))
            and any((MULTI_DATA / "episodes").glob("ep_*.h5"))):
        args.multi_handle = True
    setup(args)
    if args.plan:
        train(args)
    else:
        with pipeline_lock(args.out, local=args.data_root is not None):
            train(args)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(f"外部命令失败（退出码 {exc.returncode}）：{exc.cmd[0]}。"
                 "如模型同步失败，本地断点已保留；恢复连接后重跑或使用 ./train_full.sh --sync-only。")
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
