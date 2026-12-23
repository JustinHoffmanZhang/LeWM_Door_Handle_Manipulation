"""Train the multi-modal Door LeWM on episode-local HDF5 windows."""
import argparse
from bisect import bisect_left, bisect_right
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import hashlib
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
from torch.utils.data import DataLoader, default_collate

from door_lewm import (
    CAMERA_MODES, EXPLORE_VERSION, HISTORY, IMAGE_SIZE, KIN_DIM, MODALITIES, PIXEL_MEAN, PIXEL_STD, ROLLOUT,
    STATE_COLUMNS, STATE_DIM, TASK_DIM, TOTAL_DIM, DoorJEPA, augment_rgb_triplet, build_robot_state,
    ensure_exploration_cache, episode_progress, mirror_door_action, mirror_robot_state, normalize_rgb,
    resize_fixed_crop, resize_wrist,
)
from door_v1 import (GB, GIB, MULTI_DATA, PROJECT, SCENE_DATA, SCENE_VERSION, VERSION, available_ram,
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
        budget = min(8*GIB, int(free * 0.75), free - GIB)
        print(f"{torch.cuda.get_device_name()} | 显存空闲 {free/GIB:.1f}/{total/GIB:.1f} GiB")
        if budget < GIB:
            if args.device == "cuda":
                raise ValueError("空闲显存不足，无法在保留余量的同时训练。")
            device = "cpu"
        else:
            torch.cuda.set_per_process_memory_fraction(budget / total)
            if args.batch_size is not None:
                batch = min(64, args.batch_size)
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


def exploration_rows(root):
    path = root / "explore_v1.h5"
    if not path.is_file():
        return [], None
    with h5py.File(path, "r") as cache:
        if cache.attrs.get("version") != EXPLORE_VERSION or not cache.attrs.get("complete"):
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
                             protocol="explore"))
        identity = [EXPLORE_VERSION, int(cache.attrs.get("seed", -1)), rows]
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
    with h5py.File(root / row["path"], "r") as file:
        yield file["episodes"][row["group"]] if "group" in row else file


def _pixels(episode, frames, fixed, camera_mode="dual"):
    fixed = fixed and camera_mode != "wrist_only"
    cached = "crop_pixels" if fixed else "wrist_pixels"
    if cached in episode:
        return episode[cached][frames]
    pixels = episode["obs/pixels" if fixed else "obs/pixels_wrist"][frames]
    resize = resize_fixed_crop if fixed else resize_wrist
    return resize(pixels).movedim(-3, -1).mul_(255).round_().to(torch.uint8).contiguous().numpy()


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
        crop, wrist = None, None
        if preload:
            # Bound each worker's temporary raw RGB and float resizing buffers.
            images = []
            for fixed in ((False,) if camera_mode == "wrist_only" else (True, False)):
                image = np.empty((len(state), IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
                for start in range(0, len(image), 32):
                    frames = slice(start, start + 32)
                    image[frames] = _pixels(file, frames, fixed, camera_mode)
                images.append(image)
            crop, wrist = images[0], images[-1]
        crop0 = crop[0] if preload else _pixels(file, 0, fixed=True, camera_mode=camera_mode)
    return _Episode(state, action, expert_mask, episode_progress(action, expert_mask), bool(row["success"]),
                    crop0, crop, wrist)


class Windows:
    def __init__(self, root, rows, *, preload=False, align=False, modality="full", camera_mode="dual",
                 sim2real_lag=False, mirror_augment=False):
        if camera_mode not in CAMERA_MODES:
            raise ValueError(f"Unknown camera mode {camera_mode!r}.")
        self.root = root
        self.rows = rows
        self.modality = modality
        self.state_dim = MODALITIES[modality]
        self.camera_mode = camera_mode
        self.mirror_augment = bool(mirror_augment)
        self.sim2real_lag = sim2real_lag
        self.ends = list(accumulate(map(window_count, rows)))
        if preload:
            with ThreadPoolExecutor(max_workers=8) as pool:
                self.episodes = list(pool.map(lambda row: _read_episode(root, row, True, modality, camera_mode),
                                              rows))
        else:
            # Keep compact metadata and sensor streams resident. Read RGB on demand.
            self.episodes = [_read_episode(root, row, False, modality, camera_mode) for row in rows]
        self.buckets = [dict() for _ in range(PROGRESS_BUCKETS)]
        self.alignment_episodes = set()
        if align:
            for i, (row, episode) in enumerate(zip(rows, self.episodes)):
                if episode.success and row["protocol"] in ("expert", "real"):
                    self.alignment_episodes.add(i)
                    buckets = np.minimum((episode.progress * PROGRESS_BUCKETS).astype(int), PROGRESS_BUCKETS - 1)
                    for bucket in np.unique(buckets):
                        self.buckets[bucket][i] = np.flatnonzero(buckets == bucket)
        self.bucket_episodes = [tuple(bucket) for bucket in self.buckets]

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def _location(self, index):
        episode = bisect_right(self.ends, index)
        start = index - (self.ends[episode - 1] if episode else 0)
        return episode, start

    def _observation(self, episode_idx, frames, image_lag=0):
        episode = self.episodes[episode_idx]
        image_frames = frames
        if image_lag:
            image_frames = slice(max(0, frames.start - image_lag), frames.stop - image_lag)
        if episode.crop_pixels is not None:
            crop, wrist = episode.crop_pixels[image_frames], episode.wrist_pixels[image_frames]
        else:
            with _open_episode(self.root, self.rows[episode_idx]) as file:
                wrist = _pixels(file, image_frames, fixed=False, camera_mode=self.camera_mode)
                crop = wrist if self.camera_mode == "wrist_only" else _pixels(file, image_frames, fixed=True)
        if image_lag and frames.start < image_lag:
            pad = ((image_lag - frames.start, 0), (0, 0), (0, 0), (0, 0))
            wrist = np.pad(wrist, pad, mode="edge")
            crop = wrist if self.camera_mode == "wrist_only" else np.pad(crop, pad, mode="edge")
        return dict(crop_seq=crop, crop0=episode.crop0, wrist_seq=wrist,
                    state_seq=episode.state[frames], state0=episode.state[0])

    def _mirror_observation(self, observation):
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

    def aligned_batch(self, indices, rng, mirrored=None):
        if not self.alignment_episodes:
            return None
        queries, weights, references = [], [], []
        for query, index in enumerate(indices.tolist()):
            episode_idx, t = self._location(index)
            episode = self.episodes[episode_idx]
            if not episode.success or not bool(episode.expert_mask[t + CURRENT]):
                continue
            progress = episode.progress[[t + CURRENT, t + WINDOW - 1]]
            bucket = min(int(progress[0] * PROGRESS_BUCKETS), PROGRESS_BUCKETS - 1)
            for nearby in NEARBY_BUCKETS[bucket]:
                candidates = self.buckets[nearby]
                includes_query = episode_idx in candidates
                if len(candidates) > includes_query:
                    break
            else:
                continue
            episode_choices = self.bucket_episodes[nearby]
            choice = rng.integers(len(episode_choices) - includes_query)
            if includes_query and choice >= bisect_left(episode_choices, episode_idx):
                choice += 1
            reference_idx = episode_choices[choice]
            ref_progress = self.episodes[reference_idx].progress
            bucket_frames = candidates[reference_idx]
            first = bucket_frames[np.abs(ref_progress[bucket_frames] - progress[0]).argmin()]
            last = np.abs(ref_progress - progress[1]).argmin()
            # h5py requires strictly increasing fancy indices.
            frames, inverse = np.unique([first, max(first, last)], return_inverse=True)
            reference = self._observation(reference_idx, frames)
            for key in ("crop_seq", "wrist_seq", "state_seq"):
                reference[key] = reference[key][inverse]
            queries.append(query)
            weights.append(0.25 + 0.75 * (np.minimum(progress / 0.25, 1.0) ** 2))
            references.append(self._mirror_observation(reference)
                              if mirrored is not None and bool(mirrored[query]) else reference)
        if not references:
            return None
        return torch.tensor(queries), torch.from_numpy(np.stack(weights)), default_collate(references)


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
        self.rows = self.sim.rows + self.real.rows
        self.state_dim = self.sim.state_dim
        self.camera_mode = self.sim.camera_mode
        self.seed = seed
        epoch_size = len(self.real) if real_ratio == 1 else len(self.sim)
        self.real_count = round(epoch_size * real_ratio)
        self.sim_count = epoch_size - self.real_count
        self.set_epoch(0)

    def set_epoch(self, epoch):
        rng = np.random.default_rng(self.seed + epoch)
        sim = rng.choice(len(self.sim), size=self.sim_count, replace=False)
        repeats, remainder = divmod(self.real_count, len(self.real))
        real = np.concatenate((np.tile(np.arange(len(self.real)), repeats),
                               rng.choice(len(self.real), size=remainder, replace=False)))
        windows = np.concatenate((sim, real + len(self.sim)))
        self.index_map = rng.permutation(windows)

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
        return DoorJEPA(state_dim=config.get("state_dim", STATE_DIM) if config else STATE_DIM)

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
    rgb = [batch[name].to(device=device, dtype=torch.float32).movedim(-1, -3).div_(255)
           for name in ("crop_seq", "crop0", "wrist_seq")]
    if training:
        rgb = augment_rgb_triplet(*rgb, sim2real=sim2real, wrist_only=camera_mode == "wrist_only")
    else:
        rgb = tuple(map(normalize_rgb, rgb))
    states = [(batch[name].to(device) - stats["state_mean"]) / stats["state_std"]
              for name in ("state_seq", "state0")]
    if training and sim2real:
        states[0] = states[0] + torch.randn_like(states[0]) * 0.015
    return (*rgb, *states)


def objective(model, reg, batch, stats, reference=None, *, sim2real=False, camera_mode="dual"):
    device = stats["action_mean"].device
    crop, crop0, wrist, state, state0 = _model_inputs(batch, stats, model.training, sim2real=sim2real,
                                                   camera_mode=camera_mode)
    actions = batch["action"].to(device)
    z = model.encode_multimodal(crop, crop0, wrist, state, state0).float()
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

    eligible = torch.where(batch["success"] & batch["expert_mask"][:, CURRENT])[0].to(device)
    loss_actor = actor_mse = z.new_zeros(())
    if eligible.numel():
        current = z[eligible, CURRENT][:, None].expand(-1, 3, -1)
        goals = z_task[eligible][:, (CURRENT + 1, CURRENT + 3, CURRENT + 5)].detach()
        u_act = model.propose_pre_tanh(current, goals).float()
        target = u_target[eligible, CURRENT][:, None].expand_as(u_act)
        action = actions[eligible, CURRENT][:, None].expand_as(u_act)
        actor_mse = F.mse_loss(u_act.tanh(), action)
        loss_actor = F.smooth_l1_loss(u_act, target) + actor_mse + 1e-4 * u_act.square().mean()

    loss_align = loss_actor_paired = z.new_zeros(())
    if reference is not None:
        query, weight, ref_batch = reference
        query = query.to(device)
        inputs = _model_inputs(ref_batch, stats, model.training, sim2real=sim2real, camera_mode=camera_mode)
        z_paired = model.encode_multimodal(*inputs)[..., :TASK_DIM].float()
        z_query = z_task[query][:, (CURRENT, WINDOW - 1)]
        loss_align = ((z_query - z_paired).square().mean(dim=-1) * weight.to(device)).mean(dim=0).sum()

        paired_rows = torch.where(torch.isin(query, eligible))[0]
        if paired_rows.numel():
            paired_query = query[paired_rows]
            u_paired = model.propose_pre_tanh(z[paired_query, CURRENT], z_paired[paired_rows, 1].detach()).float()
            loss_actor_paired = (F.smooth_l1_loss(u_paired, u_target[paired_query, CURRENT])
                                 + F.mse_loss(u_paired.tanh(), actions[paired_query, CURRENT]))

    loss = loss_pred + loss_sig + 0.5 * loss_align + 0.25 * loss_idm + 0.5 * loss_actor + 0.25 * loss_actor_paired
    return dict(loss=loss, prediction_mse=task_mse, full_rollout_mse=full_mse,
                actor_mse=actor_mse, idm_mse=idm_mse, sigreg_loss=loss_sig,
                loss_actor=loss_actor, loss_actor_paired=loss_actor_paired,
                actor_windows=eligible.numel())


def _autocast(device):
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


@torch.no_grad()
def evaluate(model, reg, data, batch, stats):
    model.eval()
    device = stats["action_mean"].device
    total = dict.fromkeys(("loss", "prediction_mse", "full_rollout_mse",
                           "actor_mse", "idm_mse", "sigreg_loss"), 0.0)
    actor_windows = 0
    loader = DataLoader(data, batch_size=batch, shuffle=True, generator=torch.Generator().manual_seed(37))
    # Reuse the same projections and shuffled batches across validation epochs.
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(37)
        for inputs in loader:
            with _autocast(device):
                metrics = objective(model, reg, inputs, stats)
            count = metrics["actor_windows"]
            actor_windows += count
            for key in total:
                total[key] += metrics[key].item() * (count if key == "actor_mse" else len(inputs["action"]))
    result = {key: value / (max(actor_windows, 1) if key == "actor_mse" else len(data))
              for key, value in total.items()}
    if not all(map(math.isfinite, result.values())):
        raise ValueError("验证损失非有限，请检查轨迹与归一化。")
    result["windows"] = len(data)
    result["control_metric"] = result["prediction_mse"] + 0.5 * result["actor_mse"] + 0.25 * result["idm_mse"]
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
    # Stable across disk copies. Include the collection version and its per-episode identities.
    identity = [(int(r["index"]), int(r["seed"]), str(r["split"]), str(r["protocol"]),
                 int(r["steps"]), bool(r["success"])) for r in rows]
    version = VERSION
    if "scene" in rows[0]:
        version = rows[0].get("version", SCENE_VERSION)
        identity = [(*item, row["scene"]) for item, row in zip(identity, rows)]
    return hashlib.sha256(json.dumps([version, identity]).encode()).hexdigest()[:16]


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


def fit(args, datasets, device, batch, run, signature, exploration):
    trainset, valset, testset = datasets["train"], datasets["val"], datasets.get("test")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(args.seed)
    settings = dict(
        modality=args.modality, state_dim=MODALITIES[args.modality], sim2real=args.sim2real,
        camera_mode=args.camera_mode, mirror_augment=args.mirror_augment,
        success_only=bool(getattr(args, "success_only", False)),
        lr=args.lr, pretrained=str(args.pretrained.resolve()) if args.pretrained else None,
        real_data=str(args.real_data.resolve()) if args.real_data else None,
        real_ratio=args.real_ratio if args.real_data else None,
        validation_domain="real" if args.real_data else "sim",
    )
    if isinstance(trainset, MixedWindows):
        rows = [*trainset.real.rows, *valset.rows]
        settings["real_dataset"] = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()[:16]
    model = build_model(dict(version=3, state_dim=settings["state_dim"]))
    resume = run / "resume.pt"
    pretrained_stats = None
    if args.pretrained and not resume.exists():
        pretrained_stats = _load_pretrained(model, args.pretrained, args.modality)
    model = model.to(device)
    reg = SIGReg().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = math.ceil(len(trainset) / batch)
    schedule = dict(steps_per_epoch=steps_per_epoch, epochs=args.epochs)
    scheduler = _make_scheduler(opt, **schedule)
    if resume.exists():
        state = load_resume(resume)
        saved_config = state["config"]
        if saved_config["exploration"] != exploration:
            raise ValueError("The exploration cache differs from the one recorded in this checkpoint.")
        legacy = dict(modality="full", state_dim=STATE_DIM, sim2real=False, lr=3e-4, validation_domain="sim",
                      camera_mode="dual", mirror_augment=False, success_only=False)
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
        if start == args.epochs and (test is not None or testset is None):
            message = f"已完成 {start} 轮。"
            if test is not None:
                message += f"测试集 prediction MSE {test['prediction_mse']:.5f}。"
            print(message)
            return
        model.load_state_dict(state.pop("model"))
        opt.load_state_dict(state.pop("optimizer"))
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
        camera = ("obs/pixels_wrist+proprio" if args.camera_mode == "wrist_only"
                  else "obs/pixels+obs/pixels_wrist+proprio_tactile")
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
        state = dict(run_id=f"{signature}-v3-s{args.seed}-{uuid.uuid4().hex[:8]}",
                     config=config, history=[], best_epoch=0)
    stats = {key: torch.tensor(state["config"][key], device=device) for key in
             ("action_mean", "action_std", "state_mean", "state_std")}
    for epoch in range(start + 1, args.epochs + 1):
        require_space(args, 2 * GB)
        model.train()
        torch.manual_seed(args.seed + epoch)
        rng = np.random.default_rng(args.seed + epoch)
        if isinstance(trainset, MixedWindows):
            trainset.set_epoch(epoch)
        loader = DataLoader(trainset, batch_size=batch, shuffle=True,
                            generator=torch.Generator().manual_seed(args.seed + epoch))
        total, seen = 0., 0
        for step, inputs in enumerate(loader, start=1):
            if available_ram() < GIB:
                raise ValueError("可用内存低于 1 GiB，已暂停训练。")
            paired = trainset.aligned_batch(inputs["index"], rng, mirrored=inputs.get("mirrored"))
            opt.zero_grad(set_to_none=True)
            with _autocast(stats["state_mean"].device):
                loss = objective(model, reg, inputs, stats, paired, sim2real=args.sim2real,
                                 camera_mode=trainset.camera_mode)["loss"]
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
                print(f"epoch {epoch}/{args.epochs} | {seen}/{len(trainset)} 训练窗口")
        if seen != len(trainset):
            raise RuntimeError("训练窗口数量不匹配。")

        val = evaluate(model, reg, valset, batch, stats)
        prev_best = state["best_epoch"]
        if not prev_best or val["control_metric"] < state["history"][prev_best - 1]["validation"]["control_metric"]:
            state["best_epoch"] = epoch
            state["best_model"] = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        usage = dict(process_peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2)
        if device == "cuda":
            usage["pytorch_peak_reserved_gib"] = torch.cuda.max_memory_reserved() / GIB
        state["history"].append(dict(epoch=epoch, train_loss=total/seen, windows=seen,
                                     validation=val, device=device, batch=batch, resources=usage))
        state.update(model={k: v.detach().cpu() for k, v in model.state_dict().items()},
                     optimizer=opt.state_dict(), scheduler=scheduler.state_dict(), schedule=schedule)
        require_space(args, 2 * GB)
        save_torch(state, resume)
        val_label = "real_val" if args.real_data else "val"
        print(f"epoch {epoch}/{args.epochs} | 全部 {seen} 个训练窗口 | "
              f"{val_label} {val['loss']:.4f} | control {val['control_metric']:.4f}")
        publish(args, run, state)

    if testset is None:
        print(f"最优 epoch {state['best_epoch']} | {run}")
        return
    model.load_state_dict(state["best_model"])
    test = evaluate(model, reg, testset, batch, stats)
    report = json.loads((run / "metrics.json").read_text())
    report["test"] = test
    save_metrics(report, run / "metrics.json")
    sync_weights(args, run, state["run_id"], len(state["history"]))
    print(f"最优 epoch {state['best_epoch']}，全部 {len(testset)} 个测试窗口，"
          f"prediction MSE {test['prediction_mse']:.5f} | {run}")


def train(args):
    import gc

    rows = records(args.out)
    if not rows:
        if args.plan:
            resources(args, available_ram())
            print("训练计划需要完整的训练、验证和测试轨迹。")
            return
        raise ValueError("未找到完整轨迹，请先运行 ./create_dataset.sh。")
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
    if not args.plan and not args.no_explore_cache:
        require_space(args, 2 * GB)
        explore_options = {}
        if getattr(args, "jaka_preset", False) or args.out.name == "door_jaka_v1":
            explore_options.update(door_hand="right", wrist_gaze_init=True)
        ensure_exploration_cache(args.out, workers=args.explore_workers, **explore_options)
    extra_rows, exploration = exploration_rows(args.out)
    for row in extra_rows:
        splits[row["split"]].append(row)

    real_splits = {}
    if args.real_data:
        real_rows = load_real_rows(args.real_data)
        real_splits = {split: [row for row in real_rows if row["split"] == split] for split in ("train", "val")}

    success_only = getattr(args, "success_only", False)
    if success_only:
        for domain_splits in (splits, real_splits):
            for split in ("train", "val"):
                if split in domain_splits:
                    # HDF5 success attributes can be NumPy booleans.
                    domain_splits[split] = [row for row in domain_splits[split] if bool(row["success"])]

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
    if args.plan:
        print(f"目标 {args.epochs} 个完整 epoch，{'已有断点' if resume.exists() else '从头训练'}。")
        return
    if counts["train"][1] == 0 or (not args.real_data and any(windows == 0 for _, windows in counts.values())):
        raise ValueError("训练、验证和测试各需至少一个完整窗口。")

    preload = ram >= 20 * GIB
    threads = min(4, torch.get_num_threads())
    torch.set_num_threads(1 if preload else threads)
    print("预加载 RGB 轨迹到 RAM" if preload else "按需从 HDF5 读取 RGB", flush=True)
    try:
        datasets = {split: Windows(args.out, group, preload=preload, align=split == "train",
                                   modality=args.modality, camera_mode=args.camera_mode,
                                   sim2real_lag=args.sim2real and split == "train",
                                   mirror_augment=args.mirror_augment and split == "train")
                    for split, group in splits.items() if counts[split][1] and (split != "val" or not args.real_data)}
        if real_splits:
            real_trainset = Windows(args.real_data, real_splits["train"], preload=preload, align=True,
                                    modality=args.modality, camera_mode=args.camera_mode,
                                    sim2real_lag=args.sim2real, mirror_augment=args.mirror_augment)
            datasets["train"] = MixedWindows(datasets["train"], real_trainset, args.real_ratio, seed=args.seed)
            datasets["val"] = Windows(args.real_data, real_splits["val"], preload=preload,
                                      modality=args.modality, camera_mode=args.camera_mode)
    finally:
        torch.set_num_threads(threads)
    run.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            fit(args, datasets, device, batch, run, signature, exploration)
            return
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    storage_options(parser)
    parser.add_argument("--epochs", type=int, default=20, help="目标总轮数，含已完成轮数")
    parser.add_argument("--seed", type=int, default=1000, help="训练种子")
    parser.add_argument("--batch-size", type=int, help="训练批量上限")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--modality", choices=tuple(MODALITIES), default="full")
    parser.add_argument("--camera-mode", choices=CAMERA_MODES, default="dual")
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
    args = parser.parse_args()
    if args.epochs < 1 or args.seed < 0 or (args.batch_size is not None and args.batch_size < 2):
        parser.error("轮数必须为正，种子非负，batch 至少为 2。")
    if args.plan and args.sync_only:
        parser.error("--plan 和 --sync-only 请分别运行。")
    if args.lr is None:
        args.lr = 1e-4 if args.pretrained else 3e-4
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr 必须为有限正数。")
    if not 0 <= args.real_ratio <= 1:
        parser.error("--real-ratio 必须在 [0, 1] 内。")
    if (not args.multi_handle and not args.legacy and not getattr(args, "jaka_preset", False)
            and not any((SCENE_DATA / "episodes").glob("ep_*.h5"))
            and any((MULTI_DATA / "episodes").glob("ep_*.h5"))):
        args.multi_handle = True
    setup(args)
    if args.plan:
        train(args)
    else:
        with pipeline_lock(args.out):
            train(args)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(f"外部命令失败（退出码 {exc.returncode}）：{exc.cmd[0]}。"
                 "如模型同步失败，本地断点已保留；恢复连接后重跑或使用 ./train_full.sh --sync-only。")
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
