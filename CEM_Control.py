"""Receding-horizon iCEM control for the simulated Panda and JAKA lever door."""
import argparse
import contextlib
import csv
import json
import os
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from door_lewm import (CAMERA_MODES, HISTORY, build_robot_state, mirror_door_action, mirror_door_observation,
                       resize_depth, resize_fixed_crop, resize_wrist, supported_make_env_kwargs)
from door_planner import make_door_planner
from door_scenes import SCENES
from door_v1 import DATA, JAKA_DATA, JAKA_ENV_OPTIONS, JAKA_V2_DATA, MULTI_DATA, SCENE_DATA, records
from door_v1_train import build_model, dataset_id
from robot_hal import SafetyConfig, SimDoorAdapter


def _inference_autocast(device):
    if torch.device(device).type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


class DoorCost:
    """Score bounded OSC actions with the frozen, action-conditioned predictor."""

    def __init__(self, model, config, device, prior_weight=1.2, proposal_std=0.04, idm_weight=0.5,
                 camera_mode=None, anchor_weight: float = 0.5, force_weight=0.1, admittance_deadband_n=18.0):
        self.model = model
        self.device = device
        self.v3 = config.get("version", 2) >= 3
        self.modality = config.get("modality", "full")
        self.camera_mode = config.get("camera_mode", "dual") if camera_mode is None else camera_mode
        if self.camera_mode not in CAMERA_MODES:
            raise ValueError(f"Unknown camera mode {self.camera_mode!r}.")
        self.task_dim = config.get("task_dim", 192)
        self.prior_weight = prior_weight
        self.proposal_std = proposal_std
        self.idm_weight = idm_weight
        self.anchor_weight = anchor_weight
        self.force_weight = force_weight
        self.admittance_deadband_n = admittance_deadband_n
        self.size = config["image_size"]
        self.rgb_mean = torch.tensor(config["pixel_mean"], device=device)[:, None, None]
        self.rgb_std = torch.tensor(config["pixel_std"], device=device)[:, None, None]
        self.mean = torch.tensor(config["action_mean"], device=device)
        self.std = torch.tensor(config["action_std"], device=device)
        if self.v3:
            self.state_mean = torch.tensor(config["state_mean"], device=device)
            self.state_std = torch.tensor(config["state_std"], device=device)

    def _normalize_rgb(self, rgb):
        return (rgb.to(self.device) - self.rgb_mean) / self.rgb_std

    def _normalize_state(self, proprio, pad_force=None, wrist_wrench=None):
        state = build_robot_state(proprio, pad_force, wrist_wrench, modality=self.modality).to(self.device)
        return (state - self.state_mean) / self.state_std

    def encode(self, images):
        with torch.inference_mode(), _inference_autocast(self.device):
            rgb = torch.as_tensor(images, device=self.device).permute(0, 3, 1, 2).float() / 255
            rgb = F.interpolate(rgb, size=(self.size, self.size), mode="bilinear",
                                align_corners=False, antialias=True)
            rgb = self._normalize_rgb(rgb)
            return self.model.encode({"pixels": rgb[:, None]})["emb"][:, 0].float()

    def encode_observations(self, pixels, pixels_wrist, proprio, pad_force=None, wrist_wrench=None,
                            init_obs=None, depth_m_wrist=None):
        """Encode a frame or trajectory relative to its initial observation."""
        with torch.inference_mode(), _inference_autocast(self.device):
            wrist_only = self.camera_mode != "dual"
            rgbd = self.camera_mode == "wrist_rgbd"
            if rgbd and depth_m_wrist is None:
                raise ValueError("wrist_rgbd requires depth_m_wrist")
            if (pixels_wrist if wrist_only else pixels).ndim == 3:
                if rgbd:
                    depth_m_wrist = depth_m_wrist[None]
                if not wrist_only:
                    pixels = pixels[None]
                pixels_wrist = pixels_wrist[None]
                proprio = proprio[None]
                pad_force = pad_force[None] if pad_force is not None else None
                wrist_wrench = wrist_wrench[None] if wrist_wrench is not None else None

            embeddings = []
            for start in range(0, len(pixels_wrist if wrist_only else pixels), 16):
                frames = slice(start, start + 16)
                wrist = self._normalize_rgb(resize_wrist(pixels_wrist[frames]))
                crop = wrist if wrist_only else self._normalize_rgb(resize_fixed_crop(pixels[frames]))
                state = self._normalize_state(proprio[frames],
                                              pad_force[frames] if pad_force is not None else None,
                                              wrist_wrench[frames] if wrist_wrench is not None else None)
                if init_obs is None:
                    init_obs = dict(crop0=crop[:1], norm_state0=state[:1])
                extra = ()
                if rgbd:
                    depth = resize_depth(depth_m_wrist[frames]).to(self.device)
                    extra = (depth[None],)
                z = self.model.encode_multimodal(crop[None], init_obs["crop0"], wrist[None],
                                                 state[None], init_obs["norm_state0"], *extra)
                embeddings.append(z[0].float())
            return torch.cat(embeddings)

    def make_init_context(self, sample0):
        if self.camera_mode != "dual":
            crop0 = self._normalize_rgb(resize_wrist(sample0["pixels_wrist"][None]))
        else:
            crop0 = self._normalize_rgb(resize_fixed_crop(sample0["pixels"][None]))
        state0 = self._normalize_state(sample0["proprio"], sample0.get("fingerpad_normal_force"),
                                       sample0.get("wrist_wrench"))[None]
        return dict(crop0=crop0, norm_state0=state0)

    def encode_step(self, sample, init_ctx):
        if not self.v3:
            return self.encode(sample["pixels"][None])
        pixels = None if self.camera_mode != "dual" else sample["pixels"]
        return self.encode_observations(pixels, sample["pixels_wrist"], sample["proprio"],
                                        sample.get("fingerpad_normal_force"), sample.get("wrist_wrench"), init_ctx,
                                        sample.get("depth_m_wrist"))

    def get_action(self, info, horizon=1, prefix_actions=None):
        """Propose pre-tanh actions after rolling through the unexecuted prefix."""
        with torch.inference_mode(), _inference_autocast(self.device):
            if not self.v3:
                return torch.zeros(len(info["history"]), horizon, 7, dtype=torch.float32, device=self.device)

            z = info["history"].to(self.device)
            past = info["past"].to(self.device)
            goals = info["targets"].to(self.device)
            if self.anchor_weight and "anchor" in info:
                shift = z[:, -1, :self.task_dim] - info["anchor"].to(self.device)
                goals = goals + self.anchor_weight * shift[:, None]
            step_offset = 0
            if prefix_actions is not None and prefix_actions.shape[1] > 0:
                step_offset = prefix_actions.shape[1]
                controls = torch.cat((past, prefix_actions.to(self.device).tanh()), dim=1)
                act_emb = self.model.action_encoder((controls - self.mean) / self.std)
                for t in range(step_offset):
                    pred = self.model.predict(z, act_emb[:, t:t + HISTORY])[:, -1:]
                    z = torch.cat((z[:, 1:], pred), dim=1)
                past = controls[:, -(HISTORY - 1):]

            proposals = []
            for s in range(horizon):
                goal_idx = min(step_offset + s + 2, goals.shape[1] - 1)
                u = self.model.propose_pre_tanh(z[:, -1], goals[:, goal_idx]).float().clamp(-2.5, 2.5)
                proposals.append(u)
                controls = torch.cat((past, u[:, None].tanh()), dim=1)
                act_emb = self.model.action_encoder((controls - self.mean) / self.std)
                pred = self.model.predict(z, act_emb[:, -HISTORY:])[:, -1:]
                z = torch.cat((z[:, 1:], pred), dim=1)
                past = controls[:, -(HISTORY - 1):]
            return torch.stack(proposals, dim=1)

    def predict_steps(self, info, candidates):
        """Yield the next embeddings, flattened over batch and candidate."""
        batch, samples, horizon, dim = candidates.shape
        z = info["history"].flatten(0, 1)
        # Past controls connect the observed frames. Each candidate supplies
        # exactly one new control per predicted next frame.
        controls = torch.cat((info["past"], candidates.tanh()), dim=2)
        controls = controls.reshape(batch * samples, -1, dim)
        embedded = self.model.action_encoder((controls - self.mean) / self.std)
        for t in range(horizon):
            pred = self.model.predict(z, embedded[:, t:t + HISTORY])[:, -1:]
            yield pred[:, 0]
            z = torch.cat((z[:, 1:], pred), dim=1)

    def _force_penalty(self, info, actions):
        if "force_push_world" not in info or not self.force_weight:
            return 0.
        force = torch.as_tensor(info["force_push_world"], device=actions.device, dtype=actions.dtype)
        if force.ndim == 2:
            force = force[:, None]
        norm = force.norm(dim=-1, keepdim=True)
        direction = torch.where(norm > self.admittance_deadband_n, force / norm.clamp_min(1e-8), 0.)
        push = (actions[..., :3] * direction.unsqueeze(-2)).sum(-1)
        return self.force_weight * push.relu().square().mean(-1)

    def get_cost(self, info, candidates):
        with torch.inference_mode(), _inference_autocast(self.device):
            goals = info["targets"].flatten(0, 1)
            lat_cost = goals.new_zeros(len(goals))
            if not self.v3:
                for t, prediction in enumerate(self.predict_steps(info, candidates)):
                    lat_cost += (prediction - goals[:, t]).square().mean(-1)
                return lat_cost.reshape(candidates.shape[:2]).float() + self._force_penalty(info, candidates.tanh())

            horizon = candidates.shape[2]
            actions = candidates.tanh()
            z_prev = info["history"].flatten(0, 1)[:, -1]
            if self.anchor_weight and "anchor" in info:
                shift = z_prev[:, :self.task_dim] - info["anchor"].flatten(0, 1)
                goals = goals + self.anchor_weight * shift[:, None]
            use_idm = self.idm_weight != 0
            if use_idm:
                candidates_flat_tanh = actions.flatten(0, 1)
                idm_cost = goals.new_zeros(len(goals))
            w_sum = 0.0
            for t, prediction in enumerate(self.predict_steps(info, candidates)):
                weight = 1.0 + 0.25 * t
                lat_cost += weight * (prediction[:, :self.task_dim] - goals[:, t]).square().mean(-1)
                w_sum += weight
                if use_idm:
                    inferred = self.model.idm_head(torch.cat((z_prev, prediction, prediction - z_prev), dim=-1))
                    idm_cost += (inferred.tanh() - candidates_flat_tanh[:, t]).square().mean(-1)
                    z_prev = prediction
            cost = (lat_cost / max(w_sum, 1.0) + (
                self.idm_weight * idm_cost / max(horizon, 1) if use_idm else 0.0
            )).reshape(candidates.shape[:2])
            if self.prior_weight > 0:
                if "prior_tanh" in info:
                    prior = info["prior_tanh"][:, 0]
                else:
                    base_info = {key: value[:, 0] for key, value in info.items()}
                    prior = self.get_action(base_info, horizon=horizon, prefix_actions=None).tanh()
                cost += self.prior_weight * (actions - prior[:, None]).square().mean(dim=(-1, -2))
            if horizon > 1:
                cost += 0.02 * (actions[:, :, 1:] - actions[:, :, :-1]).square().mean(dim=(-1, -2))
            return cost.float() + self._force_penalty(info, actions)


def select_target_window(z_curr_task, targets, cursor, horizon, stalled_steps=0):
    """Match the current task embedding to the reference and select future targets."""
    dists = (targets - z_curr_task).square().mean(dim=-1)
    lo = 0 if stalled_steps >= 18 else max(0, cursor - 20)
    hi = min(len(targets) - 1, cursor + 6)
    idx = torch.arange(lo, hi + 1, device=targets.device)
    hysteresis = 0.02 * ((cursor - idx).clamp_min(0).float() / 20.0) - 1e-3 * (idx - lo).float()
    matched = int(idx[(dists[lo:hi + 1] + hysteresis).argmin()].item())

    # Small latent differences during a stationary hold still allow progress.
    next_k = min(len(targets) - 1, cursor + 1)
    ref_delta = (targets[next_k] - targets[cursor]).square().mean()
    if matched > cursor:
        new_cursor = matched
    elif ref_delta <= 0.02 and dists[next_k] <= dists[matched] + 0.02:
        new_cursor = next_k
    else:
        new_cursor = matched
    times = torch.arange(new_cursor + 1, new_cursor + 1 + horizon, device=targets.device)
    return new_cursor, times.clamp_max(len(targets) - 1), float(dists[new_cursor].item())


def advance_target_cursor(z_curr_task, targets, cursor, horizon, *, t_close=115, sample=None, state=None,
                          use_tactile=True, forward_snap: bool = False):
    """Advance one reference frame at a time, with holds and retries around grasping."""
    dists = (targets - z_curr_task).square().mean(dim=-1)
    end = len(targets) - 1
    next_k = min(end, cursor + 1)
    if state is None:
        state = {}
    proprio = sample["proprio"] if sample is not None else ()
    grip_width = float(proprio[-2]) if len(proprio) >= 9 else 0.08
    if use_tactile:
        pad_force = sample["fingerpad_normal_force"] if sample is not None else np.zeros(2, dtype=np.float32)
        pad_total = float(np.sum(pad_force))
        both_pads = bool(pad_force[0] > 0.5 and pad_force[1] > 0.5)
        wait_for_grasp = not both_pads and pad_total < 3.0
        empty_grasp = grip_width < 0.014 and pad_total < 0.5
    else:
        grip_speed = float(proprio[-1]) if len(proprio) >= 9 else 0.0
        settled = abs(grip_speed) < 0.015
        wait_for_grasp = not (0.015 <= grip_width <= 0.055 and settled)
        empty_grasp = grip_width < 0.014 and settled
    if cursor == t_close - 1 and dists[next_k] > dists[cursor] + 0.02 and state.get("align_wait", 0) < 15:
        state["align_wait"] = state.get("align_wait", 0) + 1
        new_cursor = cursor
    elif cursor == min(end, t_close + 22) and wait_for_grasp and state.get("grasp_wait", 0) < 20:
        state["grasp_wait"] = state.get("grasp_wait", 0) + 1
        new_cursor = cursor
    else:
        new_cursor = next_k

    reset = False
    if sample is not None and new_cursor >= t_close + 15 and empty_grasp:
        state["empty_closed"] = state.get("empty_closed", 0) + 1
        if state["empty_closed"] >= 6 and state.get("retries", 0) < 2:
            new_cursor = max(0, t_close - 55)
            state["empty_closed"] = 0
            state["align_wait"] = 0
            state["grasp_wait"] = 0
            state["retries"] = state.get("retries", 0) + 1
            reset = True
    else:
        state["empty_closed"] = 0
    if forward_snap and not reset and max(0, t_close - 55) <= new_cursor < t_close - 2:
        hi = min(t_close - 1, new_cursor + 30)
        best_k = new_cursor + int(dists[new_cursor:hi + 1].argmin().item())
        if best_k > new_cursor and dists[best_k].item() < dists[new_cursor].item() - 0.10:
            new_cursor = best_k
    times = torch.arange(new_cursor + 1, new_cursor + 1 + horizon, device=targets.device).clamp_max(end)
    return new_cursor, times, reset


def _estimate_t_close(f, length):
    if "action" in f:
        closing = f["action"][:length, 6] > 0
        if "expert_mask" in f:
            mask = np.asarray(f["expert_mask"], dtype=bool).reshape(-1)
            closing = closing[:len(mask)] & mask[:len(closing)]
        starts = np.flatnonzero(closing[:-2] & closing[1:-1] & closing[2:])
        if starts.size:
            return int(starts[0])
    return int(0.58 * (length - 1))


def _encode_reference(path, cost, previews=None):
    with h5py.File(path, "r") as f:
        if f.attrs.get("split") != "train" or not f.attrs.get("success", False):
            raise ValueError("目标参考必须来自成功的训练回合。")
        images = f.get("obs/pixels") if cost.camera_mode != "dual" else f["obs/pixels"]
        if cost.v3:
            targets = cost.encode_observations(images, f["obs/pixels_wrist"], f["obs/proprio"],
                                               f.get("obs/fingerpad_normal_force"), f.get("obs/wrist_wrench"),
                                               None, f.get("obs/depth_m_wrist"))
            targets = targets[:, :cost.task_dim]
        else:
            targets = torch.cat([cost.encode(images[i:i+8]) for i in range(0, len(images), 8)])
        if previews is not None:
            previews.append((images if images is not None else f["obs/pixels_wrist"])[:, ::2, ::2, :])
        return targets, _estimate_t_close(f, len(targets))


def _roots(data_root):
    if isinstance(data_root, (str, Path)):
        return [Path(data_root)]
    return [Path(root) for root in data_root]


def _training_references(data_root, robot=None, *, require_expert=False):
    """Choose the embodiment before restricting the bank to neutral placements."""
    matches, experts, successes = [], [], []
    for root in _roots(data_root):
        manifest = root / "manifest.csv"
        if manifest.is_file():
            with manifest.open(newline="") as stream:
                paths = [root / row["path"] for row in csv.DictReader(stream)
                         if row["split"] == "train" and row["success"].lower() in ("true", "1")]
        else:
            paths = sorted((root / "episodes").glob("ep_*.h5"))
        for path in paths:
            if not path.is_file():
                continue
            with h5py.File(path, "r") as f:
                attrs = f.attrs
                if (attrs.get("split") != "train" or not attrs.get("success", False)
                        or not attrs.get("quality_passed", True)
                        or (require_expert and attrs.get("protocol") != "expert")):
                    continue
                entry = (path, attrs.get("scene"), attrs.get("placement_xy_mm_yaw_deg_height_mm"))
                successes.append(entry)
                if attrs.get("protocol", "expert") == "expert":
                    experts.append(entry)
                    if robot is None or attrs.get("robot", "Panda") == robot:
                        matches.append(entry)
    return matches or experts or successes


def _reference_groups(root, robot=None):
    """Pick the most centered expert per scene and yaw, keeping the first on ties."""
    groups = {0: {}, 10: {}}
    scenes = {f"door{i:02d}" for i in range(1, 7)}
    distances = {}
    for path, scene, placement in _training_references(root, robot, require_expert=True):
        if scene not in scenes or np.shape(placement) != (4,):
            continue
        dx, dy, yaw, dh = placement
        if yaw not in groups:
            continue
        distance = abs(dx) + abs(dy) + abs(dh)
        if distance < distances.get((yaw, scene), float("inf")):
            distances[yaw, scene] = distance
            groups[yaw][scene] = path
    return groups


def build_reference_bank(data_root, cost, *, previews=None, default=None, robot=None):
    """Use at most one successful training expert per scene and yaw."""
    groups = _reference_groups(data_root, robot)
    if sum(map(len, groups.values())) < 2:
        default = default or _roots(data_root)[0] / "episodes/ep_000000.h5"
        path = _default_reference(default, robot, data_root)
        return [_encode_reference(path, cost, previews)]

    bank = []
    for yaw, group in groups.items():
        if not group:
            continue
        print(f"Reference yaw {yaw}° | {', '.join(sorted(group))}", flush=True)
        episodes = [_encode_reference(path, cost, previews if i == 0 else None)
                    for i, path in enumerate(group.values())]
        before = min(t for _, t in episodes)
        if before == 0 and any(t > 0 for _, t in episodes):
            # Keep a reset frame even when one demonstration closes immediately.
            before = 1
        after = min(len(z) - t for z, t in episodes)
        # Align closing frames without cropping away the actual reset observation.
        aligned = []
        for i, (z, t) in enumerate(episodes):
            approach = np.linspace(0, t, before + 1).round().astype(int)[:-1]
            indices = np.r_[approach, np.arange(t, t + after)]
            aligned.append(z[indices])
            if previews is not None and i == 0:
                previews[-1] = previews[-1][indices]
        bank.append((torch.stack(aligned).mean(0), before))
    return bank


def _reference_distances(z0_task, bank):
    """Squared distances between the live and reference reset task embeddings."""
    starts = torch.stack([targets[0] for targets, _ in bank])
    return (starts - z0_task).square().sum(-1)


def _default_reference(default, robot=None, data_roots=None):
    roots = data_roots or default.parent.parent
    candidates = _training_references(roots, robot)
    if not candidates:
        raise ValueError(f"没有找到成功的训练回合：{roots}")

    def rank(entry):
        path, _, placement = entry
        distance = np.abs(placement).sum() if placement is not None else float("inf")
        return path != default, distance

    return min(candidates, key=rank)[0]


def control_paths(reference, checkpoint, *, defer_reference=False):
    data_roots = (JAKA_DATA, DATA, MULTI_DATA, SCENE_DATA, JAKA_V2_DATA)
    reference_path = Path("episodes/ep_000000.h5")
    data_root = next((root for path in (reference, checkpoint) if path is not None
                      for root in data_roots if path.resolve().is_relative_to(root)), None)
    if data_root is None and checkpoint is not None:
        data_root = next((root for root in checkpoint.resolve().parents if (root / "episodes").is_dir()), None)
    if data_root is None:
        if any((JAKA_DATA / "episodes").glob("ep_*.h5")):
            data_root = JAKA_DATA
        else:
            data_root = next((root for root in data_roots[1:] if (root / reference_path).is_file()), DATA)
    if checkpoint is None:
        rows = records(data_root)
        if not rows:
            raise ValueError(f"没有找到训练回合 {data_root / 'episodes'}，请指定 --checkpoint 和 --reference。")
        signature = dataset_id([dict(row, root=data_root) for row in rows])
        checkpoints = data_root / "full"
        v3_checkpoint = checkpoints / f"{signature}-v3-s1000" / "best.pt"
        if data_root in (JAKA_DATA, JAKA_V2_DATA):
            mode = "wrist_rgbd" if data_root == JAKA_V2_DATA else "wrist_only"
            wrist_checkpoints = checkpoints.glob(f"{signature}-v3-s1000*{mode}*/best.pt")
            checkpoint = max((path for path in wrist_checkpoints if path.is_file()),
                             key=lambda path: (path.stat().st_mtime_ns, path), default=v3_checkpoint)
        else:
            legacy_checkpoint = checkpoints / f"{signature}-s1000" / "best.pt"
            candidates = (v3_checkpoint, legacy_checkpoint)
            checkpoint = next((path for path in candidates if path.is_file()), v3_checkpoint)
    if reference is None:
        reference = data_root / reference_path
        if not defer_reference:
            reference = _default_reference(reference)
    return reference, checkpoint


def _env_options(args, reference, checkpoint, cfg, camera_mode):
    jaka = any(path.resolve().is_relative_to(JAKA_DATA) for path in (reference, checkpoint))
    env_options = dict(JAKA_ENV_OPTIONS) if jaka else dict(door_hand="left", wrist_gaze_init=False)
    env_options["robot"] = "Panda"
    keys = ("robot", "door_hand", "wrist_gaze_init", "right_base_layout", "compliant_osc", "camera_depths")
    if reference.exists() and not all(key in cfg for key in keys):
        with h5py.File(reference, "r") as episode:
            env_options.update({key: episode.attrs[key] for key in keys if key in episode.attrs})
    env_options.update({key: cfg[key] for key in keys if key in cfg})
    if "robot" not in cfg and cfg.get("robots"):
        env_options["robot"] = cfg["robots"][0]
    for key in ("robot", "door_hand", "wrist_gaze_init"):
        if (override := getattr(args, key, None)) is not None:
            env_options[key] = override
    if camera_mode == "wrist_rgbd":
        env_options["camera_depths"] = True
    return env_options


@torch.inference_mode()
def run(args, viewer=None):
    from door_task import make_env

    torch.set_num_threads(2)
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA 不可用，可使用 --device cpu。")
    reference, checkpoint = control_paths(args.reference, args.checkpoint, defer_reference=True)
    if not checkpoint.is_file():
        raise ValueError(f"没有找到 {checkpoint}，请等待首轮完成或指定 --checkpoint。")
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    cfg = saved["config"]
    v3 = cfg.get("version", 2) >= 3
    cameras = (("obs/pixels+obs/pixels_wrist+proprio_tactile", "obs/pixels_wrist+proprio",
                "obs/pixels_wrist+obs/depth_m_wrist+proprio")
               if v3 else ("obs/pixels",))
    if (cfg["history"], cfg["action_dim"]) != (HISTORY, 7) or cfg["camera"] not in cameras:
        raise ValueError("需要本项目的三帧历史、七维动作模型和对应的观测配置。")
    camera_mode = cfg.get("camera_mode", "dual")
    if getattr(args, "wrist_only", False) and camera_mode != "wrist_rgbd":
        camera_mode = "wrist_only"
    if camera_mode == "wrist_only" and not v3:
        raise ValueError("The wrist_only camera mode requires a v3 DoorJEPA checkpoint.")
    wrist_only = camera_mode != "dual"
    reference_root = getattr(args, "reference_root", None)
    roots = ([reference_root] if reference_root else cfg.get("data_roots")) or [reference.parent.parent]
    if args.reference is None:
        reference = Path(roots[0]) / "episodes/ep_000000.h5"
    else:
        roots = [reference.parent.parent]
    env_options = _env_options(args, reference, checkpoint, cfg, camera_mode)
    if args.reference is None:
        reference = _default_reference(reference, env_options["robot"], roots)
        env_options = _env_options(args, reference, checkpoint, cfg, camera_mode)
    if wrist_only and not viewer:
        env_options["wrist_only"] = True
    compliant_osc = env_options.get("compliant_osc", False)
    steps = args.steps if args.steps is not None else (380 if compliant_osc else 300)
    forward_snap = getattr(args, "forward_snap", None)
    if forward_snap is None:
        forward_snap = camera_mode == "wrist_only" and not compliant_osc
    anchor_weight = getattr(args, "anchor_weight", None)
    if anchor_weight is None:
        anchor_weight = 0.0 if wrist_only else 0.5
    mode = getattr(args, "reference_mode", "auto")
    if mode == "auto":
        mode = "bank" if wrist_only and args.reference is None else "single"
    deadband = getattr(args, "admittance_deadband", None)
    if deadband is None:
        deadband = 18.0
        if compliant_osc:
            deadband = 28.0 if env_options["robot"] == "JakaZu5" else 22.0
    model = build_model(cfg)
    model.load_state_dict(saved.pop("model"))
    model = model.to(device).eval()
    if getattr(args, "compile", False):
        cache_root = Path(__file__).resolve().parent / ".cache"
        os.environ.setdefault("TRITON_CACHE_DIR", str(cache_root / "triton"))
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(cache_root / "inductor"))
        model = torch.compile(model)
        # DoorCost calls named methods, which the compiled module forwards unchanged.
        methods = ("encode_multimodal", "predict", "propose_pre_tanh") if v3 else ("encode", "predict")
        for method in methods:
            setattr(model, method, torch.compile(getattr(model, method)))
    cost = DoorCost(model, cfg, device, prior_weight=args.prior_weight,
                    proposal_std=args.proposal_std, idm_weight=args.idm_weight, camera_mode=camera_mode,
                    anchor_weight=anchor_weight, admittance_deadband_n=deadband,
                    force_weight=getattr(args, "force_weight", 0.1))
    use_tactile = not getattr(args, "no_tactile", False) and cost.modality == "full"
    mask_tactile = cost.v3 and cost.modality == "full" and getattr(args, "mask_tactile_input", False)
    mirror_policy = getattr(args, "mirror_policy", False)

    def encoder_sample(sample):
        if mask_tactile:
            return dict(sample, fingerpad_normal_force=np.zeros(2, dtype=np.float32))
        return sample

    previews = [] if viewer else None
    if mode == "bank":
        bank = build_reference_bank(roots, cost, previews=previews, default=reference, robot=env_options["robot"])
    else:
        bank = [_encode_reference(reference, cost, previews)]
    print(f"规划器 {args.planner} | 权重 {checkpoint} | epoch {saved['epoch']} | 参考 {mode} ({len(bank)})", flush=True)
    safety_options = dict(
        max_force_n=getattr(args, "max_force_n", 45.0),
        max_torque_nm=getattr(args, "max_torque_nm", 12.0),
        max_action_delta=getattr(args, "max_action_delta", 0.80),
        deadline_ms=getattr(args, "deadline_ms", 50.0),
        tare_wrench=getattr(args, "tare_wrench", False),
        enable_admittance=getattr(args, "admittance", True),
        admittance_gain_per_n=getattr(args, "admittance_gain", 0.025),
        admittance_deadband_n=deadband,
    )
    results = []
    cancelled = False
    for seed in range(args.seed, args.seed + args.episodes):
        solver = make_door_planner(cost, args.horizon, seed, planner=args.planner,
                                   samples=args.samples, elites=args.elites,
                                   iterations=args.iterations, device=device)
        raw_env = make_env(scene=args.scene, camera_obs=True, training_sensors=True,
                           randomize_placement=True, horizon=steps, seed=seed,
                           **supported_make_env_kwargs(make_env, **env_options))
        mass = getattr(args, "tool_mass_kg", None)
        if mass is None:
            mass = SimDoorAdapter.default_tool_mass_kg(raw_env)
        safety_cfg = SafetyConfig(tool_mass_kg=mass, **safety_options)
        with SimDoorAdapter(env=raw_env, safety=safety_cfg,
                            abort_on_trip=getattr(args, "safety_abort", False),
                            camera_lag_steps=getattr(args, "sim_camera_lag", 0)) as adapter:
            if not env_options.get("camera_depths", True):
                # The legacy HAL reader assumes every RGB camera has a depth stream.
                from door_task.environment import camera_observation
                adapter._training_observation = camera_observation
            raw_sample = adapter.reset()
            # The adapter already applies gravity compensation and optional tare.
            peaks = np.zeros(2)

            def record_wrench(sample):
                if "wrist_wrench" in sample:
                    wrench = np.asarray(sample["wrist_wrench"]).reshape(2, 3)
                    np.maximum(peaks, np.linalg.norm(wrench, axis=1), out=peaks)

            record_wrench(raw_sample)
            init_ctx = None
            cursor = 0
            tracker_state = {}
            recovery = 0
            angle = float(np.rad2deg(raw_env.get_task_state()["door_angle"]))
            def draw(step_count, reference_index, success, terminal):
                viewer.update(raw_sample, preview[reference_index], scene=args.scene,
                              episode=len(results)+1, episodes=args.episodes, seed=seed,
                              step=step_count, steps=steps, epoch=saved["epoch"], angle=angle,
                              threshold=float(np.rad2deg(raw_env.success_angle)), success=success, terminal=terminal)

            past = torch.zeros(HISTORY - 1, 7, device=device)
            warm = None
            max_angle = 0.
            for step in range(steps):
                plan_started = time.perf_counter()
                # Full-state checkpoints were trained on raw sensor readings.
                sample = raw_sample
                if cost.modality != "eef_only" and not safety_cfg.tare_wrench and "wrist_wrench" in sample:
                    sample = dict(sample, wrist_wrench=adapter.raw_wrench)
                if mirror_policy:
                    sample = mirror_door_observation(sample)
                current_sample = encoder_sample(sample)
                if step == 0 and cost.v3:
                    init_ctx = cost.make_init_context(current_sample)
                z_curr = cost.encode_step(current_sample, init_ctx)
                z = z_curr.repeat(HISTORY, 1) if step == 0 else torch.cat((z[1:], z_curr))
                if step == 0:
                    z0_task = z_curr[0, :cost.task_dim] if cost.v3 else z_curr[0]
                    distances = _reference_distances(z0_task, bank)
                    centroid = int(distances.argmin().item())
                    targets, t_close = bank[centroid]
                    if viewer:
                        preview = previews[centroid]
                if cost.v3 and not recovery:
                    cursor, times, reset = advance_target_cursor(
                        z[-1, :cost.task_dim], targets, cursor, args.horizon,
                        t_close=t_close, sample=sample, state=tracker_state, use_tactile=use_tactile,
                        forward_snap=forward_snap,
                    )
                    if reset:
                        recovery = 12
                        if hasattr(solver, "previous_elites"):
                            solver.previous_elites = None
                elif not cost.v3:
                    times = torch.arange(step + 1, step + 1 + args.horizon, device=device)
                    times = times.clamp_max(len(targets) - 1)
                viewer_seconds = 0.0
                if viewer:
                    reference_index = int(times[-1].item())
                    viewer_started = time.perf_counter()
                    if step == 0:
                        draw(0, reference_index, False, False)
                    if not viewer.proceed():
                        cancelled = True
                        break
                    viewer_seconds = time.perf_counter() - viewer_started
                if recovery:
                    action_np = np.array([0., 0.25, 0., 0., 0., 0., -1.], dtype=np.float32)
                    recovery -= 1
                else:
                    info = dict(history=z[None], past=past[None], targets=targets[times][None])
                    if cost.v3:
                        info["anchor"] = targets[cursor][None]
                    if "wrist_wrench" in sample and adapter.guard.force_push_world is not None:
                        push = adapter.guard.force_push_world
                        if mirror_policy:
                            push = push * [-1, 1, 1]
                        info["force_push_world"] = torch.as_tensor(push, dtype=z.dtype, device=device)[None]
                    plan = solver.solve(info, init_action=None if cost.v3 else warm)["actions"]
                    action = plan[0, 0].tanh()
                    if not torch.isfinite(action).all():
                        raise ValueError(f"{args.planner} 产生非有限动作。")
                    action_np = action.detach().cpu().numpy()
                if mirror_policy:
                    action_np = mirror_door_action(action_np)
                elapsed_ms = (time.perf_counter() - plan_started - viewer_seconds) * 1000.0
                adapter.guard.record_plan_time(elapsed_ms)
                raw_sample, done, status = adapter.step(action_np)
                record_wrench(raw_sample)
                executed = status["executed_action"]
                if mirror_policy:
                    executed = mirror_door_action(executed)
                past = torch.cat((past[1:], torch.as_tensor(
                    executed, dtype=past.dtype, device=device,
                )[None]))
                angle = float(np.rad2deg(status["task_state"]["door_angle"]))
                max_angle = max(max_angle, angle)
                if viewer:
                    draw(step+1, reference_index, status["success"], done)
                if status["success"] or done:
                    break
                if not cost.v3:
                    warm = plan[:, 1:]
            if cancelled:
                print(f"已退出，未完成的回合 seed={seed} 不计入成功率。")
                break
            safety = adapter.guard.summary()
            result = dict(seed=seed, steps=step+1, success=bool(status["success"]),
                          robot=env_options["robot"], tool_mass_kg=safety_cfg.tool_mass_kg,
                          max_force_n=float(peaks[0]), max_torque_nm=float(peaks[1]),
                          final_angle_deg=angle, max_angle_deg=max_angle,
                          mean_plan_ms=round(safety["mean_plan_ms"], 2),
                          p95_plan_ms=round(safety["p95_plan_ms"], 2),
                          overruns=safety["overruns"], clamped_steps=safety["clamped_steps"],
                          centroid=centroid, centroid_distances_sq=distances.tolist(),
                          admittance_steps=safety.get("admittance_steps", 0),
                          force_trips=safety["force_trips"], workspace_trips=safety["workspace_trips"])
            print(json.dumps(result), flush=True)
            results.append(result)
    print(f"开门成功 {sum(r['success'] for r in results)}/{len(results)}")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(dict(checkpoint=str(checkpoint), epoch=saved["epoch"],
                                              settings=dict(vars(args), reference=reference, reference_mode=mode,
                                                            steps=steps, admittance_deadband=deadband,
                                                            robot=env_options["robot"], tool_mass_kg=safety_cfg.tool_mass_kg,
                                                            anchor_weight=anchor_weight, forward_snap=forward_snap),
                                              results=results, cancelled=cancelled), default=str, indent=2)+"\n")

    if viewer and not cancelled:
        viewer.proceed(finished=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="默认使用参考数据集、种子1000的 best.pt")
    parser.add_argument("--robot", choices=("Panda", "JakaZu5"))
    parser.add_argument("--reference-root", type=Path)
    parser.add_argument("--reference", type=Path, help="默认优先使用成功的训练回合 ep_000000.h5")
    parser.add_argument("--scene", choices=SCENES, default="door01")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--compile", action="store_true", help="使用 torch.compile 加速世界模型推理")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=3000)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--planner", choices=("icem", "cem", "actor"), default="icem",
                        help="默认 iCEM，可选择原 CEM 或直接执行 actor 提议")
    parser.add_argument("--prior-weight", type=float, default=1.2)
    parser.add_argument("--proposal-std", type=float, default=0.04)
    parser.add_argument("--idm-weight", type=float, default=0.5)
    parser.add_argument("--reference-mode", choices=("auto", "single", "bank"), default="auto")
    parser.add_argument("--forward-snap", action=argparse.BooleanOptionalAction)
    parser.add_argument("--anchor-weight", type=float)
    parser.add_argument("--force-weight", type=float, default=0.1)
    parser.add_argument("--admittance", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--admittance-gain", type=float, default=0.025)
    parser.add_argument("--admittance-deadband", type=float)
    parser.add_argument("--tool-mass-kg", type=float)
    parser.add_argument("--wrist-only", action="store_true")
    parser.add_argument("--mirror-policy", action="store_true")
    parser.add_argument("--door-hand", choices=("left", "right"))
    parser.add_argument("--wrist-gaze-init", action=argparse.BooleanOptionalAction)
    parser.add_argument("--no-tactile", action="store_true",
                        help="禁用指垫触觉判据，仅靠夹爪开度与开合速度判断抓稳/空夹")
    parser.add_argument("--mask-tactile-input", "--zero-missing-tactile", action="store_true",
                        help="将 full 模型的实时指垫触觉输入置零")
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--elites", type=int, default=6)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--sim-camera-lag", type=int, default=0, help="模拟相机传输延迟步数")
    parser.add_argument("--tare-wrench", action="store_true", help="回合重置时对腕部六维力传感器去皮归零")
    parser.add_argument("--max-force-n", type=float, default=45.0, help="腕部合力安全告警阈值（N）")
    parser.add_argument("--max-torque-nm", type=float, default=12.0, help="腕部合力矩安全告警阈值（N·m）")
    parser.add_argument("--max-action-delta", type=float, default=0.80, help="连续控制轴每步最大动作变化率限制")
    parser.add_argument("--deadline-ms", type=float, default=50.0, help="20 Hz 控制周期规划耗时预算（ms）")
    parser.add_argument("--safety-abort", action="store_true",
                        help="安全阈值触发时立即终止回合（实机默认开启，仿真默认仅统计告警）")
    parser.add_argument("--gui", action="store_true", help="打开实时控制窗口；空格暂停或继续，Esc 退出")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if ((args.steps is not None and args.steps < 1)
            or min(args.episodes, args.horizon, args.iterations) < 1 or args.seed < 0):
        parser.error("步数、回合、规划时域和迭代数必须为正，种子非负。")
    if not 2 <= args.elites <= args.samples:
        parser.error("需要 2 <= elites <= samples。")
    if args.tool_mass_kg is not None and (not np.isfinite(args.tool_mass_kg) or args.tool_mass_kg < 0):
        parser.error("--tool-mass-kg must be finite and nonnegative.")
    if args.sim_camera_lag < 0:
        parser.error("--sim-camera-lag 必须非负。")
    for name in ("max_force_n", "max_torque_nm", "max_action_delta", "deadline_ms"):
        value = getattr(args, name)
        if not np.isfinite(value) or value <= 0:
            parser.error(f"--{name.replace('_', '-')} 必须为有限正数。")
    if args.gui:
        from cem_viewer import CEMViewer
        with CEMViewer(args.planner) as viewer:
            run(args, viewer)
    else:
        run(args)
