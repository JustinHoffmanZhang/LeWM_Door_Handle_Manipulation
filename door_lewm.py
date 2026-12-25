"""Multi-modal Door LeWM and offline exploration data collection."""

import inspect
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from lewm.module import ARPredictor, Embedder, MLP

HISTORY = 3
ROLLOUT = 5
IMAGE_SIZE = 112
CROP_Y = slice(16, 192)
CROP_X = slice(32, 208)
TASK_DIM = 192
KIN_DIM = 64
TOTAL_DIM = 256
STATE_DIM = 33
CAMERA_MODES = ("dual", "wrist_only", "wrist_rgbd")
MODALITIES = {"full": STATE_DIM, "no_tactile": 31, "rgb_proprio": 25, "eef_only": 11}
# Columns of the full state used by each modality, also used for cached data and weight transfer.
STATE_COLUMNS = {
    "full": tuple(range(STATE_DIM)),
    "no_tactile": (*range(25), *range(27, 33)),
    "rgb_proprio": tuple(range(25)),
    "eef_only": tuple(range(14, 25)),
}
_WRENCH_SIGNS = (-1, 1, 1, 1, -1, -1)
_JOINT_SIGNS = (-1, 1, -1, 1, -1, 1, -1)
_FULL_STATE_SIGNS = (
    *_JOINT_SIGNS, *_JOINT_SIGNS,
    -1, 1, 1,                 # EEF position
    1, -1, -1, -1, 1, 1,      # EEF rotation columns
    1, 1, 1, 1,               # Gripper and pad force
    *_WRENCH_SIGNS,
)
_STATE_NEGATED_COLUMNS = {
    modality: tuple(i for i, column in enumerate(columns) if _FULL_STATE_SIGNS[column] == -1)
    for modality, columns in STATE_COLUMNS.items()
}
PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)
EXPLORE_VERSION = "explore-v1"


def _require_features(values, size, name):
    if not values.ndim or values.shape[-1] != size:
        raise ValueError(f"{name} must have {size} features on the last axis.")


def _negate_columns(values, columns):
    if torch.is_tensor(values):
        result = values.clone(memory_format=torch.contiguous_format)
    else:
        result = values.copy(order="C")
    result[..., columns] = -values[..., columns]
    return result


def _flip(values, axis):
    if torch.is_tensor(values):
        return torch.flip(values, dims=(axis,)).contiguous()
    return np.ascontiguousarray(np.flip(values, axis=axis))


def mirror_door_action(action) -> np.ndarray | torch.Tensor:
    """Reflect translations and axial rotations across the sagittal plane."""
    _require_features(action, 7, "Action")
    return _negate_columns(action, (0, 4, 5))


def mirror_door_observation(sample: dict) -> dict:
    """Reflect RGB, depth, proprioception and force readings in a new sample."""
    mirrored = dict(sample)
    for key in ("pixels", "pixels_wrist"):
        if (pixels := sample.get(key)) is not None:
            mirrored[key] = _flip(pixels, -2)
    for key in ("depth_m", "depth_m_wrist"):
        if (depth := sample.get(key)) is not None:
            axis = -2 if depth.ndim >= 3 and depth.shape[-1] == 1 else -1
            if isinstance(depth, np.ndarray):
                mirrored[key] = np.flip(depth, axis=axis).copy(order="C")
            else:
                mirrored[key] = _flip(depth, axis)
    if (proprio := sample.get("proprio")) is not None:
        if proprio.ndim and proprio.shape[-1] == 9:
            columns = (0, 4, 5)
        elif proprio.ndim and proprio.shape[-1] == 21:
            columns = (-9, -5, -4)
        elif proprio.ndim and proprio.shape[-1] >= 23:
            columns = (0, 2, 4, 6, 7, 9, 11, 13, 14, 18, 19)
        else:
            raise ValueError("Proprio must have 9, 21 or at least 23 features on the last axis.")
        mirrored["proprio"] = _negate_columns(proprio, columns)
    if (pad_force := sample.get("fingerpad_normal_force")) is not None:
        _require_features(pad_force, 2, "Fingerpad normal force")
        mirrored["fingerpad_normal_force"] = _flip(pad_force, -1)
    if (wrench := sample.get("wrist_wrench")) is not None:
        _require_features(wrench, 6, "Wrist wrench")
        mirrored["wrist_wrench"] = _negate_columns(wrench, (0, 4, 5))
    return mirrored


def mirror_robot_state(state, modality="full") -> np.ndarray | torch.Tensor:
    """Reflect the features produced by build_robot_state for this modality."""
    if modality not in MODALITIES:
        raise ValueError(f"Unknown robot state modality {modality!r}.")
    _require_features(state, MODALITIES[modality], "Robot state")
    mirrored = _negate_columns(state, _STATE_NEGATED_COLUMNS[modality])
    if modality == "full":
        mirrored[..., 25:27] = state[..., (26, 25)]
    return mirrored


def supported_make_env_kwargs(make_env_fn, **optional_kwargs) -> dict:
    """Keep optional arguments accepted by the environment factory."""
    def keyword_parameters(fn):
        params = inspect.signature(fn).parameters.values()
        names = {p.name for p in params if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
        return names, any(p.kind == p.VAR_KEYWORD for p in params)

    names, variadic = keyword_parameters(make_env_fn)
    if variadic and getattr(make_env_fn, "__module__", "").startswith("door_task"):
        from door_task.environment import DoorHandleEnv

        init_names, variadic = keyword_parameters(DoorHandleEnv.__init__)
        names.update(init_names)
    return {key: value for key, value in optional_kwargs.items() if variadic or key in names}


def quat_xyzw_to_rot6d(quat):
    """Return the first two rotation columns in column order."""
    if quat.dtype not in (torch.float32, torch.float64):
        quat = quat.float()
    x, y, z, w = (quat / quat.norm(dim=-1, keepdim=True).clamp_min(1e-8)).unbind(-1)
    return torch.stack((
        1 - 2 * (y*y + z*z), 2 * (x*y + z*w), 2 * (x*z - y*w),
        2 * (x*y - z*w), 1 - 2 * (x*x + z*z), 2 * (y*z + x*w),
    ), dim=-1)


def build_robot_state(proprio, pad_force=None, wrist_wrench=None, modality="full"):
    if modality not in MODALITIES:
        raise ValueError(f"Unknown robot state modality {modality!r}.")
    proprio = torch.as_tensor(proprio, dtype=torch.float32)
    size = proprio.shape[-1]
    if modality == "eef_only":
        if size not in (9, 21) and size < 23:
            raise ValueError(f"eef_only expects 9, 21 or at least 23 proprio features, got {size}.")
        return torch.cat((proprio[..., -9:-6], quat_xyzw_to_rot6d(proprio[..., -6:-2]),
                          proprio[..., -2:]), dim=-1)
    if size < 23:
        raise ValueError(f"{modality} expects at least 23 proprio features, got {size}.")
    parts = [proprio[..., :17], quat_xyzw_to_rot6d(proprio[..., 17:21]), proprio[..., 21:23]]
    if modality == "full":
        if pad_force is None:
            raise ValueError("full robot state requires fingerpad_normal_force.")
        pad_force = torch.as_tensor(pad_force, dtype=torch.float32, device=proprio.device)
        parts.append(pad_force.clamp_min(0).log1p())
    if modality in ("full", "no_tactile"):
        if wrist_wrench is None:
            raise ValueError(f"{modality} robot state requires wrist_wrench.")
        wrist_wrench = torch.as_tensor(wrist_wrench, dtype=torch.float32, device=proprio.device)
        parts.append((wrist_wrench / 10.0).asinh())
    return torch.cat(parts, dim=-1)


def _resize_rgb(pixels, crop):
    if isinstance(pixels, np.ndarray) and any(stride < 0 for stride in pixels.strides):
        pixels = np.ascontiguousarray(pixels)
    pixels = torch.as_tensor(pixels)
    if crop and max(pixels.shape[-3:-1]) > IMAGE_SIZE:
        pixels = pixels[..., CROP_Y, CROP_X, :]
    h, w, _ = pixels.shape[-3:]
    rgb = pixels.reshape(-1, h, w, 3).permute(0, 3, 1, 2).float().div_(255)
    if (h, w) != (IMAGE_SIZE, IMAGE_SIZE):
        rgb = F.interpolate(rgb, (IMAGE_SIZE, IMAGE_SIZE), mode="bilinear",
                            align_corners=False, antialias=True).clamp_(0, 1)
    return rgb.reshape(*pixels.shape[:-3], 3, IMAGE_SIZE, IMAGE_SIZE)


def resize_fixed_crop(pixels):
    return _resize_rgb(pixels, crop=True)


def resize_wrist(pixels_wrist):
    return _resize_rgb(pixels_wrist, crop=False)


def resize_depth(depth_m):
    """Convert native wrist depth in metres to unit-range NCHW without changing the source."""
    if isinstance(depth_m, np.ndarray):
        depth_m = np.ascontiguousarray(depth_m)
    depth = torch.as_tensor(depth_m, dtype=torch.float32)
    if depth.ndim >= 3 and depth.shape[-1] == 1:
        depth = depth.squeeze(-1)
    clean = depth.nan_to_num(nan=2.5, posinf=2.5, neginf=2.5).clamp_(0.02, 2.5).sub_(0.02).div_(2.48)
    resized = F.interpolate(clean.reshape(-1, 1, *depth.shape[-2:]), (IMAGE_SIZE, IMAGE_SIZE),
                            mode="bilinear", align_corners=False)
    return resized.reshape(*depth.shape[:-2], 1, IMAGE_SIZE, IMAGE_SIZE)


def normalize_rgb(rgb):
    return (rgb - rgb.new_tensor(PIXEL_MEAN)[:, None, None]) / rgb.new_tensor(PIXEL_STD)[:, None, None]


def _camera_perturbation(rgb, translation, degrees, scale_delta):
    batch, frames, channels, height, width = rgb.shape
    angle = rgb.new_empty(batch).uniform_(-degrees, degrees).deg2rad()
    scale = rgb.new_empty(batch).uniform_(1 - scale_delta, 1 + scale_delta)
    shift = rgb.new_empty(batch, 2).uniform_(-translation, translation)
    cos, sin = angle.cos() * scale, angle.sin() * scale
    theta = torch.stack((cos, -sin, shift[:, 0], sin, cos, shift[:, 1]), dim=-1)
    # Stack time into channels so the entire clip shares one sampling grid.
    flat = rgb.reshape(batch, frames * channels, height, width)
    grid = F.affine_grid(theta.reshape(batch, 2, 3), flat.shape, align_corners=False)
    flat = F.grid_sample(flat, grid, mode="bilinear", padding_mode="border", align_corners=False)

    center = rgb.new_empty(batch, 2, 1, 1).uniform_(-1, 1)
    sigma = rgb.new_empty(batch, 1, 1).uniform_(0.15, 0.40)
    amplitude = rgb.new_empty(batch, 1, 1).uniform_(0.08, 0.28)
    amplitude *= torch.rand_like(amplitude) < 0.5
    y, x = torch.meshgrid(torch.linspace(-1, 1, height, device=rgb.device, dtype=rgb.dtype),
                          torch.linspace(-1, 1, width, device=rgb.device, dtype=rgb.dtype), indexing="ij")
    distance = (torch.stack((x, y)) - center).square().sum(dim=1)
    flat = flat + (amplitude * (-distance / (2 * sigma.square())).exp())[:, None]

    blur = torch.rand(batch, 1, 1, 1, device=rgb.device) < 0.3
    blurred = F.avg_pool2d(flat, kernel_size=3, stride=1, padding=1, count_include_pad=False)
    noise_sigma = rgb.new_empty(batch, 1, 1, 1).uniform_(0, 0.025)
    noisy = torch.where(blur, blurred, flat) + torch.randn_like(flat) * noise_sigma
    return noisy.reshape_as(rgb), grid


def _augment_depth(depth_seq, grid):
    # Reuse the RGB clip's grid, with time stacked into channels as above.
    depth = F.grid_sample(depth_seq.flatten(1, 2), grid, mode="bilinear", padding_mode="border",
                          align_corners=False).reshape_as(depth_seq)
    scale = depth.new_empty(len(depth), 1, 1, 1, 1).uniform_(0.985, 1.015)
    bias = torch.empty_like(scale).uniform_(-0.005, 0.005)
    sigma = torch.empty_like(scale).uniform_(0, 0.006)
    depth = depth * scale + bias + torch.randn_like(depth) * sigma
    dropout = (torch.rand_like(scale) < 0.3) & (torch.rand_like(depth) < 0.01)
    return depth.masked_fill_(dropout, 0).clamp_(0, 1)


def _camera_cutout(rgb):
    batch, _, _, height, width = rgb.shape
    shape = (batch, 1, 1)
    h = torch.randint(8, 19, shape, device=rgb.device).clamp_max(height)
    w = torch.randint(8, 19, shape, device=rgb.device).clamp_max(width)
    top = (torch.rand(shape, device=rgb.device) * (height - h + 1)).long()
    left = (torch.rand(shape, device=rgb.device) * (width - w + 1)).long()
    y = torch.arange(height, device=rgb.device)[None, :, None]
    x = torch.arange(width, device=rgb.device)[None, None, :]
    cutout = ((y >= top) & (y < top + h) & (x >= left) & (x < left + w)
              & (torch.rand(shape, device=rgb.device) < 0.3))
    return rgb.masked_fill(cutout[:, None, None], 0)


def augment_rgb_triplet(crop_seq, crop0, wrist_seq, sim2real=False, wrist_only=False, depth_seq=None):
    batch = crop_seq.shape[0]
    gain = crop_seq.new_empty(batch, 1, 3, 1, 1).uniform_(0.68, 1.32)
    brightness = crop_seq.new_empty(batch, 1, 1, 1, 1).uniform_(-0.08, 0.08)
    contrast = torch.empty_like(brightness).uniform_(0.8, 1.25)
    permutation = torch.rand_like(gain).argsort(dim=2)
    mix = torch.empty_like(brightness).uniform_(0.15, 0.45)
    mix *= torch.rand_like(mix) < 0.35
    gray_weight = torch.empty_like(brightness).uniform_(0.4, 1.0)
    gray_weight *= torch.rand_like(brightness) < 0.35
    luminance = crop_seq.new_tensor((0.299, 0.587, 0.114))[:, None, None]

    def transform(rgb):
        rgb = (rgb * gain - 0.5) * contrast + 0.5 + brightness
        rgb = rgb.lerp(rgb.gather(2, permutation.expand_as(rgb)), mix)
        gray = (rgb * luminance).sum(dim=-3, keepdim=True)
        return rgb.lerp(gray, gray_weight)

    crop_seq, crop0 = transform(crop_seq), transform(crop0[:, None])
    if sim2real and wrist_only:
        clip, grid = _camera_perturbation(torch.cat((crop0, crop_seq), dim=1), 0.008, 0.8, 0.01)
        if depth_seq is not None:
            depth_seq = _augment_depth(depth_seq, grid)
        crop0_out = normalize_rgb(clip[:, 0].clamp_(0, 1))
        seq_out = normalize_rgb(_camera_cutout(clip[:, 1:]).clamp_(0, 1))
        rgb = (seq_out, crop0_out, seq_out)
    else:
        wrist_seq = transform(wrist_seq)
        if sim2real:
            fixed, _ = _camera_perturbation(torch.cat((crop0, crop_seq), dim=1), 0.04, 2.5, 0.03)
            crop0, crop_seq = fixed[:, :1], _camera_cutout(fixed[:, 1:])
            wrist_seq, _ = _camera_perturbation(wrist_seq, 0.008, 0.8, 0.01)
            wrist_seq = _camera_cutout(wrist_seq)
        rgb = tuple(normalize_rgb(frame.clamp_(0, 1)) for frame in (crop_seq, crop0[:, 0], wrist_seq))
    return rgb if depth_seq is None else (*rgb, depth_seq)


def _first_close(actions, expert_mask):
    if isinstance(actions, torch.Tensor):
        actions = actions.detach().cpu().numpy()
    steps = len(actions)
    if steps == 0:
        return None
    closing = actions[:, 6] > 0
    closes = np.flatnonzero(closing)
    if expert_mask is not None:
        if isinstance(expert_mask, torch.Tensor):
            expert_mask = expert_mask.detach().cpu().numpy()
        mask = np.asarray(expert_mask, dtype=bool).reshape(-1)
        expert_closes = np.flatnonzero(closing & mask)
        if expert_closes.size:
            closes = expert_closes
    return int(closes[0]) if closes.size else None


def valid_alignment_mask(actions, expert_mask=None):
    """Exclude open-gripper retries after the first expert close."""
    close = _first_close(actions, expert_mask)
    valid = np.ones(len(actions), dtype=bool)
    if close is not None:
        grip = actions[:, 6]
        if torch.is_tensor(grip):
            grip = grip.detach().cpu().numpy()
        valid[close:] = grip[close:] >= 0
    return valid


def episode_progress(actions, expert_mask=None):
    steps = len(actions)
    if not steps:
        return np.zeros(1, dtype=np.float32)
    t_close = _first_close(actions, expert_mask)
    if t_close is None:
        t_close = int(0.58 * steps)
    t_pre = max(1, min(t_close - 1, t_close - 50))
    t_grasp = min(steps, max(t_close + 1, t_close + 25))
    # Keep the endpoints and omit coincident or out-of-order interior knots.
    knots = [(0, 0.0)]
    if 0 < t_pre < t_close:
        knots.append((t_pre, 0.25))
    if 0 < t_close < steps:
        knots.append((t_close, 0.50))
    if 0 < t_grasp < steps:
        knots.append((t_grasp, 0.65))
    knots.append((steps, 1.0))
    return np.interp(np.arange(steps + 1), *zip(*knots)).astype(np.float32)


def _coordinate_grid(size):
    v, u = torch.meshgrid(torch.linspace(-1, 1, size), torch.linspace(-1, 1, size), indexing="ij")
    return torch.stack((u, v))


class _DownsampleBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, out_channels), nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_channels),
        )
        self.skip = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, stride=2, bias=False),
            nn.GroupNorm(8, out_channels),
        )

    def forward(self, x):
        return F.gelu(self.main(x) + self.skip(x))


class SpatialTower(nn.Module):
    def __init__(self, in_channels, out_dim=192):
        super().__init__()
        self.register_buffer("grid", _coordinate_grid(IMAGE_SIZE), persistent=False)
        self.register_buffer("keypoint_grid", _coordinate_grid(28).flatten(1).T.contiguous(), persistent=False)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels + 2, 48, 5, stride=2, padding=2),
            nn.GroupNorm(8, 48), nn.GELU(),
        )
        self.down1 = _DownsampleBlock(48, 64)
        self.down2 = _DownsampleBlock(64, 128)
        self.down3 = _DownsampleBlock(128, 192)
        self.temperature = 0.5
        self.project = nn.Sequential(
            nn.Linear(512, 192), nn.LayerNorm(192), nn.GELU(), nn.Linear(192, out_dim),
        )

    def forward(self, x):
        grid = self.grid.to(dtype=x.dtype).expand(x.shape[0], -1, -1, -1)
        features = self.down1(self.stem(torch.cat((x, grid), dim=1)))
        heatmaps = (features.flatten(2).float() / self.temperature).softmax(dim=-1)
        keypoints = (heatmaps @ self.keypoint_grid.float()).flatten(1)
        features = self.down3(self.down2(features))
        pooled = (features.mean(dim=(-2, -1)), features.amax(dim=(-2, -1)))
        return self.project(torch.cat((*pooled, keypoints.to(features.dtype)), dim=-1))


class DoorJEPA(nn.Module):
    def __init__(self, state_dim=STATE_DIM, camera_mode="dual"):
        super().__init__()
        self.state_dim = state_dim
        self.rgbd = camera_mode == "wrist_rgbd"
        if self.rgbd:
            self.depth_tower = SpatialTower(1, 192)
        self.scene_tower = SpatialTower(3, 192)
        self.fixed_tower = SpatialTower(9, 192)
        self.wrist_tower = SpatialTower(3, 192)
        self.state_tower = nn.Sequential(
            nn.Linear(state_dim * 3, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, 192), nn.LayerNorm(192), nn.GELU(),
        )
        self.task_projector = MLP(192 * (5 if self.rgbd else 4), 1024, TASK_DIM, nn.LayerNorm)
        self.kin_projector = MLP(192 * (5 if self.rgbd else 3), 512, KIN_DIM, nn.LayerNorm)
        self.action_encoder = Embedder(input_dim=7, emb_dim=TOTAL_DIM)
        self.predictor = ARPredictor(num_frames=HISTORY, depth=6, heads=8, mlp_dim=1024,
                                     input_dim=TOTAL_DIM, hidden_dim=TOTAL_DIM,
                                     dim_head=32, dropout=0.05)
        self.pred_proj = MLP(TOTAL_DIM, 1024, TOTAL_DIM, nn.LayerNorm)
        self.idm_head = MLP(TOTAL_DIM * 3, 512, 7, nn.LayerNorm)
        self.actor_head = nn.Sequential(
            nn.Linear(TOTAL_DIM + TASK_DIM * 2, 512), nn.LayerNorm(512), nn.GELU(),
            nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, 7),
        )

    def forward(self, crop_seq, crop0, wrist_seq, norm_state_seq, norm_state0, depth_seq=None, prev_wrist=None):
        inputs = (crop_seq, crop0, wrist_seq, norm_state_seq, norm_state0)
        if self.rgbd:
            return self.encode_multimodal(*inputs, depth_seq)
        return self.encode_multimodal(*inputs)

    def encode_multimodal(self, crop_seq, crop0, wrist_seq, norm_state_seq, norm_state0,
                          depth_seq=None, prev_wrist=None):
        batch, frames = crop_seq.shape[:2]
        if self.rgbd and depth_seq is None:
            raise ValueError("wrist_rgbd requires depth_m_wrist")
        initial_crop = crop0[:, None].expand_as(crop_seq)
        fixed = torch.cat((crop_seq, initial_crop, crop_seq - initial_crop), dim=2)
        f_scene = self.scene_tower(crop0)[:, None].expand(-1, frames, -1)
        f_fixed = self.fixed_tower(fixed.flatten(0, 1)).reshape(batch, frames, -1)
        f_wrist = self.wrist_tower(wrist_seq.flatten(0, 1)).reshape(batch, frames, -1)
        initial_state = norm_state0[:, None].expand_as(norm_state_seq)
        f_state = self.state_tower(torch.cat((norm_state_seq, initial_state,
                                             norm_state_seq - initial_state), dim=-1))
        task = (f_scene, f_fixed, f_wrist, f_state)
        kin = (f_scene, f_state, f_fixed)
        if self.rgbd:
            f_depth = self.depth_tower(depth_seq.flatten(0, 1)).reshape(batch, frames, -1)
            task += (f_depth,)
            kin += (f_wrist, f_depth)
        z_task = self.task_projector(torch.cat(task, dim=-1))
        z_kin = self.kin_projector(torch.cat(kin, dim=-1))
        return torch.cat((z_task, z_kin), dim=-1)

    def predict(self, emb, act_emb):
        raw = self.predictor(emb, act_emb)
        delta = self.pred_proj(raw.reshape(-1, raw.size(-1))).reshape_as(raw)
        return emb + delta

    def propose_pre_tanh(self, z_t, goal_task):
        return self.actor_head(torch.cat((z_t, goal_task, goal_task - z_t[..., :TASK_DIM]), dim=-1))


def _perturb_action(rng, expert, lever_axis):
    mode = rng.integers(6)
    if mode == 0:
        return rng.uniform(-1, 1, 7)
    action = expert.copy()
    noise = 0.35 if mode == 1 else 0.08
    if mode == 2:
        action[:6] *= -1
    elif mode == 3:
        action[:] = 0
    elif mode == 4:
        action[6] *= -1
    elif mode == 5:
        action[:3] = -0.35 * lever_axis
        action[3:6] = 0
    return np.clip(action + rng.normal(0, noise, 7), -1, 1)


def _exploration_modality(robot, state_modality):
    return "eef_only" if robot != "Panda" else state_modality


def _collect_exploration(job, robot: str = "Panda", state_modality: str = "full"):
    import os

    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("LP_NUM_THREADS", "1")
    from door_task import make_env
    from door_task.scripted_policy import ScriptedDoorPolicy, rotation
    from door_task.sensors import CAMERAS
    from door_task.environment import camera_observation

    index, split, scene, seed, multi = job[:5]
    door_hand, wrist_gaze_init = job[5:7] if len(job) != 5 else ("left", False)
    wrist_only = job[7] if len(job) > 7 else False
    if door_hand not in ("left", "right"):
        raise ValueError(f"Unknown door hand {door_hand!r}.")
    rng = np.random.default_rng(seed)
    height = rng.uniform(-40, 40) / 1000 if multi else None
    options = dict(job[8]) if len(job) > 8 else dict(camera_depths=not wrist_only)
    horizon = 320 if options.get("compliant_osc") else 260
    robot = options.setdefault("robot", robot)
    state_modality = _exploration_modality(robot, options.pop("state_modality", state_modality))
    env = make_env(scene=scene, seed=seed, horizon=horizon, handle_height_offset=height,
                   camera_obs=True, training_sensors=True, randomize_placement=True,
                   **supported_make_env_kwargs(make_env, door_hand=door_hand, wrist_gaze_init=wrist_gaze_init,
                                               wrist_only=wrist_only, **options))
    try:
        if multi:
            dx, dy = rng.uniform(-40, 40, 2)
            sampler = env.placement_initializer
            sampler.x_range = [(80 + dx) / 1000] * 2
            sampler.y_range = [dy / 1000] * 2
            yaw = rng.uniform(-20, 20)
            sampler.rotation = np.deg2rad(-90 + yaw)

        obs = env.reset()
        # The environment forces a post-step sample after integration. Avoid
        # rendering the same two views at the physics-substep sample boundary.
        if not wrist_only:
            for camera in CAMERAS:
                for suffix in (("image", "depth_m") if options["camera_depths"] else ("image",)):
                    env.modify_observable(f"{camera}_{suffix}", "sampling_rate", env.control_freq / (2 * horizon))
        policy = ScriptedDoorPolicy(env, obs)
        # Deadlines still collect four bursts when an earlier disturbance stalls a stage.
        schedule = (
            ("approach", int(rng.integers(15, 41)), 40),
            ("align", int(rng.integers(18, 34)), 95),
            ("grasp", int(rng.integers(10, 23)), 155),
            ("pull", int(rng.integers(4, 12)), 220),
        )
        actions = np.empty((horizon, 7), dtype=np.float32)
        expert_mask = np.ones(horizon, dtype=bool)
        sensor_keys = ("proprio", "fingerpad_normal_force", "wrist_wrench")
        views = [("wrist_pixels", "pixels_wrist", resize_wrist)]
        if not wrist_only:
            views.append(("crop_pixels", "pixels", resize_fixed_crop))
        frame_keys = (*sensor_keys, *(key for _, key, _ in views))

        if options["camera_depths"]:
            frame_keys += ("depth_m_wrist",)

        def observe(obs):
            sample = camera_observation(obs)
            return {key: sample[key] for key in frame_keys}

        frames = [observe(obs)]
        burst, remaining, lost_contact = 0, 0, 0
        expert_action = np.zeros(7)
        state = env.get_task_state()

        for t in range(horizon):
            both = bool(state["left_finger_contacts"] and state["right_finger_contacts"])
            lost_contact = lost_contact + 1 if policy.stage in ("turn", "pull") and not both else 0
            if remaining == 0 and burst < len(schedule):
                stage, offset, deadline = schedule[burst]
                if (policy.stage == stage and policy.stage_steps >= offset) or t >= deadline:
                    remaining = int(rng.integers(4, 7))
                    burst += 1
            if remaining:
                action = _perturb_action(rng, expert_action, policy.lever_axis)
                if not both:
                    policy.contact_steps = 0
                expert_mask[t] = False
                remaining -= 1
                if remaining == 0:
                    policy.integral.fill(0)
            else:
                if (policy.stage == "grasp" and policy.stage_steps > 40 and not both) or lost_contact >= 3:
                    policy._advance("approach")
                    policy.contact_steps = 0
                    lost_contact = 0
                if policy.stage in ("approach", "align"):
                    approach = policy.stage == "approach"
                    target = policy.pivot + policy.radius
                    if approach:
                        target = target - 0.09 * policy.grasp_rotation[:, 2]
                    swing = rotation(policy.hinge_axis, state["door_angle"])
                    target = policy.hinge + swing @ (target - policy.hinge)
                    threshold = 0.018 if approach else 0.012
                    distance = np.linalg.norm(obs["robot0_eef_pos"] - target)
                    if distance > threshold or obs["gripper_width_speed"][0] <= 0.065:
                        policy.stage_steps = min(policy.stage_steps, 64 if approach else 49)
                expert_action = action = policy.action(obs)
            actions[t] = action
            obs, _, done, info = env.step(actions[t])
            frames.append(observe(obs))
            if info["success"] or done:
                break
            state = info["task_state"]
    finally:
        env.close()

    steps = len(frames) - 1
    state = build_robot_state(*(np.stack([frame[key] for frame in frames]) for key in sensor_keys),
                              modality=state_modality)
    data = dict(state=state.numpy(), action=actions[:steps], expert_mask=expert_mask[:steps])
    if options["camera_depths"]:
        depth = np.stack([frame["depth_m_wrist"] for frame in frames]).astype(np.float32, copy=False)
        data["depth_m_wrist"] = depth.squeeze(-1) if depth.ndim == 4 else depth
    for field, key, resize in views:
        data[field] = torch.cat([
            resize(np.stack([frame[key] for frame in frames[start:start + 32]]))
            .movedim(1, -1).mul_(255).round_().to(torch.uint8)
            for start in range(0, len(frames), 32)
        ]).contiguous().numpy()
    from door_v1 import peak_wrench
    attrs = dict(split=split, scene=scene or "", success=bool(info["success"]), steps=steps,
                 robot=robot, state_modality=state_modality, **peak_wrench(frames, robot))
    if multi:
        attrs["placement_xy_mm_yaw_deg_height_mm"] = (dx, dy, yaw, height * 1000)
    return index, attrs, data


def _explore_worker_init():
    torch.set_num_threads(1)


def _cache_is_complete(path, count, door_hand="left", wrist_gaze_init=False, wrist_only=False,
                       right_base_layout="legacy", compliant_osc=False, camera_depths=False, multi=None,
                       robot: str = "Panda", state_modality: str = "full"):
    import h5py

    state_modality = _exploration_modality(robot, state_modality)

    def valid_episode(ep, legacy):
        if (ep.attrs.get("robot", "Panda" if legacy else None) != robot
                or ep.attrs.get("state_modality", "full" if legacy else None) != state_modality):
            return False
        if not legacy and ep["state"].shape[-1] != MODALITIES[state_modality]:
            return False
        if camera_depths:
            depth = ep["depth_m_wrist"]
            if depth.shape != (int(ep.attrs["steps"]) + 1, 256, 256) or depth.dtype != np.float32:
                return False
        return not wrist_only or "wrist_pixels" in ep

    try:
        with h5py.File(path, "r") as cache:
            legacy = "robot" not in cache.attrs and "state_modality" not in cache.attrs
            return (cache.attrs.get("version") == EXPLORE_VERSION
                    and bool(cache.attrs.get("complete"))
                    and cache.attrs.get("robot", "Panda" if legacy else None) == robot
                    and cache.attrs.get("state_modality", "full" if legacy else None) == state_modality
                    and cache.attrs.get("door_hand", "left") == door_hand
                    and bool(cache.attrs.get("wrist_gaze_init", False)) == bool(wrist_gaze_init)
                    and cache.attrs.get("right_base_layout", "legacy") == right_base_layout
                    and cache.attrs.get("compliant_osc", False) == compliant_osc
                    and cache.attrs.get("camera_depths", False) == camera_depths
                    and (multi is None or cache.attrs.get("multi", False) == multi)
                    and len(cache["episodes"]) >= count
                    and (wrist_only or not cache.attrs.get("wrist_only", False))
                    and all(valid_episode(ep, legacy) for ep in cache["episodes"].values()))
    except (OSError, KeyError):
        return False


def ensure_exploration_cache(data_root, seed=2026, train_episodes=96, val_episodes=24,
                             workers=min(8, os.cpu_count() or 4), door_hand="left", wrist_gaze_init=False,
                             wrist_only=False, right_base_layout="legacy", compliant_osc=False, camera_depths=False,
                             robot: str = "Panda", state_modality: str = "full"):
    """Collect train and validation perturbation trajectories into an atomic local cache."""
    import fcntl
    import multiprocessing

    import h5py

    if min(train_episodes, val_episodes, seed) < 0:
        raise ValueError("Exploration episode counts and seed must be nonnegative.")
    if door_hand not in ("left", "right"):
        raise ValueError(f"Unknown door hand {door_hand!r}.")
    root = Path(data_root)
    path = root / "explore_v1.h5"
    multi = root.name in ("door_handles_v2", "door_jaka_v1", "door_jaka_v2")
    if not multi:
        for path_ep in (root / "episodes").glob("ep_*.h5"):
            with h5py.File(path_ep, "r") as episode:
                if "placement_xy_mm_yaw_deg_height_mm" in episode.attrs:
                    multi = True
                    break
    options = dict(right_base_layout=right_base_layout, compliant_osc=compliant_osc, camera_depths=camera_depths,
                   robot=robot, state_modality=_exploration_modality(robot, state_modality))
    count = train_episodes + val_episodes
    if _cache_is_complete(path, count, door_hand, wrist_gaze_init, wrist_only, multi=multi, **options):
        return path
    root.mkdir(parents=True, exist_ok=True)
    lock = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if _cache_is_complete(path, count, door_hand, wrist_gaze_init, wrist_only, multi=multi, **options):
            return path
        jobs = []
        for split, size, scenes in (("train", train_episodes, range(1, 7)),
                                    ("val", val_episodes, range(7, 9))):
            names = [None] if root.name == "door_v1" else [f"door{n:02d}" for n in scenes]
            for i in range(size):
                index = len(jobs)
                jobs.append((index, split, names[i % len(names)], seed + index,
                             multi, door_hand, wrist_gaze_init, wrist_only, options))
        partial = path.with_suffix(".h5.partial")
        try:
            with h5py.File(partial, "w") as cache:
                cache.attrs.update(version=EXPLORE_VERSION, complete=False, seed=seed,
                                   door_hand=door_hand, wrist_gaze_init=bool(wrist_gaze_init),
                                   wrist_only=bool(wrist_only), multi=multi, **options)
                episodes = cache.create_group("episodes")

                def write(results):
                    for completed, (index, attrs, data) in enumerate(results, start=1):
                        ep = episodes.create_group(f"ep_{index:04d}")
                        ep.attrs.update(attrs)
                        for key, value in data.items():
                            chunks = (1, *value.shape[1:]) if value.ndim >= 3 else True
                            compression = None if key == "depth_m_wrist" else "lzf"
                            ep.create_dataset(key, data=value, chunks=chunks, compression=compression)
                        if completed % 8 == 0 or completed == count:
                            print(f"探索轨迹 {completed}/{count}", flush=True)

                if workers <= 1:
                    threads = torch.get_num_threads()
                    _explore_worker_init()
                    try:
                        write(map(_collect_exploration, jobs))
                    finally:
                        torch.set_num_threads(threads)
                else:
                    pool = multiprocessing.get_context("spawn").Pool(
                        processes=workers, initializer=_explore_worker_init)
                    with pool:
                        write(pool.imap_unordered(_collect_exploration, jobs))
                        pool.close()
                        pool.join()
                cache.attrs["complete"] = True
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
    finally:
        os.close(lock)
    return path
