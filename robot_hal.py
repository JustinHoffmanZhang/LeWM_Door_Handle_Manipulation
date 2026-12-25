"""Door-task adapters and application-level checks for normalized OSC actions."""

import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, replace
from threading import Lock

import numpy as np
from scipy.spatial.transform import Rotation


_TRANSLATION_METERS = 0.05
_CAMERA_KEYS = ("pixels", "pixels_wrist", "depth_m", "depth_m_wrist")


def _has_proprio_tail(p):
    """The common tail is XYZ, XYZW, aperture and aperture velocity."""
    return p.ndim == 1 and (p.size in (9, 21) or p.size >= 23)


def _wrist_rotation(proprio):
    p = np.asarray(proprio)
    if not _has_proprio_tail(p):
        return None
    q = p[-6:-2]
    if np.isfinite(q).all() and np.linalg.norm(q) > 1e-8:
        return Rotation.from_quat(q).as_matrix()
    return None


def _external_wrench(raw_wrench, proprio, tool_mass_kg, wrench_bias):
    """Return local external wrench and world push, or no direction without a valid pose."""
    local = np.asarray(raw_wrench, dtype=np.float64) - wrench_bias
    rotation = _wrist_rotation(proprio)
    if rotation is None:
        return local, None
    # MuJoCo's ft_frame shares the grip site's axes and reads +mg at rest.
    local[:3] -= rotation.T @ [0., 0., tool_mass_kg * 9.81]
    return local, rotation @ local[:3]


def _rising_force_rate(previous, force, stamp):
    """Positive change in compensated force magnitude, in N/s."""
    if previous is None:
        return 0.0
    last_force, last_stamp = previous
    if stamp is None and last_stamp is None:
        dt = 0.05  # Nominal 20 Hz for untimed observations.
    elif stamp is None or last_stamp is None:
        return 0.0
    else:
        dt = float(stamp) - float(last_stamp)
    if not np.isfinite(dt) or dt <= 0:
        return 0.0
    return max(0.0, force - last_force) / dt


@dataclass
class SafetyConfig:
    """Workspace, action, wrench, and timing limits for the door task.

    With admittance enabled, a rising force is projected over the horizon
    for the deadband and hard-contact checks. Zero rate gain disables both
    prediction and rate damping. Trip limits always use measured loads.
    """

    eef_min_xyz: tuple[float, float, float] = (-0.65, -0.65, 0.78)
    eef_max_xyz: tuple[float, float, float] = (0.55, 0.45, 1.45)
    max_trans_norm: float = 1.0
    max_rot_norm: float = 1.0
    max_action_delta: float = 0.65
    max_force_n: float = 45.0
    max_torque_nm: float = 12.0
    deadline_ms: float = 50.0
    tare_wrench: bool = False
    enable_admittance: bool = False
    admittance_gain_per_n: float = 0.025
    admittance_deadband_n: float = 18.0
    admittance_hard_n: float = 35.0
    torque_admittance_gain: float = 0.05
    torque_admittance_deadband_nm: float = 6.0
    tool_mass_kg: float = 0.0
    admittance_rate_gain: float = 0.002  # s/N
    admittance_rate_horizon_s: float = 0.05

    def __post_init__(self):
        low = np.asarray(self.eef_min_xyz, dtype=np.float32)
        high = np.asarray(self.eef_max_xyz, dtype=np.float32)
        if (low.shape != (3,) or high.shape != (3,) or not np.isfinite(low).all()
                or not np.isfinite(high).all() or not np.all(low < high)):
            raise ValueError("EEF bounds must be finite XYZ triples with min below max")
        for name in ("max_trans_norm", "max_rot_norm", "max_action_delta",
                     "max_force_n", "max_torque_nm", "deadline_ms"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
            setattr(self, name, value)
        for name in ("tare_wrench", "enable_admittance"):
            if not isinstance(getattr(self, name), (bool, np.bool_)):
                raise ValueError(f"{name} must be a boolean")
        for name in ("admittance_gain_per_n", "admittance_deadband_n", "admittance_hard_n",
                     "admittance_rate_gain", "admittance_rate_horizon_s",
                     "torque_admittance_gain", "torque_admittance_deadband_nm", "tool_mass_kg"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
            setattr(self, name, value)


class SafetyGuard:
    """Tracks the latest robot state and limits commands between resets."""

    def __init__(self, config: SafetyConfig | None = None):
        self.config = config if config is not None else SafetyConfig()
        self.reset()

    @staticmethod
    def _eef_position(obs):
        proprio = np.asarray(obs["proprio"])
        if _has_proprio_tail(proprio):
            return proprio[-9:-6].astype(np.float32)
        return np.empty(0, dtype=np.float32)

    def reset(self, initial_obs: dict | None = None):
        obs = initial_obs if initial_obs is not None else {}
        self.initial_eef_pos = self._eef_position(obs) if "proprio" in obs else None
        self.eef_pos = None if self.initial_eef_pos is None else self.initial_eef_pos.copy()
        self.wrench_bias = np.zeros(6, dtype=np.float32)
        if self.config.tare_wrench and "wrist_wrench" in obs and obs.get("wrist_wrench_valid", True):
            self.wrench_bias = np.asarray(obs["wrist_wrench"], dtype=np.float32).copy()
            if self.wrench_bias.shape != (6,):
                raise ValueError("wrist_wrench must have shape (6,)")
            if self.config.tool_mass_kg:
                bias, _ = _external_wrench(self.wrench_bias, obs.get("proprio"), self.config.tool_mass_kg, 0.)
                self.wrench_bias = bias.astype(np.float32)
        self.admittance_steps = 0
        self._force_sample = None
        self._rising_force_n_s = 0.0
        self.force_push_world = self.torque_world = None
        if self.config.enable_admittance:
            self._update_wrench(obs)
        self.last_action = None
        self.last_gripper = -1.0
        self.overruns = 0
        self.clamped_steps = 0
        self.force_trips = 0
        self.workspace_trips = 0
        self.plan_ms_history = []

    def _wrench_reason(self, wrench):
        if wrench.shape != (6,):
            return "invalid_wrist_wrench_shape"
        if not np.isfinite(wrench).all():
            return "non_finite_wrist_wrench"
        if np.linalg.norm(wrench[:3]) > self.config.max_force_n:
            return "force_limit"
        if np.linalg.norm(wrench[3:]) > self.config.max_torque_nm:
            return "torque_limit"
        return None

    def _workspace_reason(self):
        if self.eef_pos is None:
            return None
        if self.eef_pos.shape != (3,):
            return "invalid_eef_position_shape"
        if not np.isfinite(self.eef_pos).all():
            return "non_finite_eef_position"
        low = np.asarray(self.config.eef_min_xyz, dtype=np.float32)
        high = np.asarray(self.config.eef_max_xyz, dtype=np.float32)
        if np.any(self.eef_pos < low) or np.any(self.eef_pos > high):
            return "workspace_limit"
        return None

    def _update_wrench(self, obs):
        previous = self._force_sample
        self._force_sample = None
        self._rising_force_n_s = 0.0
        self.force_push_world = self.torque_world = None
        if "wrist_wrench" not in obs or not obs.get("wrist_wrench_valid", True):
            return None
        dtype = np.float32 if self.config.tare_wrench else np.float64
        raw = np.asarray(obs["wrist_wrench"], dtype=dtype)
        if raw.shape != (6,) or not np.isfinite(raw).all():
            return raw
        if not self.config.tool_mass_kg and not self.config.enable_admittance:
            return raw - self.wrench_bias if self.config.tare_wrench else raw
        local, push = _external_wrench(raw, obs.get("proprio"), self.config.tool_mass_kg, self.wrench_bias)
        if push is not None and np.isfinite(local).all():
            self.force_push_world = push
            self.torque_world = _wrist_rotation(obs["proprio"]) @ local[3:]
            self._force_sample = (np.linalg.norm(push), obs.get("time_s"))
            if self.config.enable_admittance:
                self._rising_force_n_s = _rising_force_rate(previous, *self._force_sample)
        return local

    def process_observation(self, obs: dict) -> tuple[dict, bool, str | None]:
        processed = dict(obs)
        wrench_reason = None
        wrench = self._update_wrench(obs)
        if wrench is not None:
            if self.config.tare_wrench or self.config.tool_mass_kg:
                processed["wrist_wrench"] = wrench.astype(np.float32)
            wrench_reason = self._wrench_reason(wrench.astype(np.float64, copy=False))
            self.force_trips += int(wrench_reason is not None)

        if "proprio" in processed:
            self.eef_pos = self._eef_position(processed)
        workspace_reason = self._workspace_reason()
        self.workspace_trips += int(workspace_reason is not None)
        reason = wrench_reason or workspace_reason
        if wrench_reason is not None and workspace_reason is not None:
            reason = f"{wrench_reason}+{workspace_reason}"
        return processed, reason is not None, reason

    def _limit_motion(self, action, eef_pos):
        if eef_pos is not None:
            if eef_pos.shape != (3,) or not np.isfinite(eef_pos).all():
                action[:3] = 0.0
            else:
                low = np.asarray(self.config.eef_min_xyz, dtype=np.float32)
                high = np.asarray(self.config.eef_max_xyz, dtype=np.float32)
                for axis, pos in enumerate(eef_pos):
                    if pos <= low[axis]:
                        push = min(1.0, (float(low[axis]) - float(pos)) / _TRANSLATION_METERS)
                        action[axis] = max(action[axis], push)
                    elif pos >= high[axis]:
                        push = -min(1.0, (float(pos) - float(high[axis])) / _TRANSLATION_METERS)
                        action[axis] = min(action[axis], push)

        for group, limit in ((action[:3], self.config.max_trans_norm),
                             (action[3:6], self.config.max_rot_norm)):
            norm = np.linalg.norm(group)
            if norm > limit:
                group *= limit / norm

    def _yield_to_contact(self, safe):
        cfg = self.config
        force = self._force_sample[0]
        torque = np.linalg.norm(self.torque_world)
        rate = self._rising_force_n_s if cfg.admittance_rate_gain else 0.0
        effective_force = force + rate * cfg.admittance_rate_horizon_s
        if effective_force > cfg.admittance_deadband_n:
            direction = self.force_push_world / force
            delta = cfg.admittance_gain_per_n * max(0., force - cfg.admittance_deadband_n)
            # A forecast can brake an approach. Only measured contact can
            # command retreat, so a short sampling interval cannot kick the arm.
            approach = max(0., safe[:3] @ direction - delta)
            delta += min(approach, cfg.admittance_rate_gain * rate)
            safe[:3] = np.clip(safe[:3] - delta * direction, -1, 1)
        if torque > cfg.torque_admittance_deadband_nm:
            delta = cfg.torque_admittance_gain * (torque - cfg.torque_admittance_deadband_nm)
            safe[3:6] = np.clip(safe[3:6] - delta * self.torque_world / torque, -1, 1)
        if (effective_force > min(cfg.admittance_deadband_n, cfg.admittance_hard_n)
                or torque > cfg.torque_admittance_deadband_nm):
            self.admittance_steps += 1
        return self.force_push_world / force if effective_force > cfg.admittance_hard_n else None

    def filter_action(self, action_7d, current_obs: dict | None = None) -> np.ndarray:
        """Apply workspace and norm limits before and after the slew limit."""
        error = "Expected a finite real action of shape (7,)"
        raw = np.asarray(action_7d)
        if raw.shape != (7,) or np.iscomplexobj(raw):
            raise ValueError(error)
        try:
            raw = raw.astype(np.float64, copy=False)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(error) from exc
        if not np.isfinite(raw).all():
            raise ValueError(error)
        safe = np.clip(raw, -1.0, 1.0)
        eef_pos = self.eef_pos
        if current_obs is not None and "proprio" in current_obs:
            eef_pos = self._eef_position(current_obs)
        hard_direction = None
        if self.config.enable_admittance:
            if current_obs is not None:
                self._update_wrench(current_obs)
            if self.force_push_world is not None:
                hard_direction = self._yield_to_contact(safe)
        self._limit_motion(safe, eef_pos)
        if self.last_action is not None:
            previous = self.last_action[:6].astype(np.float64)
            delta = self.config.max_action_delta
            safe[:6] = np.clip(safe[:6], previous - delta, previous + delta)
            # Workspace direction and motion norms take priority over slew.
            self._limit_motion(safe, eef_pos)
        # Slew limiting must never restore a push into a hard contact.
        if hard_direction is not None:
            projection = safe[:3] @ hard_direction
            if projection > 0:
                safe[:3] -= projection * hard_direction
                self._limit_motion(safe, eef_pos)
        safe = safe.astype(np.float32)
        self.clamped_steps += int(not np.allclose(safe, raw, atol=1e-6))
        self.last_action = safe.copy()
        self.last_gripper = float(safe[6])
        return safe

    def safe_hold_action(self) -> np.ndarray:
        """Request zero Cartesian delta while preserving the gripper command."""
        return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, self.last_gripper], dtype=np.float32)

    def record_plan_time(self, elapsed_ms: float):
        elapsed_ms = float(elapsed_ms)
        self.plan_ms_history.append(elapsed_ms)
        self.overruns += int(elapsed_ms > self.config.deadline_ms)

    def summary(self) -> dict:
        history = self.plan_ms_history
        return {
            "mean_plan_ms": float(np.mean(history)) if history else 0.0,
            "p95_plan_ms": float(np.percentile(history, 95)) if history else 0.0,
            "max_plan_ms": float(max(history)) if history else 0.0,
            "overruns": self.overruns,
            "clamped_steps": self.clamped_steps,
            **({"admittance_steps": self.admittance_steps} if self.config.enable_admittance else {}),
            "force_trips": self.force_trips,
            "workspace_trips": self.workspace_trips,
        }


def _validate_skew(max_skew_s):
    if not np.isfinite(max_skew_s) or max_skew_s < 0:
        raise ValueError("max_skew_s must be finite and nonnegative")


class TimestampedSensorBuffer:
    """Bounded callback buffers with timestamps in a shared clock domain.

    The buffer copies incoming arrays so callbacks can reuse their storage.
    Missing wrench, fingerpad, and IMU readings are represented by zero vectors.
    """

    def __init__(self, maxlen: int = 64, *, require_fixed_rgb: bool = True):
        if maxlen < 1:
            raise ValueError("maxlen must be positive")
        if not isinstance(require_fixed_rgb, (bool, np.bool_)):
            raise ValueError("require_fixed_rgb must be a boolean")
        self.require_fixed_rgb = bool(require_fixed_rgb)
        self._fixed = deque(maxlen=maxlen)
        self._wrist = deque(maxlen=maxlen)
        self._robot = deque(maxlen=maxlen)
        self._lock = Lock()

    @staticmethod
    def _timestamp(timestamp_s):
        timestamp_s = float(timestamp_s)
        if not np.isfinite(timestamp_s):
            raise ValueError("timestamp_s must be finite")
        return timestamp_s

    def _push_camera(self, stream, timestamp_s, image_uint8, depth_m):
        timestamp_s = self._timestamp(timestamp_s)
        image = np.array(image_uint8, dtype=np.uint8, copy=True, order="C")
        depth = None if depth_m is None else np.array(depth_m, dtype=np.float32, copy=True, order="C")
        with self._lock:
            stream.append((timestamp_s, image, depth))

    def push_fixed_rgb(self, timestamp_s: float, image_uint8: np.ndarray, depth_m: np.ndarray | None = None):
        self._push_camera(self._fixed, timestamp_s, image_uint8, depth_m)

    def push_wrist_rgb(self, timestamp_s: float, image_uint8: np.ndarray, depth_m: np.ndarray | None = None):
        self._push_camera(self._wrist, timestamp_s, image_uint8, depth_m)

    def push_robot_state(self, timestamp_s: float, proprio_23d, wrist_wrench_6d=None,
                         fingerpad_force_2d=None, wrist_imu_6d=None):
        """Store 21-D JAKA, 23-D Panda or compact 9-D proprioception."""
        state = {"time_s": self._timestamp(timestamp_s)}
        proprio = np.array(proprio_23d, dtype=np.float32, copy=True)
        if proprio.shape not in ((21,), (23,), (9,)):
            raise ValueError("proprio must have shape (21,), (23,) or (9,)")
        state["proprio"] = proprio
        if wrist_wrench_6d is None:
            # Distinguish padding from a measurement before subtracting gravity.
            state["wrist_wrench_valid"] = False
        for key, values, length in (
            ("wrist_wrench", wrist_wrench_6d, 6),
            ("fingerpad_normal_force", fingerpad_force_2d, 2),
            ("wrist_imu", wrist_imu_6d, 6),
        ):
            if values is None:
                values = np.zeros(length, dtype=np.float32)
            else:
                values = np.array(values, dtype=np.float32, copy=True)
            if values.shape != (length,):
                raise ValueError(f"{key} must have shape ({length},)")
            state[key] = values
        with self._lock:
            self._robot.append(state)

    def latest_aligned(self, max_skew_s: float = 0.08) -> dict:
        """Pair the newest robot state with the closest frame from each camera."""
        _validate_skew(max_skew_s)
        with self._lock:
            if self.require_fixed_rgb and (not self._robot or not self._fixed or not self._wrist):
                raise TimeoutError("Robot state and both RGB streams must have data")
            if not self._robot or not self._wrist:
                raise TimeoutError("Robot state and wrist RGB stream must have data")
            state = max(reversed(self._robot), key=lambda entry: entry["time_s"])
            state_ts = state["time_s"]
            fixed = min(reversed(self._fixed), key=lambda frame: abs(frame[0] - state_ts),
                        default=None)
            wrist = min(reversed(self._wrist), key=lambda frame: abs(frame[0] - state_ts))

        sample = {key: value.copy() if isinstance(value, np.ndarray) else value
                  for key, value in state.items()}
        for frame, suffix, camera in ((fixed, "", "fixed"), (wrist, "_wrist", "wrist")):
            if frame is None:
                continue
            timestamp_s, image, depth = frame
            if abs(timestamp_s - state_ts) > max_skew_s:
                raise ValueError(f"{camera} RGB timestamp exceeds max_skew_s")
            sample["pixels" + suffix] = image.copy()
            if depth is not None:
                sample["depth_m" + suffix] = depth.copy()
        if fixed is None:
            sample["pixels"] = sample["pixels_wrist"].copy()
            if "depth_m_wrist" in sample:
                sample["depth_m"] = sample["depth_m_wrist"].copy()
            sample["wrist_only"] = True
        return sample


def _make_guard(safety):
    return safety if isinstance(safety, SafetyGuard) else SafetyGuard(safety)


def _safety_status(guard, tripped, reason):
    return {"tripped": tripped, "reason": reason, "summary": guard.summary()}


class DoorRobotAdapter(ABC):
    """Reset, step, and close interface shared by simulation and hardware."""

    @abstractmethod
    def reset(self) -> dict:
        """Initialize the episode and return its first observation."""

    @abstractmethod
    def step(self, action_7d) -> tuple[dict, bool, dict]:
        """Execute one command and return the observation, done flag, and status."""

    @abstractmethod
    def close(self) -> None:
        """Release resources owned by the adapter."""

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


class SimDoorAdapter(DoorRobotAdapter):
    """Expose the deployment observation and safety interface in MuJoCo.

    Set auto_tool_mass=True for raw simulated F/T samples. A nonzero
    configured tool mass always takes precedence over the model estimate.
    """

    def __init__(self, env=None, safety: SafetyConfig | SafetyGuard | None = None,
                 abort_on_trip: bool = True, camera_lag_steps: int = 0, *,
                 auto_tool_mass: bool = False, **env_kwargs):
        if not isinstance(camera_lag_steps, (int, np.integer)) or camera_lag_steps < 0:
            raise ValueError("camera_lag_steps must be a nonnegative integer")
        if not isinstance(auto_tool_mass, (bool, np.bool_)):
            raise ValueError("auto_tool_mass must be a boolean")

        from door_task import make_env
        from door_task.sensors import training_observation

        if env is None:
            env_kwargs.setdefault("camera_obs", True)
            env_kwargs.setdefault("training_sensors", True)
            env = make_env(**env_kwargs)
        self.env = env
        self.guard = _make_guard(safety)
        if auto_tool_mass and self.guard.config.tool_mass_kg == 0.0:
            self.guard.config = replace(self.guard.config, tool_mass_kg=self.default_tool_mass_kg(env))
        self.abort_on_trip = abort_on_trip
        self.camera_lag_steps = camera_lag_steps
        self._training_observation = training_observation
        self._camera_frames = deque()
        self._reset_done = False

    @staticmethod
    def default_tool_mass_kg(env):
        """Estimate the single arm's tool mass, leaving unknown models uncompensated."""
        robots = getattr(env, "robots", ())
        robot = robots[0] if robots else getattr(env, "robot", env)
        model = getattr(robot, "robot_model", robot)
        gripper = getattr(robot, "gripper", None)
        if isinstance(gripper, dict):
            gripper = gripper.get("right")
        names = [getattr(env, "robot_name", None)]
        for part in (robot, model, gripper):
            names.extend((type(part).__name__, part if isinstance(part, str) else getattr(part, "name", None)))
        if "PGI14080Gripper" in names or "JakaZu5" in names:
            return 1.16
        if "Panda" in names:
            return 0.52
        return 0.0

    @staticmethod
    def _capture_frames(obs):
        return {key: obs[key].copy() for key in _CAMERA_KEYS if key in obs}

    def reset(self) -> dict:
        self._reset_done = False
        obs = self._training_observation(self.env.reset())
        self._camera_frames.clear()
        self._camera_frames.extend(self._capture_frames(obs) for _ in range(self.camera_lag_steps))
        self.guard.reset(obs)
        self.raw_wrench = obs.get("wrist_wrench")
        processed, _, _ = self.guard.process_observation(obs)
        self._reset_done = True
        return processed

    def step(self, action_7d) -> tuple[dict, bool, dict]:
        if not self._reset_done:
            raise RuntimeError("Reset the environment before stepping")
        safe = self.guard.filter_action(action_7d)
        raw_obs, _, done, info = self.env.step(safe)
        obs = self._training_observation(raw_obs)
        if self.camera_lag_steps:
            self._camera_frames.append(self._capture_frames(obs))
            delayed = self._camera_frames.popleft()
            for key in _CAMERA_KEYS:
                obs.pop(key, None)
            obs.update(delayed)
        self.raw_wrench = obs.get("wrist_wrench")
        processed, tripped, reason = self.guard.process_observation(obs)
        status = dict(info)
        status["safety"] = _safety_status(self.guard, tripped, reason)
        status["executed_action"] = safe
        return processed, bool(done or (tripped and self.abort_on_trip)), status

    def close(self) -> None:
        self.env.close()


class RealRobotAdapter(DoorRobotAdapter):
    """Pace policy-driven OSC commands and monitor asynchronously sampled state.

    Call reset before stepping. The time between handing an observation to the
    caller and its next step call is recorded as planning latency. Safety trips
    with abort enabled hold position until the next reset.
    """

    def __init__(self, sensor_buffer: TimestampedSensorBuffer,
                 safety: SafetyConfig | SafetyGuard | None = None, control_hz: float = 20.0,
                 max_skew_s: float = 0.08, abort_on_trip: bool = True, *,
                 sleep_fn=None, clock_fn=None):
        if not np.isfinite(control_hz) or control_hz <= 0:
            raise ValueError("control_hz must be finite and positive")
        _validate_skew(max_skew_s)
        self.sensor_buffer = sensor_buffer
        self.guard = _make_guard(safety)
        self.control_hz = float(control_hz)
        self.max_skew_s = float(max_skew_s)
        self.abort_on_trip = abort_on_trip
        self._period_s = 1.0 / self.control_hz
        self._sleep_fn = sleep_fn if sleep_fn is not None else lambda duration: time.sleep(duration)
        self._clock_fn = clock_fn if clock_fn is not None else lambda: time.monotonic()
        self._cycle_started_s = None
        self._plan_started_s = None
        self._abort_reason = None
        self._last_raw_observation = None
        self._last_processed_wrench = None
        self._last_observation_reason = None

    def _dispatch(self, action):
        self._send_osc_delta(action.copy())

    def _read_observation(self):
        try:
            return self.sensor_buffer.latest_aligned(self.max_skew_s)
        except (TimeoutError, ValueError):
            self._plan_started_s = None
            self._dispatch(self.guard.safe_hold_action())
            raise

    def _process_new_observation(self, obs):
        last = self._last_raw_observation
        if (last is not None and obs["time_s"] == last["time_s"]
                and obs.get("wrist_wrench_valid", True) == last["wrist_wrench_valid"]
                and np.array_equal(obs["wrist_wrench"], last["wrist_wrench"], equal_nan=True)
                and np.array_equal(obs["proprio"], last["proprio"], equal_nan=True)):
            processed = dict(obs, wrist_wrench=self._last_processed_wrench.copy())
            return processed, self._last_observation_reason

        processed, _, reason = self.guard.process_observation(obs)
        self._last_raw_observation = {
            "time_s": obs["time_s"],
            "wrist_wrench_valid": obs.get("wrist_wrench_valid", True),
            "wrist_wrench": obs["wrist_wrench"].copy(),
            "proprio": obs["proprio"].copy(),
        }
        self._last_processed_wrench = processed["wrist_wrench"].copy()
        self._last_observation_reason = reason
        return processed, reason

    def reset(self) -> dict:
        self._plan_started_s = None
        self._last_raw_observation = None
        self._move_to_home()
        self.guard.reset()
        obs = self._read_observation()
        self.guard.reset(obs)
        processed, reason = self._process_new_observation(obs)
        self._abort_reason = reason if self.abort_on_trip else None
        if self._abort_reason is not None:
            self._dispatch(self.guard.safe_hold_action())
        self._cycle_started_s = self._plan_started_s = self._clock_fn()
        return processed

    def step(self, action_7d) -> tuple[dict, bool, dict]:
        if self._plan_started_s is None:
            raise RuntimeError("Reset the robot before stepping")
        entered_s = self._clock_fn()
        self.guard.record_plan_time((entered_s - self._plan_started_s) * 1000.0)

        pre_obs = self._read_observation()
        processed, pre_reason = self._process_new_observation(pre_obs)
        reason = self._abort_reason or pre_reason
        holding = self._abort_reason is not None or (reason is not None and self.abort_on_trip)
        if holding:
            executed = self.guard.safe_hold_action()
        else:
            executed = self.guard.filter_action(action_7d)
        self._dispatch(executed)

        remaining_s = self._cycle_started_s + self._period_s - self._clock_fn()
        if remaining_s > 0:
            self._sleep_fn(remaining_s)

        post_obs = self._read_observation()
        processed, post_reason = self._process_new_observation(post_obs)
        reason = reason or post_reason
        if holding or (reason is not None and self.abort_on_trip):
            self._abort_reason = reason
            if not holding:
                executed = self.guard.safe_hold_action()
                self._dispatch(executed)

        status = {"safety": _safety_status(self.guard, reason is not None, reason),
                  "executed_action": executed}
        self._cycle_started_s = self._plan_started_s = self._clock_fn()
        return processed, self._abort_reason is not None, status

    def close(self) -> None:
        self._plan_started_s = None
        self._disconnect()

    @abstractmethod
    def _move_to_home(self) -> None:
        """Move to the configured home pose and set the gripper to open.

        Return after motion settles and the sensor buffer has received an
        aligned sample from home. Wrench taring uses that sample.
        """

    @abstractmethod
    def _send_osc_delta(self, safe_action_7d: np.ndarray) -> None:
        """Send one normalized world-frame operational-space control command.

        The order is [dx, dy, dz, axis_angle_rx, axis_angle_ry, axis_angle_rz,
        gripper]. Multiply the translation vector by 0.05 m per unit in the
        world frame. Multiply the rotation vector by 0.5 rad per unit and
        apply it as a world-frame axis-angle delta. Its direction is the
        rotation axis and its norm gives the angle in radians. The gripper
        command is -1.0 for open and +1.0 for close. Six zero motion components
        request a Cartesian hold, with the supplied gripper command retained.
        """

    @abstractmethod
    def _disconnect(self) -> None:
        """Stop hardware command streaming and release the SDK or ROS resources."""


class MirrorDoorAdapter(DoorRobotAdapter):
    """Present a physical right-handle door in the canonical left-handle frame."""

    def __init__(self, adapter: DoorRobotAdapter):
        self.adapter = adapter

    @property
    def paces_step(self) -> bool:
        return (isinstance(self.adapter, RealRobotAdapter) or hasattr(self.adapter, "_period_s")
                or bool(getattr(self.adapter, "paces_step", False)))

    @staticmethod
    def mirror_safety_config(config: SafetyConfig | None = None) -> SafetyConfig:
        cfg = SafetyConfig() if config is None else config
        low, high = cfg.eef_min_xyz, cfg.eef_max_xyz
        return replace(cfg, eef_min_xyz=(-high[0], low[1], low[2]),
                       eef_max_xyz=(-low[0], high[1], high[2]))

    @staticmethod
    def _reflect_observation(obs: dict) -> dict:
        reflected = dict(obs)
        for key in _CAMERA_KEYS:
            if obs.get(key) is not None:
                reflected[key] = np.ascontiguousarray(obs[key][:, ::-1, ...])
        if obs.get("proprio") is not None:
            proprio = np.array(obs["proprio"], dtype=np.float32, copy=True)
            if _has_proprio_tail(proprio):
                proprio[[-9, -5, -4]] *= -1
            if proprio.shape == (23,):
                # Only the Panda joint-axis reflection is defined here.
                proprio[:-9].reshape(2, 7)[:, ::2] *= -1
            reflected["proprio"] = proprio
        if obs.get("fingerpad_normal_force") is not None:
            reflected["fingerpad_normal_force"] = np.array(
                obs["fingerpad_normal_force"][::-1], dtype=np.float32, copy=True, order="C"
            )
        if obs.get("wrist_wrench") is not None:
            wrench = np.array(obs["wrist_wrench"], dtype=np.float32, copy=True)
            wrench[[0, 4, 5]] *= -1
            reflected["wrist_wrench"] = wrench
        return reflected

    @staticmethod
    def _reflect_action(action_7d) -> np.ndarray:
        error = "Expected a finite real action of shape (7,)"
        try:
            action = np.asarray(action_7d)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(error) from exc
        if action.shape != (7,) or action.dtype.kind not in "iuf":
            raise ValueError(error)
        with np.errstate(over="ignore", invalid="ignore"):
            action = action.astype(np.float32)
        if not np.isfinite(action).all():
            raise ValueError(error)
        action[[0, 4, 5]] *= -1
        return action

    def reset(self) -> dict:
        return self._reflect_observation(self.adapter.reset())

    def step(self, action_7d) -> tuple[dict, bool, dict]:
        obs, done, status = self.adapter.step(self._reflect_action(action_7d))
        status = dict(status)
        if status.get("executed_action") is not None:
            status["executed_action"] = self._reflect_action(status["executed_action"])
        return self._reflect_observation(obs), done, status

    def close(self) -> None:
        self.adapter.close()
