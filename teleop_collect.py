"""Record door teleoperation demonstrations and inspect HDF5 alignment."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Mapping
from contextlib import ExitStack, contextmanager
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Protocol, runtime_checkable

import h5py
import numpy as np
from PIL import Image, ImageDraw


VERSION = "door-real-teleop-v1"
ACTION_FRAME = "world; normalized xyz, axis-angle, gripper"
MIN_STEPS = 8  # HISTORY + ROLLOUT in the door trainer.
MANIFEST_COLUMNS = ("path", "index", "seed", "split", "protocol", "steps", "success",
                    "scene", "control_hz", "version")
SPLITS = ("train", "val", "test")
OBS_FIELDS = {
    "pixels": ((256, 256, 3), np.dtype("uint8")),
    "pixels_wrist": ((256, 256, 3), np.dtype("uint8")),
    "proprio": ((23,), np.dtype("float32")),
    "fingerpad_normal_force": ((2,), np.dtype("float32")),
    "wrist_wrench": ((6,), np.dtype("float32")),
    "time_s": ((), np.dtype("float64")),
}
DEPTH_FIELDS = {name: ((256, 256), np.dtype("float32"))
                for name in ("depth_m", "depth_m_wrist")}
STEP_FIELDS = {"action": ((7,), np.dtype("float32")), "stage": ((), np.dtype("S16")),
               "expert_mask": ((), np.dtype("bool"))}
SENSOR_DEFAULTS = {"fingerpad_normal_force": 2, "wrist_wrench": 6}


def _action(action):
    action = np.asarray(action, dtype=np.float32)
    if action.shape != (7,) or not np.isfinite(action).all():
        raise ValueError("Expected a finite action of shape (7,)")
    return np.clip(action, -1., 1.)


@runtime_checkable
class TeleopInput(Protocol):
    def reset(self, env=None, obs=None) -> None: ...

    def step(self, obs=None) -> tuple[np.ndarray, str | None, bool]: ...

    def close(self) -> None: ...


class _TerminalKeys:
    """Approximate held keys with key repeats on terminals without key-up events."""

    def __init__(self):
        self.active_until = {}
        if os.name != "nt":
            import termios
            import tty

            self.fd = sys.stdin.fileno()
            self.settings = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)

    def __call__(self):
        if os.name == "nt":
            import msvcrt

            chars = []
            while msvcrt.kbhit():
                char = msvcrt.getwch()
                if char in ("\x00", "\xe0"):
                    msvcrt.getwch()  # Skip the second byte of an extended key.
                else:
                    chars.append(char)
            keys = "".join(chars)
        else:
            import select

            keys = os.read(self.fd, 4096).decode(errors="ignore") if select.select(
                [self.fd], [], [], 0)[0] else ""
            keys = re.sub(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|O[a-zA-Z])", "", keys)

        names = {" ": "space", "\n": "enter", "\r": "enter", "\x1b": "esc",
                 "\x08": "backspace", "\x7f": "backspace"}
        now = time.monotonic()
        self.active_until = {key: end for key, end in self.active_until.items() if end > now}
        for char in keys.lower():
            key = names.get(char, char)
            # Cover the initial typematic delay for toggles and episode commands.
            hold = 0.70 if key in {"space", "enter", "f", "backspace", "esc"} else 0.16
            self.active_until[key] = now + hold
        return self.active_until.keys()

    def close(self):
        if os.name != "nt":
            import termios

            termios.tcsetattr(self.fd, termios.TCSANOW, self.settings)


class KeyboardTeleopInput(TeleopInput):
    """W/S, A/D, Q/E translate. I/K, J/L, U/O rotate. Space toggles grip."""

    _axes = (("w", "s"), ("a", "d"), ("q", "e"), ("i", "k"), ("j", "l"), ("u", "o"))
    _aliases = {" ": "space", "spacebar": "space", "return": "enter", "escape": "esc"}
    _commands = {"esc": "quit", "backspace": "discard", "f": "save_failure",
                 "enter": "save_success"}

    def __init__(self, key_provider: Callable[[], Iterable[str]] | None = None):
        self._key_provider = key_provider
        self._terminal = None
        self._pygame = None
        self._held = set()
        self._previous = set()
        self._gripper = -1.
        if key_provider is not None:
            return
        if not sys.platform.startswith("linux") or any(os.environ.get(name) for name in
                ("DISPLAY", "WAYLAND_DISPLAY", "SDL_VIDEODRIVER")):
            try:
                self._open_window()
                return
            except (ImportError, RuntimeError):
                pass
        if sys.stdin.isatty():
            self._terminal = _TerminalKeys()
            print("W/S A/D Q/E move, I/K J/L U/O rotate, Space grips, R tags perturbation. "
                  "Enter saves success, F saves failure, Backspace discards, Esc quits.",
                  file=sys.stderr)
            return
        raise RuntimeError("Keyboard teleoperation requires a pygame display, a TTY, or a key_provider")

    def _open_window(self):
        import pygame

        try:
            pygame.display.init()
            self._screen = pygame.display.set_mode((512, 256))
        except pygame.error as exc:
            pygame.display.quit()
            raise RuntimeError("Could not open the pygame teleoperation window") from exc
        pygame.display.set_caption("Door teleop | Space grip, R perturb, Enter / F save, Esc quit")
        self._pygame = pygame

    def reset(self, env=None, obs=None):
        self._gripper = -1.

    def _window_keys(self, obs):
        pygame = self._pygame
        pressed = set()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pressed.add("esc")
            elif event.type == pygame.WINDOWFOCUSLOST:
                self._held.clear()
            elif event.type in (pygame.KEYDOWN, pygame.KEYUP):
                key = self._key_name(pygame.key.name(event.key))
                if event.type == pygame.KEYUP:
                    self._held.discard(key)
                elif key not in self._held:
                    self._held.add(key)
                    pressed.add(key)
        if obs is not None:
            self._screen.fill((0, 0, 0))
            for x, name in ((0, "pixels"), (256, "pixels_wrist")):
                if obs.get(name) is not None:
                    image = np.ascontiguousarray(obs[name], dtype=np.uint8)
                    surface = pygame.image.frombuffer(image, (image.shape[1], image.shape[0]), "RGB")
                    self._screen.blit(pygame.transform.scale(surface, (256, 256)), (x, 0))
            pygame.display.flip()
        return self._held | pressed, pressed

    @classmethod
    def _key_name(cls, key):
        key = key.lower()
        return cls._aliases.get(key, key)

    def step(self, obs=None):
        if self._pygame is not None:
            held, pressed = self._window_keys(obs)
        else:
            provider = self._key_provider if self._key_provider is not None else self._terminal
            held = {self._key_name(key) for key in provider()}
            pressed = held - self._previous
            self._previous = held
        if "space" in pressed:
            self._gripper = -self._gripper
        action = np.array([int(pos in held) - int(neg in held) for pos, neg in self._axes]
                          + [self._gripper], dtype=np.float32)
        command = next((value for key, value in self._commands.items() if key in pressed), None)
        return action, command, "r" in held

    def close(self):
        if self._terminal is not None:
            self._terminal.close()
            self._terminal = None
        if self._pygame is not None:
            self._pygame.display.quit()
            self._pygame = None


class GamepadTeleopInput(TeleopInput):
    """Read raw six-axis devices or SDL-mapped Xbox-style controllers.

    In raw mode, axis 6 or toggle button 0 controls grip. Buttons 1 through 5
    save success, save failure, discard, quit, and tag perturbations respectively.
    Mapped controllers use the left stick and triggers for translation, and the
    right stick and shoulders for rotation. A toggles grip. Y, X, Back, Start,
    and B correspond to buttons 1 through 5. Pass motion_axes to use raw axes.
    """

    _commands = {4: "quit", 3: "discard", 2: "save_failure", 1: "save_success"}

    def __init__(self, joystick=None, *, deadzone=0.1, axis_scale=1.,
                 motion_axes=None, gripper_axis=6):
        self.deadzone = float(deadzone)
        self.axis_scale = np.broadcast_to(np.asarray(axis_scale, dtype=np.float32), (6,))
        self.motion_axes = tuple(range(6) if motion_axes is None else motion_axes)
        self.gripper_axis = gripper_axis
        if (not 0 <= self.deadzone < 1 or not np.isfinite(self.axis_scale).all()
                or len(self.motion_axes) != 6 or min(self.motion_axes) < 0
                or (gripper_axis is not None and gripper_axis < 0)):
            raise ValueError("Expected six nonnegative axis indices, finite scale, and deadzone in [0, 1)")
        self._pygame = None
        self._controller = None
        self._owns_controller_module = None
        self._owns_display = False
        self._buttons = set()
        self._gripper = -1.
        if joystick is None:
            try:
                import pygame
            except ImportError as exc:
                raise RuntimeError("Gamepad teleoperation requires pygame") from exc
            self._pygame = pygame
            try:
                pygame.joystick.init()
                if not pygame.joystick.get_count():
                    raise RuntimeError("No joystick/gamepad is connected")
                if not pygame.display.get_init():
                    pygame.display.init()  # SDL needs the video subsystem to pump events.
                    self._owns_display = True
                joystick = pygame.joystick.Joystick(0)
                joystick.init()
                if motion_axes is None:
                    from pygame._sdl2 import controller

                    if not controller.get_init():
                        controller.init()
                        self._owns_controller_module = controller
                    if controller.is_controller(0):
                        self._controller = controller.Controller.from_joystick(joystick)
            except pygame.error as exc:
                self.close()
                raise RuntimeError(f"Could not initialize the joystick/gamepad: {exc}") from exc
            except RuntimeError:
                self.close()
                raise
        self.joystick = joystick

    def reset(self, env=None, obs=None):
        self._gripper = -1.

    def _read_controller(self):
        pygame = self._pygame
        axis = self._controller.get_axis
        button = self._controller.get_button
        motion = (axis(pygame.CONTROLLER_AXIS_LEFTX) / 32767.,
                  -axis(pygame.CONTROLLER_AXIS_LEFTY) / 32767.,
                  (axis(pygame.CONTROLLER_AXIS_TRIGGERRIGHT)
                   - axis(pygame.CONTROLLER_AXIS_TRIGGERLEFT)) / 32767.,
                  axis(pygame.CONTROLLER_AXIS_RIGHTX) / 32767.,
                  -axis(pygame.CONTROLLER_AXIS_RIGHTY) / 32767.,
                  int(button(pygame.CONTROLLER_BUTTON_RIGHTSHOULDER))
                  - int(button(pygame.CONTROLLER_BUTTON_LEFTSHOULDER)))
        mapped = (pygame.CONTROLLER_BUTTON_A, pygame.CONTROLLER_BUTTON_Y, pygame.CONTROLLER_BUTTON_X,
                  pygame.CONTROLLER_BUTTON_BACK, pygame.CONTROLLER_BUTTON_START, pygame.CONTROLLER_BUTTON_B)
        return motion, {i for i, key in enumerate(mapped) if button(key)}, False

    def _read_joystick(self):
        joystick = self.joystick
        axes = joystick.get_numaxes()
        motion = [joystick.get_axis(i) if i < axes else 0. for i in self.motion_axes]
        buttons = {i for i in range(min(6, joystick.get_numbuttons())) if joystick.get_button(i)}
        trigger = (self.gripper_axis is not None and self.gripper_axis < axes
                   and joystick.get_axis(self.gripper_axis) > 0.5)
        return motion, buttons, trigger

    def step(self, obs=None):
        if self._pygame is not None:
            self._pygame.event.pump()
        read = self._read_joystick if self._controller is None else self._read_controller
        motion, buttons, trigger = read()
        motion = np.asarray(motion, dtype=np.float32)
        motion[np.abs(motion) <= self.deadzone] = 0.
        pressed = buttons - self._buttons
        self._buttons = buttons
        if 0 in pressed:
            self._gripper = -self._gripper
        grip = 1. if trigger else self._gripper
        command = next((value for i, value in self._commands.items() if i in pressed), None)
        return _action(np.r_[motion * self.axis_scale, grip]), command, 5 in buttons

    def close(self):
        if self._pygame is not None:
            if self._controller is not None:
                self._controller.quit()
                self._controller = None
            if self._owns_controller_module is not None:
                self._owns_controller_module.quit()
                self._owns_controller_module = None
            self._pygame.joystick.quit()
            if self._owns_display:
                self._pygame.display.quit()
            self._pygame = None


class ScriptedDemoInput(TeleopInput):
    """Run the simulation expert with at most one burst per eligible stage."""

    def __init__(self, perturb_prob=0., perturb_steps=6, perturb_scale=0.35, seed=0):
        if not 0 <= perturb_prob <= 1 or perturb_steps < 1 or not 0 <= perturb_scale <= 1:
            raise ValueError("Invalid perturbation probability, duration, or scale")
        self.perturb_prob = perturb_prob
        self.perturb_steps = perturb_steps
        self.perturb_scale = perturb_scale
        self.rng = np.random.default_rng(seed)
        self._policy = None
        self.stage = "teleop"

    def reset(self, env=None, obs=None):
        from door_task.scripted_policy import ScriptedDoorPolicy

        self._policy = ScriptedDoorPolicy(env, obs)
        self._perturbed_stages = set()
        self._remaining = 0
        self.stage = self._policy.stage

    def step(self, obs=None):
        if self._policy is None:
            raise RuntimeError("Reset the scripted input with a simulation environment before stepping")
        if not self._remaining:
            expert = _action(self._policy.action(obs))
            stage = self._policy.stage
            if (stage not in {"approach", "align", "turn"} or stage in self._perturbed_stages
                    or self.rng.random() >= self.perturb_prob):
                self.stage = stage
                return expert, None, False
            self._perturbed_stages.add(stage)
            self._remaining = self.perturb_steps
            self._burst_action = _action(np.r_[self.rng.uniform(-self.perturb_scale,
                                                               self.perturb_scale, 6), expert[6]])
        self._remaining -= 1
        self.stage = "perturb"
        return self._burst_action.copy(), None, True

    def close(self):
        self._policy = None


def normalize_observation(raw_obs, fallback_time_s=None):
    """Return HDF5 frame fields from a HAL observation or training-sensor obs."""
    fallback = float(fallback_time_s or 0.)
    if "proprio" in raw_obs or "pixels" in raw_obs or "pixels_wrist" in raw_obs:
        sample = raw_obs
    else:
        from door_task.sensors import CAMERAS, training_observation

        raw = dict(raw_obs)
        stamp = raw.get("sensor_time_s")
        if stamp is None:
            stamp = raw.get("time_s")
        raw["sensor_time_s"] = fallback if stamp is None else np.asarray(stamp).item()
        for name, length in {**SENSOR_DEFAULTS, "wrist_imu": 6}.items():
            if raw.get(name) is None:
                raw[name] = np.zeros(length, dtype=np.float32)
        # The simulator adapter indexes depth whenever the corresponding RGB exists.
        missing_depths = []
        for camera, name in zip(CAMERAS, DEPTH_FIELDS):
            key = camera + "_depth_m"
            if raw.get(key) is None:
                raw[key] = np.empty(0, dtype=np.float32)
                missing_depths.append(name)
        sample = training_observation(raw)
        for name in missing_depths:
            sample.pop(name, None)

    if sample.get("pixels") is None and sample.get("pixels_wrist") is not None:
        sample = dict(sample)
        sample["pixels"] = np.array(sample["pixels_wrist"], copy=True)
        if sample.get("depth_m") is None and sample.get("depth_m_wrist") is not None:
            sample["depth_m"] = np.array(sample["depth_m_wrist"], copy=True)

    normalized = {}
    for name, (shape, dtype) in {**OBS_FIELDS, **DEPTH_FIELDS}.items():
        value = sample.get(name)
        if value is None:
            if name in DEPTH_FIELDS:
                continue
            if name == "time_s":
                value = fallback
            elif name in SENSOR_DEFAULTS:
                value = np.zeros(shape, dtype=dtype)
            else:
                raise ValueError(f"Observation is missing {name}")
        array = np.asarray(value, dtype=dtype)
        if name == "proprio" and array.shape == (9,):
            padded = np.zeros(shape, dtype=dtype)
            padded[14:23] = array
            array = padded
        if name in DEPTH_FIELDS and array.shape == (*shape, 1):
            array = array[..., 0]
        if name == "time_s" and array.shape == (1,):
            array = array.reshape(())
        if array.shape != shape:
            raise ValueError(f"Observation {name} has shape {array.shape}; expected {shape}")
        normalized[name] = float(array) if name == "time_s" else array
    return normalized


class EpisodeBuffer:
    """Snapshot obs[0], then one (action, stage, mask, obs[t+1]) per step."""

    def __init__(self, initial_obs=None, *, fallback_time_s=None):
        self.reset(initial_obs, fallback_time_s=fallback_time_s)

    def reset(self, initial_obs=None, *, fallback_time_s=None):
        """Clear the recording and optionally snapshot a new initial observation."""
        self._observations = []
        self._actions = []
        self._stages = []
        self._expert_mask = []
        if initial_obs is not None:
            self.start(initial_obs, fallback_time_s=fallback_time_s)

    @staticmethod
    def _snapshot(obs, fallback_time_s):
        return {name: value.copy() if isinstance(value, np.ndarray) else value
                for name, value in normalize_observation(obs, fallback_time_s).items()}

    def start(self, obs, *, fallback_time_s=None):
        if self._observations:
            raise RuntimeError("EpisodeBuffer already has an initial observation")
        self._observations.append(self._snapshot(obs, fallback_time_s))

    def append(self, action, next_obs, *, is_perturbation=False, stage=None, fallback_time_s=None):
        if not self._observations:
            raise RuntimeError("Start the EpisodeBuffer before appending steps")
        action = _action(action)
        if stage is None:
            stage = b"perturb" if is_perturbation else b"teleop"
        if isinstance(stage, str):
            stage = stage.encode("utf-8")
        if not isinstance(stage, bytes) or not 1 <= len(stage) <= 16 or b"\x00" in stage:
            raise ValueError("Stage must be a nonempty label of at most 16 bytes without NULs")
        self._observations.append(self._snapshot(next_obs, fallback_time_s))
        self._actions.append(action)
        self._stages.append(stage)
        self._expert_mask.append(not is_perturbation)

    def __len__(self):
        return len(self._actions)

    @property
    def steps(self):
        return len(self)

    @property
    def has_perturbation(self):
        return not all(self._expert_mask)

    @property
    def last_observation(self):
        return self._observations[-1]

    def _step_arrays(self):
        return {"action": np.asarray(self._actions, dtype="float32").reshape(-1, 7),
                "stage": np.asarray(self._stages, dtype="S16"),
                "expert_mask": np.asarray(self._expert_mask, dtype=bool)}

    def _observation_arrays(self):
        if not self._observations:
            raise ValueError("An episode needs an initial observation")
        for name, (_, dtype) in {**OBS_FIELDS, **DEPTH_FIELDS}.items():
            if all(name in frame for frame in self._observations):
                yield name, np.asarray([frame[name] for frame in self._observations], dtype=dtype)


def split_for_teleop(index: int, val_every: int = 5) -> str:
    return "val" if index > 0 and val_every > 0 and (index + 1) % val_every == 0 else "train"


def _episode_paths(root):
    return sorted((root / "episodes").glob("ep_*.h5"))


@contextmanager
def _dataset_lock(root):
    """Serialize publishers using the fixed staging paths in this dataset."""
    if os.name != "nt":
        import fcntl

        fd = os.open(root, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)
    else:
        import msvcrt

        key = hashlib.sha256(os.fsencode(os.path.normcase(root.resolve()))).hexdigest()
        lock = Path(tempfile.gettempdir()) / f"door-teleop-{key}.lock"
        with lock.open("a+b") as stream:
            # Windows supports locking a region past EOF, including an empty file.
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def _write_array(group, name, array):
    chunk_frames = 1 if array.ndim >= 3 else min(max(len(array), 1), 256)
    maxshape = None if len(array) else (None, *array.shape[1:])
    group.create_dataset(name, data=array, maxshape=maxshape, chunks=(chunk_frames, *array.shape[1:]),
                         compression="lzf", shuffle=array.dtype.itemsize > 1)


def _attr_text(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _manifest_row(root, path, attrs):
    row = {key: attrs[key] for key in MANIFEST_COLUMNS if key != "path"}
    row["path"] = path.relative_to(root).as_posix()
    for name in ("split", "protocol", "scene", "version"):
        row[name] = _attr_text(row[name])
    return row


def write_teleop_episode(root, buffer, *, index, seed=0, success, scene="real_door",
                         split=None, val_every=5, protocol=None, control_hz=20.,
                         extra_attrs=None) -> Path:
    """Publish a new episode and a manifest based on the completed HDF5 files."""
    root = Path(root)
    index = int(index)
    episode_split = split or split_for_teleop(index, val_every)
    control_hz = float(control_hz)
    if index < 0 or episode_split not in SPLITS or not np.isfinite(control_hz) or control_hz <= 0:
        raise ValueError("Expected a nonnegative index, valid split, and positive finite control_hz")
    attrs = dict(extra_attrs or {})
    attrs.update(version=VERSION, index=index, seed=int(seed), split=episode_split,
                 protocol=protocol or ("real_recovery" if buffer.has_perturbation else "real_teleop"),
                 steps=len(buffer), success=bool(success), control_hz=control_hz,
                 scene=str(scene or ""), action_frame=ACTION_FRAME)
    path = root / "episodes" / f"ep_{index:06d}.h5"
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".h5.partial")
    manifest = root / "manifest.csv"
    manifest_partial = root / "manifest.csv.partial"
    with _dataset_lock(root):
        if path.exists():
            raise FileExistsError(f"Episode already exists: {path}")
        try:
            with h5py.File(partial, "w") as episode:
                episode.attrs.update(attrs)
                obs = episode.create_group("obs")
                for name, array in buffer._observation_arrays():
                    _write_array(obs, name, array)
                for name, array in buffer._step_arrays().items():
                    _write_array(episode, name, array)

            rows = [_manifest_row(root, path, attrs)]
            for previous in _episode_paths(root):
                with h5py.File(previous, "r") as episode:
                    rows.append(_manifest_row(root, previous, episode.attrs))
            rows.sort(key=lambda row: int(row["index"]))
            with manifest_partial.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=MANIFEST_COLUMNS)
                writer.writeheader()
                writer.writerows(rows)

            partial.replace(path)
            try:
                manifest_partial.replace(manifest)
            except OSError:
                path.unlink()
                raise
        finally:
            partial.unlink(missing_ok=True)
            manifest_partial.unlink(missing_ok=True)
    return path


def _check_dataset(group, name, count, spec, errors):
    shape, dtype = spec
    expected = (count, *shape)
    dataset = group.get(name)
    if not isinstance(dataset, h5py.Dataset):
        errors.append(f"missing dataset {group.name.rstrip('/')}/{name}")
        return None
    if dataset.shape != expected or dataset.dtype != dtype:
        errors.append(f"{dataset.name} has shape {dataset.shape} and dtype {dataset.dtype}, "
                      f"expected {expected} and {dtype}")
        return None
    return dataset


def _check_episode(episode, errors):
    required = (*MANIFEST_COLUMNS[1:], "action_frame")
    missing = [name for name in required if name not in episode.attrs]
    if missing:
        errors.append(f"missing attributes: {', '.join(missing)}")
    if _attr_text(episode.attrs.get("split", "")) not in SPLITS:
        errors.append("split must be train, val, or test")
    steps = episode.attrs.get("steps")
    if not isinstance(steps, (int, np.integer)) or steps < 0:
        errors.append("steps must be a nonnegative integer")
        return None
    steps = int(steps)
    if steps < MIN_STEPS:
        errors.append(f"steps must be at least {MIN_STEPS}; found {steps}")
    hz = float(episode.attrs.get("control_hz", np.nan))
    if not np.isfinite(hz) or hz <= 0:
        errors.append("control_hz must be positive and finite")
    obs = episode.get("obs")
    if not isinstance(obs, h5py.Group):
        errors.append("missing obs group")
        return None

    times = None
    fields = {**OBS_FIELDS, **{name: spec for name, spec in DEPTH_FIELDS.items() if name in obs}}
    for name, spec in fields.items():
        dataset = _check_dataset(obs, name, steps + 1, spec, errors)
        if dataset is None:
            continue
        if name == "time_s":
            times = dataset[:]
            if not np.isfinite(times).all():
                errors.append(f"{dataset.name} contains NaN or Inf")
            continue
        # Bound memory when checking compressed images and depth for read errors.
        for start in range(0, len(dataset), 16):
            values = dataset[start:start + 16]
            if dataset.dtype.kind == "f" and not np.isfinite(values).all():
                errors.append(f"{dataset.name} contains NaN or Inf")
                break
    for name in obs.keys() - fields.keys():
        dataset = obs[name]
        if (not isinstance(dataset, h5py.Dataset) or not dataset.shape
                or dataset.shape[0] != steps + 1):
            errors.append(f"/obs/{name} must be a dataset with {steps + 1} observations")

    for name, spec in STEP_FIELDS.items():
        dataset = _check_dataset(episode, name, steps, spec, errors)
        if dataset is not None:
            values = dataset[:]
            if name == "action":
                if not np.isfinite(values).all():
                    errors.append("/action contains NaN or Inf")
                if np.any(np.abs(values) > 1.):
                    errors.append("/action contains values outside [-1, 1]")
    if times is None or not np.isfinite(times).all():
        return None
    with np.errstate(over="ignore"):
        dt = np.diff(times)
    if np.any(dt <= 0.) or not np.isfinite(dt).all():
        errors.append("time_s must be strictly increasing with finite intervals")
    if errors:
        return None
    return dt, float(np.max(np.abs(dt - 1. / hz)))


def _export_alignment(root, path):
    frames = []
    with h5py.File(path, "r") as episode:
        obs = episode["obs"]
        count = len(obs["time_s"])
        indices = np.linspace(0, count - 1, min(count, 32), dtype=int)
        times = obs["time_s"][indices]
        for i, stamp in zip(indices, times):
            step = min(i, count - 2)
            stage = episode["stage"][step].decode("utf-8", errors="replace")
            grip = episode["action"][step, 6]
            pads = " ".join(f"{value:+.2f}" for value in obs["fingerpad_normal_force"][i])
            wrench = " ".join(f"{value:+.2f}" for value in obs["wrist_wrench"][i])
            frame = Image.new("RGB", (512, 304))
            frame.paste(Image.fromarray(obs["pixels"][i]), (0, 0))
            frame.paste(Image.fromarray(obs["pixels_wrist"][i]), (256, 0))
            hud = ImageDraw.Draw(frame)
            hud.text((8, 258), f"{stamp:.3f} s   Step {i}/{count - 1}   {stage}   Grip {grip:+.2f}",
                     fill="white")
            hud.text((8, 273), f"Pad forces (N)  {pads}", fill="white")
            hud.text((8, 288), f"Wrist wrench (N, Nm)  {wrench}", fill="white")
            frames.append(frame)
        intervals = np.diff(times, append=times[-1])
        intervals[-1] = 1. / float(episode.attrs["control_hz"])
        durations = (np.rint(np.clip(intervals, 0.02, 655.35) * 100) * 10).astype(int).tolist()

    path = root / "alignment.gif"
    partial = root / "alignment.gif.partial"
    with _dataset_lock(root):
        try:
            frames[0].save(partial, format="GIF", save_all=True, append_images=frames[1:],
                           duration=durations, loop=0)
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
    return path


def validate_teleop_dataset(root, export_gif=True, *, max_dt_s=0.10):
    """Check every published episode. Timing gaps warn; invalid alignment fails."""
    root = Path(root)
    paths = _episode_paths(root)
    summary = dict(episodes=len(paths), train_episodes=0, val_episodes=0, success_episodes=0,
                   warnings=[], errors=[], dt_median_s=None, max_dt_s=None, max_jitter_s=None,
                   gif_path=None, valid=False)
    partials = sorted((*root.glob("*.partial"), *root.glob("episodes/*.partial")))
    summary["warnings"].extend(f"Leftover staging file: {path.relative_to(root).as_posix()}"
                               for path in partials if path.is_file())
    if not paths:
        summary["errors"].append("No episodes/ep_*.h5 files found")
    intervals = []
    jitters = []
    first_valid = None
    for path in paths:
        errors = []
        timing = None
        try:
            with h5py.File(path, "r") as episode:
                split = _attr_text(episode.attrs.get("split", ""))
                summary["train_episodes"] += int(split == "train")
                summary["val_episodes"] += int(split == "val")
                summary["success_episodes"] += int(bool(episode.attrs.get("success", False)))
                timing = _check_episode(episode, errors)
        except (OSError, RuntimeError, ValueError, TypeError, KeyError, OverflowError) as exc:
            errors.append(f"could not read episode: {exc}")
        summary["errors"].extend(f"{path.name}: {message}" for message in errors)
        if errors or timing is None:
            continue
        dt, jitter = timing
        intervals.append(dt)
        jitters.append(jitter)
        first_valid = first_valid or path
        if dt.max() > max_dt_s:
            summary["warnings"].append(f"{path.name}: possible dropped frames or timestamp jitter "
                                       f"(max dt {dt.max():.3f} s, max jitter {jitter:.3f} s)")
    if intervals:
        dt = np.concatenate(intervals)
        summary.update(dt_median_s=float(np.median(dt)), max_dt_s=float(dt.max()), max_jitter_s=max(jitters))
    summary["valid"] = not summary["errors"]
    if export_gif and first_valid is not None:
        try:
            summary["gif_path"] = str(_export_alignment(root, first_valid))
        except (OSError, RuntimeError, ValueError) as exc:
            summary["warnings"].append(f"Could not export alignment.gif: {exc}")
    return summary


def _env_step(env, action):
    result = env.step(action)
    if isinstance(result, Mapping):
        return result, bool(result.get("done", False)), result
    if len(result) == 3:
        obs, done, info = result
    elif len(result) == 5:
        obs, _, terminated, truncated, info = result
        done = terminated or truncated
    else:
        obs, _, done, info = result
    return obs, bool(done), info or {}


def collect_teleop_episodes(root, teleop_input: TeleopInput | None = None, *, env=None,
                            episodes=1, scene=None, seed=0, horizon=320, control_hz=20.,
                            val_every=5, randomize=True, perturb_prob=0., perturb_steps=6,
                            realtime=None, max_short_retries: int = 5) -> list[Path]:
    """Append recordings, closing the input and environment on exit.

    A supplied environment provides reset() and step(action), and optionally
    close(). Reset returns an observation or (observation, info). Step returns
    an observation mapping, a HAL (observation, done, info) tuple, a robosuite
    tuple, or a Gymnasium tuple. The info mapping can signal success directly
    or via task_state and can report an executed_action after safety filtering.
    Interactive input is paced by default when the environment does not pace
    its own steps. Scripted collection uses the environment's natural rate.
    Save, discard and quit operate on the buffer up to the last executed step.
    Save commands require at least MIN_STEPS recorded steps. At the horizon or
    environment termination, save with the reported outcome. Retry short
    terminations up to max_short_retries times in a row.
    """
    root = Path(root)
    if horizon < MIN_STEPS:
        raise ValueError(f"horizon must be at least {MIN_STEPS} steps")
    if episodes < 1 or seed < 0 or not np.isfinite(control_hz) or control_hz <= 0:
        raise ValueError("Expected positive episodes and control_hz, and a nonnegative seed")
    if not isinstance(max_short_retries, (int, np.integer)) or max_short_retries < 0:
        raise ValueError("max_short_retries must be a nonnegative integer")
    if env is None and control_hz != 20.:
        raise ValueError("The built-in DoorHandleEnv uses 20 Hz; supply an env for another rate")
    provider = (teleop_input if teleop_input is not None else
                ScriptedDemoInput(perturb_prob=perturb_prob, perturb_steps=perturb_steps, seed=seed))
    scripted = isinstance(provider, ScriptedDemoInput)
    if realtime is None:
        realtime = not (scripted or any(cls.__name__ == "RealRobotAdapter" for cls in type(env).__mro__)
                        or hasattr(env, "_period_s") or getattr(env, "paces_step", False))
    period = 1. / control_hz
    paths = []
    with ExitStack() as resources:
        if env is not None and callable(getattr(env, "close", None)):
            resources.callback(env.close)
        resources.callback(provider.close)
        indices = [int(path.stem[3:]) for path in _episode_paths(root) if path.stem[3:].isdigit()]
        index = max(indices, default=-1) + 1
        short_aborts = 0

        while len(paths) < episodes:
            episode_seed = seed + index
            with ExitStack() as attempt:
                current_env = env
                if current_env is None:
                    from door_task import make_env

                    current_env = make_env(scene=scene, seed=episode_seed, horizon=horizon,
                                           training_sensors=True, camera_obs=True,
                                           randomize_placement=randomize)
                    attempt.callback(current_env.close)
                raw = current_env.reset()
                if isinstance(raw, tuple):
                    raw, _ = raw
                buffer = EpisodeBuffer(raw)
                provider.reset(current_env, raw if scripted else buffer.last_observation)
                success = False
                cycle_started = time.monotonic() if realtime else None
                previous_step_time = None
                for _ in range(horizon):
                    action, command, perturbation = provider.step(raw if scripted else buffer.last_observation)
                    if command == "quit":
                        return paths
                    if command == "discard":
                        break
                    if command in ("save_success", "save_failure"):
                        if buffer.steps >= MIN_STEPS:
                            success = command == "save_success"
                            break
                        print(f"Ignoring {command}. Recorded {buffer.steps} of the {MIN_STEPS} "
                              "steps required to save.", file=sys.stderr)
                        command = None
                    if command is not None:
                        raise ValueError(f"Unknown teleoperation command: {command!r}")
                    action = _action(action)
                    raw, done, info = _env_step(current_env, action.copy())
                    # Use one nominal period for the first action's fallback timestamp.
                    dt = period
                    if realtime:
                        step_time = time.monotonic()
                        if previous_step_time is not None:
                            dt = step_time - previous_step_time
                        previous_step_time = step_time
                    fallback = buffer.last_observation["time_s"] + dt
                    executed = info.get("executed_action")
                    buffer.append(action if executed is None else executed, raw,
                                  stage=getattr(provider, "stage", None),
                                  is_perturbation=perturbation, fallback_time_s=fallback)
                    task_state = info.get("task_state")
                    success = bool(info.get("success", task_state.get("success", False)
                                            if isinstance(task_state, Mapping) else False))
                    if realtime:
                        remaining = cycle_started + period - time.monotonic()
                        if remaining > 0:
                            time.sleep(remaining)
                        cycle_started = time.monotonic()
                    if done or (scripted and success and buffer.steps >= MIN_STEPS):
                        break

                if command == "discard":
                    short_aborts = 0
                    continue
                if buffer.steps < MIN_STEPS:
                    short_aborts += 1
                    message = (f"Environment terminated after {buffer.steps} steps. "
                               f"Episodes require at least {MIN_STEPS} steps.")
                    if short_aborts > max_short_retries:
                        raise RuntimeError(f"{message} Aborted {short_aborts} consecutive short episodes.")
                    print(f"{message} Retrying ({short_aborts}/{max_short_retries}).", file=sys.stderr)
                    continue
                paths.append(write_teleop_episode(
                    root, buffer, index=index, seed=episode_seed, success=success,
                    scene=scene if scene is not None else ("" if env is None else "real_door"),
                    val_every=val_every, control_hz=control_hz))
                index += 1
                short_aborts = 0
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--input", choices=("scripted", "keyboard", "gamepad"), default="scripted")
    parser.add_argument("--scene", help="Simulation scene ID, such as door01")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--no-gif", action="store_true")
    parser.add_argument("--val-every", type=int, default=5)
    parser.add_argument("--horizon", type=int, default=320)
    parser.add_argument("--control-hz", type=float, default=20., help="The built-in simulator uses 20 Hz")
    parser.add_argument("--perturb-prob", type=float, default=0.)
    parser.add_argument("--perturb-steps", type=int, default=6)
    parser.add_argument("--no-randomize", action="store_true")
    args = parser.parse_args(argv)
    try:
        if not args.validate_only:
            if args.horizon < MIN_STEPS:
                parser.error(f"--horizon must be at least {MIN_STEPS} steps")
            if args.episodes < 1 or args.seed < 0 or args.control_hz != 20.:
                parser.error("Use positive episodes, a nonnegative seed, and 20 Hz for simulation")
            inputs = {"scripted": lambda: None, "keyboard": KeyboardTeleopInput,
                      "gamepad": GamepadTeleopInput}
            paths = collect_teleop_episodes(
                args.out, inputs[args.input](), episodes=args.episodes, scene=args.scene,
                seed=args.seed, horizon=args.horizon, control_hz=args.control_hz,
                val_every=args.val_every, randomize=not args.no_randomize,
                perturb_prob=args.perturb_prob, perturb_steps=args.perturb_steps)
            if not paths:
                return 0
        summary = validate_teleop_dataset(args.out, export_gif=not args.no_gif)
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"teleop_collect: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    return int(not summary["valid"])


if __name__ == "__main__":
    raise SystemExit(main())
