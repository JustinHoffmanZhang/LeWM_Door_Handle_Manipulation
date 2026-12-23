"""Recorder, input, and dataset quality tests without live hardware."""

from contextlib import redirect_stderr
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import h5py
import numpy as np
from PIL import Image

from robot_hal import DoorRobotAdapter, MirrorDoorAdapter
from teleop_collect import (
    ACTION_FRAME, MANIFEST_COLUMNS, VERSION, EpisodeBuffer, GamepadTeleopInput,
    KeyboardTeleopInput, ScriptedDemoInput, TeleopInput, collect_teleop_episodes,
    normalize_observation, split_for_teleop, validate_teleop_dataset, write_teleop_episode,
)


SCRIPT = Path(__file__).resolve().with_name("teleop_collect.py")
ACTION = np.array([0.2, -0.1, 0.3, 0., 0.4, -0.5, -1.], dtype=np.float32)


def observation(i=0, *, stamp=None, depth=False):
    proprio = np.zeros(23, dtype=np.float32)
    proprio[0] = i
    proprio[20] = 1.  # Unit quaternion in xyzw order.
    obs = dict(pixels=np.full((256, 256, 3), (10 + i, 20, 30), dtype=np.uint8),
               pixels_wrist=np.full((256, 256, 3), (40, 50 + i, 60), dtype=np.uint8),
               proprio=proprio, time_s=0.05 * i if stamp is None else stamp)
    if depth:
        obs.update(depth_m=np.full((256, 256, 1), 1.25, dtype=np.float64),
                   depth_m_wrist=np.full((256, 256), 0.25, dtype=np.float32))
    return obs


def episode_buffer(steps=8, *, stamps=None, perturb=False, depth=False):
    stamps = np.arange(steps + 1) * 0.05 if stamps is None else stamps
    buffer = EpisodeBuffer(observation(stamp=stamps[0], depth=depth))
    for i in range(steps):
        changed = perturb and i == 2
        buffer.append(ACTION, observation(i + 1, stamp=stamps[i + 1], depth=depth),
                      is_perturbation=changed, stage="align" if i == 1 else None)
    return buffer


class DatasetTests(unittest.TestCase):
    def test_normalize_wrist_only_rgb_and_optional_depth(self):
        for has_depth in (False, True):
            with self.subTest(has_depth=has_depth):
                raw = observation(depth=has_depth)
                raw["pixels"] = raw["depth_m"] = None
                normalized = normalize_observation(raw)
                np.testing.assert_array_equal(normalized["pixels"], raw["pixels_wrist"])
                self.assertFalse(np.shares_memory(normalized["pixels"], raw["pixels_wrist"]))
                self.assertIsNone(raw["pixels"])
                self.assertIsNone(raw["depth_m"])
                if has_depth:
                    np.testing.assert_array_equal(normalized["depth_m"], raw["depth_m_wrist"])
                    self.assertFalse(np.shares_memory(normalized["depth_m"], raw["depth_m_wrist"]))
                    raw["pixels"] = raw["pixels_wrist"].copy()
                    self.assertNotIn("depth_m", normalize_observation(raw))
                else:
                    self.assertNotIn("depth_m", normalized)
                    self.assertNotIn("depth_m_wrist", normalized)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_atomic_write_and_sorted_manifest(self):
        buffer = episode_buffer(perturb=True, depth=True)
        write_teleop_episode(self.root, buffer, index=4, seed=10, success=False)
        actual_replace = Path.replace
        replacements = []

        def track_replace(partial, final):
            self.assertTrue(partial.is_file())
            replacements.append((partial.name, Path(final).name))
            if partial.suffixes == [".h5", ".partial"]:
                self.assertFalse(final.exists())
                with h5py.File(partial, "r") as file:
                    self.assertEqual(file.attrs["steps"], 8)
            return actual_replace(partial, final)

        with patch.object(Path, "replace", track_replace):
            path = write_teleop_episode(self.root, buffer, index=0, seed=6, success=True,
                                        scene="door01", extra_attrs={"operator": "tester", "steps": 100})
        self.assertEqual(replacements, [("ep_000000.h5.partial", "ep_000000.h5"),
                                        ("manifest.csv.partial", "manifest.csv")])
        self.assertEqual(list(self.root.rglob("*.partial")), [])
        with h5py.File(path, "r") as file:
            self.assertEqual(file.attrs["version"], VERSION)
            self.assertEqual(file.attrs["action_frame"], ACTION_FRAME)
            self.assertEqual(file.attrs["operator"], "tester")
            self.assertEqual(file.attrs["steps"], 8)
            self.assertEqual(file.attrs["protocol"], "real_recovery")
            self.assertEqual(file.attrs["control_hz"], 20.)
            np.testing.assert_array_equal(file["obs/proprio"][:, 0], np.arange(9))
            np.testing.assert_array_equal(file["action"][:], np.tile(ACTION, (8, 1)))
            self.assertEqual(file["stage"].dtype, np.dtype("S16"))
            self.assertEqual(file["stage"][:3].tolist(), [b"teleop", b"align", b"perturb"])
            np.testing.assert_array_equal(file["expert_mask"][:], np.arange(8) != 2)
            self.assertEqual(file["obs/depth_m"].shape, (9, 256, 256))
            self.assertEqual(file["obs/depth_m_wrist"][0, 0, 0], 0.25)
            datasets = [*file["obs"].values(), file["action"], file["stage"], file["expert_mask"]]
            for dataset in datasets:
                self.assertEqual(dataset.compression, "lzf", dataset.name)
                self.assertEqual(dataset.shuffle, dataset.dtype.itemsize > 1, dataset.name)
                if dataset.ndim >= 3:
                    self.assertEqual(dataset.chunks[0], 1)
        with (self.root / "manifest.csv").open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            self.assertEqual(reader.fieldnames, list(MANIFEST_COLUMNS))
            rows = list(reader)
        self.assertEqual([row["index"] for row in rows], ["0", "4"])
        self.assertEqual([row["path"] for row in rows], ["episodes/ep_000000.h5", "episodes/ep_000004.h5"])
        self.assertEqual([row["split"] for row in rows], ["train", "val"])
        self.assertEqual([row["success"] for row in rows], ["True", "False"])
        self.assertEqual([row["seed"] for row in rows], ["6", "10"])

    def test_failed_manifest_publication_cleans_staging(self):
        buffer = episode_buffer()
        write_teleop_episode(self.root, buffer, index=0, success=True)
        manifest = self.root / "manifest.csv"
        previous = manifest.read_bytes()
        actual_replace = Path.replace

        def fail_manifest(partial, final):
            if final == manifest:
                raise PermissionError("manifest busy")
            return actual_replace(partial, final)

        with patch.object(Path, "replace", fail_manifest), self.assertRaisesRegex(PermissionError, "busy"):
            write_teleop_episode(self.root, buffer, index=1, success=True)
        self.assertEqual(manifest.read_bytes(), previous)
        self.assertEqual([path.name for path in (self.root / "episodes").iterdir()], ["ep_000000.h5"])
        self.assertEqual(list(self.root.rglob("*.partial")), [])
        self.assertTrue(write_teleop_episode(self.root, buffer, index=1, success=False).exists())

    def test_buffer_copies_frames_and_only_keeps_complete_depth_streams(self):
        frame = observation(depth=True)
        buffer = EpisodeBuffer(frame)
        frame["time_s"] = None
        frame["proprio"][0] = 42.
        frame["pixels"][0, 0] = [1, 2, 3]
        frame["depth_m"] = None
        buffer.append(ACTION, frame, fallback_time_s=0.05)
        frame["proprio"][0] = -1.
        with self.assertRaisesRegex(ValueError, "16 bytes"):
            buffer.append(ACTION, frame, stage="é" * 9)
        path = write_teleop_episode(self.root, buffer, index=0, success=False)
        with h5py.File(path, "r") as file:
            obs = file["obs"]
            np.testing.assert_array_equal(obs["proprio"][:, 0], [0., 42.])
            np.testing.assert_array_equal(obs["pixels"][:, 0, 0], [[10, 20, 30], [1, 2, 3]])
            np.testing.assert_array_equal(obs["time_s"][:], [0., 0.05])
            self.assertNotIn("depth_m", obs)
            self.assertIn("depth_m_wrist", obs)

    def test_buffer_reset_clears_steps_and_optionally_restarts(self):
        buffer = episode_buffer(perturb=True)
        self.assertEqual(buffer.steps, 8)
        buffer.reset()
        self.assertEqual(buffer.steps, 0)
        self.assertFalse(buffer.has_perturbation)
        with self.assertRaisesRegex(RuntimeError, "Start the EpisodeBuffer"):
            buffer.append(ACTION, observation())

        buffer.start(observation())
        buffer.append(ACTION, observation(1), is_perturbation=True)
        buffer.reset(dict(observation(2), time_s=None), fallback_time_s=12.)
        self.assertEqual(buffer.steps, 0)
        self.assertEqual(buffer.last_observation["time_s"], 12.)
        buffer.append(ACTION, observation(3, stamp=12.05))
        path = write_teleop_episode(self.root, buffer, index=0, success=True)
        with h5py.File(path, "r") as file:
            np.testing.assert_array_equal(file["obs/proprio"][:, 0], [2., 3.])
            np.testing.assert_array_equal(file["stage"][:], [b"teleop"])
            np.testing.assert_array_equal(file["expert_mask"][:], [True])

    def test_missing_and_none_sensors_work_with_build_robot_state(self):
        from door_lewm import build_robot_state

        buffer = EpisodeBuffer(observation())
        next_obs = dict(observation(1), fingerpad_normal_force=None, wrist_wrench=None, time_s=None)
        buffer.append(ACTION, next_obs, fallback_time_s=0.05)
        sample = normalize_observation(next_obs)
        self.assertEqual(sample["time_s"], 0.)
        path = write_teleop_episode(self.root, buffer, index=0, success=True)
        with h5py.File(path, "r") as file:
            obs = file["obs"]
            forces = obs["fingerpad_normal_force"][:]
            wrench = obs["wrist_wrench"][:]
            for values, dim in ((forces, 2), (wrench, 6)):
                self.assertEqual(values.dtype, np.float32)
                np.testing.assert_array_equal(values, np.zeros((2, dim), dtype=np.float32))
            state = build_robot_state(obs["proprio"][:], forces, wrench).numpy()
            self.assertEqual(state.shape, (2, 33))
            np.testing.assert_array_equal(state[:, -8:], 0.)
            np.testing.assert_array_equal(obs["time_s"][:], [0., 0.05])

    def test_compact_proprio_records_canonical_eef_only_dataset(self):
        from door_lewm import build_robot_state
        from door_v1_train import Windows, load_real_rows

        steps = 8
        compact = np.array([[0.2 + i * 0.01, -0.1, 0.3, 0.5, -0.5, 0.5, 0.5, 0.04, -0.02]
                            for i in range(steps + 1)], dtype=np.float64)
        buffer = EpisodeBuffer(dict(observation(), proprio=compact[0]))
        for i in range(1, steps + 1):
            buffer.append(ACTION, dict(observation(i), proprio=compact[i]))
        path = write_teleop_episode(self.root, buffer, index=0, success=True)

        expected_state = build_robot_state(compact, modality="eef_only").numpy()
        with h5py.File(path, "r") as file:
            proprio = file["obs/proprio"][:]
            self.assertEqual(proprio.shape, (steps + 1, 23))
            self.assertEqual(proprio.dtype, np.float32)
            np.testing.assert_array_equal(proprio[:, :14], 0.)
            np.testing.assert_array_equal(proprio[:, 14:23], compact.astype(np.float32))
            state = build_robot_state(proprio, modality="eef_only").numpy()
            np.testing.assert_array_equal(state, expected_state)

        summary = validate_teleop_dataset(self.root, export_gif=False)
        self.assertTrue(summary["valid"], summary)
        train_rows = [row for row in load_real_rows(self.root) if row["split"] == "train"]
        windows = Windows(self.root, train_rows, modality="eef_only")
        self.assertEqual(len(windows), 2)
        for i in range(len(windows)):
            with self.subTest(window=i):
                np.testing.assert_array_equal(windows[i]["state_seq"], expected_state[i:i + 8])

    def test_first_episode_is_a_cem_reference_even_when_val_every_is_one(self):
        self.assertEqual([split_for_teleop(i) for i in range(6)], ["train"] * 4 + ["val", "train"])
        self.assertEqual([split_for_teleop(i, 1) for i in range(3)], ["train", "val", "val"])
        self.assertEqual(split_for_teleop(4, 0), "train")
        self.assertEqual(split_for_teleop(4, -1), "train")
        path = write_teleop_episode(self.root, episode_buffer(), index=0, success=True, val_every=1)
        self.assertEqual(path.name, "ep_000000.h5")
        with h5py.File(path, "r") as reference:
            self.assertEqual(reference.attrs["split"], "train")
            self.assertTrue(reference.attrs["success"])
            self.assertEqual(reference.attrs["protocol"], "real_teleop")
            for name, shape in (("pixels", (9, 256, 256, 3)), ("pixels_wrist", (9, 256, 256, 3)),
                                ("proprio", (9, 23)), ("fingerpad_normal_force", (9, 2)),
                                ("wrist_wrench", (9, 6))):
                self.assertEqual(reference[f"obs/{name}"].shape, shape)
            self.assertEqual(reference["action"].shape, (8, 7))

    def test_clean_validation(self):
        write_teleop_episode(self.root, episode_buffer(depth=True), index=0, success=True)
        write_teleop_episode(self.root, episode_buffer(), index=1, success=False, val_every=1)
        summary = validate_teleop_dataset(self.root, export_gif=False)
        self.assertTrue(summary["valid"], summary)
        self.assertEqual((summary["episodes"], summary["train_episodes"], summary["val_episodes"],
                          summary["success_episodes"]), (2, 1, 1, 1))
        self.assertEqual(summary["warnings"], [])
        self.assertEqual(summary["errors"], [])
        self.assertIsNone(summary["gif_path"])
        self.assertAlmostEqual(summary["dt_median_s"], 0.05)
        self.assertAlmostEqual(summary["max_dt_s"], 0.05)
        self.assertAlmostEqual(summary["max_jitter_s"], 0.)

    def test_validation_warns_about_leftover_partial_files(self):
        write_teleop_episode(self.root, episode_buffer(), index=0, success=True)
        partials = ("manifest.csv.partial", "episodes/ep_000001.h5.partial")
        for name in partials:
            (self.root / name).write_bytes(b"incomplete")
        summary = validate_teleop_dataset(self.root, export_gif=False)
        self.assertTrue(summary["valid"], summary)
        self.assertEqual(summary["episodes"], 1)
        self.assertEqual(len(summary["warnings"]), len(partials))
        for name in partials:
            self.assertIn(name, "\n".join(summary["warnings"]))
            self.assertTrue((self.root / name).is_file())

    def test_trainer_loads_teleop_dataset_windows(self):
        from door_v1_train import Windows, load_real_rows

        write_teleop_episode(self.root, episode_buffer(perturb=True), index=0, success=True)
        train_rows = [row for row in load_real_rows(self.root) if row["split"] == "train"]
        self.assertEqual(train_rows, [dict(path="episodes/ep_000000.h5", steps=8, success=True,
                                           split="train", protocol="real_recovery")])
        windows = Windows(self.root, train_rows)
        self.assertEqual(len(windows), 2)
        for i in range(len(windows)):
            with self.subTest(window=i):
                item = windows[i]
                self.assertEqual(item["index"], i)
                self.assertTrue(item["success"])
                self.assertEqual(item["state_seq"].shape, (8, 33))
                self.assertEqual(item["action"].shape, (7, 7))
                for key in ("crop_seq", "wrist_seq"):
                    self.assertEqual(item[key].shape, (8, 112, 112, 3))
                np.testing.assert_array_equal(item["state_seq"][:, 0], np.arange(i, i + 8))
                np.testing.assert_array_equal(item["action"], np.tile(ACTION, (7, 1)))
                self.assertEqual(item["expert_mask"].dtype, np.dtype(bool))
                np.testing.assert_array_equal(item["expert_mask"], np.arange(i, i + 7) != 2)

    def test_timestamp_gap_warns_without_invalidating_episode(self):
        times = np.arange(9) * 0.05
        times[4:] += 0.10
        write_teleop_episode(self.root, episode_buffer(stamps=times), index=0, success=True)
        summary = validate_teleop_dataset(self.root, export_gif=False)
        self.assertTrue(summary["valid"], summary)
        self.assertIn("dropped frames", summary["warnings"][0])
        self.assertAlmostEqual(summary["dt_median_s"], 0.05)
        self.assertAlmostEqual(summary["max_dt_s"], 0.15)
        self.assertAlmostEqual(summary["max_jitter_s"], 0.10)

    def test_validation_rejects_nonfinite_values(self):
        for name in ("obs/proprio", "obs/fingerpad_normal_force", "obs/wrist_wrench", "obs/time_s",
                     "obs/depth_m", "action"):
            for number in (np.nan, np.inf):
                with self.subTest(name=name, number=number), tempfile.TemporaryDirectory(dir=self.root) as root:
                    path = write_teleop_episode(root, episode_buffer(depth=True), index=0, success=True)
                    with h5py.File(path, "r+") as file:
                        data = file[name]
                        data[(0,) * data.ndim] = number
                    summary = validate_teleop_dataset(root, export_gif=False)
                    self.assertFalse(summary["valid"], summary)
                    self.assertTrue(any(f"/{name} contains NaN or Inf" in error for error in summary["errors"]))

    def test_validation_rejects_bad_alignment_and_metadata(self):
        cases = {
            "range": ("action", (4, 5), 1.0001, "outside [-1, 1]"),
            "backward time": ("obs/time_s", 4, 0.10, "strictly increasing"),
            "repeated time": ("obs/time_s", 4, 0.15, "strictly increasing"),
            "missing attr": ("version", None, None, "missing attributes: version"),
            "split": ("split", None, "dev", "split must be"),
        }
        for case, (key, idx, value, message) in cases.items():
            with self.subTest(case=case), tempfile.TemporaryDirectory(dir=self.root) as root:
                path = write_teleop_episode(root, episode_buffer(), index=0, success=True)
                with h5py.File(path, "r+") as file:
                    if idx is not None:
                        file[key][idx] = file[key][idx - 1] if case == "repeated time" else value
                    elif value is None:
                        del file.attrs[key]
                    else:
                        file.attrs[key] = value
                summary = validate_teleop_dataset(root, export_gif=False)
                self.assertFalse(summary["valid"], summary)
                self.assertIn(message, "\n".join(summary["errors"]))

    def test_validation_requires_exact_dataset_shapes_and_dtypes(self):
        replacements = (("obs/pixels", (9, 256, 256, 3), "float32"),
                        ("obs/pixels_wrist", (9, 128, 256, 3), "uint8"),
                        ("obs/proprio", (8, 23), "float32"), ("action", (9, 7), "float32"),
                        ("stage", (8,), "S15"), ("expert_mask", (8,), "uint8"),
                        ("obs/depth_m", (9, 256, 256, 1), "float32"))
        for name, shape, dtype in replacements:
            with self.subTest(name=name), tempfile.TemporaryDirectory(dir=self.root) as root:
                path = write_teleop_episode(root, episode_buffer(depth=True), index=0, success=True)
                with h5py.File(path, "r+") as file:
                    del file[name]
                    file.create_dataset(name, shape=shape, dtype=dtype)
                summary = validate_teleop_dataset(root, export_gif=False)
                self.assertFalse(summary["valid"], summary)
                self.assertIn(f"/{name} has shape", "\n".join(summary["errors"]))

    def test_validation_rejects_short_and_unreadable_episodes_and_uses_valid_one_for_gif(self):
        write_teleop_episode(self.root, episode_buffer(7), index=0, success=True)
        write_teleop_episode(self.root, episode_buffer(), index=1, success=True)
        bad = self.root / "episodes" / "ep_000002.h5"
        bad.write_bytes(b"corrupt HDF5")
        truncated = self.root / "episodes" / "ep_000003.h5"
        with (self.root / "episodes" / "ep_000001.h5").open("rb") as stream:
            truncated.write_bytes(stream.read(128))
        summary = validate_teleop_dataset(self.root)
        self.assertFalse(summary["valid"], summary)
        self.assertEqual(summary["episodes"], 4)
        self.assertIn("at least 8", summary["errors"][0])
        self.assertIn("ep_000002.h5: could not read", summary["errors"][1])
        self.assertIn("ep_000003.h5: could not read", summary["errors"][2])
        self.assertEqual(Path(summary["gif_path"]), self.root / "alignment.gif")
        with Image.open(summary["gif_path"]) as image:
            self.assertEqual(image.size, (512, 304))
            self.assertEqual(image.n_frames, 9)
            preview = image.convert("RGB")
            expected = observation()
            np.testing.assert_array_equal(preview.crop((0, 0, 256, 256)), expected["pixels"])
            np.testing.assert_array_equal(preview.crop((256, 0, 512, 256)), expected["pixels_wrist"])
            for y in (256, 271, 286):
                self.assertIsNotNone(preview.crop((0, y, 512, y + 15)).getbbox())
        self.assertFalse((self.root / "alignment.gif.partial").exists())


class InputTests(unittest.TestCase):
    def test_injected_keyboard_mapping_and_gripper_edges(self):
        keys = iter([(), ("W", "a", "q", "i", "j", "u", "space", "r"),
                     ("space", "r"), ("s", "d", "e", "k", "l", "o"), (" ", "Return"),
                     ("Space", "Return"), ("f",), ("BACKSPACE",), ("Escape",)])
        provider = KeyboardTeleopInput(lambda: next(keys))
        self.addCleanup(provider.close)
        self.assertIsInstance(provider, TeleopInput)
        provider.reset()
        expected = [([0.] * 6 + [-1.], None, False), ([1.] * 7, None, True),
                    ([0.] * 6 + [1.], None, True), ([-1.] * 6 + [1.], None, False),
                    ([0.] * 6 + [-1.], "save_success", False), ([0.] * 6 + [-1.], None, False),
                    ([0.] * 6 + [-1.], "save_failure", False), ([0.] * 6 + [-1.], "discard", False),
                    ([0.] * 6 + [-1.], "quit", False)]
        for axes, command, perturb in expected:
            action, got_command, got_perturb = provider.step()
            self.assertEqual(action.dtype, np.float32)
            self.assertEqual(action.shape, (7,))
            np.testing.assert_array_equal(action, axes)
            self.assertEqual((got_command, got_perturb), (command, perturb))

    def test_keyboard_reports_missing_interactive_source(self):
        with patch.dict(os.environ, {}, clear=True), patch("sys.platform", "linux"), \
                patch("sys.stdin.isatty", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "display, a TTY, or a key_provider"):
                KeyboardTeleopInput()

    def test_gamepad_reports_disconnected_device(self):
        pygame = Mock()
        pygame.error = RuntimeError
        pygame.joystick.get_count.return_value = 0
        with patch.dict(sys.modules, {"pygame": pygame}):
            with self.assertRaisesRegex(RuntimeError, "No joystick/gamepad is connected"):
                GamepadTeleopInput()
        pygame.joystick.quit.assert_called_once()

    def test_gamepad_six_axes_buttons_and_trigger(self):
        axes = [0.05, -0.2, 0.3, -0.75, 0.8, -0.9, -1.]
        buttons = {5}
        joystick = Mock(get_numaxes=lambda: len(axes), get_axis=lambda i: axes[i],
                        get_numbuttons=lambda: 6, get_button=lambda i: i in buttons)
        provider = GamepadTeleopInput(joystick, deadzone=0.1, axis_scale=[2, 2, 2, 2, -1, 1])
        self.addCleanup(provider.close)
        action, command, perturb = provider.step()
        self.assertEqual(action.dtype, np.float32)
        np.testing.assert_allclose(action, [0., -0.4, 0.6, -1., -0.8, -0.9, -1.])
        self.assertIsNone(command)
        self.assertIs(perturb, True)
        axes[6] = 0.8
        self.assertEqual(provider.step()[0][6], 1.)
        axes[6] = -1.
        buttons.clear()
        buttons.update({0, 1})
        action, command, perturb = provider.step()
        self.assertEqual(action[6], 1.)
        self.assertEqual(command, "save_success")
        self.assertIs(perturb, False)
        self.assertEqual(provider.step()[0][6], 1.)
        self.assertIsNone(provider.step()[1])
        for button, command in ((2, "save_failure"), (3, "discard"), (4, "quit")):
            buttons.clear()
            buttons.add(button)
            self.assertEqual(provider.step()[1], command)
        buttons.clear()
        buttons.add(0)
        self.assertEqual(provider.step()[0][6], -1.)

    def test_mapped_gamepad_uses_neutral_triggers_and_buttons(self):
        import pygame
        from pygame._sdl2 import controller

        values = {}
        buttons = set()
        mapped = Mock(get_axis=lambda key: values.get(key, 0), get_button=lambda key: key in buttons)
        with patch.multiple(pygame.joystick, init=Mock(), quit=Mock(),
                            get_count=Mock(return_value=1), Joystick=Mock()), \
                patch.object(pygame.display, "get_init", return_value=True), \
                patch.object(pygame.event, "pump"), \
                patch.multiple(controller, get_init=Mock(return_value=True),
                               is_controller=Mock(return_value=True),
                               Controller=Mock(from_joystick=Mock(return_value=mapped))):
            provider = GamepadTeleopInput()
            try:
                np.testing.assert_array_equal(provider.step()[0], [0.] * 6 + [-1.])
                values[pygame.CONTROLLER_AXIS_TRIGGERRIGHT] = 32767
                buttons.update((pygame.CONTROLLER_BUTTON_LEFTSHOULDER, pygame.CONTROLLER_BUTTON_Y))
                action, command, tag = provider.step()
                np.testing.assert_array_equal(action, [0., 0., 1., 0., 0., -1., -1.])
                self.assertEqual(command, "save_success")
                self.assertFalse(tag)
            finally:
                provider.close()
        mapped.quit.assert_called_once()


class CollectionTests(unittest.TestCase):
    def test_wrist_only_collection_and_alignment_gif_with_optional_mirror(self):
        class WristRobot(DoorRobotAdapter):
            _period_s = 0.05

            def __init__(self, depth):
                self.depth = depth
                self.step_index = 0
                self.closed = False
                self.commands = []

            def frame(self):
                obs = observation(self.step_index, depth=self.depth)
                del obs["pixels"]
                obs.pop("depth_m", None)
                obs["proprio"] = np.array([0.12, 0., 1., 0., 0., 0., 1., 0.04, 0.])
                obs["pixels_wrist"][:, 128:] = (180, 190, 200)
                if self.depth:
                    obs["depth_m_wrist"][:, 128:] = 0.75
                return obs

            def reset(self):
                self.step_index = 0
                return self.frame()

            def step(self, action):
                self.commands.append(action.copy())
                self.step_index += 1
                return self.frame(), False, {"executed_action": action * 0.5, "success": True}

            def close(self):
                self.closed = True

        for mirrored in (False, True):
            for depth in (False, True):
                with self.subTest(mirrored=mirrored, depth=depth), tempfile.TemporaryDirectory() as root:
                    physical = WristRobot(depth)
                    adapter = MirrorDoorAdapter(physical) if mirrored else physical
                    provider = Mock(spec=TeleopInput)
                    provider.step.return_value = (ACTION, None, False)
                    with patch("teleop_collect.time.sleep") as sleep:
                        paths = collect_teleop_episodes(root, provider, env=adapter, horizon=8)
                    sleep.assert_not_called()
                    self.assertTrue(physical.closed)
                    self.assertEqual(len(paths), 1)
                    expected_command = ACTION.copy()
                    if mirrored:
                        expected_command[[0, 4, 5]] *= -1
                    np.testing.assert_array_equal(physical.commands, np.tile(expected_command, (8, 1)))

                    with h5py.File(paths[0], "r") as file:
                        frames = file["obs"]
                        np.testing.assert_array_equal(frames["pixels"][:], frames["pixels_wrist"][:])
                        expected_color = (180, 190, 200) if mirrored else (40, 50, 60)
                        np.testing.assert_array_equal(frames["pixels"][0, 0, 0], expected_color)
                        np.testing.assert_allclose(frames["proprio"][:, 14], -0.12 if mirrored else 0.12)
                        np.testing.assert_allclose(frames["time_s"][:], 0.05 * np.arange(9))
                        np.testing.assert_array_equal(file["action"][:], np.tile(ACTION * 0.5, (8, 1)))
                        if depth:
                            np.testing.assert_array_equal(frames["depth_m"][:], frames["depth_m_wrist"][:])
                            self.assertEqual(frames["depth_m"][0, 0, 0], 0.75 if mirrored else 0.25)
                        else:
                            self.assertNotIn("depth_m", frames)
                            self.assertNotIn("depth_m_wrist", frames)
                    summary = validate_teleop_dataset(root)
                    self.assertTrue(summary["valid"], summary)
                    self.assertEqual(summary["warnings"], [])
                    with Image.open(Path(root) / "alignment.gif") as gif:
                        self.assertEqual(gif.size, (512, 304))
                        self.assertEqual(gif.n_frames, 9)
                        frame = gif.convert("RGB")
                        self.assertEqual(frame.getpixel((0, 0)), expected_color)
                        self.assertEqual(frame.getpixel((256, 0)), expected_color)

    def test_real_robot_uses_only_adapter_pacing(self):
        from robot_hal import RealRobotAdapter, TimestampedSensorBuffer

        now = 0.
        command_times = []

        class Robot(RealRobotAdapter):
            disconnected = False

            def publish(self):
                sample = observation(stamp=now)
                sample["proprio"][16] = 1.  # Z position within the safety workspace.
                self.sensor_buffer.push_fixed_rgb(now, sample["pixels"])
                self.sensor_buffer.push_wrist_rgb(now, sample["pixels_wrist"])
                self.sensor_buffer.push_robot_state(now, sample["proprio"])

            def _move_to_home(self):
                self.publish()

            def _send_osc_delta(self, safe_action_7d):
                command_times.append(now)

            def _disconnect(self):
                self.disconnected = True

        robot = Robot(TimestampedSensorBuffer())

        def sleep_and_publish(delay):
            nonlocal now
            now += delay
            robot.publish()

        def read_keys():
            nonlocal now
            now += 0.002
            return ("w",)

        robot_clock = Mock(monotonic=lambda: now, sleep=Mock(side_effect=sleep_and_publish))
        recorder_clock = Mock(monotonic=lambda: now, sleep=Mock(side_effect=sleep_and_publish))
        provider = KeyboardTeleopInput(read_keys)
        with tempfile.TemporaryDirectory() as root:
            with patch("robot_hal.time", robot_clock), patch("teleop_collect.time", recorder_clock):
                paths = collect_teleop_episodes(root, provider, env=robot, horizon=8)
            recorder_clock.sleep.assert_not_called()
            self.assertEqual(robot_clock.sleep.call_count, 8)
            self.assertEqual(robot.guard.summary()["overruns"], 0)
            np.testing.assert_allclose(robot.guard.plan_ms_history, np.full(8, 2.))
            np.testing.assert_allclose(command_times, 0.002 + 0.05 * np.arange(8))
            with h5py.File(paths[0], "r") as file:
                np.testing.assert_allclose(file["obs/time_s"][:], 0.05 * np.arange(9))
            self.assertTrue(validate_teleop_dataset(root, export_gif=False)["valid"])
            self.assertTrue(robot.disconnected)

    def test_interactive_pacing_waits_after_each_step(self):
        now = 0.
        step_times = []

        def step(action):
            nonlocal now
            step_times.append(now)
            now += 0.01
            return dict(observation(), time_s=None)

        def sleep(delay):
            nonlocal now
            now += delay

        env = Mock(spec=["reset", "step"], reset=Mock(return_value=observation()),
                   step=Mock(side_effect=step))
        clock = Mock(monotonic=lambda: now, sleep=Mock(side_effect=sleep))
        provider = KeyboardTeleopInput(lambda: ("w",))
        with tempfile.TemporaryDirectory() as root, patch("teleop_collect.time", clock):
            paths = collect_teleop_episodes(root, provider, env=env, horizon=8)
            self.assertEqual(clock.sleep.call_count, 8)
            np.testing.assert_allclose(step_times, 0.05 * np.arange(8))
            with h5py.File(paths[0], "r") as file:
                np.testing.assert_allclose(file["obs/time_s"][:], 0.05 * np.arange(9))

    def test_collection_rejects_short_horizon(self):
        with tempfile.TemporaryDirectory() as root, self.assertRaisesRegex(ValueError, "horizon.*8 steps"):
            collect_teleop_episodes(root, horizon=7)

    def test_premature_save_commands_are_ignored_until_minimum_steps(self):
        env = Mock(reset=Mock(return_value=observation()),
                   step=Mock(side_effect=[observation(i) for i in range(1, 9)]))
        keys = iter([("w",), ("enter",), ("f",), *[("w",)] * 5, ("enter",)])
        provider = KeyboardTeleopInput(lambda: next(keys))
        with tempfile.TemporaryDirectory() as root, redirect_stderr(io.StringIO()) as stderr:
            paths = collect_teleop_episodes(root, provider, env=env, realtime=False)
            self.assertIn("Ignoring save_success. Recorded 1 of the 8 steps", stderr.getvalue())
            self.assertIn("Ignoring save_failure. Recorded 2 of the 8 steps", stderr.getvalue())
            self.assertEqual(env.step.call_count, 8)
            self.assertEqual(len(paths), 1)
            with h5py.File(paths[0], "r") as file:
                self.assertEqual(file.attrs["steps"], 8)
                self.assertTrue(file.attrs["success"])
            self.assertTrue(validate_teleop_dataset(root, export_gif=False)["valid"])

    def test_consecutive_short_aborts_are_bounded_and_publish_nothing(self):
        env = Mock(reset=Mock(return_value=observation()),
                   step=Mock(return_value=(observation(1), True, {})))
        provider = Mock(step=Mock(return_value=(ACTION, None, False)), stage=None)
        with tempfile.TemporaryDirectory() as root, redirect_stderr(io.StringIO()) as stderr:
            with self.assertRaisesRegex(RuntimeError, "6 consecutive short episodes"):
                collect_teleop_episodes(root, provider, env=env, realtime=False)
            self.assertEqual(env.reset.call_count, 6)
            self.assertEqual(env.step.call_count, 6)
            self.assertIn("Retrying (5/5)", stderr.getvalue())
            self.assertEqual(list(Path(root).iterdir()), [])
        env.close.assert_called_once()
        provider.close.assert_called_once()

    def test_short_abort_retry_limit_resets_after_a_saved_episode(self):
        step_results = [(observation(i), i == steps, {})
                        for steps in (1, 8, 2, 8) for i in range(1, steps + 1)]
        env = Mock(reset=Mock(return_value=observation()), step=Mock(side_effect=step_results))
        provider = KeyboardTeleopInput(lambda: ("w",))
        with tempfile.TemporaryDirectory() as root, redirect_stderr(io.StringIO()):
            paths = collect_teleop_episodes(root, provider, env=env, realtime=False, episodes=2,
                                           max_short_retries=1)
            self.assertEqual(env.reset.call_count, 4)
            self.assertEqual([path.name for path in paths], ["ep_000000.h5", "ep_000001.h5"])
            self.assertTrue(validate_teleop_dataset(root, export_gif=False)["valid"])

    def test_hal_tuple_records_executed_actions(self):
        class Env:
            def reset(self):
                self.step_index = 0
                return observation()

            def step(self, action):
                self.step_index += 1
                executed = action.copy()
                executed[:6] *= 0.25
                done = self.step_index == 8
                return observation(self.step_index), done, {"executed_action": executed}

        provider = KeyboardTeleopInput(lambda: ("w",))
        with tempfile.TemporaryDirectory() as root:
            paths = collect_teleop_episodes(root, provider, env=Env(), realtime=False)
            with h5py.File(paths[0], "r") as file:
                self.assertEqual(file.attrs["steps"], 8)
                self.assertFalse(file.attrs["success"])
                np.testing.assert_array_equal(file["action"][:, 0], 0.25)
            self.assertTrue(validate_teleop_dataset(root, export_gif=False)["valid"])

    def test_operator_commands_discard_save_and_quit(self):
        class Env:
            def __init__(self):
                self.attempts = []
                self.closed = False

            def reset(self):
                self.attempts.append([])
                return dict(observation(), time_s=100.), {}

            def step(self, action):
                self.attempts[-1].append(action)
                i = len(self.attempts[-1])
                return dict(observation(i), time_s=None), 0., False, False, {}

            def close(self):
                self.closed = True

        keys = iter([("w",), ("backspace",), *[("a",)] * 8, ("f",),
                     *[("q",)] * 8, ("enter",), ("esc",)])
        provider = KeyboardTeleopInput(lambda: next(keys))
        env = Env()
        with tempfile.TemporaryDirectory() as root:
            paths = collect_teleop_episodes(root, provider, env=env, episodes=3, seed=50, realtime=False)
            self.assertEqual([path.name for path in paths], ["ep_000000.h5", "ep_000001.h5"])
            self.assertEqual([len(actions) for actions in env.attempts], [1, 8, 8, 0])
            for index, path in enumerate(paths):
                with h5py.File(path, "r") as file:
                    self.assertEqual(file.attrs["seed"], 50 + index)
                    self.assertEqual(bool(file.attrs["success"]), bool(index))
                    self.assertEqual(file.attrs["scene"], "real_door")
                    np.testing.assert_array_equal(file["action"][:, index + 1], 1.)
                    np.testing.assert_allclose(file["obs/time_s"][:], 100. + np.arange(9) * 0.05)
            self.assertEqual(list(Path(root).rglob("*.partial")), [])
            self.assertTrue(env.closed)

    def test_headless_scripted_recovery_and_cli_validation(self):
        from door_task import make_env

        class CameraStubEnv:
            """Use real physics and supply deterministic camera frames without OpenGL."""

            def __init__(self):
                self.env = make_env(training_sensors=True, camera_obs=False, seed=0, horizon=320)
                self.closed = False

            def __getattr__(self, key):
                return getattr(self.env, key)

            @staticmethod
            def with_cameras(raw):
                views = observation(depth=True)
                raw.update(agentview_image=views["pixels"], robot0_eye_in_hand_image=views["pixels_wrist"],
                           agentview_depth_m=views["depth_m"])
                return raw

            def reset(self):
                return self.with_cameras(self.env.reset())

            def step(self, action):
                raw, reward, done, info = self.env.step(action)
                return self.with_cameras(raw), reward, done, info

            def close(self):
                self.closed = True
                self.env.close()

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            original_cwd = Path.cwd()
            try:
                os.chdir(root)
                env = CameraStubEnv()
                provider = ScriptedDemoInput(perturb_prob=1., perturb_steps=3, perturb_scale=0.15, seed=0)
                with patch("teleop_collect.time") as clock:
                    paths = collect_teleop_episodes(root, provider, env=env)
                clock.sleep.assert_not_called()
            finally:
                os.chdir(original_cwd)
            self.assertTrue(env.closed)
            self.assertEqual(len(paths), 1)
            with h5py.File(paths[0], "r") as file:
                self.assertTrue(file.attrs["success"])
                self.assertLess(file.attrs["steps"], 320)
                self.assertEqual(file.attrs["protocol"], "real_recovery")
                mask = file["expert_mask"][:]
                np.testing.assert_array_equal(file["stage"][:] == b"perturb", ~mask)
                np.testing.assert_array_equal(mask[:4], [False, False, False, True])
                self.assertTrue(mask[-1])
                self.assertEqual(np.count_nonzero(~mask), 9)
                self.assertTrue((abs(file["action"][:][~mask, :6]) <= 0.15).all())
                self.assertEqual(file["obs/depth_m"].shape, (len(mask) + 1, 256, 256))
                self.assertNotIn("depth_m_wrist", file["obs"])
            summary = validate_teleop_dataset(root)
            self.assertTrue(summary["valid"], summary)
            self.assertEqual(summary["warnings"], [])
            with Image.open(summary["gif_path"]) as gif:
                self.assertEqual(gif.size, (512, 304))
                self.assertEqual(gif.n_frames, 32)
            cli = subprocess.run([sys.executable, "-B", str(SCRIPT), "--out", str(root),
                                  "--validate-only", "--no-gif"], cwd=root, capture_output=True,
                                 text=True, timeout=30, check=True)
            cli_summary = json.loads(cli.stdout)
            self.assertTrue(cli_summary["valid"], cli_summary)
            self.assertIsNone(cli_summary["gif_path"])


if __name__ == "__main__":
    unittest.main()
