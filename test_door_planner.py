"""Regression tests for door planning, latent progress, and model integration."""
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import nullcontext, redirect_stdout
from io import StringIO
from itertools import count
from os import utime
from pathlib import Path
import shlex
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import h5py
import numpy as np
from PIL import Image
import torch
from stable_worldmodel.protocols import Actionable

import door_v1
import door_v1_train
from CEM_Control import (DoorCost, _default_reference, _env_options, _estimate_t_close, _inference_autocast,
                         _reference_distances, _reference_groups,
                         advance_target_cursor, build_reference_bank, control_paths, run, select_target_window)
from door_lewm import (EXPLORE_VERSION, HISTORY, IMAGE_SIZE, MODALITIES, PIXEL_MEAN, PIXEL_STD, STATE_COLUMNS,
                       STATE_DIM, TASK_DIM, TOTAL_DIM, DoorJEPA, _cache_is_complete, augment_rgb_triplet,
                       build_robot_state, ensure_exploration_cache, episode_progress, mirror_door_action,
                       mirror_door_observation, mirror_robot_state,
                       normalize_rgb, quat_xyzw_to_rot6d, resize_depth, resize_fixed_crop, resize_wrist, supported_make_env_kwargs)
from door_planner import make_door_planner
from door_v1_train import (CURRENT, WINDOW, MixedWindows, Windows, _load_pretrained, build_model, load_real_rows,
                           objective, train_stats)
from lewm.module import SIGReg


class TestSensorModalities(unittest.TestCase):
    def test_jaka_eef_tail_and_mirror(self):
        p = torch.arange(1, 43, dtype=torch.float32).reshape(2, 21)
        expected = build_robot_state(p[:, -9:], modality="eef_only")
        for size in (9, 21, 23, 25):
            values = torch.cat((torch.zeros(2, size - 9), p[:, -9:]), dim=1)
            torch.testing.assert_close(build_robot_state(values, modality="eef_only"), expected)
        for values in (p, p.numpy()):
            mirrored = mirror_door_observation(dict(proprio=values))["proprio"]
            signs = np.ones(21)
            signs[[-9, -5, -4]] = -1
            np.testing.assert_array_equal(mirrored, np.asarray(values) * signs)
            torch.testing.assert_close(build_robot_state(mirrored, modality="eef_only"),
                                       mirror_robot_state(expected, "eef_only"))
        for modality in ("full", "no_tactile", "rgb_proprio"):
            with self.assertRaises(ValueError):
                build_robot_state(p, torch.ones(2, 2), torch.ones(2, 6), modality)

    def test_state_features_and_model_for_each_modality(self):
        generator = torch.Generator().manual_seed(28)
        proprio = torch.randn(2, 3, 23, generator=generator)
        pad = torch.randn(2, 3, 2, generator=generator)
        wrench = torch.randn(2, 3, 6, generator=generator)
        rot = quat_xyzw_to_rot6d(proprio[..., 17:21])
        eef = torch.cat((proprio[..., 14:17], rot, proprio[..., 21:23]), dim=-1)
        base = torch.cat((proprio[..., :14], eef), dim=-1)
        tactile = pad.clamp_min(0).log1p()
        force = (wrench / 10.0).asinh()
        cases = {
            "full": (pad, wrench, torch.cat((base, tactile, force), dim=-1)),
            "no_tactile": (None, wrench, torch.cat((base, force), dim=-1)),
            "rgb_proprio": (None, None, base),
            "eef_only": (None, None, eef),
        }
        for modality, (pad_arg, wrench_arg, expected) in cases.items():
            with self.subTest(modality=modality):
                state = build_robot_state(proprio, pad_arg, wrench_arg, modality=modality)
                torch.testing.assert_close(state, expected, rtol=0, atol=0)
                dim = MODALITIES[modality]
                self.assertEqual(state.shape, (2, 3, dim))
                model = DoorJEPA(state_dim=dim)
                self.assertEqual(model.state_dim, dim)
                self.assertEqual(model.state_tower[0].weight.shape, (256, dim * 3))
                self.assertEqual(build_model(dict(version=3, state_dim=dim)).state_dim, dim)
        torch.testing.assert_close(build_robot_state(proprio[..., 14:23], modality="eef_only"), eef)
        self.assertTrue(torch.equal(build_robot_state(proprio, pad, wrench), cases["full"][-1]))

    def test_sim2real_rgb_augmentation_preserves_shape_and_range(self):
        generator = torch.Generator().manual_seed(41)
        rgb = (torch.rand(2, 3, 3, 32, 32, generator=generator),
               torch.rand(2, 3, 32, 32, generator=generator),
               torch.rand(2, 3, 3, 24, 24, generator=generator))
        with torch.random.fork_rng():
            torch.manual_seed(42)
            augmented = augment_rgb_triplet(*rgb, sim2real=True)
        self.assertIsInstance(augmented, tuple)
        self.assertEqual(len(augmented), 3)
        for original, result in zip(rgb, augmented):
            self.assertEqual(result.shape, original.shape)
            self.assertTrue(result.isfinite().all())
            pixels = result * result.new_tensor(PIXEL_STD)[:, None, None] + result.new_tensor(PIXEL_MEAN)[:, None, None]
            self.assertTrue(((pixels >= -1e-7) & (pixels <= 1 + 1e-7)).all())

    def test_color_mix_is_shared_across_views_and_time(self):
        frames = torch.zeros(64, 2, 3, 1, 1)
        frames[:, :, 0] = 0.6
        with torch.random.fork_rng():
            torch.manual_seed(41)
            crop, initial, wrist = augment_rgb_triplet(frames, frames[:, 0], frames.clone())
        torch.testing.assert_close(crop, initial[:, None].expand_as(crop))
        torch.testing.assert_close(crop, wrist)
        # Only channel mixing can make green and blue differ for pure red inputs.
        pixels = initial[:, :, 0, 0] * torch.tensor(PIXEL_STD) + torch.tensor(PIXEL_MEAN)
        self.assertTrue(((pixels[:, 1] - pixels[:, 2]).abs() > 0.01).any())

    def test_rgbd_sim2real_shares_grid_and_augments_depth_only_during_training(self):
        frames = torch.full((16, 3, 32, 32, 3), 120, dtype=torch.uint8)
        depth = torch.full((16, 3, 1, 32, 32), 0.5)
        states = torch.zeros(16, 3, 11)
        batch = dict(crop_seq=frames, crop0=frames[:, 0], depth_seq=depth, state_seq=states, state0=states[:, 0])
        stats = dict(state_mean=torch.zeros(11), state_std=torch.ones(11))
        with (torch.random.fork_rng(),
              patch("door_lewm.F.grid_sample", wraps=torch.nn.functional.grid_sample) as sample):
            torch.manual_seed(42)
            crop, initial, wrist, _, _, augmented = door_v1_train._model_inputs(
                batch, stats, training=True, sim2real=True, camera_mode="wrist_rgbd")
        rgb_call, depth_call = sample.call_args_list
        torch.testing.assert_close(rgb_call.args[1], depth_call.args[1], rtol=0, atol=0)
        self.assertEqual(rgb_call.kwargs, depth_call.kwargs)
        self.assertEqual(crop.shape, (16, 3, 3, 32, 32))
        self.assertEqual(initial.shape, crop[:, 0].shape)
        torch.testing.assert_close(crop, wrist)
        self.assertEqual(augmented.shape, depth.shape)
        self.assertTrue(((augmented >= 0) & (augmented <= 1)).all())
        self.assertTrue((augmented == 0).any())
        self.assertGreater(augmented[augmented > 0].std().item(), 0.)
        for training, sim2real in ((False, True), (True, False)):
            inputs = door_v1_train._model_inputs(batch, stats, training, sim2real, "wrist_rgbd")
            torch.testing.assert_close(inputs[-1], torch.full_like(depth, 0.5))


class TestDoorReflection(unittest.TestCase):
    def test_reflects_observation_and_action_without_mutation(self):
        rgb = np.arange(2 * 3 * 4 * 3, dtype=np.uint8).reshape(2, 3, 4, 3)[:, :, ::2]
        depth = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        action = np.arange(1, 29, dtype=np.float64).reshape(7, 4).T
        wrench = np.arange(1, 13, dtype=np.float32).reshape(2, 6)
        pad = np.array([[1, 3], [6, 2]], dtype=np.float32)
        for as_array in (np.asarray, torch.from_numpy):
            for dim, negated in ((9, (0, 4, 5)), (23, (0, 2, 4, 6, 7, 9, 11, 13, 14, 18, 19)),
                                 (25, (0, 2, 4, 6, 7, 9, 11, 13, 14, 18, 19))):
                with self.subTest(array=as_array, proprio_dim=dim):
                    proprio = np.arange(1, 2 * dim + 1, dtype=np.float64).reshape(2, dim)
                    mirrored_proprio = proprio.copy()
                    mirrored_proprio[..., negated] *= -1
                    arrays = dict(pixels=rgb, pixels_wrist=rgb + 3, depth_m=depth,
                                  depth_m_wrist=depth[..., None], proprio=proprio,
                                  fingerpad_normal_force=pad, wrist_wrench=wrench)
                    sample = {key: as_array(value) for key, value in arrays.items()}
                    snapshots = {key: value.copy() for key, value in arrays.items()}
                    sample.update(timestamp=12, other=None)
                    reflected = mirror_door_observation(sample)
                    self.assertIsNot(reflected, sample)
                    self.assertEqual(reflected["timestamp"], 12)
                    self.assertIsNone(reflected["other"])
                    self.assertEqual(mirror_door_observation({"pixels": None}), {"pixels": None})
                    expected = dict(pixels=rgb[..., ::-1, :], pixels_wrist=(rgb + 3)[..., ::-1, :],
                                    depth_m=depth[..., ::-1], depth_m_wrist=depth[..., ::-1, None],
                                    proprio=mirrored_proprio, fingerpad_normal_force=pad[..., ::-1],
                                    wrist_wrench=wrench * [-1, 1, 1, 1, -1, -1])
                    twice = mirror_door_observation(reflected)
                    for key, value in expected.items():
                        self.assertEqual(reflected[key].dtype, sample[key].dtype)
                        self.assertTrue(np.asarray(reflected[key]).flags.c_contiguous)
                        np.testing.assert_array_equal(reflected[key], value)
                        np.testing.assert_array_equal(twice[key], snapshots[key])
                        np.testing.assert_array_equal(sample[key], snapshots[key])
                        if torch.is_tensor(reflected[key]):
                            self.assertEqual(reflected[key].device, sample[key].device)

                    commands = as_array(action)
                    original = action.copy()
                    mirrored = mirror_door_action(commands)
                    self.assertEqual(mirrored.dtype, commands.dtype)
                    self.assertTrue(np.asarray(mirrored).flags.c_contiguous)
                    np.testing.assert_array_equal(mirrored, original * [-1, 1, 1, 1, -1, -1, 1])
                    np.testing.assert_array_equal(mirror_door_action(mirrored), original)
                    np.testing.assert_array_equal(commands, original)
                    if torch.is_tensor(mirrored):
                        self.assertEqual(mirrored.device, commands.device)

    def test_rejects_wrong_feature_dimensions(self):
        with self.assertRaises(ValueError):
            mirror_door_action(np.zeros((2, 6)))
        for key, dim in (("proprio", 10), ("fingerpad_normal_force", 3), ("wrist_wrench", 7)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                mirror_door_observation({key: torch.zeros(2, dim)})
        with self.assertRaises(ValueError):
            mirror_robot_state(np.zeros(11), "full")

    def test_built_state_reflection_commutes_for_all_modalities(self):
        rng = np.random.default_rng(83)
        sample = dict(proprio=rng.normal(size=(2, 3, 23)), fingerpad_normal_force=rng.normal(size=(2, 3, 2)),
                      wrist_wrench=rng.normal(size=(2, 3, 6)))
        for modality, compact in [*((m, False) for m in MODALITIES), ("eef_only", True)]:
            with self.subTest(modality=modality, compact=compact):
                observation = dict(sample, proprio=sample["proprio"][..., 14:] if compact else sample["proprio"])

                def state(obs):
                    return build_robot_state(obs["proprio"], obs["fingerpad_normal_force"],
                                             obs["wrist_wrench"], modality=modality)

                original = state(observation)
                reflected = state(mirror_door_observation(observation))
                torch.testing.assert_close(mirror_robot_state(original, modality), reflected, rtol=0, atol=1e-6)
                for values in (original, original.numpy()):
                    mirrored = mirror_robot_state(values, modality)
                    self.assertEqual(mirrored.dtype, values.dtype)
                    self.assertTrue(np.asarray(mirrored).flags.c_contiguous)
                    np.testing.assert_array_equal(mirror_robot_state(mirrored, modality), original)

    def test_quaternion_columns_match_sagittal_matrix_conjugation(self):
        quat = torch.tensor([[0.3, -0.6, 0.2, 0.7], [0.5, 0.5, 0.5, 0.5]], dtype=torch.float64)
        normalized = torch.nn.functional.normalize(quat)
        basis = torch.eye(3, dtype=quat.dtype)[None].expand(len(quat), -1, -1)
        vector = normalized[:, None, :3].expand_as(basis)
        cross = torch.linalg.cross(vector, basis)
        rotation = (basis + 2 * (normalized[:, None, 3:] * cross + torch.linalg.cross(vector, cross))).mT
        sagittal = torch.diag(quat.new_tensor([-1, 1, 1]))

        proprio = torch.zeros(len(quat), 9, dtype=quat.dtype)
        proprio[:, 3:7] = quat
        mirrored = mirror_door_observation({"proprio": proprio})["proprio"][:, 3:7]
        expected = (sagittal @ rotation @ sagittal)[..., :2].mT.flatten(-2)
        torch.testing.assert_close(quat_xyzw_to_rot6d(mirrored), expected, rtol=0, atol=1e-6)


class TestExplorationOptions(unittest.TestCase):
    def test_wrist_only_collection_and_cache_compatibility(self):
        from door_task import make_env

        def short_episode(**kwargs):
            return make_env(**dict(kwargs, horizon=2))

        with (TemporaryDirectory() as directory, patch("door_task.make_env", side_effect=short_episode) as factory,
              patch("door_lewm.resize_fixed_crop") as crop, redirect_stdout(StringIO())):
            options = dict(train_episodes=1, val_episodes=0, workers=1, wrist_only=True)
            path = ensure_exploration_cache(directory, **options)
            crop.assert_not_called()
            with h5py.File(path, "r") as cache:
                self.assertTrue(cache.attrs["wrist_only"])
                self.assertEqual(set(cache["episodes/ep_0000"]), {"wrist_pixels", "state", "action", "expert_mask"})
            self.assertTrue(_cache_is_complete(path, 1, wrist_only=True))
            self.assertFalse(_cache_is_complete(path, 2, wrist_only=True))
            self.assertFalse(_cache_is_complete(path, 1))
            with h5py.File(path, "r+") as cache:
                del cache.attrs["wrist_only"]
                ep = cache["episodes/ep_0000"]
                ep["crop_pixels"] = ep["wrist_pixels"]
            self.assertEqual(ensure_exploration_cache(directory, **options), path)
            factory.assert_called_once()
            self.assertEqual(factory.call_args.kwargs["horizon"], 260)
            with h5py.File(path, "r+") as cache:
                del cache["episodes/ep_0000/wrist_pixels"]
            self.assertFalse(_cache_is_complete(path, 1, wrist_only=True))

    def test_native_depth_cache_tracks_placement_and_environment(self):
        from door_task import make_env

        options = dict(door_v1.JAKA_V2_ENV_OPTIONS, wrist_only=True, camera_depths=True)
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            root = Path(directory)
            (root / "episodes").mkdir()
            with h5py.File(root / "episodes/ep_000000.h5", "w") as episode:
                episode.attrs["placement_xy_mm_yaw_deg_height_mm"] = [0, 0, 0, 0]
            with patch("door_task.make_env", side_effect=lambda **kw: make_env(**dict(kw, horizon=2))) as factory:
                path = ensure_exploration_cache(root, train_episodes=1, val_episodes=0, workers=1, **options)
            self.assertEqual(factory.call_args.kwargs["horizon"], 320)
            self.assertIsNotNone(factory.call_args.kwargs["handle_height_offset"])
            self.assertTrue(_cache_is_complete(path, 1, multi=True, **options))
            for changed in (dict(right_base_layout="legacy"), dict(compliant_osc=False), dict(camera_depths=False)):
                self.assertFalse(_cache_is_complete(path, 1, **(options | changed)))
            with h5py.File(path) as cache:
                depth = cache["episodes/ep_0000/depth_m_wrist"]
                self.assertEqual(depth.shape, (3, 256, 256))
                self.assertEqual(depth.dtype, np.float32)

    def test_jaka_cache_uses_compact_state_and_rejects_mismatched_groups(self):
        from door_task import make_env

        options = dict(door_v1.JAKA_V2_ENV_OPTIONS, robot="JakaZu5", wrist_only=True, camera_depths=True)
        with (TemporaryDirectory() as directory, redirect_stdout(StringIO()),
              patch("door_task.make_env", side_effect=lambda **kw: make_env(**dict(kw, horizon=2)))):
            path = ensure_exploration_cache(directory, train_episodes=1, val_episodes=0, workers=1, **options)
            self.assertTrue(_cache_is_complete(path, 1, state_modality="eef_only", **options))
            self.assertFalse(_cache_is_complete(path, 1, **(options | dict(robot="Panda"))))
            with h5py.File(path, "r+") as cache:
                ep = cache["episodes/ep_0000"]
                for attrs in (cache.attrs, ep.attrs):
                    self.assertEqual((attrs["robot"], attrs["state_modality"]), ("JakaZu5", "eef_only"))
                self.assertEqual(ep["state"].shape, (3, 11))
                self.assertEqual(ep["depth_m_wrist"].shape, (3, 256, 256))
                self.assertEqual(ep["depth_m_wrist"].dtype, np.float32)
                self.assertIsNone(ep["depth_m_wrist"].compression)
                ep.attrs["robot"] = "Panda"
            self.assertFalse(_cache_is_complete(path, 1, **options))

    def test_factory_options_respect_explicit_and_forwarded_signatures(self):
        from door_task.environment import DoorHandleEnv, make_env

        def explicit(*, door_hand):
            return door_hand

        def old_init(self, *, camera_obs=False):
            pass

        def new_init(self, *, door_hand="left", wrist_gaze_init=False):
            pass

        def variadic_init(self, **kwargs):
            pass

        options = dict(door_hand="right", wrist_gaze_init=True)
        self.assertEqual(supported_make_env_kwargs(explicit, **options), {"door_hand": "right"})
        self.assertEqual(supported_make_env_kwargs(Mock(), **options), options)
        for init, expected in ((old_init, {}), (new_init, options), (variadic_init, options)):
            with self.subTest(init=init), patch.object(DoorHandleEnv, "__init__", init):
                self.assertEqual(supported_make_env_kwargs(make_env, **options), expected)

    def test_legacy_cache_matches_only_default_door_settings(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "explore_v1.h5"
            with h5py.File(path, "w") as cache:
                cache.attrs.update(version=EXPLORE_VERSION, complete=True)
                cache.create_group("episodes/ep_0000")
            self.assertTrue(_cache_is_complete(path, 1))
            self.assertFalse(_cache_is_complete(path, 2))
            self.assertFalse(_cache_is_complete(path, 1, "right"))
            self.assertFalse(_cache_is_complete(path, 1, wrist_gaze_init=True))
            with h5py.File(path, "r+") as cache:
                cache.attrs.update(door_hand="right", wrist_gaze_init=True)
            self.assertTrue(_cache_is_complete(path, 1, "right", True))
            self.assertFalse(_cache_is_complete(path, 1, "right", False))


class TestEpisodeProgress(unittest.TestCase):
    def test_anchors_grasp_after_perturbed_close_actions(self):
        actions = np.zeros((160, 7), dtype=np.float32)
        actions[17:39, 6] = 1
        grasp_step = 124
        actions[grasp_step:, 6] = 1
        expert_mask = np.ones(len(actions), dtype=bool)
        expert_mask[17:39] = False

        for mask in (expert_mask, torch.from_numpy(expert_mask[:, None])):
            with self.subTest(mask_type=type(mask)):
                progress = episode_progress(actions, mask)
                self.assertLess(progress[38], 0.50)
                self.assertEqual(progress[grasp_step], 0.50)

        unmasked_progress = episode_progress(actions)
        self.assertEqual(unmasked_progress[17], 0.50)
        np.testing.assert_array_equal(episode_progress(actions, np.zeros_like(expert_mask)), unmasked_progress)


class TestTrainingSplits(unittest.TestCase):
    def test_jaka_v2_training_weights(self):
        script = Path(__file__).with_name("run_jaka_v2_tonight.sh").read_text()
        command = next(line for line in script.replace("\\\n", " ").splitlines() if "door_v1_train.py" in line)
        args = shlex.split(command)
        for flag, expected in (("--align-weight", .5), ("--paired-actor-weight", .35),
                               ("--same-actor-weight", .50), ("--cross-embodiment-prob", .10),
                               ("--xyz-jitter", .004)):
            self.assertEqual(float(args[args.index(flag) + 1]), expected, flag)

    def test_preload_budget_counts_all_splits_and_cameras(self):
        ram = 20 * door_v1.GIB
        frames = int(ram * 0.60) // (IMAGE_SIZE * IMAGE_SIZE * 3)
        train = [dict(steps=frames - 1)]
        plan = door_v1_train._preload_plan
        self.assertTrue(plan([train], "wrist_only", ram)[1])
        estimate, preload = plan([[dict(steps=270)] * 2080], "wrist_rgbd", 60 * door_v1.GIB)
        self.assertTrue(preload)
        self.assertEqual(estimate, 2080 * 271 * IMAGE_SIZE ** 2 * 5)
        self.assertFalse(plan([train, [dict(steps=WINDOW)]], "wrist_only", ram)[1])
        self.assertFalse(plan([train], "dual", ram)[1])
        self.assertFalse(plan([[dict(steps=WINDOW)]], "wrist_only", ram - 1)[1])

    def test_evaluation_caps_windows_reproducibly(self):
        data = [dict(action=i) for i in range(31)]
        seen = []

        def metrics(model, reg, inputs, stats, **kwargs):
            seen.extend(inputs["action"].tolist())
            keys = ("loss", "prediction_mse", "full_rollout_mse", "actor_mse", "idm_mse", "sigreg_loss")
            return dict.fromkeys(keys, torch.tensor(1.0)) | dict(actor_windows=len(inputs["action"]))

        with patch.object(door_v1_train, "objective", side_effect=metrics):
            for limit in (7, 7, None):
                result = door_v1_train.evaluate(torch.nn.Identity(), None, data, 3,
                                                dict(action_mean=torch.zeros(7)), max_eval_windows=limit)
                self.assertEqual(result["windows"], limit or len(data))
                self.assertEqual(result["loss"], 1.0)
        self.assertEqual(len(set(seen[:7])), 7)
        self.assertEqual(seen[:7], seen[7:14])
        self.assertCountEqual(seen[14:], range(len(data)))

    def test_compiled_weights_load_into_uncompiled_model(self):
        model = torch.nn.Linear(3, 2)
        wrapped = torch.nn.Module()
        wrapped._orig_mod = model
        for module in (model, wrapped):
            weights = door_v1_train._model_state_dict(module)
            self.assertEqual(set(weights), {"weight", "bias"})
            torch.nn.Linear(3, 2).load_state_dict(weights)

    def test_training_merges_roots_and_filters_force_before_preload(self):
        def records(root):
            return [dict(index=i, seed=i, robot=root.name, protocol="expert", steps=WINDOW,
                         split=split, success=True, max_force_n=force)
                    for i, (split, force) in enumerate((("train", 42.), ("val", 43.), ("test", 43.)))]

        def exploration(root, camera_mode):
            return [dict(split="val", success=True, steps=WINDOW, protocol="explore")], root.name

        with (TemporaryDirectory() as directory, redirect_stdout(StringIO()),
              patch.object(door_v1_train, "records", side_effect=records),
              patch.object(door_v1_train, "exploration_rows", side_effect=exploration),
              patch.object(door_v1_train, "ensure_exploration_cache") as ensure,
              patch.object(door_v1_train, "require_space"),
              patch.object(door_v1_train, "_read_episode", return_value=Namespace(success=False)) as read,
              patch.object(door_v1_train, "resources", return_value=("cpu", 2)),
              patch.object(door_v1_train, "fit", return_value=None) as fit):
            roots = [Path(directory) / robot for robot in ("JakaZu5", "Panda")]
            argv = ["door_v1_train.py", "--data-root", str(roots[0]), "--extra-data-root", str(roots[1]),
                    "--balance-robot", "--modality", "eef_only", "--max-force-filter", "42", "--align-weight", "1.0"]
            with patch("sys.argv", argv):
                door_v1_train.main()
            args, datasets = fit.call_args.args[:2]
            self.assertEqual(args.align_weight, 1.0)
            self.assertEqual(args.robots, ["JakaZu5", "Panda"])
            self.assertEqual(args.data_roots, roots)
            self.assertEqual([(c.args[0], c.kwargs["robot"], c.kwargs["state_modality"])
                              for c in ensure.call_args_list], [(r, r.name, "eef_only") for r in roots])
            self.assertEqual(read.call_count, 4)
            for split in ("train", "val"):
                self.assertIsInstance(datasets[split], Windows)
                self.assertEqual([(r["root"], r["robot"]) for r in datasets[split].rows],
                                 [(root, root.name) for root in roots])
            self.assertEqual(len(fit.call_args.kwargs["test_rows"]), 2)

    def test_success_only_filters_training_and_validation_but_preserves_test(self):
        splits = ("train", "val", "test")
        success, failure = [
            {split: dict(index=i, seed=1000 + i, split=split, protocol="expert", steps=WINDOW, success=flag)
             for i, split in enumerate(splits, start=start)}
            for start, flag in ((0, np.bool_(True)), (3, np.bool_(False)))
        ]
        rows = [*success.values(), *failure.values()]
        explore_success = dict(success["train"], protocol="explore")
        explore_failure = dict(failure["train"], protocol="explore")
        real_rows = [dict(row, protocol="real") for row in rows]
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        with (TemporaryDirectory() as directory, redirect_stdout(StringIO()),
              patch.object(door_v1_train, "setup", side_effect=lambda args: setattr(args, "out", Path(directory))),
              patch.object(door_v1_train, "pipeline_lock", return_value=nullcontext()),
              patch.object(door_v1_train, "records", return_value=rows),
              patch.object(door_v1_train, "exploration_rows", return_value=([explore_success, explore_failure], "cache")),
              patch.object(door_v1_train, "load_real_rows", return_value=real_rows),
              patch.object(door_v1_train, "_read_episode", return_value=Namespace(success=False)),
              patch.object(door_v1_train, "resources", return_value=("cpu", 2)),
              patch.object(door_v1_train, "fit", return_value=None) as fit):
            for real_data in ([], ["--real-data", directory]):
                argv = ["door_v1_train.py", "--success-only", "--no-explore-cache", *real_data]
                with self.subTest(real_data=bool(real_data)), patch("sys.argv", argv):
                    door_v1_train.main()
                    args, datasets, _, _, _, saved_signature, exploration = fit.call_args.args
                    self.assertTrue(args.success_only)
                    self.assertEqual(args.align_weight, 0.5)
                    self.assertEqual((saved_signature, exploration), (door_v1_train.dataset_id(rows), "cache"))
                    train = datasets["train"]
                    if real_data:
                        self.assertEqual(train.real.rows, [real_rows[0]])
                        train = train.sim
                    self.assertEqual(train.rows, [success["train"], explore_success])
                    self.assertEqual(datasets["val"].rows, [real_rows[1] if real_data else success["val"]])
                    self.assertNotIn("test", datasets)
                    self.assertEqual(fit.call_args.kwargs["test_rows"], [success["test"], failure["test"]])


class TestRealWindows(unittest.TestCase):
    def write_episode(self, root, index, pixel, *, steps=WINDOW + 2, split=None):
        path = root / "episodes" / f"ep_{index:06d}.h5"
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as file:
            file.attrs.update(steps=steps, success=True)
            if split is not None:
                file.attrs["split"] = split
            obs = file.create_group("obs")
            values = pixel + np.arange(steps + 1, dtype=np.uint8)
            rgb = np.broadcast_to(values[:, None, None, None], (steps + 1, IMAGE_SIZE, IMAGE_SIZE, 3))
            obs["pixels"] = rgb
            obs["pixels_wrist"] = rgb + 1
            proprio = np.zeros((steps + 1, 23), dtype=np.float32)
            proprio[:, 14] = np.arange(steps + 1)
            proprio[:, 20] = 1
            obs["proprio"] = proprio
            file["action"] = np.broadcast_to(np.arange(steps, dtype=np.float32)[:, None], (steps, 7))

    def test_rgbd_windows_jitter_retry_mask_and_paired_goals(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for i in range(2):
                self.write_episode(root, i, 10, split="train")
                with h5py.File(root / "episodes" / f"ep_{i:06d}.h5", "r+") as f:
                    f.attrs.update(protocol="expert", right_base_layout="hinge_side", compliant_osc=True,
                                   camera_depths=True, door_hand="right", wrist_gaze_init=True)
                    f["obs/depth_m_wrist"] = np.full((WINDOW + 3, 256, 256), 1.26, np.float32)
                    f["action"][CURRENT, 6] = -1
            rows = [r for r in load_real_rows(root) if r["split"] == "train"]
            cfg = door_v1_train._environment_options(root, rows[0], "wrist_rgbd")
            options = _env_options(Namespace(), root / "unused", root / "best.pt", cfg, "wrist_rgbd")
            self.assertEqual(options, dict(door_v1.JAKA_V2_ENV_OPTIONS, robot="Panda", camera_depths=True))
            for preload in (True, False):
                data = Windows(root, rows, preload=preload, align=True, modality="eef_only",
                               camera_mode="wrist_rgbd", xyz_jitter=.04, multi_lookahead_paired=True)
                item = data[0]
                self.assertAlmostEqual(item["depth_seq"].mean(), .5, places=5)
                offset = item["state0"][:3]
                self.assertTrue(0 < np.max(np.abs(offset)) <= .04)
                np.testing.assert_allclose(data[1]["state_seq"][0, :3], offset + [1., 0., 0.], atol=1e-6)
                query, weights, ref = data.aligned_batch(torch.arange(2), np.random.default_rng(2))
                self.assertEqual(query.tolist(), [1])
                self.assertEqual(weights.shape, (1, 4))
                goals = ref["state_seq"][0, :, 0] - ref["state0"][0, 0]
                torch.testing.assert_close(goals, torch.tensor([3., 4., 6., 8.]))
                self.assertEqual(ref["depth_seq"].shape[:2], (1, 4))
                self.assertEqual(ref["crop0"][0, 0, 0, 0].item(), 11)
                self.assertEqual(ref["crop_seq"][0, :, 0, 0, 0].tolist(), [14, 15, 17, 19])

    def test_mixed_robot_rgbd_pairs_in_both_directions(self):
        with TemporaryDirectory() as directory:
            rows = []
            for robot, base in (("JakaZu5", 10), ("Panda", 50)):
                root = Path(directory) / robot
                for i in range(2):
                    self.write_episode(root, i, base + i, split="train")
                    with h5py.File(door_v1.episode_path(root, i), "r+") as f:
                        f.attrs.update(robot=robot, protocol="expert")
                        if robot == "JakaZu5":
                            shorter = f["obs/proprio"][:, 2:]
                            del f["obs/proprio"]
                            f["obs/proprio"] = shorter
                        f["obs/depth_m_wrist"] = np.full((WINDOW + 3, 256, 256), 1.11, np.float32)
                rows.extend(dict(row, root=root) for row in load_real_rows(root) if row["split"] == "train")
            for preload in (False, True):
                data = Windows(Path(directory), rows, preload=preload, align=True,
                               camera_mode="wrist_rgbd", modality="eef_only")
                self.assertEqual(set(data.buckets_by_robot), {"JakaZu5", "Panda"})
                self.assertEqual(data[0]["state_seq"].shape, (WINDOW, 11))
                self.assertEqual(data[0]["depth_seq"].dtype, np.float32)
                if preload:
                    self.assertEqual(data.episodes[0].depth.dtype, np.float16)
                indices = torch.tensor([0, data.ends[1]])
                for prob in (0., 1.):
                    queries, _, ref = data.aligned_batch(indices, np.random.default_rng(9),
                                                         cross_embodiment_prob=prob)
                    self.assertEqual(queries.tolist(), [0, 1])
                    self.assertEqual(ref["depth_seq"].dtype, torch.float32)
                    self.assertEqual(ref["state_seq"][:, 0, 0].tolist(), [CURRENT, CURRENT])
                    pixels = ref["crop0"][:, 0, 0, 0].tolist()
                    if prob:
                        self.assertIn(pixels[0], (51, 52))
                        self.assertIn(pixels[1], (11, 12))
                    else:
                        self.assertEqual(pixels, [12, 52])

    def test_robot_yaw_sampler_balances_each_pool(self):
        rows = [dict(robot=robot, yaw_deg=yaw, protocol=protocol)
                for protocol in ("expert", "explore") for robot in ("JakaZu5", "Panda")
                for yaw in range(-20, 21, 10)]
        ends = np.cumsum(np.arange(1, 21))
        windows = Mock(rows=rows, ends=ends)
        windows.__len__ = Mock(return_value=int(ends[-1]))
        sampler = door_v1_train._WindowSampler(windows, 42, .25, 400, balance_robot=True, balance_yaw=True)
        for epoch in range(2):
            sampler.epoch = epoch
            counts = np.bincount(np.searchsorted(ends, list(sampler), side="right"))
            self.assertEqual(counts.tolist(), [30] * 10 + [10] * 10)

    def test_yaw_balancing_weights_windows_and_preserves_exploration_ratio(self):
        rows = [dict(protocol=protocol, yaw_deg=yaw) for protocol in ("expert", "explore") for yaw in (0, 10)]
        windows = Mock(rows=rows, ends=[90, 100, 190, 200])
        windows.__len__ = Mock(return_value=200)
        sampler = door_v1_train._WindowSampler(windows, 42, .3, 10000, balance_yaw=True)
        indices = np.array(list(sampler))
        self.assertEqual((indices >= 100).sum(), 3000)
        self.assertAlmostEqual((indices % 100 >= 90).mean(), .5, delta=.02)

    def test_paired_validation_metric_is_deterministic(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for i in range(2):
                self.write_episode(root, i, i * 20, split="val")
            data = Windows(root, load_real_rows(root), modality="eef_only", multi_lookahead_paired=True)
            model = DoorJEPA(state_dim=11)
            stats = {key: torch.tensor(value) for key, value in train_stats(data).items()}
            reg = SIGReg(num_proj=16)
            with patch.object(model, "propose_pre_tanh", wraps=model.propose_pre_tanh) as actor:
                metrics = door_v1_train.evaluate(model, reg, data, 2, stats, max_eval_windows=2)
                self.assertEqual(actor.call_args.args[1].shape, (2, 3, TASK_DIM))
                self.assertEqual(metrics, door_v1_train.evaluate(model, reg, data, 2, stats, max_eval_windows=2))
            expected = (.5 * metrics["prediction_mse"] + 3. * metrics["actor_mse"] + .5 * metrics["idm_mse"]
                        + 3. * metrics["paired_actor_mse"] + .05 * metrics["align_loss"])
            self.assertAlmostEqual(metrics["control_metric"], expected)
            weighted = door_v1_train.evaluate(model, reg, data, 2, stats, max_eval_windows=2, align_weight=1.0)
            self.assertAlmostEqual(weighted["loss"] - metrics["loss"], .5 * metrics["align_loss"], places=5)
            self.assertEqual(weighted["control_metric"], metrics["control_metric"])

    def test_load_real_rows_infers_validation_and_reuses_tiny_sets(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_episode(root, 0, 50)
            rows = load_real_rows(root)
            self.assertEqual([row["split"] for row in rows], ["train", "val"])
            self.assertEqual(rows[0]["path"], rows[1]["path"])
            for index in range(1, 5):
                self.write_episode(root, index, 50, split="train")
            rows = load_real_rows(root)
            self.assertEqual([row["split"] for row in rows], ["train"] * 4 + ["val"])
            self.assertTrue(all(row["success"] and row["protocol"] == "real" for row in rows))
            self.write_episode(root, 1, 50, split="val")
            self.assertEqual([row["split"] for row in load_real_rows(root)], ["train", "val", "train", "train", "train"])

    def test_exploration_sampler_preserves_global_indices_and_alignment(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_episode(root, 0, 10, split="train")
            self.write_episode(root, 1, 80, steps=WINDOW, split="train")
            rows = [row for row in load_real_rows(root) if row["split"] == "train"]
            rows[0]["protocol"], rows[1]["protocol"] = "expert", "explore"
            windows = Windows(root, rows, align=True, preload=True, modality="eef_only")
            sampler = door_v1_train._WindowSampler(windows, seed=7, explore_ratio=0.625, epoch_windows=8)
            loader = door_v1_train._loader(windows, 8, "cpu", sampler=sampler)
            sampler.epoch = 2
            batches = door_v1_train._aligned_batches(loader, np.random.default_rng(9), None)
            inputs, (queries, _, references) = next(batches)
            indices = inputs["index"].tolist()
            self.assertEqual(indices, list(sampler))
            self.assertEqual(len(indices), 8)
            explore = [i for i, index in enumerate(indices) if index >= windows.ends[0]]
            self.assertEqual(len(explore), 5)
            self.assertEqual(queries.tolist(), explore)
            self.assertEqual(references["crop0"][:, 0, 0, 0].tolist(), [10] * 5)
            self.assertEqual(sorted([indices.count(4), indices.count(5)]), [2, 3])
            self.assertEqual(len({i for i in indices if i < windows.ends[0]}), 3)
            for position, index in enumerate(indices):
                episode, t = windows._location(index)
                self.assertEqual(inputs["crop_seq"][position, 0, 0, 0, 0].item(), (10, 80)[episode] + t)
            sampler.epoch = 3
            self.assertNotEqual(indices, list(sampler))
            capped = door_v1_train._WindowSampler(windows, seed=7, epoch_windows=8)
            self.assertEqual(sorted(capped), list(range(len(windows))))

    def test_mixed_windows_oversample_real_and_delegate_alignment(self):
        with TemporaryDirectory() as directory:
            sim_root, real_root = Path(directory) / "sim", Path(directory) / "real"
            for index in range(2):
                self.write_episode(sim_root, index, 10 + index, steps=2 * WINDOW, split="train")
                self.write_episode(real_root, index, 80 + index, steps=WINDOW - 1, split="train")
            sim_rows = [row for row in load_real_rows(sim_root) if row["split"] == "train"]
            real_rows = [row for row in load_real_rows(real_root) if row["split"] == "train"]
            for modality in ("rgb_proprio", "eef_only"):
                with self.subTest(modality=modality):
                    sim = Windows(sim_root, sim_rows, align=True, modality=modality)
                    real = Windows(real_root, real_rows, align=True, modality=modality)
                    mixed = MixedWindows(sim, real, real_ratio=0.3, seed=7)
                    mixed.set_epoch(2)
                    mapping = mixed.index_map.copy()
                    mixed.set_epoch(3)
                    self.assertFalse(np.array_equal(mapping, mixed.index_map))
                    mixed.set_epoch(2)
                    np.testing.assert_array_equal(mapping, mixed.index_map)
                    is_real = mapping >= len(sim)
                    self.assertAlmostEqual(is_real.mean(), 0.3, delta=1 / len(mixed))
                    self.assertGreater(is_real.sum(), len(real))

                    positions = torch.tensor([np.flatnonzero(is_real)[0], np.flatnonzero(~is_real)[0]])
                    for index, real_sample in zip(positions.tolist(), (True, False)):
                        window = mixed[index]
                        self.assertEqual(window["index"], index)
                        self.assertEqual(window["state_seq"].shape, (WINDOW, MODALITIES[modality]))
                        self.assertEqual(window["crop0"][0, 0, 0] >= 80, real_sample)
                    queries, weights, references = mixed.aligned_batch(positions, np.random.default_rng(8))
                    torch.testing.assert_close(queries, torch.tensor([0, 1]))
                    self.assertEqual(weights.shape, (2, 2))
                    self.assertEqual((references["crop0"][:, 0, 0, 0] >= 80).tolist(), [True, False])
                    self.assertEqual(len(train_stats(mixed)["state_mean"]), MODALITIES[modality])

    def test_alignment_pairs_clean_successful_queries_with_expert_references(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            episodes = (("expert", True), ("explore", True), ("early_pull", True), ("expert", False))
            for index, (protocol, success) in enumerate(episodes):
                self.write_episode(root, index, 40 + index, split="train")
                with h5py.File(root / "episodes" / f"ep_{index:06d}.h5", "r+") as file:
                    file.attrs.update(protocol=protocol, success=success)
                    if protocol == "explore":
                        expert_mask = np.ones(len(file["action"]), dtype=bool)
                        expert_mask[CURRENT] = False
                        file["expert_mask"] = expert_mask

            rows = [row for row in load_real_rows(root) if row["split"] == "train"]
            windows = Windows(root, rows, align=True, modality="eef_only")
            explore, early_pull, failed = windows.ends[:-1]
            indices = torch.tensor([explore, early_pull, failed, explore + 1, 0])
            paired = windows.aligned_batch(indices, np.random.default_rng(7))

            self.assertIsNotNone(paired)
            queries, _, references = paired
            torch.testing.assert_close(queries, torch.tensor([1, 3]))
            self.assertEqual(references["crop0"][:, 0, 0, 0].tolist(), [40, 40])

    def test_image_lag_clamps_at_episode_start_and_leaves_other_inputs_aligned(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_episode(root, 0, 40)
            rows = load_real_rows(root)[:1]
            for preload in (False, True):
                windows = Windows(root, rows, preload=preload, modality="eef_only", sim2real_lag=True)
                for draw, lag in ((0.1, 1), (0.24, 1), (0.25, 0), (0.9, 0)):
                    with self.subTest(preload=preload, lag=lag), patch("door_v1_train.torch.rand", return_value=torch.tensor(draw)):
                        window = windows[0]
                    actual_frames = np.arange(WINDOW)
                    image_frames = np.maximum(0, actual_frames - lag)
                    np.testing.assert_array_equal(window["crop_seq"][:, 0, 0, 0], 40 + image_frames)
                    np.testing.assert_array_equal(window["wrist_seq"][:, 0, 0, 0], 41 + image_frames)
                    np.testing.assert_array_equal(window["state_seq"][:, 0], actual_frames)
                    np.testing.assert_array_equal(window["action"][:, 0], actual_frames[:-1])
                    self.assertEqual(window["crop0"][0, 0, 0], 40)

    def test_mirrors_windows_and_only_the_matching_alignment_references(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for index in range(2):
                self.write_episode(root, index, 40 + index, split="train")
                with h5py.File(root / "episodes" / f"ep_{index:06d}.h5", "r+") as file:
                    for field in ("pixels", "pixels_wrist"):
                        file[f"obs/{field}"][:, :, :12, :] = 200
                    file["obs/fingerpad_normal_force"] = np.tile([1., 7.], (WINDOW + 3, 1))
                    file["obs/wrist_wrench"] = np.tile([1., 2., 3., 4., 5., 6.], (WINDOW + 3, 1))
            rows = [row for row in load_real_rows(root) if row["split"] == "train"]
            plain = Windows(root, rows, align=True)
            mirrored = Windows(root, rows, align=True, mirror_augment=True)
            with patch("door_v1_train.torch.rand") as rand:
                window = plain[1]
                rand.assert_not_called()
            self.assertIs(window["mirrored"], False)
            with patch("door_v1_train.torch.rand", return_value=torch.tensor(0.1)):
                reflected = mirrored[1]
            with patch("door_v1_train.torch.rand", return_value=torch.tensor(0.9)):
                unreflected = mirrored[1]
            self.assertIs(reflected["mirrored"], True)
            self.assertIs(unreflected["mirrored"], False)
            rgb_keys = ("crop_seq", "crop0", "wrist_seq")
            state_keys = ("state_seq", "state0")
            for key in (*rgb_keys, *state_keys, "action", "expert_mask"):
                np.testing.assert_array_equal(unreflected[key], window[key])
                np.testing.assert_array_equal(plain[1][key], window[key])
            for key in rgb_keys:
                np.testing.assert_array_equal(reflected[key], window[key][..., ::-1, :])
                self.assertTrue(reflected[key].flags.c_contiguous)
            for key in state_keys:
                np.testing.assert_array_equal(reflected[key], mirror_robot_state(window[key]))
            np.testing.assert_array_equal(reflected["action"], mirror_door_action(window["action"]))
            np.testing.assert_array_equal(reflected["expert_mask"], window["expert_mask"])

            mixed = MixedWindows(mirrored, plain, real_ratio=0.5)
            for windows, indices in ((mirrored, torch.tensor([1, 2])),
                                      (mixed, torch.tensor([np.flatnonzero(mixed.index_map >= len(plain))[0],
                                                            np.flatnonzero(mixed.index_map < len(plain))[0]]))):
                result = windows.aligned_batch(indices, np.random.default_rng(7))
                reflected_result = windows.aligned_batch(indices, np.random.default_rng(7), mirrored=[True, False])
                queries, weights, references = result
                torch.testing.assert_close(queries, torch.tensor([0, 1]))
                torch.testing.assert_close(queries, reflected_result[0])
                torch.testing.assert_close(weights, reflected_result[1])
                for key in rgb_keys:
                    torch.testing.assert_close(reflected_result[2][key][0], references[key][0].flip(-2))
                    torch.testing.assert_close(reflected_result[2][key][1], references[key][1])
                for key in state_keys:
                    torch.testing.assert_close(reflected_result[2][key][0], mirror_robot_state(references[key][0]))
                    torch.testing.assert_close(reflected_result[2][key][1], references[key][1])

            stats = train_stats(mirrored)
            action_mean = np.asarray(stats["action_mean"])
            state_mean = np.asarray(stats["state_mean"])
            state_std = np.asarray(stats["state_std"])
            np.testing.assert_array_equal(action_mean, mirror_door_action(action_mean))
            np.testing.assert_array_equal(state_mean, mirror_robot_state(state_mean))
            np.testing.assert_array_equal(state_std, np.abs(mirror_robot_state(state_std)))
            expected_pad_std = (np.log1p(7.) - np.log1p(1.)) / 2
            np.testing.assert_allclose(state_std[25:27], expected_pad_std, atol=1e-6)


class TestWristOnly(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def wrist_frames(self, count):
        frames = np.zeros((count, 256, 256, 3), dtype=np.uint8)
        frames[:, :16, :, 0] = 220
        frames[:, 192:, :, 1] = 180
        frames[:, :, :32, 2] = np.arange(1, count + 1)[:, None, None]
        return frames

    def config(self, **kwargs):
        return dict(dict(version=3, history=HISTORY, action_dim=7, camera="obs/pixels_wrist+proprio",
                         camera_mode="wrist_only", modality="eef_only", state_dim=MODALITIES["eef_only"],
                         image_size=IMAGE_SIZE, task_dim=1, pixel_mean=PIXEL_MEAN, pixel_std=PIXEL_STD,
                         action_mean=[0.] * 7, action_std=[1.] * 7, state_mean=[0.] * MODALITIES["eef_only"],
                         state_std=[1.] * MODALITIES["eef_only"]), **kwargs)

    @torch.no_grad()
    def test_rgbd_stationary_wrist_uses_initial_anchor_in_train_and_eval(self):
        model = build_model(self.config(camera_mode="wrist_rgbd"))
        wrist = torch.ones(2, 2, 3, IMAGE_SIZE, IMAGE_SIZE)
        initial = torch.full_like(wrist[:, 0], .25)
        state = torch.zeros(2, 2, model.state_dim)
        inputs = (wrist, initial, wrist, state, state[:, 0])
        with self.assertRaisesRegex(ValueError, "depth_m_wrist"):
            model(*inputs)
        anchor = initial[:, None].expand_as(wrist)
        expected = torch.cat((wrist, anchor, wrist - anchor), dim=2).flatten(0, 1)
        with (patch.object(model.scene_tower, "forward", wraps=model.scene_tower.forward) as scene,
              patch.object(model.fixed_tower, "forward", wraps=model.fixed_tower.forward) as fixed):
            for training in (True, False):
                model.train(training)
                model(*inputs, depth_seq=wrist[:, :, :1], prev_wrist=wrist)
                torch.testing.assert_close(scene.call_args.args[0], initial)
                torch.testing.assert_close(fixed.call_args.args[0], expected)

    def test_rgbd_depth_and_streaming_match_across_chunk_boundary(self):
        depth = np.full((17, 256, 256), 1.26, np.float32)
        depth[:4] = np.array([np.nan, np.inf, -np.inf, -1.], np.float32)[:, None, None]
        resized = resize_depth(depth[..., None])
        self.assertEqual(resized.shape, (17, 1, IMAGE_SIZE, IMAGE_SIZE))
        torch.testing.assert_close(resized[:5, 0, 0, 0], torch.tensor([1., 1., 1., 0., .5]))
        self.assertTrue(np.isnan(depth[0]).all())
        config = self.config(camera_mode="wrist_rgbd")
        model = build_model(config).eval()
        self.assertTrue(hasattr(model, "depth_tower"))
        cost = DoorCost(model, config, "cpu")
        frames = self.wrist_frames(17)
        proprio = np.zeros((17, 9), np.float32)
        expected = cost.encode_observations(None, frames, proprio, depth_m_wrist=depth)
        self.assertEqual(expected.shape, (17, TOTAL_DIM))
        ctx = cost.make_init_context(dict(pixels_wrist=frames[0], proprio=proprio[0]))
        torch.testing.assert_close(ctx["crop0"], normalize_rgb(resize_wrist(frames[:1])))
        for i in (0, 15, 16):
            sample = dict(pixels_wrist=frames[i], proprio=proprio[i], depth_m_wrist=depth[i])
            actual = cost.encode_step(sample, ctx)
            torch.testing.assert_close(actual, expected[i:i+1], atol=1e-5, rtol=1e-5)
        self.assertEqual(set(ctx), {"crop0", "norm_state0"})

    def test_sim2real_augmentation_keeps_wrist_streams_identical_and_crop0_clean(self):
        with torch.random.fork_rng(), patch("door_lewm._camera_cutout", side_effect=torch.zeros_like):
            torch.manual_seed(42)
            frames = torch.full((2, 3, 3, 32, 32), 0.5)
            crop, crop0, wrist = augment_rgb_triplet(frames, frames[:, 0], frames.clone(),
                                                     sim2real=True, wrist_only=True)
        torch.testing.assert_close(crop, wrist, rtol=0, atol=0)
        torch.testing.assert_close(crop, normalize_rgb(torch.zeros_like(crop)), rtol=0, atol=0)
        self.assertTrue((crop0 > normalize_rgb(torch.zeros_like(crop0))).all())

    def test_sim2real_objective_backpropagates_both_actor_losses(self):
        self._check_sim2real_objective("wrist_only", lookaheads=1)

    def test_sim2real_rgbd_objective_uses_all_paired_goals(self):
        self._check_sim2real_objective("wrist_rgbd", lookaheads=3)

    def _check_sim2real_objective(self, camera_mode, lookaheads):
        state_dim = MODALITIES["eef_only"]
        generator = torch.Generator().manual_seed(42)
        model = DoorJEPA(state_dim=state_dim, camera_mode=camera_mode)
        reg = SIGReg(num_proj=32)
        stats = {key: torch.tensor(self.config()[key])
                 for key in ("action_mean", "action_std", "state_mean", "state_std")}

        def observations(count, frames):
            wrist = torch.randint(256, (count, frames, IMAGE_SIZE, IMAGE_SIZE, 3),
                                  dtype=torch.uint8, generator=generator)
            state = torch.randn(count, frames, state_dim, generator=generator)
            obs = dict(crop_seq=wrist, crop0=wrist[:, 0], wrist_seq=wrist, state_seq=state, state0=state[:, 0])
            if camera_mode == "wrist_rgbd":
                obs["depth_seq"] = torch.rand(count, frames, 1, IMAGE_SIZE, IMAGE_SIZE, generator=generator)
            return obs

        actions = torch.rand(3, WINDOW - 1, 7, generator=generator) * 2 - 1
        batch = dict(observations(3, WINDOW), action=actions, success=torch.tensor([True, False, True]),
                     expert_mask=torch.ones(3, WINDOW - 1, dtype=torch.bool))
        paired = (torch.tensor([1, 2]), torch.ones(2, lookaheads + 1), observations(2, lookaheads + 1))
        embeddings = []
        encode = model.encode_multimodal

        def encode_wrist(crop, crop0, wrist, state, state0, depth_seq=None):
            torch.testing.assert_close(crop, wrist, rtol=0, atol=0)
            embeddings.append(encode(crop, crop0, wrist, state, state0, depth_seq))
            return embeddings[-1]

        with (patch.object(model, "encode_multimodal", side_effect=encode_wrist),
              patch.object(model, "propose_pre_tanh", wraps=model.propose_pre_tanh) as propose):
            metrics = objective(model, reg, batch, stats, reference=paired, camera_mode=camera_mode, sim2real=True)

        self.assertEqual(metrics["actor_windows"], 2)
        self.assertEqual(propose.call_count, 2)
        current, goal = propose.call_args.args
        self.assertEqual(embeddings[1].shape[1], lookaheads + 1)
        expected_current = embeddings[0][2:3, CURRENT:CURRENT + 1].expand(-1, lookaheads, -1)
        torch.testing.assert_close(current, expected_current.squeeze(1))
        torch.testing.assert_close(goal, embeddings[1][1:2, 1:, :TASK_DIM].squeeze(1))
        self.assertFalse(goal.requires_grad)
        for key in ("loss_actor", "loss_actor_paired"):
            with self.subTest(loss=key):
                self.assertTrue(metrics[key].isfinite())
                self.assertGreater(metrics[key].item(), 0)
                gradient, = torch.autograd.grad(metrics[key], model.actor_head[-1].weight, retain_graph=True)
                self.assertTrue(gradient.isfinite().all())
                self.assertTrue(gradient.any())
        self.assertTrue(metrics["loss"].isfinite())
        metrics["loss"].backward()
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(parameter.grad.isfinite().all())

    def test_environment_returns_only_wrist_rgb_with_depth_disabled(self):
        from door_task import make_env
        from door_task.environment import wrist_rgb_observation

        env = make_env(camera_obs=True, training_sensors=True, wrist_only=True, camera_depths=False)
        self.addCleanup(env.close)
        self.assertEqual(env.camera_names, ["robot0_eye_in_hand"])
        with patch.object(env.sim, "render", wraps=env.sim.render) as render:
            for obs in (env.reset(), env.step(np.zeros(7))[0]):
                self.assertNotIn("agentview_image", obs)
                self.assertNotIn("robot0_eye_in_hand_depth_m", obs)
                sample = wrist_rgb_observation(obs)
                self.assertEqual(set(sample), {"pixels_wrist", "proprio", "fingerpad_normal_force",
                                               "wrist_wrench", "wrist_imu", "time_s"})
                self.assertEqual(sample["pixels_wrist"].shape, (256, 256, 3))
                self.assertEqual(sample["pixels_wrist"].dtype, np.uint8)
            self.assertEqual(render.call_count, 2)

    def test_collect_record_and_inspect_wrist_only_episode(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            args = Namespace(out=root, episodes=1, workers=1, seed=1000, legacy=False, reserve_gb=30)
            with (patch.object(door_v1, "JAKA_DATA", root), patch.dict(door_v1.DATASET_VERSIONS,
                  {root: door_v1.JAKA_VERSION}), patch.object(door_v1, "HORIZON", 3),
                  patch.object(door_v1, "require_space") as require_space,
                  patch.object(door_v1, "disk_free", return_value=100 * door_v1.GB), redirect_stdout(StringIO())):
                door_v1.collect(args)
                path = door_v1.episode_path(root, 0)
                first_check = 5 * door_v1.WRIST_FRAME_BOUND + door_v1.TRAIN_HEADROOM
                require_space.assert_called_once_with(args, first_check)
                self.assertEqual(door_v1.episode_record(path, root)["steps"], 3)
                self.assertTrue((root / "manifest.csv").is_file())
                self.assertFalse(path.with_suffix(".h5.partial").exists())
                with h5py.File(path) as file:
                    self.assertEqual(set(file), {"action", "stage", "events", "diagnostics", "obs"})
                    self.assertEqual(set(file["obs"]), {"pixels_wrist", "proprio", "fingerpad_normal_force",
                                                        "wrist_wrench", "wrist_imu", "time_s"})
                    rgb = file["obs/pixels_wrist"]
                    self.assertEqual(rgb.shape, (4, 256, 256, 3))
                    self.assertEqual(rgb.dtype, np.uint8)
                    self.assertEqual(rgb.compression, "gzip")
                # A resumed collection must leave the completed episode in place.
                with patch.object(door_v1, "collect_one") as collect_one:
                    door_v1.collect(args)
                    collect_one.assert_not_called()
                door_v1.inspect(args)
                with Image.open(root / "alignment.gif") as preview:
                    self.assertEqual(preview.size, (256, 292))
                    self.assertEqual(preview.n_frames, 4)

    def test_quality_filter_retries_preserve_placement_and_report_peaks(self):
        outcomes = iter([(False, 1, 1), (True, 43, 1), (True, 1, 12), (True, 42, 11)])
        attempts = []

        def attempt(path, index, seed, args, *, placement_seed):
            attempts.append((index, seed, placement_seed))
            success, force, torque = next(outcomes)
            with h5py.File(path, "w") as file:
                file.attrs.update(success=success, max_force_n=force, max_torque_nm=torque)

        args = Namespace(quality_filter=True, max_force_filter=42., max_torque_filter=11., max_retries=3)
        with TemporaryDirectory() as directory, patch.object(door_v1, "_collect_attempt", side_effect=attempt):
            path = Path(directory) / "test.h5"
            door_v1.collect_one(path, 7, 1007, args)
            self.assertEqual(attempts, [(7, 1007 + i * 100_000, 1007) for i in range(4)])
            with h5py.File(path) as file:
                self.assertTrue(file.attrs["quality_passed"])
                self.assertEqual(file.attrs["retries"], 3)
        for robot, mass in (("Panda", .52), ("JakaZu5", 1.16)):
            frames = [dict(proprio=np.r_[np.zeros(18), 1., 0., 0.],
                           wrist_wrench=[3., 4., 9.81 * mass, 0., 0., 2.])]
            self.assertEqual(door_v1.peak_wrench(frames, robot), dict(max_force_n=5., max_torque_nm=2.))

    def test_exhausted_jaka_retry_can_be_validated_and_resumed(self):
        with (TemporaryDirectory() as directory, redirect_stdout(StringIO()),
              patch.object(door_v1, "HORIZON", 3), patch.object(door_v1, "require_space"),
              patch.object(door_v1, "disk_free", return_value=100 * door_v1.GB)):
            root = Path(directory)
            args = Namespace(out=root, preset=door_v1.JAKA_V2_DATA, robot="JakaZu5", seed=1000, episodes=1,
                             legacy=False, workers=1, reserve_gb=30, quality_filter=True, max_retries=1,
                             max_force_filter=42., max_torque_filter=11.)
            door_v1.collect(args)
            row, = door_v1.records(root, args=args)
            self.assertEqual((row["seed"], row["placement_seed"], row["robot"]), (101000, 1000, "JakaZu5"))
            self.assertFalse(row["quality_passed"])
            with h5py.File(root / row["path"]) as f:
                np.testing.assert_array_equal(f.attrs["placement_xy_mm_yaw_deg_height_mm"],
                                              door_v1.handle_placement(0, 1000))
                self.assertEqual(f["obs/proprio"].shape, (4, 21))
                self.assertEqual(f["obs/depth_m_wrist"].dtype, np.float32)
                self.assertIsNone(f["obs/depth_m_wrist"].compression)
            with (root / "manifest.csv").open() as stream:
                entry, = door_v1.csv.DictReader(stream)
            self.assertEqual(entry["robot"], "JakaZu5")
            for key in ("max_force_n", "max_torque_nm"):
                self.assertEqual(float(entry[key]), row[key])
            with patch.object(door_v1, "collect_one") as attempt:
                door_v1.collect(args)
                attempt.assert_not_called()

    def test_collect_flushes_50_then_pending_rows_on_interrupt(self):
        def collect_partial(path, index, seed, args):
            if index == 53:
                raise KeyboardInterrupt
            path.write_text(str(index))

        def record(path, root, *, partial):
            return dict(index=int(path.read_text()), path=str(path.with_suffix("").relative_to(root)))

        with (TemporaryDirectory() as directory, redirect_stdout(StringIO()) as output,
              patch.object(door_v1, "require_space"), patch.object(door_v1, "available_ram", return_value=door_v1.GIB),
              patch.object(door_v1, "collect_one", side_effect=collect_partial),
              patch.object(door_v1, "episode_record", side_effect=record),
              patch.object(door_v1, "write_manifest", wraps=door_v1.write_manifest) as write):
            root = Path(directory)
            with self.assertRaises(KeyboardInterrupt):
                door_v1.collect(Namespace(out=root, episodes=20000, workers=1, seed=1000))
            self.assertEqual(write.call_count, 2)
            self.assertEqual(len((root / "manifest.csv").read_text().splitlines()), 54)
            self.assertEqual(len(output.getvalue().splitlines()), 2)
            self.assertFalse(list(root.rglob("*.partial")))

    def test_parallel_collection_keeps_completed_sibling_when_a_worker_fails(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            args = Namespace(out=root, episodes=3, workers=2, seed=1000, legacy=False)

            def collect_partial(path, index, seed, args):
                path.write_text(str(seed))
                if index == 0:
                    raise ValueError("interrupted episode")

            completed = door_v1.episode_path(root, 1)
            row = dict(path=str(completed.relative_to(root)), index=1, seed=1001)
            with (patch.object(door_v1, "JAKA_DATA", root),
                  patch.object(door_v1, "require_space") as require_space,
                  patch.object(door_v1, "available_ram", return_value=door_v1.GIB),
                  patch.object(door_v1, "ProcessPoolExecutor", return_value=ThreadPoolExecutor(max_workers=2)),
                  patch.object(door_v1, "wait", side_effect=lambda futures, **_: wait(futures)),
                  patch.object(door_v1, "collect_one", side_effect=collect_partial),
                  patch.object(door_v1, "episode_record", return_value=row), redirect_stdout(StringIO())):
                with self.assertRaisesRegex(ValueError, "interrupted episode"):
                    door_v1.collect(args)
            self.assertTrue(completed.is_file())
            self.assertIn(row["path"], (root / "manifest.csv").read_text())
            self.assertEqual(list((root / "episodes").iterdir()), [completed])
            require_space.assert_called_once_with(args, 2 * (door_v1.HORIZON + 2) * door_v1.WRIST_FRAME_BOUND
                                                  + door_v1.TRAIN_HEADROOM)

    def test_reference_bank_matches_robot_before_placement_and_falls_back(self):
        with TemporaryDirectory() as directory:
            roots = [Path(directory) / name for name in ("Panda", "JakaZu5")]
            for root in roots:
                (root / "episodes").mkdir(parents=True)
                for i, yaw in enumerate((0, 10)):
                    with h5py.File(door_v1.episode_path(root, i), "w") as f:
                        f.attrs.update(robot=root.name, scene="door01", protocol="expert", split="train",
                                       success=True, placement_xy_mm_yaw_deg_height_mm=[0, 0, yaw, 0])
            first = door_v1.episode_path(roots[0], 0)
            for root in roots:
                self.assertEqual(_default_reference(first, root.name, roots), door_v1.episode_path(root, 0))
                with (patch("CEM_Control._encode_reference", return_value=(torch.zeros(4, 2), 2)) as encode,
                      redirect_stdout(StringIO())):
                    self.assertEqual(len(build_reference_bank(roots, Mock(), robot=root.name)), 2)
                    self.assertEqual([call.args[0] for call in encode.call_args_list],
                                     [door_v1.episode_path(root, i) for i in range(2)])
            self.assertEqual(_reference_groups(roots[0], "JakaZu5")[0]["door01"], first)
            for i in range(2):
                with h5py.File(door_v1.episode_path(roots[1], i), "r+") as f:
                    f.attrs["placement_xy_mm_yaw_deg_height_mm"] = [20, 0, -10, 0]
            self.assertFalse(any(_reference_groups(roots, "JakaZu5").values()))
            self.assertEqual(_default_reference(first, "JakaZu5", roots), door_v1.episode_path(roots[1], 0))
            with patch("CEM_Control._encode_reference") as encode:
                self.assertEqual(build_reference_bank(roots, Mock(), robot="JakaZu5"), [encode.return_value])
                self.assertEqual(encode.call_args.args[0], door_v1.episode_path(roots[1], 0))

    def test_sparse_reference_groups_choose_nearest_center_per_scene_and_yaw(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "episodes").mkdir()
            indices = count()

            def add(scene, placement, **overrides):
                path = door_v1.episode_path(root, next(indices))
                with h5py.File(path, "w") as f:
                    f.attrs.update(scene=scene, split="train", success=True, quality_passed=True,
                                   robot="JakaZu5", protocol="expert", placement_xy_mm_yaw_deg_height_mm=placement)
                    f.attrs.update(overrides)
                return path

            expected = {0: {}, 10: {}}
            for yaw in expected:
                for i in range(1, 7):
                    scene = f"door{i:02d}"
                    add(scene, [10, -10, yaw, -10])
                    expected[yaw][scene] = add(scene, [-20, 0, yaw, 0])
            add("door01", [0, 0, 0, 0], robot="Panda")
            add("door01", [0, 0, 0, 0], quality_passed=False)
            add("door01", [0, 0, 0, 0], protocol="early_pull")
            self.assertEqual(_reference_groups(root, "JakaZu5"), expected)

            expected[10]["door06"] = add("door06", [0, 0, 10, 0])
            self.assertEqual(_reference_groups(root, "JakaZu5"), expected)

    def test_bank_averages_unique_training_scenes_preserving_reset_and_close(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "episodes").mkdir()
            rows = []
            for i, (scene, split, yaw, close) in enumerate((
                ("door01", "test", 0, 2), ("door01", "train", 0, 2), ("door01", "train", 0, 4),
                ("door02", "train", 0, 4), ("door06", "train", 10, 3), ("door07", "train", 0, 3),
                ("door03", "train", -10, 3), ("door04", "train", 10, 2), ("door05", "train", 0, 2),
            )):
                path = root / "episodes" / f"ep_{i:06d}.h5"
                with h5py.File(path, "w") as f:
                    f.attrs.update(scene=scene, split=split, success=i != 8,
                                   protocol="early_pull" if i == 7 else "expert",
                                   placement_xy_mm_yaw_deg_height_mm=[0, 0, yaw, 0])
                    f["obs/pixels_wrist"] = np.zeros((8, 2, 2, 3), np.uint8)
                    f["obs/proprio"] = np.arange(8, dtype=np.float32)[:, None] + i
                    actions = np.zeros((7, 7))
                    actions[close:, 6] = 1
                    f["action"] = actions
                # Even a stale manifest must not admit a held-out or failed episode.
                rows.append(dict(path=str(path.relative_to(root)), split="train", success=True,
                                 protocol="expert", yaw_deg=yaw, dx_mm=0, dy_mm=0, height_mm=0))
            for manifest in (False, True):
                if manifest:
                    door_v1.write_manifest(root, rows)
                cost = Mock(v3=True, camera_mode="wrist_only", task_dim=1)
                cost.encode_observations.side_effect = lambda fixed, wrist, p, *_: torch.tensor(p[:]).repeat(1, 2)
                with redirect_stdout(StringIO()):
                    bank = build_reference_bank(root, cost)
                (neutral, t0), (yawed, t1) = bank
                self.assertEqual(cost.encode_observations.call_count, 3)
                self.assertEqual((t0, t1), (2, 3))
                torch.testing.assert_close(neutral, torch.tensor([2., 3.5, 5., 6., 7., 8.])[:, None])
                torch.testing.assert_close(yawed[:, 0], torch.arange(8).float() + 4)
                torch.testing.assert_close(_reference_distances(torch.tensor([2.]), bank), torch.tensor([0., 4.]))
                torch.testing.assert_close(_reference_distances(torch.tensor([4.]), bank), torch.tensor([4., 0.]))

    def test_bank_preserves_reset_when_one_expert_closes_immediately(self):
        groups = {0: {"door01": Path("first"), "door02": Path("second")}, 10: {}}
        episodes = [(torch.arange(5.)[:, None], 0), (torch.arange(10., 15.)[:, None], 2)]
        with (patch("CEM_Control._reference_groups", return_value=groups),
              patch("CEM_Control._encode_reference", side_effect=episodes), redirect_stdout(StringIO())):
            (targets, close), = build_reference_bank(".", Mock())
        self.assertEqual(close, 1)
        torch.testing.assert_close(targets[:, 0], torch.tensor([5., 6., 7., 8.]))

    def test_recovery_bypasses_planning_for_twelve_guarded_commands(self):
        args = Namespace(device="cpu", reference=None, checkpoint=Path("best.pt"), scene="door01",
                         seed=3000, episodes=1, steps=13, planner="icem", samples=4, elites=2,
                         iterations=1, horizon=1, prior_weight=1., proposal_std=.04, idm_weight=.5, report=None)
        adapter = Mock()
        sample = dict(proprio=np.zeros(9), pixels_wrist=self.wrist_frames(1)[0])
        adapter.reset.return_value = sample
        adapter.step.side_effect = lambda a: (sample, False, dict(executed_action=a, success=False,
                                                                  task_state=dict(door_angle=0.)))
        adapter.guard.summary.return_value = dict(mean_plan_ms=0, p95_plan_ms=0, overruns=0,
                                                  clamped_steps=0, force_trips=0, workspace_trips=0)
        solver = Mock(**{"solve.return_value": {"actions": torch.zeros(1, 1, 7)}})
        model = Mock()
        model.to.return_value.eval.return_value = model
        model.encode_multimodal.return_value = torch.tensor([[[1., -100., -100.]]])
        env = Mock(**{"get_task_state.return_value": dict(door_angle=0.)})
        bank = [(torch.zeros(3, 1), 1), (torch.ones(3, 1), 2)]
        with (patch("CEM_Control.control_paths", return_value=(Path("ref.h5"), args.checkpoint)),
              patch.object(Path, "is_file", return_value=True),
              patch("torch.load", return_value=dict(config=self.config(), model={}, epoch=1)),
              patch("CEM_Control.build_model", return_value=model),
              patch("CEM_Control._default_reference", return_value=Path("ref.h5")),
              patch("CEM_Control.build_reference_bank", return_value=bank),
              patch("door_task.make_env", return_value=env),
              patch("CEM_Control.SimDoorAdapter") as factory,
              patch("CEM_Control.make_door_planner", return_value=solver) as planner,
              patch("CEM_Control.advance_target_cursor", side_effect=[
                  (0, torch.tensor([1]), True), (1, torch.tensor([2]), False)]) as advance,
              redirect_stdout(StringIO())):
            factory.return_value.__enter__.return_value = adapter
            run(args)
        self.assertEqual(planner.call_args.args[0].anchor_weight, 0.)
        self.assertEqual(advance.call_count, 2)
        self.assertTrue(advance.call_args.kwargs["forward_snap"])
        self.assertEqual(factory.call_args.kwargs["safety"].admittance_deadband_n, 18.0)
        self.assertEqual(advance.call_args.kwargs["t_close"], 2)
        self.assertEqual(adapter.step.call_count, 13)
        for call in adapter.step.call_args_list[:12]:
            np.testing.assert_array_equal(call.args[0], [0, .25, 0, 0, 0, 0, -1])
        solver.solve.assert_called_once()
        self.assertIsNone(solver.previous_elites)
        self.assertEqual(solver.solve.call_args.args[0]["past"][0, -1, 6], -1)

    def test_controller_falls_back_to_a_successful_training_reference(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "door_handles_v2"
            initial = root / "episodes" / "ep_000000.h5"
            reference = initial.with_name("ep_000001.h5")
            initial.parent.mkdir(parents=True)
            with h5py.File(initial, "w") as episode:
                episode.attrs.update(split="train", success=False)
            with h5py.File(reference, "w") as episode:
                episode.attrs.update(split="train", success=True)
            checkpoint = root / "full" / "best.pt"
            with patch("CEM_Control.MULTI_DATA", root):
                self.assertEqual(control_paths(None, checkpoint), (reference, checkpoint))
                with h5py.File(initial, "r+") as episode:
                    episode.attrs["success"] = True
                self.assertEqual(control_paths(None, checkpoint), (initial, checkpoint))

    def test_controller_prefers_the_closest_expert_when_the_default_is_missing(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            episodes = root / "episodes"
            episodes.mkdir()
            for index, split, protocol, placement in (
                (1, "train", "early_pull", [0, 0, 0, 0]),
                (2, "train", "expert", [-20, 20, -10, 10]),
                (3, "train", "expert", [0, -10, 10, 0]),
                (4, "test", "expert", [0, 0, 0, 0]),
            ):
                with h5py.File(episodes / f"ep_{index:06d}.h5", "w") as episode:
                    episode.attrs.update(split=split, success=True, protocol=protocol,
                                         placement_xy_mm_yaw_deg_height_mm=placement)
            checkpoint = root / "full" / "best.pt"
            with patch("CEM_Control.JAKA_DATA", root):
                self.assertEqual(control_paths(None, checkpoint), (episodes / "ep_000003.h5", checkpoint))

    def test_controller_finds_the_newest_jaka_wrist_only_checkpoint(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            initial = root / "episodes" / "ep_000000.h5"
            initial.parent.mkdir()
            with h5py.File(initial, "w") as episode:
                episode.attrs.update(split="train", success=True)
            full = root / "full"
            fallback = full / "dataset-v3-s1000" / "best.pt"
            older = full / "dataset-v3-s1000-eef_only-finetune-wrist_only" / "best.pt"
            newest = full / "dataset-v3-s1000-wrist_only-retrained" / "best.pt"
            with (patch("CEM_Control.JAKA_DATA", root), patch("CEM_Control.records", return_value=[{}]),
                  patch("CEM_Control.dataset_id", return_value="dataset")):
                fallback.parent.mkdir(parents=True)
                fallback.touch()
                self.assertEqual(control_paths(None, None), (initial, fallback))
                for checkpoint, mtime in ((newest, 2000), (older, 1000)):
                    checkpoint.parent.mkdir()
                    checkpoint.touch()
                    utime(checkpoint, (mtime, mtime))
                self.assertEqual(control_paths(None, None), (initial, newest))
                self.assertEqual(control_paths(initial, None), (initial, newest))
                self.assertEqual(control_paths(None, older), (initial, older))

    def test_windows_read_only_the_wrist_stream_in_raw_and_cached_episodes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            frames = self.wrist_frames(WINDOW + 1)
            resized = resize_wrist(frames).movedim(-3, -1).mul(255).round().byte().numpy()
            self.assertEqual((resized[0, 0, 0, 0], resized[0, -1, 0, 1]), (220, 180))
            proprio = np.zeros((len(frames), 9), dtype=np.float32)
            for cached in (False, True):
                path = root / f"{cached}.h5"
                with h5py.File(path, "w") as file:
                    file["action"] = np.zeros((len(frames) - 1, 7), dtype=np.float32)
                    file["obs/proprio"] = proprio
                    if cached:
                        file["wrist_pixels"] = resized
                        file["crop_pixels"] = np.zeros_like(resized)
                    else:
                        file["obs/pixels_wrist"] = frames
                for preload in (False, True):
                    with self.subTest(cached=cached, preload=preload):
                        rows = [dict(path=path.name, steps=len(frames) - 1, success=True)]
                        windows = Windows(root, rows, preload=preload, modality="eef_only", camera_mode="wrist_only")
                        window = windows[1]
                        np.testing.assert_array_equal(window["crop_seq"], resized[1:])
                        np.testing.assert_array_equal(window["wrist_seq"], resized[1:])
                        np.testing.assert_array_equal(window["crop0"], resized[0])
                        if preload:
                            self.assertIs(windows.episodes[0].crop_pixels, windows.episodes[0].wrist_pixels)

            dual = Windows(root, rows, modality="eef_only")
            with self.assertRaisesRegex(ValueError, "same camera mode"):
                MixedWindows(windows, dual)
            with self.assertRaisesRegex(ValueError, "camera mode"):
                Windows(root, [], camera_mode="invalid")

    def test_door_cost_uses_full_fov_wrist_for_both_towers_and_initial_context(self):
        frames = self.wrist_frames(17)
        expected = normalize_rgb(resize_wrist(frames))
        self.assertFalse(torch.equal(expected, normalize_rgb(resize_fixed_crop(frames))))
        model = Mock(encode_multimodal=Mock(side_effect=lambda crop, *args: crop.mean(dim=(-1, -2))))
        cost = DoorCost(model, self.config(), "cpu")
        proprio = np.zeros((len(frames), 9), dtype=np.float32)
        with patch("CEM_Control.resize_fixed_crop", side_effect=AssertionError("fixed camera read")):
            full = cost.encode_observations(None, frames, proprio)
            self.assertEqual(model.encode_multimodal.call_count, 2)
            for offset, call in zip((0, 16), model.encode_multimodal.call_args_list):
                crop, crop0, wrist, _, _ = call.args
                torch.testing.assert_close(crop[0], expected[offset:offset + 16])
                torch.testing.assert_close(wrist, crop)
                torch.testing.assert_close(crop0, expected[:1])
            sample0 = dict(pixels_wrist=frames[0], proprio=proprio[0])
            context = cost.make_init_context(sample0)
            torch.testing.assert_close(context["crop0"], expected[:1])
            sample = dict(pixels_wrist=frames[-1], proprio=proprio[-1])
            torch.testing.assert_close(cost.encode_step(sample, context), full[-1:])
        with self.assertRaisesRegex(ValueError, "camera mode"):
            DoorCost(model, self.config(), "cpu", camera_mode="invalid")

    def test_pretrained_dual_full_transfer_slices_only_the_first_state_layer(self):
        source_config = self.config(camera_mode="dual", camera="obs/pixels+obs/pixels_wrist+proprio_tactile",
                                    modality="full", state_dim=STATE_DIM)
        source = build_model(source_config)
        target = build_model(self.config())
        with TemporaryDirectory() as directory:
            path = Path(directory) / "best.pt"
            torch.save(dict(config=source_config, model=source.state_dict()), path)
            with redirect_stdout(StringIO()):
                self.assertIsNone(_load_pretrained(target, path, "eef_only"))
        source_weights, target_weights = source.state_dict(), target.state_dict()
        self.assertEqual(source_weights.keys(), target_weights.keys())
        for key, weight in source_weights.items():
            expected = weight
            if key == "state_tower.0.weight":
                expected = weight.reshape(weight.shape[0], 3, STATE_DIM)[:, :, STATE_COLUMNS["eef_only"]]
                expected = expected.reshape_as(target_weights[key])
            torch.testing.assert_close(expected, target_weights[key], atol=0, rtol=0, msg=key)

    def test_controller_uses_wrist_only_reference_and_mirrors_the_live_policy_frame(self):
        frames = self.wrist_frames(3)
        live_proprio = np.arange(1, 10, dtype=np.float32)
        live = [dict(pixels_wrist=frame, proprio=live_proprio + i) for i, frame in enumerate(frames)]
        command = torch.tensor([0.12, 0.19, 0.23, 0.31, 0.38, 0.41, 0.47])
        executed = np.array([0.04, 0.06, 0.08, 0.12, 0.16, 0.18, 0.21], dtype=np.float32)
        signs = np.array([-1, 1, 1, 1, -1, -1, 1], dtype=np.float32)
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "best.pt"
            reference = Path(directory) / "reference.h5"
            with h5py.File(reference, "w") as file:
                file.attrs.update(split="train", success=True, compliant_osc=True)
                file["obs/pixels_wrist"] = frames
                file["obs/proprio"] = np.zeros((len(frames), 9), dtype=np.float32)

            cases = (("JakaZu5", True, None, None, 380, 28.0),
                     ("Panda", True, None, None, 380, 22.0),
                     ("Panda", False, None, None, 300, 18.0),
                     ("JakaZu5", True, 2, 20.0, 2, 20.0))
            for robot, compliant, steps, deadband, expected_steps, expected_deadband in cases:
                with self.subTest(robot=robot, compliant=compliant, steps=steps):
                    override = steps is not None
                    config = (self.config(camera_mode="dual", camera="obs/pixels+obs/pixels_wrist+proprio_tactile")
                              if override else self.config())
                    config["compliant_osc"] = compliant
                    torch.save(dict(config=config, model={}, epoch=1), checkpoint)
                    args = Namespace(checkpoint=checkpoint, reference=reference, device="cpu", planner="icem",
                                     robot=robot, admittance_deadband=deadband,
                                     scene="door01", steps=steps, episodes=1, seed=3000, horizon=1, samples=4, elites=2,
                                     iterations=1, prior_weight=1.2, proposal_std=0.04, idm_weight=0.5, report=None,
                                     wrist_only=override, mirror_policy=True, door_hand="left" if override else None,
                                     wrist_gaze_init=False if override else None)
                    model = Mock()
                    model.to.return_value.eval.return_value = model
                    model.encode_multimodal.side_effect = lambda crop, crop0, wrist, state, state0: state
                    env = Mock(success_angle=1., **{"get_task_state.return_value": {"door_angle": 0.}})
                    factory = Mock(return_value=env)
                    adapter = Mock()
                    adapter.reset.return_value = live[0]
                    status = dict(executed_action=executed, task_state={"door_angle": 0.1}, success=False)
                    adapter.step.side_effect = [(live[1], False, status), (live[2], True, status)]
                    adapter.guard.summary.return_value = dict(mean_plan_ms=0, p95_plan_ms=0, overruns=0,
                                                              clamped_steps=0, force_trips=0, workspace_trips=0)
                    solver = Mock(**{"solve.return_value": {"actions": command.atanh()[None, None]}})
                    viewer = Mock(**{"proceed.return_value": True})
                    with (patch("door_task.make_env", factory),
                          patch("CEM_Control.JAKA_DATA", Path(directory)),
                          patch("CEM_Control.build_model", return_value=model),
                          patch("CEM_Control.SimDoorAdapter") as adapter_class,
                          patch("CEM_Control.make_door_planner", return_value=solver) as planner,
                          patch("CEM_Control.advance_target_cursor", return_value=(0, torch.tensor([1]), False)) as advance,
                          redirect_stdout(StringIO())):
                        adapter_class.return_value.__enter__.return_value = adapter
                        run(args, viewer)

                    self.assertEqual(planner.call_args.args[0].camera_mode, "wrist_only")
                    self.assertEqual(factory.call_args.kwargs["horizon"], expected_steps)
                    self.assertEqual(viewer.update.call_args.kwargs["steps"], expected_steps)
                    self.assertEqual(advance.call_args.kwargs["forward_snap"], not compliant)
                    self.assertEqual(planner.call_args.args[0].admittance_deadband_n, expected_deadband)
                    safety = adapter_class.call_args.kwargs["safety"]
                    self.assertEqual(safety.admittance_deadband_n, expected_deadband)
                    self.assertEqual((safety.max_force_n, safety.max_torque_nm), (45.0, 12.0))
                    self.assertEqual(factory.call_args.kwargs["door_hand"], "left" if override else "right")
                    self.assertIs(factory.call_args.kwargs["wrist_gaze_init"], not override)
                    reference_call, *live_calls = model.encode_multimodal.call_args_list
                    torch.testing.assert_close(reference_call.args[0][0], normalize_rgb(resize_wrist(frames)))
                    for i, call in enumerate(live_calls):
                        crop, crop0, wrist, _, _ = call.args
                        expected = normalize_rgb(resize_wrist(frames[i:i + 1, :, ::-1, :]))
                        torch.testing.assert_close(crop[0], expected)
                        torch.testing.assert_close(wrist, crop)
                        torch.testing.assert_close(crop0, normalize_rgb(resize_wrist(frames[:1, :, ::-1, :])))
                        policy_sample = advance.call_args_list[i].kwargs["sample"]
                        np.testing.assert_array_equal(policy_sample["proprio"],
                                                      live[i]["proprio"] * [-1, 1, 1, 1, -1, -1, 1, 1, 1])
                        np.testing.assert_array_equal(policy_sample["pixels_wrist"], frames[i, :, ::-1, :])
                        np.testing.assert_allclose(adapter.step.call_args_list[i].args[0], command.numpy() * signs,
                                                   atol=1e-7)
                    first_info, second_info = [call.args[0] for call in solver.solve.call_args_list]
                    torch.testing.assert_close(first_info["past"], torch.zeros(1, HISTORY - 1, 7))
                    np.testing.assert_array_equal(second_info["past"][0, -1], executed * signs)
                    self.assertIs(viewer.update.call_args_list[0].args[0], live[0])
                    self.assertIs(viewer.update.call_args_list[1].args[0], live[1])
                    np.testing.assert_array_equal(viewer.update.call_args_list[0].args[1], frames[1, ::2, ::2])

            torch.save(dict(config=self.config(version=2, camera_mode="dual", camera="obs/pixels")), checkpoint)
            args.wrist_only = True
            with self.assertRaisesRegex(ValueError, "requires a v3"):
                run(args)


class RecordingCost:
    def __init__(self):
        self.batches = []

    def get_cost(self, info, candidates):
        self.batches.append(candidates[0].clone())
        return (candidates.tanh() - info["goal"]).square().mean(dim=(-1, -2))


class TestDoorICEM(unittest.TestCase):
    def test_elite_memory_and_budget(self):
        cost = RecordingCost()
        solver = make_door_planner(cost, horizon=5, seed=18)
        info = {"goal": torch.full((1, 5, 7), 0.9)}
        plan = solver.solve(info)["actions"]
        self.assertEqual([len(batch) for batch in cost.batches], [32, 16, 12])
        for current, following in zip(cost.batches, cost.batches[1:]):
            scores = (current.tanh() - info["goal"]).square().mean(dim=(-1, -2))
            torch.testing.assert_close(current[scores.argsort()[:3]], following[1:4])
        final = cost.batches[-1]
        order = (final.tanh() - info["goal"]).square().mean(dim=(-1, -2)).argsort()
        torch.testing.assert_close(plan[0], final[order[0]])
        solver.solve(info, init_action=plan[:, 1:])
        torch.testing.assert_close(cost.batches[3][0, :-1], plan[0, 1:])
        torch.testing.assert_close(cost.batches[3][1:4, :-1], final[order[:3], 1:])

    def test_single_step_small_population(self):
        info = {"goal": torch.ones(1, 1, 7)}
        plans = []
        for _ in range(2):
            cost = RecordingCost()
            solver = make_door_planner(cost, horizon=1, seed=21, samples=2, elites=2)
            plan = solver.solve(info)["actions"]
            best_score = min((batch.tanh() - 1).square().mean((-1, -2)).min() for batch in cost.batches)
            torch.testing.assert_close((plan.tanh() - 1).square().mean(), best_score)
            plans.append(solver.solve(info, init_action=plan[:, 1:])["actions"])
        self.assertEqual(plans[0].shape, (1, 1, 7))
        torch.testing.assert_close(*plans)


class ActionableRecordingCost(RecordingCost):
    v3 = True
    proposal_std = 0.30

    def __init__(self):
        super().__init__()
        self.proposals = []

    def get_action(self, info, horizon=1, prefix_actions=None):
        self.proposals.append((horizon, prefix_actions))
        offset = 0 if prefix_actions is None else prefix_actions.shape[1]
        return info["goal"][:, offset:offset + horizon].atanh()


class TestActionablePlanning(unittest.TestCase):
    def test_icem_reuses_fresh_door_cost_prior(self):
        config = dict(version=3, image_size=IMAGE_SIZE, task_dim=1,
                      pixel_mean=PIXEL_MEAN, pixel_std=PIXEL_STD,
                      action_mean=[0.0] * 7, action_std=[1.0] * 7,
                      state_mean=[0.0] * STATE_DIM, state_std=[1.0] * STATE_DIM)
        model = Mock(
            propose_pre_tanh=lambda z, goal: (0.4 * (goal - z)).expand(-1, 7),
            action_encoder=lambda controls: controls,
            predict=lambda z, controls: z + controls[..., :1],
        )
        cost = DoorCost(model, config, "cpu", prior_weight=1.2, idm_weight=0.)
        get_cost = cost.get_cost
        horizon = 5
        info = dict(history=torch.full((1, HISTORY, 1), 0.15),
                    past=torch.zeros(1, HISTORY - 1, 7),
                    targets=torch.linspace(-0.2, 0.9, horizon).reshape(1, horizon, 1))

        def solve(init_action, *, cached):
            scores = []

            def score(expanded, candidates):
                if not cached:
                    expanded = {key: value for key, value in expanded.items() if key != "prior_tanh"}
                scores.append(get_cost(expanded, candidates))
                return scores[-1]

            solver = make_door_planner(cost, horizon, seed=18, iterations=3)
            with (patch.object(cost, "get_cost", side_effect=score),
                  patch.object(cost, "get_action", wraps=cost.get_action) as get_action):
                plan = solver.solve(info, init_action=init_action)["actions"]
            self.assertEqual(len(scores), 4)
            unprefixed_calls = sum(call.kwargs["prefix_actions"] is None
                                   for call in get_action.call_args_list)
            self.assertEqual(unprefixed_calls, 1 if cached else 5)
            self.assertEqual(get_action.call_count, unprefixed_calls + (init_action is not None))
            return plan, scores

        for init_action in (None, torch.full((1, horizon - 1, 7), -0.2)):
            with self.subTest(warm=init_action is not None):
                torch.testing.assert_close(solve(init_action, cached=True),
                                           solve(init_action, cached=False), rtol=0, atol=0)

    def test_actor_returns_fresh_proposal_for_first_observation(self):
        horizon = 5
        cost = ActionableRecordingCost()
        solver = make_door_planner(cost, horizon, seed=18, planner="actor")
        desired = torch.linspace(-0.9, 0.9, 2 * horizon * 7).reshape(2, horizon, 7)
        plan = solver.solve({"goal": desired.tanh()}, init_action=desired[:1, 1:])["actions"]
        self.assertEqual(plan.shape, (1, horizon, 7))
        self.assertEqual(plan.device.type, "cpu")
        torch.testing.assert_close(plan, desired[:1])
        self.assertEqual(cost.proposals, [(horizon, None)])
        self.assertEqual(cost.batches, [])

    def test_actor_requires_actionable_v3_cost(self):
        v2_cost = ActionableRecordingCost()
        v2_cost.v3 = False
        for cost in (RecordingCost(), v2_cost):
            with self.assertRaisesRegex(ValueError, "Actionable v3 cost"):
                make_door_planner(cost, horizon=5, seed=18, planner="actor")

    def test_icem_requires_more_than_five_percent_improvement_over_actor(self):
        class FixedScoreCost(ActionableRecordingCost):
            def get_cost(self, info, candidates):
                self.batches.append(candidates[0].clone())
                return 100 - info["improvement"] * candidates[..., 0, 0]

        horizon = 2
        actor = torch.zeros(1, horizon, 7)
        elite = torch.ones_like(actor)
        warm_prefix = torch.full((1, horizon - 1, 7), 0.5)
        for init_action in (None, warm_prefix):
            for improvement, expected in ((4., actor), (5., actor), (6., elite)):
                with self.subTest(warm=init_action is not None, improvement=improvement):
                    cost = FixedScoreCost()
                    solver = make_door_planner(cost, horizon, seed=18, samples=2, elites=2,
                                               iterations=1)
                    info = {"goal": actor, "improvement": torch.tensor([improvement])}
                    with patch.object(solver, "sample", return_value=torch.cat((actor, elite))):
                        plan = solver.solve(info, init_action=init_action)["actions"]
                    torch.testing.assert_close(plan, expected)
                    self.assertEqual(len(cost.batches), 2)
                    finalists = cost.batches[-1]
                    self.assertEqual(finalists.shape, (3, horizon, 7))
                    torch.testing.assert_close(finalists[0], actor[0])
                    torch.testing.assert_close(finalists[2], elite[0])

    def test_icem_selects_denoised_elite_mean_when_it_scores_best(self):
        cost = ActionableRecordingCost()
        solver = make_door_planner(cost, horizon=1, seed=18, samples=3, elites=2, iterations=1)
        actor = torch.full((1, 1, 7), 2.0)
        samples = torch.cat((actor, torch.ones_like(actor), -torch.ones_like(actor)))
        with (patch.object(cost, "get_action", return_value=actor),
              patch.object(solver, "sample", return_value=samples)):
            plan = solver.solve({"goal": torch.zeros_like(actor)})["actions"]
        torch.testing.assert_close(plan, actor.lerp(torch.zeros_like(actor), 0.9))

    def test_warm_start_with_actor_tail(self):
        for planner in ("icem", "cem"):
            for horizon in (1, 5):
                with self.subTest(planner=planner, horizon=horizon):
                    cost = ActionableRecordingCost()
                    self.assertIsInstance(cost, Actionable)
                    solver = make_door_planner(cost, horizon, seed=18, planner=planner,
                                               samples=8, elites=2, iterations=1)
                    desired = torch.linspace(0.2, 0.9, horizon * 7).reshape(1, horizon, 7)
                    plan = solver.solve({"goal": -desired.tanh()})["actions"]
                    self.assertEqual(plan.shape, (1, horizon, 7))
                    self.assertEqual(cost.proposals, [(horizon, None)])
                    torch.testing.assert_close(cost.batches[0][0], -desired[0])

                    prefix = plan[:, 1:]
                    warm_batch_index = len(cost.batches)
                    plan = solver.solve({"goal": desired.tanh()}, init_action=prefix)["actions"]
                    self.assertEqual(plan.shape, (1, horizon, 7))
                    self.assertEqual(cost.proposals[1][0], 1)
                    torch.testing.assert_close(cost.proposals[1][1], prefix)
                    warm = torch.cat((prefix, desired[:, -1:]), dim=1)
                    torch.testing.assert_close(cost.batches[warm_batch_index][0], warm[0])
                    if planner == "icem":
                        self.assertEqual(cost.proposals[2:], [(horizon, None)])
                        torch.testing.assert_close(cost.batches[warm_batch_index][-1], desired[0])
                        torch.testing.assert_close(plan, desired)
                    else:
                        self.assertEqual(len(cost.proposals), 2)
                        self.assertEqual(solver.var_scale, cost.proposal_std)


class TestTargetWindow(unittest.TestCase):
    def test_advances_across_stationary_hold(self):
        targets = torch.tensor([[0.0], [0.08], [0.09], [0.09], [0.09], [1.0]])
        cursor = 1
        while cursor < 4:
            new_cursor, times, _ = select_target_window(targets[0], targets, cursor, horizon=3)
            self.assertGreater(new_cursor, cursor)
            cursor = new_cursor
        self.assertEqual(cursor, 4)
        torch.testing.assert_close(times, torch.tensor([5, 5, 5]))

        # These spacings keep the initial match at the cursor even with hysteresis.
        targets = torch.tensor([[0.0], [0.50], [0.535], [0.55], [1.50]])
        z_curr_task = torch.tensor([0.50])
        cursor = 1
        for expected_cursor in (2, 3, 3):
            cursor, times, _ = select_target_window(z_curr_task, targets, cursor, horizon=3)
            self.assertEqual(cursor, expected_cursor)
        torch.testing.assert_close(times, torch.tensor([4, 4, 4]))

    def test_stays_at_unreached_transition(self):
        targets = torch.arange(8).float()[:, None]
        cursor, times, distance = select_target_window(torch.tensor([2.1]), targets, cursor=2, horizon=3)
        self.assertEqual(cursor, 2)
        self.assertAlmostEqual(distance, 0.01)
        torch.testing.assert_close(times, torch.tensor([3, 4, 5]))

    def test_recovers_from_slip_with_wider_search_after_stall(self):
        targets = torch.arange(50).float()[:, None]
        nearby, _, _ = select_target_window(targets[27], targets, cursor=30, horizon=3)
        limited, _, _ = select_target_window(targets[3], targets, cursor=30, horizon=3, stalled_steps=17)
        recovered, times, distance = select_target_window(targets[3], targets, cursor=30, horizon=3,
                                                          stalled_steps=18)
        self.assertEqual(nearby, 27)
        self.assertEqual(limited, 10)
        self.assertEqual(recovered, 3)
        self.assertEqual(distance, 0.0)
        torch.testing.assert_close(times, torch.tensor([4, 5, 6]))


class TestAdvanceTargetCursor(unittest.TestCase):
    def setUp(self):
        self.targets = torch.arange(160, dtype=torch.float32)[:, None]
        self.t_close = 100

    def sample(self, grip_width, pad_force):
        proprio = np.zeros(23, dtype=np.float32)
        proprio[21] = grip_width
        return dict(proprio=proprio, fingerpad_normal_force=np.array(pad_force, dtype=np.float32))

    def test_forward_snap_stays_in_alignment_and_rebuilds_times(self):
        for cursor, goal, expected in ((43, 75, 44), (44, 95, 75), (60, 68, 68),
                                       (80, 105, 99), (97, 99, 98), (100, 120, 101)):
            advanced, times, reset = advance_target_cursor(
                self.targets[goal], self.targets, cursor, 3, t_close=100, forward_snap=True)
            self.assertFalse(reset)
            self.assertEqual(advanced, expected)
            torch.testing.assert_close(times, torch.arange(expected + 1, expected + 4))
        small = self.targets * .01
        self.assertEqual(advance_target_cursor(small[65], small, 60, 1, t_close=100, forward_snap=True)[0], 61)

    def test_sustained_expert_close(self):
        actions = np.zeros((15, 7))
        actions[[0, 1, 3, 4, 5, 9, 10, 11], 6] = 1
        episode = dict(action=actions)
        self.assertEqual(_estimate_t_close(episode, 16), 3)
        episode["expert_mask"] = np.arange(15)[:, None] != 4
        self.assertEqual(_estimate_t_close(episode, 16), 9)
        self.assertEqual(_estimate_t_close(episode, 8), int(.58 * 7))
        self.assertEqual(_estimate_t_close({}, 16), int(.58 * 15))

    def test_advances_one_frame_and_clamps_the_target_window(self):
        cursor, times, reset = advance_target_cursor(self.targets[50], self.targets, 10, 3)
        self.assertEqual(cursor, 11)
        torch.testing.assert_close(times, torch.tensor([12, 13, 14]))
        self.assertFalse(reset)

        for cursor in (158, 159):
            advanced, times, reset = advance_target_cursor(self.targets[-1], self.targets, cursor, 3)
            self.assertEqual(advanced, 159)
            torch.testing.assert_close(times, torch.tensor([159, 159, 159]))
            self.assertFalse(reset)

    def test_holds_before_closing_until_aligned_or_timeout(self):
        pre_close = self.t_close - 1
        for hold_steps in (1, 15):
            with self.subTest(hold_steps=hold_steps):
                state = {}
                cursor = pre_close
                for _ in range(hold_steps):
                    cursor, times, reset = advance_target_cursor(
                        self.targets[pre_close], self.targets, cursor, 2, t_close=self.t_close, state=state,
                    )
                    self.assertEqual(cursor, pre_close)
                    torch.testing.assert_close(times, torch.tensor([100, 101]))
                    self.assertFalse(reset)
                self.assertEqual(state["align_wait"], hold_steps)

                observed = self.targets[self.t_close if hold_steps == 1 else pre_close]
                cursor, _, reset = advance_target_cursor(
                    observed, self.targets, cursor, 2, t_close=self.t_close, state=state,
                )
                self.assertEqual(cursor, self.t_close)
                self.assertFalse(reset)

    def test_holds_for_tactile_grasp_until_pad_contact(self):
        grasp = self.t_close + 22
        state = {}
        cursor, times, reset = advance_target_cursor(
            self.targets[grasp], self.targets, grasp, 2, t_close=self.t_close,
            sample=self.sample(0.03, [1.0, 0.0]), state=state,
        )
        self.assertEqual(cursor, grasp)
        torch.testing.assert_close(times, torch.tensor([123, 124]))
        self.assertEqual(state["grasp_wait"], 1)
        self.assertFalse(reset)

        for pad_force in ([0.6, 0.6], [3.0, 0.0]):
            with self.subTest(pad_force=pad_force):
                cursor, times, reset = advance_target_cursor(
                    self.targets[grasp], self.targets, grasp, 2, t_close=self.t_close,
                    sample=self.sample(0.03, pad_force), state=state,
                )
                self.assertEqual(cursor, grasp + 1)
                torch.testing.assert_close(times, torch.tensor([124, 125]))
                self.assertFalse(reset)

    def test_retries_after_six_empty_grasp_steps(self):
        state = {"align_wait": 3, "grasp_wait": 2}
        cursor = self.t_close + 14
        sample = self.sample(0.013, [0.2, 0.2])
        for empty_steps in range(1, 7):
            cursor, times, reset = advance_target_cursor(
                self.targets[cursor], self.targets, cursor, 3, t_close=self.t_close,
                sample=sample, state=state,
            )
            if empty_steps < 6:
                self.assertEqual(cursor, self.t_close + 14 + empty_steps)
                self.assertEqual(state["empty_closed"], empty_steps)
                self.assertFalse(reset)
        self.assertTrue(reset)
        self.assertEqual(cursor, self.t_close - 55)
        torch.testing.assert_close(times, torch.tensor([46, 47, 48]))
        self.assertEqual(state, dict(align_wait=0, grasp_wait=0, empty_closed=0, retries=1))

    def test_jaka_cursor_checks_trailing_width_and_velocity(self):
        p = np.zeros(21)
        for width, speed, expected in ((.03, 0., 33), (.03, .02, 32), (.08, 0., 32)):
            p[-2:] = (width, speed)
            cursor, _, _ = advance_target_cursor(torch.zeros(1), torch.zeros(64, 1), 32, 1,
                                                  t_close=10, sample=dict(proprio=p), use_tactile=False)
            self.assertEqual(cursor, expected)

    def test_compact_proprio_matches_full_grasp_and_retry_behavior(self):
        grasp = self.t_close + 22
        for use_tactile in (False, True):
            for width, speed, pad_force, expected in (
                (0.030, -0.020, [0.0, 0.0], (grasp, False)),
                (0.030, 0.002, [0.6, 0.6], (grasp + 1, False)),
                (0.013, 0.0, [0.0, 0.0], (self.t_close - 55, True)),
            ):
                with self.subTest(use_tactile=use_tactile, width=width, speed=speed):
                    full = self.sample(width, pad_force)
                    full["proprio"][22] = speed
                    compact = dict(full, proprio=full["proprio"][14:].copy())
                    full_state = {"empty_closed": 5}
                    compact_state = full_state.copy()
                    full_cursor, full_times, full_reset = advance_target_cursor(
                        self.targets[grasp], self.targets, grasp, 3, t_close=self.t_close,
                        sample=full, state=full_state, use_tactile=use_tactile,
                    )
                    cursor, times, reset = advance_target_cursor(
                        self.targets[grasp], self.targets, grasp, 3, t_close=self.t_close,
                        sample=compact, state=compact_state, use_tactile=use_tactile,
                    )
                    self.assertEqual((full_cursor, full_reset), expected)
                    self.assertEqual((cursor, reset), expected)
                    torch.testing.assert_close(times, full_times)
                    self.assertEqual(compact_state, full_state)

    def test_tactile_free_grasp_waits_for_settled_width(self):
        grasp = self.t_close + 22
        state = {}
        for width, speed in ((0.060, 0.0), (0.030, -0.018), (0.009, 0.0), (0.030, 0.002)):
            with self.subTest(width=width, speed=speed):
                proprio = np.zeros(9, dtype=np.float32)
                proprio[7:] = (width, speed)
                cursor, _, reset = advance_target_cursor(
                    self.targets[grasp], self.targets, grasp, 2, t_close=self.t_close,
                    sample={"proprio": proprio}, state=state, use_tactile=False,
                )
                self.assertEqual(cursor, grasp if speed != 0.002 else grasp + 1)
                self.assertFalse(reset)
        self.assertEqual(state["grasp_wait"], 3)
        self.assertEqual(state["empty_closed"], 0)

        state = {"grasp_wait": 20}
        cursor, _, reset = advance_target_cursor(self.targets[grasp], self.targets, grasp, 2,
                                                  t_close=self.t_close, state=state, use_tactile=False)
        self.assertEqual(cursor, grasp + 1)
        self.assertFalse(reset)

    def test_tactile_free_retry_requires_six_consecutive_settled_empty_steps(self):
        state = {}
        proprio = np.zeros(23, dtype=np.float32)
        proprio[21] = 0.013
        cursor = self.t_close + 14
        for step in range(9):
            proprio[22] = 0.02 if step == 2 else 0.0
            cursor, times, reset = advance_target_cursor(
                self.targets[cursor], self.targets, cursor, 3, t_close=self.t_close,
                sample={"proprio": proprio}, state=state, use_tactile=False,
            )
            self.assertEqual(reset, step == 8)
            if step < 8:
                self.assertEqual(state["empty_closed"], (step + 1) if step < 2 else step - 2)
        self.assertEqual(cursor, self.t_close - 55)
        torch.testing.assert_close(times, torch.tensor([46, 47, 48]))
        self.assertEqual(state, dict(align_wait=0, grasp_wait=0, empty_closed=0, retries=1))


class TestDoorCost(unittest.TestCase):
    @patch("CEM_Control.torch.amp.autocast")
    @patch("CEM_Control.torch.cuda.is_bf16_supported")
    def test_inference_autocast_requires_bf16_capable_cuda(self, supported, autocast):
        with _inference_autocast("cpu") as context:
            self.assertIsNone(context)
        supported.assert_not_called()
        supported.return_value = False
        with _inference_autocast(torch.device("cuda")) as context:
            self.assertIsNone(context)
        autocast.assert_not_called()
        supported.return_value = True
        self.assertIs(_inference_autocast("cuda"), autocast.return_value)
        autocast.assert_called_once_with("cuda", dtype=torch.bfloat16)

    def test_inference_outputs_are_float32_with_bf16_autocast(self):
        config = dict(version=3, image_size=IMAGE_SIZE, task_dim=1,
                      pixel_mean=PIXEL_MEAN, pixel_std=PIXEL_STD,
                      action_mean=[0.0] * 7, action_std=[1.0] * 7,
                      state_mean=[0.0] * STATE_DIM, state_std=[1.0] * STATE_DIM)

        def project(values, size):
            self.assertTrue(torch.is_inference_mode_enabled())
            result = values @ values.new_ones(values.shape[-1], size)
            self.assertEqual(result.dtype, torch.bfloat16)
            return result

        model = Mock(
            encode=lambda info: {"emb": project(info["pixels"].mean(dim=(-2, -1)), 1)},
            encode_multimodal=lambda crop, crop0, wrist, state, state0: project(state, 1),
            propose_pre_tanh=lambda z, goal: project(z, 7),
            action_encoder=lambda controls: controls,
            predict=lambda z, controls: project(z, 1),
            idm_head=lambda transitions: project(transitions, 7),
        )
        cost = DoorCost(model, config, "cpu")
        pixels = torch.zeros(224, 224, 3, dtype=torch.uint8)
        wrist = torch.zeros(128, 128, 3, dtype=torch.uint8)
        info = dict(history=torch.zeros(1, HISTORY, 1, dtype=torch.bfloat16),
                    past=torch.zeros(1, HISTORY - 1, 7),
                    targets=torch.zeros(1, 1, 1, dtype=torch.bfloat16))
        expanded = {key: value[:, None] for key, value in info.items()}
        candidates = torch.zeros(1, 1, 1, 7)
        with patch("CEM_Control._inference_autocast",
                   side_effect=lambda device: torch.amp.autocast("cpu", dtype=torch.bfloat16)):
            self.assertEqual(cost.encode(pixels[None]).dtype, torch.float32)
            embeddings = cost.encode_observations(pixels, wrist, torch.zeros(23), torch.zeros(2), torch.zeros(6))
            self.assertEqual(embeddings.dtype, torch.float32)
            self.assertEqual(cost.get_action(info).dtype, torch.float32)
            self.assertEqual(cost.get_cost(expanded, candidates).dtype, torch.float32)
            legacy_cost = DoorCost(model, dict(config, version=2), "cpu")
            self.assertEqual(legacy_cost.get_action(info).dtype, torch.float32)
            self.assertEqual(legacy_cost.get_cost(expanded, candidates).dtype, torch.float32)

    def test_force_cost_only_penalizes_positive_world_push_above_deadband(self):
        config = dict(version=3, image_size=IMAGE_SIZE, task_dim=1, pixel_mean=PIXEL_MEAN, pixel_std=PIXEL_STD,
                      action_mean=[0.] * 7, action_std=[1.] * 7, state_mean=[0.], state_std=[1.])
        cost = DoorCost(Mock(), config, "cpu", prior_weight=0., idm_weight=0., anchor_weight=0., force_weight=.2)
        actions = torch.zeros(2, 3, 2, 7)
        actions[:, 0, :, 0] = .5
        actions[:, 1, :, 0] = -.5
        actions[:, 2, :, 1] = .5
        force = torch.tensor([[20., 0., 0.], [18., 0., 0.]])
        info = dict(history=torch.zeros(2, 3, HISTORY, 1), targets=torch.zeros(2, 3, 2, 1),
                    anchor=torch.ones(2, 3, 1), force_push_world=force[:, None].expand(-1, 3, -1))
        with patch.object(cost, "predict_steps", return_value=[torch.zeros(6, 1)] * 2):
            scores = cost.get_cost(info, actions.atanh())
        torch.testing.assert_close(scores, torch.tensor([[.05, 0., 0.], [0., 0., 0.]]))

    def test_v3_anchor_shifts_task_goals_and_normalizes_weighted_error(self):
        config = dict(version=3, image_size=IMAGE_SIZE, task_dim=1,
                      pixel_mean=PIXEL_MEAN, pixel_std=PIXEL_STD,
                      action_mean=[0.0] * 7, action_std=[1.0] * 7,
                      state_mean=[0.0] * STATE_DIM, state_std=[1.0] * STATE_DIM)
        cost = DoorCost(Mock(), config, "cpu", prior_weight=0., idm_weight=0.)
        anchor = torch.tensor([[[1.], [1.]], [[2.], [2.]]])
        offset = torch.tensor([[[1.], [-2.]], [[3.], [-4.]]])
        history = torch.full((2, 2, HISTORY, 2), 10.)
        history[:, :, -1, :1] = anchor + 2 * offset
        targets = (anchor[:, :, None] + torch.tensor([[1.], [3.]])).expand(2, 2, 2, 1)
        candidates = torch.zeros(2, 2, 2, 7)
        errors = torch.tensor([[0., 0.], [1., 2.]])[None, :, :, None]
        prediction_task = targets + offset[:, :, None] + errors
        predictions = torch.cat((prediction_task, torch.full_like(prediction_task, 100.)), dim=-1)
        info = dict(history=history, targets=targets, anchor=anchor)

        with patch.object(cost, "predict_steps", return_value=predictions.flatten(0, 1).unbind(dim=1)):
            scores = cost.get_cost(info, candidates)
        expected = torch.tensor([[0., (1. + 1.25 * 4.) / 2.25]]).expand(2, 2)
        torch.testing.assert_close(scores, expected)

    def test_v3_action_transports_goals_from_initial_history_when_anchor_is_present(self):
        config = dict(version=3, image_size=IMAGE_SIZE, task_dim=1,
                      pixel_mean=PIXEL_MEAN, pixel_std=PIXEL_STD,
                      action_mean=[0.] * 7, action_std=[1.] * 7,
                      state_mean=[0.] * STATE_DIM, state_std=[1.] * STATE_DIM)
        model = Mock(action_encoder=lambda controls: controls,
                     predict=lambda z, controls: z + 2,
                     propose_pre_tanh=lambda z, goal: goal.expand(-1, 7))
        cost = DoorCost(model, config, "cpu")
        history = torch.zeros(2, HISTORY, 2)
        history[:, -1, 0] = torch.tensor([1.2, -0.6])
        targets = torch.tensor([0.1, 0.2, 0.3, 0.4]).reshape(1, 4, 1).expand(2, -1, -1)
        info = dict(history=history, past=torch.zeros(2, HISTORY - 1, 7), targets=targets)
        anchored = dict(info, anchor=torch.tensor([[0.4], [0.2]]))
        offset = torch.tensor([0.4, -0.4]).reshape(2, 1, 1)

        for prefix, indices in ((None, [2, 3]), (torch.zeros(2, 1, 7), [3, 3])):
            with self.subTest(prefix=prefix is not None):
                goals = targets[:, indices]
                actions = cost.get_action(info, horizon=2, prefix_actions=prefix)
                torch.testing.assert_close(actions, goals.expand(-1, -1, 7))
                actions = cost.get_action(anchored, horizon=2, prefix_actions=prefix)
                torch.testing.assert_close(actions, (goals + offset).expand(-1, -1, 7))

    def test_v3_idm_penalizes_actions_that_contradict_predicted_transitions(self):
        config = dict(version=3, image_size=IMAGE_SIZE, task_dim=1,
                      pixel_mean=PIXEL_MEAN, pixel_std=PIXEL_STD,
                      action_mean=[0.0] * 7, action_std=[1.0] * 7,
                      state_mean=[0.0] * STATE_DIM, state_std=[1.0] * STATE_DIM)
        model = Mock(idm_head=lambda latents: latents[:, -1:].expand(-1, 7))
        cost = DoorCost(model, config, "cpu", prior_weight=0.)
        history = torch.arange(4 * HISTORY, dtype=torch.float32).reshape(2, 2, HISTORY, 1)
        consistent = torch.tensor([[0.5, -0.25], [0.25, -0.75]])[:, :, None].expand(-1, -1, 7)
        candidates = torch.stack((consistent, -consistent), dim=1)
        deltas = consistent[:, None, :, :1].expand(-1, 2, -1, -1)
        targets = history[:, :, -1:] + deltas.cumsum(dim=2)
        info = {"history": history, "targets": targets}
        predictions = targets.flatten(0, 1).unbind(dim=1)

        with patch.object(cost, "predict_steps", return_value=predictions):
            scores = cost.get_cost(info, candidates)
        self.assertTrue(scores.isfinite().all())
        self.assertTrue((scores[:, 1] > scores[:, 0]).all())
        actions = consistent.tanh()
        smoothness = 0.02 * actions.diff(dim=1).square().mean(dim=(-1, -2))
        torch.testing.assert_close(scores[:, 0], smoothness)
        expected_penalty = 0.5 * (2 * actions).square().mean(dim=(-1, -2))
        torch.testing.assert_close(scores[:, 1], smoothness + expected_penalty)

    @torch.inference_mode()
    def test_v3_encoding_proposals_and_cost(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(2)
        config = dict(version=3, image_size=IMAGE_SIZE, task_dim=TASK_DIM,
                      pixel_mean=PIXEL_MEAN, pixel_std=PIXEL_STD,
                      action_mean=[0.0] * 7, action_std=[1.0] * 7,
                      state_mean=[0.0] * STATE_DIM, state_std=[1.0] * STATE_DIM)
        model = build_model(config).eval()
        self.assertIsInstance(model, DoorJEPA)
        cost = DoorCost(model, config, "cpu")
        self.assertIsInstance(cost, Actionable)

        frames = 17
        generator = torch.Generator().manual_seed(18)
        pixels = torch.randint(256, (frames, 224, 224, 3), dtype=torch.uint8, generator=generator).numpy()
        wrist = torch.randint(256, (frames, 128, 128, 3), dtype=torch.uint8, generator=generator)
        proprio = torch.randn(frames, 23, generator=generator)
        pad_force = torch.rand(frames, 2, generator=generator)
        wrench = torch.randn(frames, 6, generator=generator)

        def sample(frame):
            return dict(pixels=pixels[frame], pixels_wrist=wrist[frame], proprio=proprio[frame],
                        fingerpad_normal_force=pad_force[frame], wrist_wrench=wrench[frame])

        embeddings = cost.encode_observations(pixels, wrist, proprio, pad_force, wrench)
        self.assertEqual(embeddings.shape, (frames, TOTAL_DIM))
        self.assertTrue(embeddings.isfinite().all())
        context = cost.make_init_context(sample(0))
        self.assertEqual(context["crop0"].shape, (1, 3, IMAGE_SIZE, IMAGE_SIZE))
        self.assertEqual(context["norm_state0"].shape, (1, STATE_DIM))
        torch.testing.assert_close(cost.encode_step(sample(0), context), embeddings[:1], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(cost.encode_step(sample(16), context), embeddings[16:])

        info = dict(history=torch.stack((embeddings[:HISTORY], embeddings[1:HISTORY + 1])),
                    past=torch.zeros(2, HISTORY - 1, 7),
                    targets=torch.stack((embeddings[3:8, :TASK_DIM], embeddings[4:9, :TASK_DIM])))
        actions = cost.get_action(info, horizon=5)
        tail = cost.get_action(info, horizon=1, prefix_actions=actions[:, :4])
        self.assertEqual(actions.shape, (2, 5, 7))
        self.assertEqual(tail.shape, (2, 1, 7))
        self.assertTrue(actions.isfinite().all())
        torch.testing.assert_close(tail, actions[:, -1:], atol=1e-6, rtol=1e-5)

        expanded = {key: value[:, None].expand(-1, 3, *value.shape[1:]) for key, value in info.items()}
        for proposal in (actions, tail):
            candidates = torch.stack((proposal, -proposal, torch.zeros_like(proposal)), dim=1)
            scores = cost.get_cost(expanded, candidates)
            self.assertEqual(scores.shape, (2, 3))
            self.assertTrue(scores.isfinite().all())


if __name__ == "__main__":
    unittest.main()
