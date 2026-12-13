"""Regression tests for door planning, latent progress, and model integration."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import h5py
import numpy as np
import torch
from stable_worldmodel.protocols import Actionable

from CEM_Control import DoorCost, _inference_autocast, advance_target_cursor, select_target_window
from door_lewm import (HISTORY, IMAGE_SIZE, MODALITIES, PIXEL_MEAN, PIXEL_STD, STATE_DIM, TASK_DIM,
                       TOTAL_DIM, DoorJEPA, augment_rgb_triplet, build_robot_state, quat_xyzw_to_rot6d)
from door_planner import make_door_planner
from door_v1_train import WINDOW, MixedWindows, Windows, build_model, load_real_rows, train_stats


class TestSensorModalities(unittest.TestCase):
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
        for original, result in zip(rgb, augmented):
            self.assertEqual(result.shape, original.shape)
            self.assertTrue(result.isfinite().all())
            pixels = result * result.new_tensor(PIXEL_STD)[:, None, None] + result.new_tensor(PIXEL_MEAN)[:, None, None]
            self.assertTrue(((pixels >= -1e-7) & (pixels <= 1 + 1e-7)).all())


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

    def test_image_lag_clamps_at_episode_start_and_leaves_other_inputs_aligned(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_episode(root, 0, 40)
            rows = load_real_rows(root)[:1]
            for preload in (False, True):
                windows = Windows(root, rows, preload=preload, modality="eef_only", sim2real_lag=True)
                for draw, lag in ((0.1, 2), (0.4, 1), (0.9, 0)):
                    with self.subTest(preload=preload, lag=lag), patch("door_v1_train.torch.rand", return_value=torch.tensor(draw)):
                        window = windows[1]
                    actual_frames = np.arange(1, WINDOW + 1)
                    image_frames = np.maximum(0, actual_frames - lag)
                    np.testing.assert_array_equal(window["crop_seq"][:, 0, 0, 0], 40 + image_frames)
                    np.testing.assert_array_equal(window["wrist_seq"][:, 0, 0, 0], 41 + image_frames)
                    np.testing.assert_array_equal(window["state_seq"][:, 0], actual_frames)
                    np.testing.assert_array_equal(window["action"][:, 0], actual_frames[:-1])
                    self.assertEqual(window["crop0"][0, 0, 0], 40)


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
