"""Five-step counterfactual action ranking on the held-out single-door episodes.

Run from the project directory with MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python evaluate_approach_ranking.py
"""
import copy
import json
from itertools import combinations

import h5py
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr
from door_planner import make_door_planner

from CEM_Control import DoorCost
from door_task import make_env
from door_task.scripted_policy import ScriptedDoorPolicy
from door_v1 import DATA
from door_v1_train import build_model

H = 5
STARTS = (0, 10, 35)
EPISODES = range(2, 963, 120)
CHECKPOINT = DATA / "full/4168a8d2f7a29402-s1000/best.pt"
REPORT = DATA.parent / "icem/approach_ranking.json"


def load_ranking_report():
    path = REPORT if REPORT.exists() else DATA.parent / "cem/approach_ranking.json"
    return json.loads(path.read_text())


def frame(env):
    return np.ascontiguousarray(env.sim.render(256, 256, camera_name="agentview")[::-1])


def approach_errors(policy, door_angles, positions, quaternions):
    """Pregrasp position error (mm) and orientation error (rad), scalar or batched."""
    angles = np.asarray(door_angles)
    swing = Rotation.from_rotvec(angles[..., None] * policy.hinge_axis)
    position = policy.pivot + policy.radius - 0.09 * policy.grasp_rotation[:, 2]
    goal = policy.hinge + swing.apply(position - policy.hinge)
    orientation = swing * Rotation.from_matrix(policy.grasp_rotation)
    wrist = Rotation.from_quat(quaternions)
    return np.linalg.norm(positions - goal, axis=-1) * 1000, (orientation * wrist.inv()).magnitude()


def pose_error(env, policy, obs):
    return approach_errors(policy, env.get_task_state()["door_angle"],
                           obs["robot0_eef_pos"], obs["robot0_eef_quat_site"])


def unsquash(action):
    # Finite preimages which saturate to exactly +/-1 in float32.
    x = torch.as_tensor(action)
    return torch.where(x.abs() == 1, 10*x, x.clamp(-.99999994, .99999994).atanh())


def make_candidates(cost, info, demo, seed, planner="icem"):
    solver = make_door_planner(cost, H, seed, planner=planner)
    result = {planner: solver.solve(info)["actions"][0], "expert": unsquash(demo)}
    for label, factor in (("reverse_xyz", -1), ("hold_xyz", 0)):
        action = demo.clone()
        action[:, :3] *= factor
        result[label] = unsquash(action)
    result["zero"] = torch.zeros_like(demo)
    rng = torch.Generator().manual_seed(seed+100000)
    for i in range(8):
        result[f"random_{i}"] = torch.randn(H, 7, generator=rng)
    return result


def window(env, reset_rng, f, reference, t, cost, seed, features=None, planner="icem"):
    actions = torch.from_numpy(f["action"][:t+H])
    stored = f["obs/pixels"][max(0,t-2):t+H+1]
    env.rng.bit_generator.state = reset_rng
    obs = env.reset()
    np.testing.assert_allclose(obs["handle_pos"], f.attrs["initial_handle_xyz_m"], atol=1e-8)
    recorded_xyz = f["obs/proprio"][:t+H+1, 14:17]
    live_frames = []
    for step in range(t+H+1):
        np.testing.assert_allclose(obs["robot0_eef_pos"], recorded_xyz[step], atol=1e-5)
        if step >= max(0, t-2):
            live_frames.append(frame(env))
        if step < t+H:
            obs = env.step(actions[step].numpy())[0]
    live_frames = np.stack(live_frames)
    archive_mae = float(np.abs(live_frames.astype(float)-stored).mean())
    encoded = cost.encode(live_frames)
    history = encoded[:min(t+1,3)]
    history = torch.cat([history[:1].expand(3-len(history), -1), history])
    past = torch.cat([torch.zeros(max(2-t,0),7), actions[max(0,t-2):t]])
    targets = {"default":reference[t+1:t+H+1], "matched":encoded[-H:]}
    info = dict(history=history[None], past=past[None], targets=targets["default"][None])
    candidates = make_candidates(cost, info, actions[t:], seed+t, planner)
    raw = torch.stack(list(candidates.values()))[None]
    expanded = {key:v[:,None].expand(-1,len(candidates),-1,-1) for key,v in info.items()}
    predicted = {}
    for key,target in targets.items():
        expanded["targets"] = target[None,None].expand(1,len(candidates),-1,-1)
        predicted[key] = cost.get_cost(expanded,raw)[0].tolist()
    if features is not None:
        features["predicted"] = list(cost.predict_steps(expanded, raw))[-1].numpy()
        features["observed"] = []
    results = []
    max_image_mae = 0.
    branch_state = None
    for i,(name,plan) in enumerate(candidates.items()):
        env.rng.bit_generator.state = reset_rng
        obs = env.reset()
        policy = ScriptedDoorPolicy(env,obs)
        for action in actions[:t]:
            obs = env.step(action.numpy())[0]
        state = np.r_[env.sim.data.qpos, env.sim.data.qvel, env.sim.data.ctrl]
        if branch_state is None:
            branch_state = state.copy()
        np.testing.assert_allclose(state, branch_state, atol=1e-10, rtol=0)
        start_mae = np.abs(frame(env).astype(float)-live_frames[-H-1]).mean()
        max_image_mae = max(max_image_mae, float(start_mae))
        pos0, ang0 = pose_error(env,policy,obs)
        frames, pos, ang = [], [], []
        for action in plan.tanh().numpy():
            obs = env.step(action)[0]
            frames.append(frame(env))
            p, a = pose_error(env,policy,obs)
            pos.append(p)
            ang.append(a)
        if name == "expert":
            replay_mae = np.abs(np.stack(frames).astype(float)-live_frames[-H:]).mean()
            max_image_mae = max(max_image_mae, float(replay_mae))
        z = cost.encode(np.stack(frames))
        if features is not None:
            features["observed"].append(z[-1].numpy())
        row = dict(candidate=name, pos_mm=pos[-1], angle_deg=float(np.rad2deg(ang[-1])),
                   pose=pos[-1]+90*ang[-1], mean_pose=float(np.mean(pos)+90*np.mean(ang)),
                   pos_path_mm=pos, angle_path_deg=np.rad2deg(ang).tolist())
        for key,target in targets.items():
            row["pred_"+key] = predicted[key][i]
            row["real_"+key] = (z-target).square().mean(-1).sum().item()
        results.append(row)
    if max_image_mae > .2:
        raise ValueError(f"Replay discrepancy {max_image_mae:.3f} RGB levels (0..255)")
    return dict(seed=seed,step=t,start_pos_mm=pos0,start_angle_deg=float(np.rad2deg(ang0)),
                max_replay_rgb_mae=max_image_mae,archive_rgb_mae=archive_mae,candidates=results)


def summarize(windows, reference):
    keys = ["pred_"+reference, "real_"+reference, "pose"]
    result = {}
    for ka,kb in combinations(keys,2):
        entries = []
        for w in windows:
            a,b = (np.array([r[k] for r in w["candidates"]]) for k in (ka,kb))
            idx = a.argmin()
            entries.append([spearmanr(a,b).statistic, float(idx==b.argmin()),
                            1+np.sum(b<b[idx]), b[idx]-b.min()])
        means = np.mean(entries,0).tolist()
        result[ka+" vs "+kb] = dict(zip(("mean_spearman","winner_agreement","mean_rank_in_second","mean_regret_in_second"),means))
    return result


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    saved = torch.load(CHECKPOINT, weights_only=True,map_location="cpu")
    model = build_model().eval()
    model.load_state_dict(saved["model"])
    cost = DoorCost(model, saved["config"], "cpu")
    with h5py.File(DATA/"episodes/ep_000000.h5") as f:
        reference = cost.encode(f["obs/pixels"][:max(STARTS)+H+1])
    windows = []
    for ep in EPISODES:
        with h5py.File(DATA/f"episodes/ep_{ep:06d}.h5") as f:
            assert f.attrs["split"] == "test"
            seed = int(f.attrs["seed"])
            env = make_env(scene="door01",seed=seed,randomize_placement=True,
                           training_sensors=True,camera_obs=False)
            # Render only scored frames, using the environment's standard offscreen renderer.
            env.has_offscreen_renderer = True
            try:
                reset_rng = copy.deepcopy(env.rng.bit_generator.state)
                for t in STARTS:
                    assert all(s == b"approach" for s in f["stage"][t:t+H])
                    windows.append(window(env,reset_rng,f,reference,t,cost,seed))
            finally:
                env.close()
        print(f"Finished {seed} ({len(windows)} windows)",flush=True)
    report = dict(planner="icem",checkpoint=str(CHECKPOINT.relative_to(DATA.parent.parent)),epoch=saved["epoch"],
                  reference="ep_000000",horizon=H,scene="door01",pose_units="terminal mm + 90 mm/rad * angle_rad",
                  summary={k:summarize(windows,k) for k in ("default","matched")}, windows=windows)
    REPORT.parent.mkdir(parents=True,exist_ok=True)
    tmp = REPORT.with_suffix(".json.partial")
    tmp.write_text(json.dumps(report,allow_nan=False,indent=2)+"\n")
    tmp.replace(REPORT)
    print(json.dumps(report["summary"],indent=2))


if __name__ == "__main__":
    main()
