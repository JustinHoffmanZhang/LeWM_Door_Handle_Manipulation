"""Replay the door01 approach and compare candidate actions against simulator truth."""
import copy
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from door_planner import make_door_planner

from CEM_Control import DoorCost
from door_task import make_env
from door_task.scripted_policy import ScriptedDoorPolicy
from door_v1_train import build_model
from evaluate_approach_ranking import H, frame, pose_error, unsquash

ROOT = Path(__file__).resolve().parent / "outputs"
DATA = ROOT / "door_handles_v2"
CHECKPOINT = DATA / "full/5999d98061bdeb36-s1000/best.pt"
SEED = 3000
WINDOWS = (0, 12, 35, 60)
N = 65


class RecordingCost(DoorCost):
    def get_cost(self, info, candidates):
        scores = super().get_cost(info, candidates)
        if self.record:
            # Best predicted sample and two fixed non-mean samples per iteration.
            for idx in (int(scores[0].argmin()), 1, 2):
                self.samples.append(candidates[0, idx].clone())
        return scores


@torch.inference_mode()
def run(window_observer=None, planner="icem"):
    torch.set_num_threads(2)
    saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model = build_model().eval()
    model.load_state_dict(saved["model"])
    cost = RecordingCost(model, saved["config"], "cpu")
    with h5py.File(DATA / "episodes/ep_000000.h5") as f:
        fixed = torch.cat([cost.encode(f["obs/pixels"][i:i+8]) for i in range(0, N+H, 8)])
    env = make_env(scene="door01", seed=SEED, randomize_placement=True,
                   training_sensors=True, camera_obs=False, horizon=320)
    env.has_offscreen_renderer = True
    rng = copy.deepcopy(env.rng.bit_generator.state)

    def replay(prefix):
        env.rng.bit_generator.state = copy.deepcopy(rng)
        obs = env.reset()
        policy = ScriptedDoorPolicy(env, obs)
        for action in prefix:
            obs = env.step(action)[0]
        return obs, policy

    def measure(obs, policy):
        dist, angle = pose_error(env, policy, obs)
        return dict(mm=float(dist), deg=float(np.rad2deg(angle)), pose=float(dist+90*angle))

    try:
        obs, policy = replay([])
        matched_frames = [frame(env)]
        for _ in range(N+H):
            obs = env.step(policy.action(obs))[0]
            matched_frames.append(frame(env))
        matched = torch.cat([cost.encode(np.stack(matched_frames[i:i+8]))
                             for i in range(0,len(matched_frames),8)])
        goals = dict(fixed=fixed, matched=matched)
        windows = []
        paths = {}
        for mode, reference in goals.items():
            solver = make_door_planner(cost, H, SEED, planner=planner)
            obs, policy = replay([])
            history = cost.encode(frame(env)[None]).repeat(3,1)
            past = torch.zeros(2,7)
            prefix = []
            warm = None
            paths[mode] = [measure(obs, policy)]
            for t in range(N):
                info = dict(history=history[None],past=past[None],targets=reference[None,t+1:t+1+H])
                cost.record = mode == "fixed" and t in WINDOWS
                cost.samples = []
                plan = solver.solve(info,init_action=warm)["actions"]
                if cost.record:
                    initial = np.r_[env.sim.data.qpos,env.sim.data.qvel,env.sim.data.ctrl]
                    obs, expert = replay(prefix)
                    actions = []
                    recovery_frames = []
                    for _ in range(H):
                        act = expert.action(obs)
                        actions.append(act)
                        obs = env.step(act)[0]
                        recovery_frames.append(frame(env))
                    branch_targets = {k:v[t+1:t+H+1] for k,v in goals.items()}
                    branch_targets["recovery"] = cost.encode(np.stack(recovery_frames))
                    demo = torch.tensor(np.stack(actions),dtype=torch.float32)
                    reverse = demo.clone()
                    reverse[:,:3] *= -1
                    plans = dict(expert=unsquash(demo),reverse=unsquash(reverse),
                                 zero=torch.zeros_like(demo))
                    plans[planner] = plan[0]
                    plans.update({f"sample_{i}":p for i,p in enumerate(cost.samples)})
                    raw = torch.stack(list(plans.values()))[None]
                    expanded = {k:v[:,None].expand(-1,len(plans),-1,-1) for k,v in info.items()}
                    predicted = torch.stack(list(cost.predict_steps(expanded,raw)),1)
                    rows = {}
                    observed_ends = []
                    for i,(name,p) in enumerate(plans.items()):
                        obs, policy = replay(prefix)
                        np.testing.assert_allclose(np.r_[env.sim.data.qpos,env.sim.data.qvel,env.sim.data.ctrl],
                                                   initial,rtol=0,atol=1e-9)
                        frames = []
                        for act in p.tanh().numpy():
                            obs = env.step(act)[0]
                            frames.append(frame(env))
                        z = cost.encode(np.stack(frames))
                        if window_observer is not None:
                            observed_ends.append(z[-1])
                        row = measure(obs,policy)
                        for label,target in branch_targets.items():
                            for kind,emb in (("real",z),("pred",predicted[i])):
                                row[kind+"_"+label] = float((emb-target).square().mean(-1).sum())
                        rows[name] = row
                    if window_observer is not None:
                        window_observer(t, plans, predicted[:, -1], torch.stack(observed_ends), goals)
                    windows.append(dict(step=t,rows=rows))
                    print("finished branches at",t,flush=True)
                    obs,policy = replay(prefix)
                action = plan[0,0].tanh()
                prefix.append(action.numpy())
                obs = env.step(prefix[-1])[0]
                paths[mode].append(measure(obs,policy))
                history = torch.cat([history[1:],cost.encode(frame(env)[None])])
                past = torch.cat([past[1:],action[None]])
                warm = plan[:,1:]
        report = dict(planner=planner,seed=SEED,checkpoint=str(CHECKPOINT),epoch=saved["epoch"],windows=windows,paths=paths)
        if window_observer is not None:
            return report
        dest = ROOT/planner/"door01_approach_diagnosis.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(report,indent=2,allow_nan=False))
    finally:
        env.close()


if __name__ == "__main__":
    run()
