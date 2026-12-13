"""Paired 65-step approaches on unseen single-door placements."""
import argparse
import json

import h5py
import numpy as np
import torch
from door_planner import make_door_planner

from branch_pilot import DATA, H, NEW_SEEDS, OUT, ROOT, PoseHead, make_scene, model_cost
from door_task.scripted_policy import ScriptedDoorPolicy
from evaluate_approach_ranking import frame, pose_error


class StageCost:
    def __init__(self, dynamics, mode):
        self.dynamics = dynamics
        self.mode = mode
        if mode in ("old", "demo_control", "observed", "mixed"):
            path = OUT / "pose_head.pt" if mode == "old" else ROOT / f"{mode}.pt"
            weights = torch.load(path, weights_only=True, map_location="cpu")
            self.head = PoseHead(weights["dim"]).eval()
            self.head.load_state_dict(weights["model"])

    def get_cost(self, info, candidates):
        if self.mode == "image":
            return self.dynamics.get_cost(info, candidates)
        for z in self.dynamics.predict_steps(info, candidates):
            terminal = z
        errors = self.head(terminal).clamp_min(0)
        return (errors[:,0] + 90*torch.deg2rad(errors[:,1])).reshape(candidates.shape[:2])


@torch.inference_mode()
def rollout(start, seed, dynamics, targets):
    cost = StageCost(dynamics, start)
    solver = make_door_planner(cost, H, seed)
    env = make_scene(seed)
    trace = []
    try:
        obs = env.reset()
        expert = ScriptedDoorPolicy(env,obs)
        past = torch.zeros(2,7)
        z = dynamics.encode(frame(env)[None]).repeat(3,1)
        warm = None
        for t in range(65):
            expert_action = expert.action(obs)
            if start == "expert":
                a = torch.tensor(expert_action,dtype=torch.float32)
            else:
                indices = torch.arange(t+1,t+H+1).clamp_max(len(targets)-1)
                info = dict(history=z[None],past=past[None],targets=targets[indices][None])
                plan = solver.solve(info,init_action=warm)["actions"]
                a, warm = plan[0,0].tanh(), plan[:,1:]
            obs, _, done, info = env.step(a.numpy())
            state = info["task_state"]
            p, angle = pose_error(env,expert,obs)
            trace.append(dict(t=t+1, action=a.tolist(), pregrasp_mm=float(p),
                              pregrasp_deg=float(np.rad2deg(angle)), door_deg=float(np.rad2deg(state["door_angle"])),
                              bilateral=bool(state["left_finger_contacts"] and state["right_finger_contacts"]),
                              pressed=bool(state["handle_turned"]), success=bool(info["success"])))
            if done or info["success"]:
                break
            if start != "expert" and t < 64:
                z = torch.cat((z[1:], dynamics.encode(frame(env)[None])))
                past = torch.cat((past[1:], a[None]))
    finally:
        env.close()
    return dict(planner=None if start == "expert" else "icem",seed=seed,start=start,trace=trace,
                pregrasp_mm=trace[-1]["pregrasp_mm"], pregrasp_deg=trace[-1]["pregrasp_deg"],
                reached=trace[-1]["pregrasp_mm"] <= 20 and trace[-1]["pregrasp_deg"] <= 15)


def run(start, seeds):
    ROOT.mkdir(exist_ok=True)
    dynamics = model_cost()
    with torch.inference_mode(), h5py.File(DATA/"episodes/ep_000000.h5") as f:
        frames = f["obs/pixels"]
        targets = torch.cat([dynamics.encode(frames[i:i+16]) for i in range(0,len(frames),16)])
    for seed in seeds:
        path = ROOT / ("" if start == "expert" else "icem") / f"approach_{seed}_{start}.json"
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            result = rollout(start,seed,dynamics,targets)
            temp = path.with_suffix(".partial")
            temp.write_text(json.dumps(result, allow_nan=False))
            temp.replace(path)
            print("Completed", seed,start,result["reached"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start",choices=["expert","old","image","demo_control","observed","mixed"])
    parser.add_argument("--seeds",type=int,nargs="+",default=NEW_SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.start,args.seeds)
