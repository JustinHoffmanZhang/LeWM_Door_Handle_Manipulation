"""Paired pregrasp first-passage experiment. Linux fork isolates each MuJoCo branch."""
import argparse
import json
import os
import traceback

import h5py
import numpy as np
import torch
from door_planner import make_door_planner

from diagnose_handle_approach import CHECKPOINT, DATA, ROOT, N, H
from CEM_Control import DoorCost
from door_task import make_env
from door_task.scripted_policy import ScriptedDoorPolicy
from door_v1_train import build_model
from evaluate_approach_ranking import frame, pose_error


def measurement(env, policy, obs):
    mm, angle = pose_error(env, policy, obs)
    return dict(mm=float(mm), deg=float(np.rad2deg(angle)), score=float(mm + 90*angle))


class Oracle:
    def __init__(self, env, policy, workers):
        self.env, self.policy, self.workers = env, policy, workers

    def simulate(self, plan):
        for action in plan:
            obs = self.env.step(action)[0]
        return measurement(self.env, self.policy, obs)["score"]

    def get_cost(self, info, candidates):
        plans = candidates[0].tanh().numpy()
        scores = []
        for start in range(0, len(plans), self.workers):
            children = []
            for plan in plans[start:start+self.workers]:
                read, write = os.pipe()
                pid = os.fork()
                if pid == 0:
                    try:
                        os.close(read)
                        os.write(write, np.float64(self.simulate(plan)).tobytes())
                    except BaseException:
                        traceback.print_exc()
                        os._exit(1)
                    os._exit(0)
                os.close(write)
                children.append((pid, read))
            for pid, read in children:
                data = os.read(read, 8)
                os.close(read)
                _, status = os.waitpid(pid, 0)
                if status or len(data) != 8:
                    raise RuntimeError("MuJoCo candidate simulation failed")
                scores.append(float(np.frombuffer(data)[0]))
        return torch.tensor([scores], dtype=candidates.dtype)


class PredictedPoseCost(DoorCost):
    def __init__(self, model, config, device, head):
        super().__init__(model, config, device)
        self.head = head

    def get_cost(self, info, candidates):
        for terminal in self.predict_steps(info, candidates):
            pass
        scores = self.score_terminal(terminal)
        return scores.reshape(candidates.shape[:2])

    def score_terminal(self, terminal):
        errors = self.head(terminal).clamp_min(0)
        return errors[:, 0] + 90 * torch.deg2rad(errors[:, 1])


class PreferenceCost(PredictedPoseCost):
    def score_terminal(self, terminal):
        return self.head(terminal)


@torch.inference_mode()
def rollout(seed, mode, workers, head=None, action_recorder=None):
    env = make_env(scene="door01", seed=seed, training_sensors=True, camera_obs=False,
                   randomize_placement=True, horizon=320)
    env.has_offscreen_renderer = mode != "oracle"
    try:
        obs = env.reset()
        policy = ScriptedDoorPolicy(env, obs)
        if mode == "oracle":
            cost = Oracle(env, policy, workers)
        else:
            weights = torch.load(CHECKPOINT, weights_only=True, map_location="cpu")
            model = build_model().eval()
            model.load_state_dict(weights["model"])
            if mode == "preference":
                cost = PreferenceCost(model, weights["config"], "cpu", head)
            elif mode == "pose":
                cost = PredictedPoseCost(model, weights["config"], "cpu", head)
            else:
                cost = DoorCost(model, weights["config"], "cpu")
                with h5py.File(DATA/"episodes/ep_000000.h5") as f:
                    goals = torch.cat([cost.encode(f["obs/pixels"][i:i+8]) for i in range(0,N+H,8)])
            history = cost.encode(frame(env)[None]).repeat(3,1)
            past = torch.zeros(2,7)
        solver = make_door_planner(cost, H, seed)
        trace = [measurement(env,policy,obs)]
        warm = None
        for t in range(N):
            info = dict(step=torch.tensor([t]))
            if mode != "oracle":
                info = dict(history=history[None], past=past[None])
                if mode == "visual":
                    info["targets"] = goals[None,t+1:t+1+H]
            plan = solver.solve(info,init_action=warm)["actions"]
            warm = plan[:,1:]
            a = plan[0,0].tanh()
            if action_recorder is not None:
                action_recorder.append(a.numpy().copy())
            obs = env.step(a.numpy())[0]
            trace.append(measurement(env, policy, obs))
            reached = trace[-1]["mm"] <= 20 and trace[-1]["deg"] <= 15
            if reached:
                break
            if mode != "oracle":
                history = torch.cat([history[1:],cost.encode(frame(env)[None])])
                past = torch.cat([past[1:],a[None]])
        return dict(planner="icem",seed=seed,mode=mode,reached=reached,steps=t+1,trace=trace)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["oracle","visual"])
    parser.add_argument("--seeds",type=int,nargs="+",default=[3000,7200,7201])
    parser.add_argument("--workers",type=int,default=8)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for seed in args.seeds:
        result = rollout(seed,args.mode,args.workers)
        dest = ROOT/"icem"/f"pregrasp_{args.mode}_{seed}.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(result,indent=2,allow_nan=False))
        print(dest,result["steps"],result["trace"][-1],flush=True)
