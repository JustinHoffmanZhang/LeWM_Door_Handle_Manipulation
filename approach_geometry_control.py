"""Approach-only controls: image-retrieved vs fixed pregrasp setpoint with proprioceptive feedback."""
import argparse
import json
import h5py
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from branch_pilot import DATA, NEW_SEEDS, ROOT, make_scene, model_cost
from door_task.scripted_policy import ScriptedDoorPolicy
from evaluate_approach_ranking import frame, pose_error
from prepare_approach_pose import CACHE


def goal_bank():
    features, points, quaternions, seeds = [], [], [], []
    with h5py.File(CACHE) as cache:
        for key,g in cache.items():
            if g.attrs["split"] != "train":
                continue
            with h5py.File(DATA/"episodes"/key) as src:
                stages = src["stage"][:]
                t = np.flatnonzero(stages == b"approach")[-1]+1
                pose = src["obs/proprio"][t,14:21]
            points.append(pose[:3])
            quaternions.append(pose[3:])
            features.append(g["features"][0])
            seeds.append(int(g.attrs["seed"]))
    return np.stack(features), np.stack(points), Rotation.from_quat(quaternions), seeds


@torch.inference_mode()
def main(evaluation_seeds):
    torch.set_num_threads(2)
    ROOT.mkdir(exist_ok=True)
    model = model_cost()
    bank, points, rotations, seeds = goal_bank()
    for seed in evaluation_seeds:
        for mode in ("fixed_goal","visual_goal"):
            env = make_scene(seed)
            try:
                obs = env.reset()
                evaluator = ScriptedDoorPolicy(env,obs)
                source = None
                if mode == "visual_goal":
                    query = model.encode(frame(env)[None])[0].numpy()
                    idx = ((bank-query)**2).mean(axis=1).argmin()
                    target, rotation, source = points[idx], rotations[idx], seeds[idx]
                else:
                    target, rotation = points.mean(axis=0), rotations.mean()
                integral = np.zeros(3)
                trace = []
                for t in range(65):
                    err = target-obs["robot0_eef_pos"]
                    integral = np.clip(integral+.08*err,-.045,.045)
                    wrist = Rotation.from_quat(obs["robot0_eef_quat_site"])
                    a = np.clip(np.r_[(1.4*err+integral)/.05, (rotation*wrist.inv()).as_rotvec()*4, -1],-1,1)
                    obs = env.step(a)[0]
                    p, ang = pose_error(env,evaluator,obs)
                    trace.append(dict(t=t+1, pregrasp_mm=float(p),pregrasp_deg=float(np.rad2deg(ang))))
            finally:
                env.close()
            p, ang = trace[-1]["pregrasp_mm"],trace[-1]["pregrasp_deg"]
            result = dict(seed=seed,start=mode,source_seed=source,trace=trace,pregrasp_mm=p,
                          pregrasp_deg=ang,reached=p<=20 and ang<=15)
            (ROOT/f"approach_{seed}_{mode}.json").write_text(json.dumps(result))
            print(seed,mode,p,ang,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=NEW_SEEDS)
    main(parser.parse_args().seeds)
