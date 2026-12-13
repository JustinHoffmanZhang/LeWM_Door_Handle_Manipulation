"""Single-door feasibility pilot. See --help and outputs/door_v1/branch_pilot."""
import argparse
import copy
import os
import csv
import json

import h5py
import numpy as np
import torch

from approach_candidates import OUT
from CEM_Control import DoorCost
from door_task import make_env
from door_task.scripted_policy import ScriptedDoorPolicy
from door_v1_train import build_model
from evaluate_approach_ranking import DATA, CHECKPOINT, H, frame, pose_error, unsquash
from train_approach_pose import PoseHead, evaluate_ranking, train
from prepare_approach_pose import CACHE

ROOT = DATA / "branch_pilot"
KINDS = ("expert", "hold", "reverse", "side", "perturb", "random", "persistent", "rotate")
NEW_SEEDS = (7200, 7201, 7202, 7203)


def model_cost():
    saved = torch.load(CHECKPOINT, weights_only=True, map_location="cpu")
    model = build_model().eval()
    model.load_state_dict(saved["model"])
    return DoorCost(model, saved["config"], "cpu")


def make_scene(seed):
    env = make_env(scene="door01", seed=seed, randomize_placement=True,
                   training_sensors=True, camera_obs=False, horizon=320)
    env.has_offscreen_renderer = True
    return env


def action_block(kind, demo, rng):
    a = demo.copy()
    if kind == "hold":
        a[:, :3] = 0
    elif kind == "reverse":
        a[:, :3] *= -1
    elif kind == "side":
        a[:, :3] = rng.uniform(-1, 1, 3)
    elif kind == "perturb":
        a += rng.normal(0, .5, a.shape)
    elif kind == "random":
        a = np.tanh(rng.normal(size=a.shape))
    elif kind == "persistent":
        a[:] = rng.uniform(-1, 1, 7)
    elif kind == "rotate":
        a[:, 3:6] = rng.uniform(-1, 1, 3)
    return np.clip(a, -1, 1).astype("f4")


@torch.inference_mode()
def collect_one(row, cost):
    seed = int(row["seed"])
    path = ROOT / f"parent_{seed}.h5"
    temp = path.with_suffix(f".{os.getpid()}.partial")
    env = make_scene(seed)
    reset_rng = copy.deepcopy(env.rng.bit_generator.state)
    try:
        with h5py.File(DATA / row["path"]) as source, h5py.File(temp, "w") as dest:
            dest.attrs.update(seed=seed, split=row["split"], parent=row["path"])
            recorded = source["action"][:65]
            for t in (0, 8 + seed % 9, 29 + seed % 16):
                anchor = None
                for k, kind in enumerate(KINDS):
                    env.rng.bit_generator.state = reset_rng
                    obs = env.reset()
                    np.testing.assert_allclose(obs["handle_pos"], source.attrs["initial_handle_xyz_m"], atol=1e-8)
                    expert = ScriptedDoorPolicy(env, obs)
                    images = [frame(env)] if t == 0 else []
                    for j, a in enumerate(recorded[:t]):
                        expert.action(obs)
                        obs = env.step(a)[0]
                        if j+1 >= t-2:
                            images.append(frame(env))
                    state = np.r_[env.sim.data.qpos, env.sim.data.qvel, env.sim.data.ctrl]
                    if anchor is None:
                        anchor = state.copy()
                    np.testing.assert_allclose(state, anchor, atol=1e-10, rtol=0)
                    while len(images) < 3:
                        images.insert(0, images[0])
                    rng = np.random.default_rng([seed, t, k])
                    block = action_block(kind, recorded[t:t+H], rng)
                    actions, labels = [], []
                    for j in range(2*H):
                        recovery = expert.action(obs)
                        a = block[j] if j < H else recovery.astype("f4")
                        obs = env.step(a)[0]
                        p, angle = pose_error(env, expert, obs)
                        labels.append([p, np.rad2deg(angle)])
                        images.append(frame(env))
                        actions.append(a)
                    images = np.stack(images)
                    z = cost.encode(images)
                    past = torch.tensor(recorded[t-2:t]) if t else torch.zeros(2,7)
                    a = torch.tensor(np.stack(actions))
                    predicted = []
                    for j in (0,H):
                        info = dict(history=z[j:j+3][None,None], past=past[None,None])
                        predicted.extend(v[0].numpy() for v in cost.predict_steps(info, unsquash(a[j:j+H])[None,None]))
                        past = a[j+H-2:j+H]
                    g = dest.create_group(f"{t}/{kind}")
                    g["pixels"] = images  # 3 observed history frames, then 10 branch observations
                    g["actions"] = a.numpy()
                    g["observed"] = z[3:].numpy()
                    g["predicted"] = np.stack(predicted)
                    g["labels"] = np.asarray(labels, dtype="f4")
        temp.replace(path)
    finally:
        env.close()


def parent_rows():
    rows = list(csv.DictReader((DATA / "manifest.csv").read_text().splitlines()))
    rng = np.random.default_rng(20261206)
    for split, count in (("train", 20), ("val", 6)):
        pool = [r for r in rows if r["split"] == split]
        for i in rng.choice(len(pool), count, replace=False):
            yield pool[i]


def collect(start=0, stop=None):
    cost = model_cost()
    for row in list(parent_rows())[start:stop]:
        if not (ROOT / f"parent_{row['seed']}.h5").exists():
            collect_one(row, cost)
        print("Collected", row["split"], row["seed"], flush=True)


def fit():
    samples = {s: [] for s in ("train","val")}
    parents = {s: [] for s in samples}
    for path in sorted(ROOT.glob("parent_*.h5")):
        with h5py.File(path) as f:
            split = f.attrs["split"]
            parents[split].append(int(f.attrs["seed"]))
            for stage in f.values():
                for g in stage.values():
                    samples[split].append(tuple(g[key][:] for key in ("observed","predicted","labels")))
    assert [len(parents[s]) for s in ("train","val")] == [20,6]
    assert not set(parents["train"]).intersection(parents["val"])
    report = dict(parents=parents, branch_counts={s:len(v) for s,v in samples.items()}, heads={})
    with h5py.File(CACHE) as cache:
        demo = [g for g in cache.values() if g.attrs["split"] == "train"]
        dx, dy = [torch.from_numpy(np.concatenate([g[k][:] for g in demo]))
                  for k in ("features", "labels")]
    n = sum(len(v[0]) for v in samples["train"])
    perm = torch.randperm(len(dx), generator=torch.Generator().manual_seed(529))[:4*n]
    for mode in ("demo_control", "observed", "mixed"):
        splits = {}
        for s, data in samples.items():
            obs, pred, labels = [torch.from_numpy(np.concatenate(v)) for v in zip(*data)]
            if s == "val":
                splits[s] = torch.cat((obs,pred)), labels.repeat(2,1)
            elif mode == "demo_control":
                splits[s] = dx[perm], dy[perm]
            else:
                other = obs if mode == "observed" else pred
                splits[s] = (torch.cat((dx[perm[:2*n]], obs, other)),
                             torch.cat((dy[perm[:2*n]], labels, labels)))
        torch.manual_seed(2026)
        head, epoch = train(splits)
        with torch.no_grad():
            x,y = splits["val"]
            val = ((head(x).clamp_min(0)-y).abs().mean(0)/head.y_scale).mean().item()
        torch.save(dict(model=head.state_dict(),dim=head.x_mean.numel()), ROOT / f"{mode}.pt")
        report["heads"][mode] = dict(epoch=epoch, val_loss=val, ranking=evaluate_ranking(head))
    (ROOT/"ranking.json").write_text(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["collect","fit"])
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    if args.command == "collect":
        collect(args.start, args.stop)
    else:
        fit()
