"""Frozen multi-handle LeWM pregrasp probe. Run collect, fit, evaluate in order."""
import argparse
import copy
import hashlib
import json

import numpy as np
import torch
from scipy.stats import spearmanr

from branch_pilot import action_block, make_scene
from diagnose_handle_approach import CHECKPOINT, H, ROOT, run
from CEM_Control import DoorCost
from door_task.scripted_policy import ScriptedDoorPolicy
from door_v1_train import build_model
from evaluate_approach_ranking import frame, pose_error, unsquash
from train_approach_pose import PoseHead, train

OUT = ROOT / "cem/frozen_pregrasp"
SPLITS = {"train": range(8100, 8116), "val": range(8200, 8204), "test": range(8300, 8304)}
KINDS = ("expert", "zero", "reverse", "side", "rotate", "perturb", "random", "persistent")


def load_cost():
    saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model = build_model().eval().requires_grad_(False)
    model.load_state_dict(saved["model"])
    return DoorCost(model, saved["config"], "cpu")


def digest():
    return hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()


def branch_rows(env, reset, prefix, rng, cost):
    steps = len(prefix)
    rows = []
    for i,kind in enumerate(KINDS):
        obs, expert = reset()
        images = [frame(env)] if not steps else []
        for j,a in enumerate(prefix):
            expert.action(obs)
            obs = env.step(a)[0]
            if j+1 >= steps-2:
                images.append(frame(env))
        while len(images)<3:
            images.insert(0,images[0])
        if i == 0:
            anchor = np.r_[env.sim.data.qpos,env.sim.data.qvel]
            demo = []
        else:
            np.testing.assert_allclose(np.r_[env.sim.data.qpos,env.sim.data.qvel],anchor,rtol=0,atol=1e-10)
            block = np.zeros((H,7)) if kind=="zero" else action_block(kind,np.asarray(demo),rng)
        actions, labels = [], []
        for j in range(H):
            if i == 0:
                a = expert.action(obs).astype("f4")
                demo.append(a)
            else:
                a = block[j].astype("f4")
            obs = env.step(a)[0]
            mm, angle = pose_error(env,expert,obs)
            labels.append([mm,np.rad2deg(angle)])
            actions.append(a)
            images.append(frame(env))
        z = cost.encode(np.stack(images))
        past = torch.tensor(np.stack(prefix[-2:])) if steps else torch.zeros(2,7)
        info = dict(history=z[:3][None,None],past=past[None,None])
        raw = unsquash(torch.tensor(np.stack(actions)))[None,None]
        pred = torch.stack(list(cost.predict_steps(info,raw)))[:,0]
        rows.append((z[3:].numpy(),pred.numpy(),np.float32(labels)))
    return rows


@torch.inference_mode()
def collect(seed, cost, sha):
    env = make_scene(seed)
    rng = np.random.default_rng(seed)
    state = copy.deepcopy(env.rng.bit_generator.state)

    def reset():
        env.rng.bit_generator.state = copy.deepcopy(state)
        obs = env.reset()
        return obs, ScriptedDoorPolicy(env, obs)

    rows = []
    try:
        # Include aligned expert states and states displaced by sustained random commands.
        for steps, noise_steps in ((0,0), (18,0), (20,12), (35,24)):
            obs, expert = reset()
            prefix = []
            for t in range(steps):
                a = expert.action(obs)
                if t >= steps-noise_steps:
                    if (t-steps+noise_steps) % 5 == 0:
                        perturb = rng.uniform(-1,1,7)
                    a = perturb
                a = a.astype("f4")
                prefix.append(a)
                obs = env.step(a)[0]
            rows.extend(branch_rows(env, reset, prefix, rng, cost))
    finally:
        env.close()
    obs,pred,labels = [np.stack(x) for x in zip(*rows)]
    np.savez_compressed(OUT/f"branches_{seed}.npz",obs=obs,pred=pred,labels=labels,sha=sha)


def read(split,sha):
    data = []
    for seed in SPLITS[split]:
        with np.load(OUT/f"branches_{seed}.npz") as f:
            assert str(f["sha"])==sha
            data.append(tuple(f[k] for k in ("obs","pred","labels")))
    return [torch.from_numpy(np.concatenate(x)) for x in zip(*data)]


def score(prediction):
    p = prediction.clamp_min(0)
    return p[...,0]+90*torch.deg2rad(p[...,1])


def rank(head, obs, pred, labels, names):
    truth = score(labels)
    result = {}
    for key,z in (("observed",obs),("predicted",pred)):
        estimate = head(z).clamp_min(0)
        costs = score(estimate)
        selection = costs.argmin()
        result[key] = dict(expert_rank=int(1+(costs < costs[0]).sum()),
                           zero_rank=int(1+(costs < costs[names.index("zero")]).sum()),
                           selected=names[selection], selected_true_rank=int(1+(truth<truth[selection]).sum()),
                           rho=float(spearmanr(truth,costs).statistic),
                           mae=(estimate-labels).abs().mean(0).tolist())
    return result


def fit(sha):
    torch.manual_seed(2026)
    splits = {}
    for split in ("train","val"):
        obs,pred,y = read(split,sha)
        splits[split] = torch.cat((obs,pred)).flatten(0,1),y.repeat(2,1,1).flatten(0,1)
    head,epoch = train(splits)
    torch.save(dict(model=head.state_dict(),dim=head.x_mean.numel(),epoch=epoch,sha=sha),OUT/"head.pt")


@torch.inference_mode()
def evaluate(sha):
    from evaluate_oracle_cem import rollout
    saved = torch.load(OUT/"head.pt",weights_only=True)
    assert saved["sha"]==sha
    head = PoseHead(saved["dim"]).eval()
    head.load_state_dict(saved["model"])
    obs,pred,y = read("test",sha)
    heldout = [rank(head,o,p,l,KINDS) for o,p,l in zip(*(v[:,-1].split(len(KINDS)) for v in (obs,pred,y)))]
    ends = {}
    def capture(t,plans,pred,real,goals):
        ends[t] = (real,pred,list(plans))
    diagnosis = ROOT/"icem/door01_approach_diagnosis.json"
    if not diagnosis.exists():
        diagnosis = ROOT/"cem/door01_approach_diagnosis.json"
    original = json.loads(diagnosis.read_text())
    baseline = run(window_observer=capture, planner=original.get("planner", "cem"))
    for replayed, recorded in zip(baseline["windows"], original["windows"]):
        assert replayed["step"] == recorded["step"]
        for name, row in replayed["rows"].items():
            np.testing.assert_allclose(row["pose"], recorded["rows"][name]["pose"], atol=1e-6)
    failure = {}
    for w in baseline["windows"]:
        real,pred,names = ends[w["step"]]
        labels = torch.tensor([[w["rows"][n]["mm"],w["rows"][n]["deg"]] for n in names])
        failure[w["step"]] = rank(head,real,pred,labels,names)
    loops = [rollout(seed,"pose",1,head=head) for seed in (3000,7200,7201)]
    for trial in loops:
        name = f"pregrasp_visual_{trial['seed']}.json"
        path = ROOT/"icem"/name
        visual = json.loads((path if path.exists() else ROOT/"cem"/name).read_text())
        assert trial["trace"][0] == visual["trace"][0]
    report = dict(checkpoint=str(CHECKPOINT),sha=sha,epoch=saved["epoch"],splits={k:list(v) for k,v in SPLITS.items()},
                  heldout=heldout,failure=failure,failure_planner=baseline["planner"],closed_loop=loops)
    (OUT/"evaluation_icem.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("collect","fit","evaluate"))
    parser.add_argument("--shard",type=int,choices=range(4))
    args=parser.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    sha=digest()
    if args.command=="collect":
        cost=load_cost()
        for seeds in SPLITS.values():
            for i,seed in enumerate(seeds):
                if args.shard is None or i%4==args.shard:
                    collect(seed,cost,sha)
                    print("collected",seed,flush=True)
    elif args.command=="fit":
        fit(sha)
    else:
        evaluate(sha)
