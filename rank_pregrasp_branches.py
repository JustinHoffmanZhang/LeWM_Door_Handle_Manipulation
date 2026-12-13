"""Frozen LeWM same-start preference learning. Run collect, then fit."""
import argparse
import copy
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from branch_pilot import make_scene
from door_task.scripted_policy import ScriptedDoorPolicy
from evaluate_oracle_cem import measurement, rollout
from train_frozen_pregrasp import (
    OUT as PRIOR, KINDS, PoseHead, branch_rows, digest, load_cost, read, score,
)

OUT = PRIOR.parents[1] / "icem/pregrasp_preferences"
FAILURES = {"train": range(8400, 8408), "val": range(8500, 8503), "test": range(8600, 8604)}


@torch.inference_mode()
def collect(seed, dynamics, sha):
    actions = []
    trial = rollout(seed, "visual", 1, action_recorder=actions)
    if trial["reached"]:
        raise ValueError(f"Seed {seed} reached pregrasp; cannot label as failed.")
    trace = trial["trace"]
    times = [max(range(lo, hi), key=lambda t: trace[t]["deg"]) for lo,hi in ((20,35),(35,50),(50,65))]
    env = make_scene(seed)
    state = copy.deepcopy(env.rng.bit_generator.state)

    def reset():
        env.rng.bit_generator.state = copy.deepcopy(state)
        obs = env.reset()
        return obs, ScriptedDoorPolicy(env, obs)

    try:
        rows = []
        rng = np.random.default_rng(seed)
        for t in times:
            obs, policy = reset()
            for action in actions[:t]:
                obs = env.step(action)[0]
            pose = measurement(env,policy,obs)
            np.testing.assert_allclose([pose["mm"],pose["deg"]], [trace[t]["mm"],trace[t]["deg"]], atol=1e-6)
            rows.extend(branch_rows(env,reset,actions[:t],rng,dynamics))
    finally:
        env.close()
    observed,predicted,labels = [np.stack(v) for v in zip(*rows)]
    np.savez_compressed(OUT/f"failed_{seed}.npz", obs=observed,pred=predicted,labels=labels,
                        sha=sha, steps=times, start_deg=[trace[t]["deg"] for t in times])
    print("collected", seed,times,[round(trace[t]["deg"]) for t in times],flush=True)


class PreferenceHead(nn.Module):
    def __init__(self, observations):
        super().__init__()
        samples = observations.flatten(0,-2)
        dim = samples.shape[-1]
        self.register_buffer("mean", samples.mean(0))
        self.register_buffer("scale", samples.std(0).clamp_min(1e-5))
        self.net = nn.Sequential(nn.Linear(dim, 128),nn.GELU(),nn.Linear(128,1))

    def forward(self, z):
        return self.net((z-self.mean)/self.scale).squeeze(-1)


def load_groups(split, sha):
    ordinary = read(split,sha)
    late = []
    for seed in FAILURES[split]:
        with np.load(OUT/f"failed_{seed}.npz") as data:
            assert str(data["sha"]) == sha
            late.append(tuple(torch.from_numpy(data[k]) for k in ("obs","pred","labels")))
    groups = {}
    for domain, tensors in (("ordinary",ordinary), ("late", [torch.cat(v) for v in zip(*late)])):
        # (anchor, horizon step, candidate, feature) -- compare actions at identical times only.
        groups[domain] = [x.reshape(-1,len(KINDS),*x.shape[1:]).transpose(1,2) for x in tensors]
    return groups


def differences(x):
    i,j = torch.triu_indices(x.shape[-1],x.shape[-1],offset=1)
    return x[...,i]-x[...,j]


def train_head(train_groups, val_groups):
    torch.manual_seed(20261207)
    x = torch.cat([v[0] for v in train_groups.values()]).flatten(0,1)
    truth = score(torch.cat([v[2] for v in train_groups.values()])).flatten(0,1)
    signs = differences(truth).sign()
    vx = torch.cat([v[0][:,-1] for v in val_groups.values()])
    vs = differences(score(torch.cat([v[2][:,-1] for v in val_groups.values()]))).sign()
    head = PreferenceHead(x)
    optimizer = torch.optim.AdamW(head.parameters(),lr=0.0005)
    best = -1
    for epoch in range(1,101):
        for ids in torch.randperm(len(x)).split(32):
            mask = signs[ids]!=0
            signed = differences(head(x[ids]))*signs[ids]
            loss = F.softplus(-signed[mask]).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            signed = differences(head(vx))*vs
            acc = float((signed[vs!=0]>0).float().mean())
        if acc > best:
            best, best_epoch, weights = acc, epoch, copy.deepcopy(head.state_dict())
        if epoch-best_epoch>=15:
            break
    head.load_state_dict(weights)
    return head.eval(),best_epoch,best


def summarize(obs, pred, truth):
    target = differences(truth).sign()
    mask = target!=0
    result = {}
    for key, costs in (("real",obs),("pred",pred)):
        diff = differences(costs)
        ranks = truth < truth.gather(1,costs.argmin(1,keepdim=True))
        result[key] = dict(pair_accuracy=float(((diff*target)[mask]>0).float().mean()),
                           best_count=int((~ranks.any(1)).sum()), groups=len(truth),
                           selected_mean_rank=float((1+ranks.sum(1)).float().mean()),
                           expert_ranks=(1+(costs<costs[:,:1]).sum(1)).tolist(),
                           zero_ranks=(1+(costs<costs[:,1:2]).sum(1)).tolist())
    real_sign,pred_sign = differences(obs).sign(),differences(pred).sign()
    result["reversed_pairs"] = int(((real_sign*pred_sign<0)&mask).sum())
    result["real_correct_to_wrong"] = int(((real_sign==target)&(pred_sign!=target)&mask).sum())
    result["pairs"] = int(mask.sum())
    result["winner_changed"] = int((obs.argmin(1)!=pred.argmin(1)).sum())
    return result


def fit(sha):
    from diagnose_handle_approach import run
    train_groups = load_groups("train",sha)
    val_groups = load_groups("val",sha)
    ordinary_head, _, _ = train_head({"ordinary": train_groups["ordinary"]},val_groups)
    head, epoch, val = train_head(train_groups,val_groups)
    torch.save(dict(model=head.state_dict(),epoch=epoch,sha=sha),OUT/"ranking_head.pt")
    old = torch.load(PRIOR/"head.pt",weights_only=True)
    assert old["sha"]==sha
    baseline = PoseHead(old["dim"]).eval()
    baseline.load_state_dict(old["model"])
    metrics = {}
    with torch.inference_mode():
        for domain,(obs,pred,y) in load_groups("test",sha).items():
            obs,pred,y = obs[:,-1],pred[:,-1],score(y[:,-1])
            metrics[domain] = dict(prior=summarize(score(baseline(obs)),score(baseline(pred)),y),
                                   ordinary_only=summarize(ordinary_head(obs),ordinary_head(pred),y),
                                   preference=summarize(head(obs),head(pred),y))
        ends = {}
        def capture(t,plans,pred,real,goals):
            ends[t] = (list(plans),head(real),head(pred))
        replay = run(window_observer=capture)
        diagnostic = {}
        for w in replay["windows"]:
            names,real,pred = ends[w["step"]]
            truth = torch.tensor([w["rows"][n]["pose"] for n in names])
            diagnostic[w["step"]] = {key:dict(winner=names[int(c.argmin())],
                expert_rank=int(1+(c<c[names.index("expert")]).sum()),
                zero_rank=int(1+(c<c[names.index("zero")]).sum())) for key,c in
                (("real",real),("pred",pred),("truth",truth))}
        loops = [rollout(seed,"preference",1,head) for seed in (3000,7200,7201)]
    report = dict(epoch=epoch,val_pair_accuracy=val,checkpoint_sha256=sha,metrics=metrics,
                  failure=diagnostic, closed_loop=loops)
    (OUT/"evaluation.json").write_text(json.dumps(report,allow_nan=False,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["collect","fit"])
    parser.add_argument("--shard", type=int, choices=range(3))
    args = parser.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    sha = digest()
    if args.command=="collect":
        dynamics = load_cost()
        for i, seed in enumerate(s for split in FAILURES.values() for s in split):
            if args.shard is None or i%3 == args.shard:
                collect(seed,dynamics,sha)
    else:
        fit(sha)
