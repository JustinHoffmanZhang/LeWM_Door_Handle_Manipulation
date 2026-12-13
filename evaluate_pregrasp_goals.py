"""Compare goal costs on identical candidate actions from the failed door01 rollout."""
import csv
import json

import h5py
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from diagnose_handle_approach import CHECKPOINT, DATA, H, N, ROOT, run
from CEM_Control import DoorCost
from door_v1_train import build_model
from lewm.module import SIGReg


def training_frames():
    """One verified pregrasp per successful training expert; sample ordinary approach frames."""
    saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model = build_model().eval()
    model.load_state_dict(saved["model"])
    encoder = DoorCost(model, saved["config"], "cpu")
    goals, ordinary, sources = [], [], []
    with (DATA/"manifest.csv").open() as manifest, torch.inference_mode():
        for row in csv.DictReader(manifest):
            if (row["split"], row["protocol"], row["success"]) != ("train", "expert", "True"):
                continue
            with h5py.File(DATA/row["path"]) as f:
                if f["stage"][N-1] != b"approach" or f["stage"][N] != b"align":
                    continue
                wrist = f["obs/proprio"][N]
                mm = np.linalg.norm(wrist[14:17] - f.attrs["initial_pregrasp_xyz_m"])*1000
                goal_rot = Rotation.from_matrix(f.attrs["initial_grasp_rotation"])
                deg = np.rad2deg((goal_rot * Rotation.from_quat(wrist[17:21]).inv()).magnitude())
                if mm > 10 or deg > 5:
                    continue
                emb = encoder.encode(f["obs/pixels"][[0, 10, 20, 30, 40, 50, 60, N]])
                goals.append(emb[-1])
                ordinary.append(emb)
                sources.append(row["path"])
    return torch.stack(goals), torch.cat(ordinary), sources


def fit_projector(goals, ordinary):
    # Image-only variant of arXiv:2612.01869, compactness plus SIGReg.
    torch.manual_seed(1000)
    projector = torch.nn.Linear(goals.shape[1], 128)
    reg = SIGReg()
    opt = torch.optim.AdamW(projector.parameters(), lr=5e-5, betas=(.9,.95))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=1500)
    for _ in range(1500):
        pos = projector(goals[torch.randint(len(goals), (48,))])
        mixed = projector(ordinary[torch.randint(len(ordinary), (48,))])
        loss = (pos-pos.mean(0)).square().mean() + .05*reg(mixed[None])
        opt.zero_grad()
        loss.backward()
        opt.step()
        scheduler.step()
    return projector.eval()


def main():
    terminals = {}

    def capture(step, plans, pred, real, goals):
        terminals[step] = (pred, real)
        for label, ref in goals.items():
            for suffix, idx in (("time", step+H), ("pregrasp", N)):
                key = f"{label}_{suffix}"
                for kind, emb in (("pred", pred), ("real", real)):
                    costs = (emb-ref[idx]).square().mean(-1)
                    for name, score in zip(plans, costs):
                        scores.setdefault((step, name), {})[f"{kind}_{key}"] = float(score)

    scores = {}
    report = run(window_observer=capture)
    for window in report["windows"]:
        for name, row in window["rows"].items():
            row.update(scores[window["step"], name])
    focal = next(w["rows"] for w in report["windows"] if w["step"] == 12)
    def rank(rows, key, name):
        return 1+sum(r[key] < rows[name][key] for r in rows.values())
    focal_rank = rank(focal, "pred_fixed_pregrasp", "expert")
    print("step 12 single goal expert rank:", focal_rank, flush=True)
    if any(rank(w["rows"], "pred_fixed_pregrasp", "expert") > 1 for w in report["windows"]):
        goals, ordinary, sources = training_frames()
        projector = fit_projector(goals, ordinary)
        with torch.no_grad():
            center = projector(goals).mean(0)
            for w in report["windows"]:
                for kind, emb in zip(("pred", "real"), terminals[w["step"]]):
                    nearest = torch.cdist(emb,goals).square().amin(-1)/goals.shape[1]
                    learned = (projector(emb)-center).square().mean(-1)
                    for row, nn, proj in zip(w["rows"].values(), nearest, learned):
                        row[kind+"_nearest"] = float(nn)
                        row[kind+"_projector"] = float(proj)
        report["projector_training_episodes"] = sources
    report.pop("paths")
    report["target_frame"] = N
    for w in report["windows"]:
        rows = w["rows"]
        w["ranking"] = {k:dict(expert=rank(rows,k,"expert"), zero=rank(rows,k,"zero"),
                               best=min(rows,key=lambda n:rows[n][k]))
                        for k in rows["expert"] if k.startswith(("real_", "pred_")) or k=="pose"}
    out = ROOT/"icem/door01_pregrasp_goal_ranking.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(out)


if __name__ == "__main__":
    main()
