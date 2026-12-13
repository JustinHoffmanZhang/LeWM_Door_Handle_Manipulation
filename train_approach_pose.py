"""Fit a frozen-feature pose probe; evaluate on demonstrations and simulated action branches."""
import copy
import json

import h5py
import numpy as np
import torch
from torch import nn
from scipy.stats import spearmanr

from approach_candidates import OUT
from evaluate_approach_ranking import H, load_ranking_report
from prepare_approach_pose import CACHE


class PoseHead(nn.Module):
    """Predict positional error in millimeters and angular error in degrees."""
    def __init__(self, dim):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(dim, 128), nn.GELU(), nn.Linear(128, 64),
                                     nn.GELU(), nn.Linear(64, 2))
        for name, size in (("x_mean", dim), ("x_scale", dim), ("y_mean", 2), ("y_scale", 2)):
            self.register_buffer(name, torch.zeros(size))

    def forward(self, x):
        normalized = self.network((x - self.x_mean) / self.x_scale)
        return normalized * self.y_scale + self.y_mean


def read_splits():
    splits = {key: [] for key in ("train", "val", "test")}
    with h5py.File(CACHE) as cache:
        for group in cache.values():
            splits[group.attrs["split"]].append((group["features"][:], group["labels"][:]))
    counts = {key: len(episodes) for key, episodes in splits.items()}
    arrays = {}
    for key, episodes in splits.items():
        arrays[key] = tuple(torch.from_numpy(np.concatenate(channel)) for channel in zip(*episodes))
    return counts, arrays


def train(splits):
    x, y = splits["train"]
    vx, vy = splits["val"]
    head = PoseHead(x.shape[1])
    head.x_mean.copy_(x.mean(0))
    head.x_scale.copy_(x.std(0).clamp_min(1e-5))
    head.y_mean.copy_(y.mean(0))
    head.y_scale.copy_(y.std(0).clamp_min(1e-5))
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001)
    best = float("inf")
    best_epoch = 0
    best_state = None
    for epoch in range(1, 61):
        for ids in torch.randperm(len(x)).split(512):
            error = (head(x[ids]) - y[ids]) / head.y_scale
            optimizer.zero_grad(set_to_none=True)
            error.square().mean().backward()
            optimizer.step()
        with torch.no_grad():
            score = ((head(vx).clamp_min(0) - vy).abs() / head.y_scale).mean().item()
        if score < best:
            best, best_epoch = score, epoch
            best_state = copy.deepcopy(head.state_dict())
        if epoch - best_epoch >= 10:
            break
    head.load_state_dict(best_state)
    return head.eval(), best_epoch


@torch.no_grad()
def evaluate_ranking(head):
    windows = load_ranking_report()["windows"]
    selections = []
    errors = {"observed": [], "predicted": []}
    with h5py.File(CACHE) as cache:
        seed_to_labels = {int(g.attrs["seed"]): g["labels"][:] for g in cache.values()
                          if g.attrs["split"] == "test"}
    for w in windows:
        rows = w["candidates"]
        names = [r["candidate"] for r in rows]
        truth = np.array([[r["pos_mm"], r["angle_deg"]] for r in rows])
        np.testing.assert_allclose(seed_to_labels[w["seed"]][w["step"] + H],
                                   truth[names.index("expert")], atol=1e-3)
        pose = np.array([r["pose"] for r in rows])
        scores = {"old_predicted": [r["pred_default"] for r in rows], "oracle": pose}
        estimates = {}
        with np.load(OUT / f"candidates_{w['seed']}_{w['step']}.npz") as features:
            assert features["names"].tolist() == names
            for key in errors:
                pred = head(torch.from_numpy(features[key])).clamp_min(0).numpy()
                scores[key] = pred[:, 0] + 90 * np.deg2rad(pred[:, 1])
                errors[key].append(np.abs(pred-truth))
                estimates[key] = pred.tolist()
        metrics = {}
        for key, score in scores.items():
            idx = int(np.argmin(score))
            metrics[key] = dict(candidate=names[idx], position_mm=truth[idx, 0],
                                angle_deg=truth[idx, 1], closer=bool(truth[idx, 0] < w["start_pos_mm"]),
                                rank=int(1+sum(pose < pose[idx])), regret=float(pose[idx]-pose.min()),
                                rho=float(spearmanr(score,pose).statistic))
        selections.append(dict(seed=w["seed"], step=w["step"], candidates=names,
                               estimates=estimates, selections=metrics))
    summary = {}
    for key in selections[0]["selections"]:
        values = [w["selections"][key] for w in selections]
        summary[key] = {field: float(np.mean([v[field] for v in values]))
                        for field in ("position_mm", "angle_deg", "regret", "rho")}
        summary[key]["closer_count"] = sum(v["closer"] for v in values)
        summary[key]["best_pose_count"] = sum(v["rank"] == 1 for v in values)
    return dict(summary=summary, candidate_mae={k: np.concatenate(v).mean(0).tolist()
                                                for k, v in errors.items()}, windows=selections)


def main():
    torch.manual_seed(2026)
    torch.set_num_threads(2)
    counts, splits = read_splits()
    head, epoch = train(splits)
    with h5py.File(CACHE) as cache:
        sha = cache.attrs["checkpoint_sha256"]
        # Expert demonstrations follow a regular schedule. Quantify how much a
        # predictor that only knows the step number could achieve.
        train_labels = [g["labels"][:] for g in cache.values() if g.attrs["split"] == "train"]
        horizon = max(map(len, train_labels))
        step_mean = np.stack([np.mean([y[t] for y in train_labels if t < len(y)], axis=0)
                              for t in range(horizon)])
        by_time_mae = {}
        for split in ("val", "test"):
            residuals = [np.abs(g["labels"][:] - step_mean[:len(g["labels"])])
                         for g in cache.values() if g.attrs["split"] == split]
            by_time_mae[split] = np.concatenate(residuals).mean(0).tolist()
    weights = OUT / "pose_head.pt"
    torch.save(dict(model=head.state_dict(), dim=head.x_mean.numel(), epoch=epoch,
                    encoder_sha256=sha, labels=["position_mm", "angle_deg"]), weights)
    # Evaluate the serialized artifact.
    saved = torch.load(weights, weights_only=True, map_location="cpu")
    head.load_state_dict(saved["model"])
    with torch.no_grad():
        metrics = {key: (head(x).clamp_min(0)-y).abs().mean(0).tolist()
                   for key, (x,y) in splits.items()}
    report = dict(episodes=counts, frames={k:len(x) for k,(x,y) in splits.items()}, best_epoch=epoch,
                  encoder_sha256=sha, demonstration_mae_mm_deg=metrics,
                  time_only_baseline_mae=by_time_mae, pose_cost="position_mm + 90 * angle_rad", ranking=evaluate_ranking(head))
    (OUT / "pose_head_results.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print("Demonstration MAE:", metrics, "\nRanking:", report["ranking"]["summary"])


if __name__ == "__main__":
    main()
