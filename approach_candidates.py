"""Rebuild the saved counterfactuals and cache terminal features for probe evaluation."""
import copy
import h5py
import numpy as np
import torch

from evaluate_approach_ranking import CHECKPOINT, DATA, EPISODES, H, STARTS, load_ranking_report, window
from CEM_Control import DoorCost
from door_task import make_env
from door_v1_train import build_model

OUT = DATA / "approach_pose"


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    saved = torch.load(CHECKPOINT, weights_only=True, map_location="cpu")
    model = build_model().eval()
    model.load_state_dict(saved["model"])
    cost = DoorCost(model, saved["config"], "cpu")
    report = load_ranking_report()
    planner = report.get("planner", "cem")
    baseline = report["windows"]
    lookup = {(w["seed"], w["step"]): w for w in baseline}
    with h5py.File(DATA / "episodes/ep_000000.h5") as f:
        reference = cost.encode(f["obs/pixels"][:max(STARTS)+H+1])
    OUT.mkdir(exist_ok=True)
    for ep in EPISODES:
        with h5py.File(DATA / f"episodes/ep_{ep:06d}.h5") as f:
            seed = int(f.attrs["seed"])
            env = make_env(scene="door01", seed=seed, randomize_placement=True,
                           training_sensors=True, camera_obs=False)
            env.has_offscreen_renderer = True
            try:
                rng = copy.deepcopy(env.rng.bit_generator.state)
                for t in STARTS:
                    features = {}
                    result = window(env, rng, f, reference, t, cost, seed, features, planner=planner)
                    old = lookup[seed, t]["candidates"]
                    rows = result["candidates"]
                    names = [r["candidate"] for r in rows]
                    assert names == [r["candidate"] for r in old]
                    for key in ("pred_default", "real_default", "pos_mm", "angle_deg"):
                        np.testing.assert_allclose([r[key] for r in rows], [r[key] for r in old],
                                                   rtol=1e-4, atol=1e-4)
                    np.savez(OUT / f"candidates_{seed}_{t}.npz", names=names, **features)
            finally:
                env.close()
        print("Verified candidate episodes through", seed, flush=True)


if __name__ == "__main__":
    main()
