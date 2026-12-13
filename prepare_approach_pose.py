"""Create frame-aligned pose labels and frozen LeWM features for legacy door episodes."""
import argparse
import csv
import hashlib
import json
import h5py
import numpy as np
import torch

from approach_candidates import OUT
from CEM_Control import DoorCost
from door_task import make_env
from door_task.scripted_policy import ScriptedDoorPolicy
from door_v1_train import build_model
from evaluate_approach_ranking import CHECKPOINT, DATA, approach_errors

CACHE = OUT / "approach_frames.h5"


@torch.inference_mode()
def main(labels_only=False):
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    output = OUT / "approach_labels.h5" if labels_only else CACHE
    if not labels_only:
        weights = torch.load(CHECKPOINT, weights_only=True, map_location="cpu")
        model = build_model().eval()
        model.load_state_dict(weights["model"])
        cost = DoorCost(model, weights["config"], "cpu")
    rows = list(csv.DictReader((DATA / "manifest.csv").read_text().splitlines()))
    env = make_env(scene="door01", seed=1000, randomize_placement=True,
                   training_sensors=True, camera_obs=False)
    part = output.with_suffix(".partial.h5")
    try:
        with h5py.File(part, "a") as dest:
            if not labels_only:
                sha = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
                if dest.attrs.get("checkpoint_sha256", sha) != sha:
                    raise ValueError("Partial cache uses a different checkpoint")
                dest.attrs["checkpoint_sha256"] = sha
            dest.attrs["columns"] = "position_mm,angle_deg"
            for i, row in enumerate(rows):
                key = row["path"].split("/")[-1]
                if key in dest:
                    continue
                if "pending" in dest:
                    del dest["pending"]
                with h5py.File(DATA / row["path"]) as src:
                    seed = int(src.attrs["seed"])
                    env.rng.bit_generator.state = np.random.default_rng(seed).bit_generator.state
                    env.reset()  # Placement draw consumed by construction during collection.
                    obs = env.reset()
                    np.testing.assert_allclose(obs["handle_pos"], src.attrs["initial_handle_xyz_m"], atol=1e-8)
                    policy = ScriptedDoorPolicy(env, obs)
                    approach = np.flatnonzero(src["stage"][:] == b"approach")
                    assert len(approach) and np.array_equal(approach, np.arange(len(approach)))
                    n = len(approach) + 1  # Include the observation after the final approach action.
                    proprio = src["obs/proprio"][:n]
                    field = json.loads(src.attrs["diagnostic_fields"]).index("door_angle")
                    pos, angle = approach_errors(policy, src["diagnostics"][:n, field],
                                                 proprio[:, 14:17], proprio[:, 17:21])
                    group = dest.create_group("pending")
                    group.attrs.update(seed=seed, split=src.attrs["split"], start_frame=0)
                    group["labels"] = np.column_stack((pos, np.rad2deg(angle))).astype("f4")
                    if not labels_only:
                        z = torch.cat([cost.encode(src["obs/pixels"][t:min(n, t+32)])
                                       for t in range(0, n, 32)])
                        group["features"] = z.numpy()
                    dest.move("pending", key)
                if (i+1) % 50 == 0:
                    dest.flush()
                    print(f"Prepared {i+1}/{len(rows)} episodes", flush=True)
    finally:
        env.close()
    part.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-only", action="store_true", help="Recompute geometry labels without image encoding")
    main(parser.parse_args().labels_only)
