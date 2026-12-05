"""Receding-horizon CEM control for the simulated Panda lever door."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch
from torch.nn import functional as F
from gymnasium.spaces import Box
from stable_worldmodel.solver import CEMSolver

from door_scenes import SCENES
from door_v1 import DATA, HORIZON, records
from door_v1_train import HISTORY, build_model, dataset_id


class DoorCost:
    """Score bounded OSC actions with the frozen, action-conditioned predictor."""

    def __init__(self, model, config, device):
        self.model = model
        self.device = device
        self.size = config["image_size"]
        self.rgb_mean = torch.tensor(config["pixel_mean"], device=device)[:, None, None]
        self.rgb_std = torch.tensor(config["pixel_std"], device=device)[:, None, None]
        self.mean = torch.tensor(config["action_mean"], device=device)
        self.std = torch.tensor(config["action_std"], device=device)

    def encode(self, images):
        rgb = torch.as_tensor(images, device=self.device).permute(0, 3, 1, 2).float() / 255
        rgb = F.interpolate(rgb, size=(self.size, self.size), mode="bilinear",
                            align_corners=False, antialias=True)
        rgb = (rgb - self.rgb_mean) / self.rgb_std
        return self.model.encode({"pixels": rgb[:, None]})["emb"][:, 0]

    def get_cost(self, info, candidates):
        batch, samples, horizon, dim = candidates.shape
        z = info["history"].flatten(0, 1)
        # Past controls connect the observed frames. Each candidate supplies
        # exactly one new control per predicted next frame.
        controls = torch.cat((info["past"], candidates.tanh()), dim=2)
        controls = controls.reshape(batch * samples, -1, dim)
        embedded = self.model.action_encoder((controls - self.mean) / self.std)
        goals = info["targets"].flatten(0, 1)
        cost = z.new_zeros(len(z))
        for t in range(horizon):
            pred = self.model.predict(z, embedded[:, t:t + HISTORY])[:, -1:]
            cost += (pred[:, 0] - goals[:, t]).square().mean(-1)
            z = torch.cat((z[:, 1:], pred), dim=1)
        return cost.reshape(batch, samples)


@torch.inference_mode()
def run(args, viewer=None):
    from door_task import make_env
    from door_task.sensors import training_observation

    torch.set_num_threads(2)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA 不可用，可使用 --device cpu。")
    checkpoint = args.checkpoint
    if checkpoint is None:
        checkpoint = DATA / "full" / (dataset_id(records(DATA)) + "-s1000") / "best.pt"
    if not checkpoint.is_file():
        raise ValueError(f"没有找到 {checkpoint}，请等待首轮完成或指定 --checkpoint。")
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    cfg = saved["config"]
    if (cfg["history"], cfg["action_dim"], cfg["camera"]) != (HISTORY, 7, "obs/pixels"):
        raise ValueError("需要本项目的固定相机 RGB、三帧历史、七维动作模型。")
    model = build_model()
    model.load_state_dict(saved.pop("model"))
    cost = DoorCost(model.to(device).eval(), cfg, device)
    with h5py.File(args.reference, "r") as f:
        if f.attrs["split"] != "train" or not f.attrs["success"]:
            raise ValueError("目标参考必须来自成功的训练回合。")
        images = f["obs/pixels"]
        targets = torch.cat([cost.encode(images[i:i+8]) for i in range(0, len(images), 8)])
        if viewer:
            preview = images[:, ::2, ::2, :]
    print(f"权重 {checkpoint} | epoch {saved['epoch']} | 目标图像 {args.reference}", flush=True)
    results = []
    cancelled = False
    for seed in range(args.seed, args.seed + args.episodes):
        solver = CEMSolver(cost, num_samples=args.samples, topk=args.elites,
                           n_steps=args.iterations, device=device, seed=seed)
        solver.configure(action_space=Box(-1., 1., (1, 7), np.float32), n_envs=1,
                         config=SimpleNamespace(action_block=1, horizon=args.horizon))
        env = make_env(scene=args.scene, camera_obs=True, training_sensors=True,
                       randomize_placement=True, horizon=args.steps, seed=seed)
        try:
            sample = training_observation(env.reset())
            z = cost.encode(sample["pixels"][None]).repeat(HISTORY, 1)
            angle = float(np.rad2deg(env.get_task_state()["door_angle"]))
            def draw(step_count, reference_index, success, terminal):
                viewer.update(sample, preview[reference_index], scene=args.scene,
                              episode=len(results)+1, episodes=args.episodes, seed=seed,
                              step=step_count, steps=args.steps, epoch=saved["epoch"], angle=angle,
                              threshold=float(np.rad2deg(env.success_angle)), success=success, terminal=terminal)

            if viewer:
                draw(0, min(args.horizon, len(targets)-1), False, False)
            past = torch.zeros(HISTORY - 1, 7, device=device)
            warm = None
            max_angle = 0.
            for step in range(args.steps):
                if viewer and not viewer.proceed():
                    cancelled = True
                    break
                times = torch.arange(step + 1, step + 1 + args.horizon, device=device)
                info = dict(history=z[None], past=past[None],
                            targets=targets[times.clamp_max(len(targets)-1)][None])
                plan = solver.solve(info, init_action=warm)["actions"]
                action = plan[0, 0].tanh()
                if not torch.isfinite(action).all():
                    raise ValueError("CEM 产生非有限动作。")
                obs, _, done, status = env.step(action.numpy())
                angle = float(np.rad2deg(status["task_state"]["door_angle"]))
                max_angle = max(max_angle, angle)
                sample = training_observation(obs)
                if viewer:
                    draw(step+1, min(step+args.horizon, len(targets)-1), status["success"], done)
                if status["success"] or done:
                    break
                warm = plan[:, 1:]
                z = torch.cat((z[1:], cost.encode(sample["pixels"][None])))
                past = torch.cat((past[1:], action[None].to(device)))
            if cancelled:
                print(f"已退出，未完成的回合 seed={seed} 不计入成功率。")
                break
            result = dict(seed=seed, steps=step+1, success=bool(status["success"]),
                          final_angle_deg=angle, max_angle_deg=max_angle)
            print(json.dumps(result), flush=True)
            results.append(result)
        finally:
            env.close()
    print(f"开门成功 {sum(r['success'] for r in results)}/{len(results)}")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(dict(checkpoint=str(checkpoint), epoch=saved["epoch"],
                                              settings=vars(args), results=results, cancelled=cancelled), default=str, indent=2)+"\n")

    if viewer and not cancelled:
        viewer.proceed(finished=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="默认使用当前单门数据、种子1000的 best.pt")
    parser.add_argument("--reference", type=Path, default=DATA/"episodes/ep_000000.h5")
    parser.add_argument("--scene", choices=SCENES, default="door01")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--steps", type=int, default=HORIZON)
    parser.add_argument("--seed", type=int, default=3000)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--elites", type=int, default=6)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--gui", action="store_true", help="打开实时控制窗口；空格暂停或继续，Esc 退出")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if min(args.steps, args.episodes, args.horizon, args.iterations) < 1 or args.seed < 0:
        parser.error("步数、回合、规划时域和迭代数必须为正，种子非负。")
    if not 2 <= args.elites <= args.samples:
        parser.error("需要 2 <= elites <= samples。")
    if args.gui:
        from cem_viewer import CEMViewer
        with CEMViewer() as viewer:
            run(args, viewer)
    else:
        run(args)
