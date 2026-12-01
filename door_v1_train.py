"""Train the fixed-view RGB/action LeWM directly on episode-local HDF5 windows."""
import argparse
from bisect import bisect_right
import hashlib
from itertools import accumulate
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import uuid

from door_v1 import (GB, GIB, PROJECT, SCENE_VERSION, VERSION, available_ram, pipeline_lock, records,
                     require_space, setup, storage_options)

import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import ViTConfig, ViTModel

from lewm.jepa import JEPA
from lewm.module import ARPredictor, Embedder, MLP, SIGReg

HISTORY = 3
IMAGE_SIZE = 112
PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)


def resources(args, ram):
    if ram < 3*GIB:
        raise ValueError("训练需要至少 3 GiB 可用内存。")
    device = "cuda" if args.device != "cpu" and torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and device == "cpu":
        raise ValueError("CUDA 不可用。请检查驱动，或使用 --device auto / cpu。")
    batch = 4
    if device == "cuda":
        free, total = torch.cuda.mem_get_info()
        budget = min(5*GIB, int(free*.65), free-GIB)
        print(f"{torch.cuda.get_device_name()} | 显存空闲 {free/GIB:.1f}/{total/GIB:.1f} GiB")
        if budget < GIB:
            if args.device == "cuda":
                raise ValueError("空闲显存不足，无法在保留余量的同时训练。")
            device = "cpu"
        else:
            # Limit this process's PyTorch allocator, leaving room for desktop/EGL.
            torch.cuda.set_per_process_memory_fraction(budget/total)
            batch = 16 if budget >= 4*GIB else 8 if budget >= 2*GIB else 2
            print(f"PyTorch 显存分配上限 {budget/GIB:.1f} GiB")
    batch = min(batch, args.batch_size or batch, 4 if ram < 4*GIB else 16)
    print(f"训练设备 {device}，batch={batch}，按需读取 4 帧窗口，数据加载子进程 0")
    return device, batch


class Windows:
    def __init__(self, root, rows):
        self.paths = [root / row["path"] for row in rows]
        self.ends = list(accumulate(int(row["steps"])-HISTORY+1 for row in rows))

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        episode = bisect_right(self.ends, index)
        t = index - (self.ends[episode-1] if episode else 0)
        with h5py.File(self.paths[episode], "r") as f:
            rgb = torch.from_numpy(f["obs/pixels"][t:t+HISTORY+1]).permute(0,3,1,2)
            action = torch.from_numpy(f["action"][t:t+HISTORY])
        # Resize before batching to keep both host and GPU memory bounded.
        rgb = F.interpolate(rgb.float()/255, size=(IMAGE_SIZE,IMAGE_SIZE), mode="bilinear",
                            align_corners=False, antialias=True)
        rgb = (rgb - rgb.new_tensor(PIXEL_MEAN)[:,None,None]) / rgb.new_tensor(PIXEL_STD)[:,None,None]
        return rgb, action


def action_stats(root, rows):
    first, second, count = np.zeros(7), np.zeros(7), 0
    for row in rows:
        with h5py.File(root / row["path"], "r") as f:
            a = f["action"][:].astype(np.float64)
            first += a.sum(0)
            second += (a*a).sum(0)
            count += len(a)
    mean = first/count
    scale = np.sqrt(np.maximum(second/count-mean**2, 0))
    scale[scale < 1e-5] = 1.0
    return torch.tensor(mean, dtype=torch.float32), torch.tensor(scale, dtype=torch.float32)


def build_model():
    # ViT-Tiny from scratch. Keep the vendored LeWM predictor and projectors.
    dim = 192
    encoder = ViTModel(ViTConfig(image_size=IMAGE_SIZE, patch_size=14, hidden_size=dim,
                                 num_hidden_layers=12, num_attention_heads=3, intermediate_size=768),
                       add_pooling_layer=False)
    predictor = ARPredictor(num_frames=HISTORY, depth=6, heads=16, mlp_dim=2048,
                            input_dim=dim, hidden_dim=dim, dim_head=64, dropout=0.1)
    return JEPA(encoder, predictor, Embedder(input_dim=7, emb_dim=dim),
                MLP(dim,2048,dim,nn.BatchNorm1d), MLP(dim,2048,dim,nn.BatchNorm1d))


def objective(model, reg, rgb, action, mean, scale):
    encoded = model.encode({"pixels": rgb.to(mean.device),
                            "action": (action.to(mean.device)-mean)/scale})
    z = encoded["emb"]
    predicted = model.predict(z[:, :-1], encoded["act_emb"])
    mse = F.mse_loss(predicted, z[:, 1:])
    return mse + 0.09*reg(z.transpose(0,1)), mse


@torch.no_grad()
def evaluate(model, reg, data, batch, mean, scale):
    model.eval()
    total = np.zeros(2)
    # Reuse the same Gaussian projections between evaluations of this split.
    with torch.random.fork_rng(devices=[mean.device] if mean.is_cuda else []):
        torch.manual_seed(37)
        for rgb, action in torch.utils.data.DataLoader(data, batch_size=batch):
            loss, mse = objective(model, reg, rgb, action, mean, scale)
            total += len(rgb) * np.array([loss.item(),mse.item()])
    if not np.isfinite(total).all():
        raise ValueError("验证损失非有限，请检查轨迹与归一化。")
    return dict(loss=float(total[0]/len(data)), prediction_mse=float(total[1]/len(data)), windows=len(data))


def git(*args, input_text=None, check=True):
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    env.setdefault("GIT_SSH_COMMAND", "ssh -o BatchMode=yes -o ConnectTimeout=15")
    return subprocess.run(["git", *args], cwd=PROJECT, env=env, text=True, input=input_text,
                          stdout=subprocess.PIPE, check=check)


def sync_weights(args, run, run_id, epoch):
    # An independent branch with an explicit three-file tree. Never use the working index.
    ref = f"refs/heads/models/door-v1/{run_id}"
    require_space(args, GB)
    entries = []
    for name in ("best.pt", "latest.pt", "metrics.json"):
        oid = git("hash-object", "-w", "--", str(run / name)).stdout.strip()
        entries.append(f"100644 blob {oid}\t{name}\n")
    tree = git("mktree", input_text="".join(entries)).stdout.strip()
    previous = git("rev-parse", "--verify", "--quiet", ref, check=False).stdout.strip()
    if previous and git("rev-parse", previous + "^{tree}").stdout.strip() == tree:
        commit = previous
    else:
        parents = ["-p", previous] if previous else []
        commit = git("commit-tree", tree, *parents, "-m", f"Door LeWM epoch {epoch}").stdout.strip()
        git("update-ref", ref, commit, previous)
    # Push this exact snapshot, never any unrelated commit or local branch. No force.
    git("-c", "pack.threads=1", "-c", "pack.window=0", "push", "origin", f"{commit}:{ref}")
    print(f"模型已同步 origin/models/door-v1/{run_id} @ {commit[:12]}")


def save_torch(obj, path):
    tmp = path.with_suffix(".pt.partial")
    with tmp.open("wb") as stream:
        torch.save(obj, stream)
    tmp.replace(path)


def save_metrics(report, path):
    tmp = path.with_suffix(".json.partial")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def publish(args, run, state, test=None):
    require_space(args, GB)
    history = state["history"]
    epoch, best_epoch = len(history), state["best_epoch"]
    latest, best = run / "latest.pt", run / "best.pt"

    report_path = run / "metrics.json"
    if report_path.exists() and latest.is_file() and best.is_file():
        report = json.loads(report_path.read_text())
        if report["run_id"] == state["run_id"] and report["epoch"] == epoch:
            sync_weights(args, run, state["run_id"], epoch)
            return

    def weights(model, number):
        return dict(model=model, config=state["config"], epoch=number,
                    validation=history[number-1]["validation"])

    save_torch(weights(state["model"], epoch), latest)
    if epoch == best_epoch:
        temp = best.with_suffix(".pt.partial")
        shutil.copyfile(latest, temp)
        temp.replace(best)
    else:
        save_torch(weights(state["best_model"], best_epoch), best)
    report = dict(run_id=state["run_id"], config=state["config"], epoch=epoch, best_epoch=best_epoch,
                  history=history, test=test)
    save_metrics(report, run / "metrics.json")
    sync_weights(args, run, state["run_id"], epoch)


def saved_test(run, state):
    path = run / "metrics.json"
    if path.exists():
        report = json.loads(path.read_text())
        if report["run_id"] == state["run_id"] and report["epoch"] == len(state["history"]):
            return report.get("test")
    return None


def dataset_id(rows):
    # Stable across disk copies. Include the collection version and its per-episode identities.
    identity = [(int(r["index"]), int(r["seed"]), str(r["split"]), str(r["protocol"]),
                 int(r["steps"]), bool(r["success"])) for r in rows]
    version = VERSION
    if "scene" in rows[0]:
        version = SCENE_VERSION
        identity = [(*item, row["scene"]) for item, row in zip(identity, rows)]
    return hashlib.sha256(json.dumps([version, identity]).encode()).hexdigest()[:16]


def load_resume(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def fit(args, splits, device, batch, run, signature):
    trainset, valset, testset = (Windows(args.out, splits[k]) for k in ("train", "val", "test"))
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = build_model().to(device)
    reg = SIGReg().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-3)
    resume = run / "resume.pt"
    if resume.exists():
        state = load_resume(resume)
        test = saved_test(run, state)
        # A failed upload or interruption after committing resume.pt is recoverable here.
        publish(args, run, state, test)
        start = len(state["history"])
        if start > args.epochs:
            raise ValueError(f"已完成 {start} 轮，请将 --epochs 设为至少 {start}。")
        if start == args.epochs and test is not None:
            print(f"已完成 {start} 轮，测试集 prediction MSE {test['prediction_mse']:.5f}。")
            return
        model.load_state_dict(state.pop("model"))
        opt.load_state_dict(state.pop("optimizer"))
        print(f"从第 {start} 个完整 epoch 恢复 | {resume}")
    else:
        start = 0
        mu, std = action_stats(args.out, splits["train"])
        config = dict(version=2, dataset=signature, history=HISTORY, image_size=IMAGE_SIZE,
                      camera="obs/pixels", action_dim=7, action_mean=mu.tolist(), action_std=std.tolist(),
                      pixel_mean=PIXEL_MEAN, pixel_std=PIXEL_STD, sigreg_weight=0.09, seed=args.seed,
                      episodes={k:len(v) for k, v in splits.items()},
                      windows=dict(train=len(trainset), val=len(valset), test=len(testset)))
        if "scene" in splits["train"][0]:
            config["scenes"] = {k:sorted({row["scene"] for row in group}) for k, group in splits.items()}
        state = dict(run_id=f"{signature}-s{args.seed}-{uuid.uuid4().hex[:8]}", config=config,
                     history=[], best_epoch=0)
    config = state["config"]
    mean, scale = (torch.tensor(config[key], device=device) for key in ("action_mean", "action_std"))
    for epoch in range(start+1, args.epochs+1):
        require_space(args, 2 * GB)
        model.train()
        # Per-epoch RNG makes an interrupted epoch restartable from its last saved boundary.
        torch.manual_seed(args.seed + epoch)
        loader = torch.utils.data.DataLoader(trainset, batch_size=batch, shuffle=True, drop_last=False,
                                             generator=torch.Generator().manual_seed(args.seed + epoch))
        total, seen = 0., 0
        for step, (rgb, action) in enumerate(loader, start=1):
            if available_ram() < GIB:
                raise ValueError("可用内存低于 1 GiB，已暂停训练。")
            opt.zero_grad(set_to_none=True)
            loss, _ = objective(model, reg, rgb, action, mean, scale)
            if not torch.isfinite(loss):
                raise ValueError("训练损失非有限。")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += len(rgb) * loss.item()
            seen += len(rgb)
            if step % 100 == 0:
                print(f"epoch {epoch}/{args.epochs} | {seen}/{len(trainset)} 训练窗口")
        if seen != len(trainset):
            raise RuntimeError("训练窗口数量不匹配。")
        val = evaluate(model, reg, valset, batch, mean, scale)
        prev_best = state["best_epoch"]
        if not prev_best or val["loss"] < state["history"][prev_best-1]["validation"]["loss"]:
            state["best_epoch"] = epoch
            state["best_model"] = {k:v.detach().to("cpu", copy=True) for k,v in model.state_dict().items()}
        usage = dict(process_peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2)
        if device == "cuda":
            usage["pytorch_peak_reserved_gib"] = torch.cuda.max_memory_reserved() / GIB
        state["history"].append(dict(epoch=epoch, train_loss=total/seen, windows=seen,
                                     validation=val, device=device, batch=batch, resources=usage))
        state.update(model={k:v.detach().cpu() for k,v in model.state_dict().items()},
                     optimizer=opt.state_dict())
        require_space(args, 2 * GB)
        save_torch(state, resume)
        print(f"epoch {epoch}/{args.epochs} | 全部 {seen} 个训练窗口 | val {val['loss']:.4f}")
        publish(args, run, state)
    model.load_state_dict(state["best_model"])
    test = evaluate(model, reg, testset, batch, mean, scale)
    report = json.loads((run / "metrics.json").read_text())
    report["test"] = test
    save_metrics(report, run / "metrics.json")
    sync_weights(args, run, state["run_id"], len(state["history"]))
    print(f"最优 epoch {state['best_epoch']}，全部 {len(testset)} 个测试窗口，"
          f"prediction MSE {test['prediction_mse']:.5f} | {run}")


def train(args):
    import gc
    rows = records(args.out)
    splits = {s:[r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    if not all(splits.values()) and args.plan:
        resources(args, available_ram())
        print("训练计划需要至少 3 条完整回合，分别用于训练、验证和测试。")
        return
    if not all(splits.values()):
        raise ValueError("训练、验证、测试各需至少一条完整轨迹，请先运行 ./create_dataset.sh（至少 3 条）。")
    signature = dataset_id(rows)
    run = args.out / "full" / f"{signature}-s{args.seed}"
    resume = run / "resume.pt"
    print("轨迹与窗口数", {s:(len(rs), len(Windows(args.out, rs))) for s, rs in splits.items()})
    print(f"本地训练目录 {run}")
    if args.sync_only:
        if not resume.exists():
            raise ValueError("当前数据集和训练种子尚无完整 epoch 检查点。")
        state = load_resume(resume)
        publish(args, run, state, saved_test(run, state))
        return
    device, batch = resources(args, available_ram())
    if args.plan:
        print(f"目标 {args.epochs} 个完整 epoch，{'已有断点' if resume.exists() else '从头训练'}。")
        return
    run.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            fit(args, splits, device, batch, run, signature)
            return
        except torch.cuda.OutOfMemoryError:
            if device != "cuda" or (batch == 2 and args.device == "cuda"):
                raise
        gc.collect()
        torch.cuda.empty_cache()
        if batch > 2:
            batch = max(2, batch//2)
        else:
            device = "cpu"
        print(f"显存不足，从最近完整 epoch 重试：{device}，batch={batch}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    storage_options(parser)
    parser.add_argument("--epochs", type=int, default=5, help="目标总轮数，含已完成轮数")
    parser.add_argument("--seed", type=int, default=1000, help="训练种子")
    parser.add_argument("--batch-size", type=int, help="训练批量上限")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--sync-only", action="store_true", help="重新推送已有本地模型")
    args = parser.parse_args()
    if args.epochs < 1 or args.seed < 0 or (args.batch_size is not None and args.batch_size < 2):
        parser.error("轮数必须为正，种子非负，batch 至少为 2。")
    if args.plan and args.sync_only:
        parser.error("--plan 和 --sync-only 请分别运行。")
    setup(args)
    if args.plan:
        train(args)
    else:
        with pipeline_lock(args.out):
            train(args)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(f"外部命令失败（退出码 {exc.returncode}）：{exc.cmd[0]}。"
                 "如模型同步失败，本地断点已保留；恢复连接后重跑或使用 ./train_full.sh --sync-only。")
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
