"""Create or extend the local RGB-D door dataset on the Ubuntu system partition."""
import argparse
from contextlib import contextmanager
from dataclasses import asdict
import csv
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys

import h5py
import numpy as np
import psutil

from door_scenes import scene_for

GIB = 1024**3
HORIZON = 320
VERSION = "door-rgbd-v1"
# Raw upper bound: two RGB8 and two float32 depth images, low-dimensional
# sensors, chunk/index overhead. LZF falls back to uncompressed chunks.
FRAME_BOUND = 1024**2
GB = 10**9
PROJECT = Path(__file__).resolve().parent
DATA = PROJECT / "outputs" / "door_v1"
SCENE_DATA = DATA.with_name("door_scenes_v1")
SCENE_VERSION = "door-rgbd-scenes-v1"
MULTI_DATA = DATA.with_name("door_handles_v2")
MULTI_VERSION = "door-handles-v2"
TRAIN_HEADROOM = 2 * GB


def storage_options(parser):
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--multi-handle", action="store_true")
    modes.add_argument("--legacy", action="store_true", help="使用原有单场景数据和断点")
    parser.add_argument("--max-gb", type=int, default=120, choices=range(1, 121),
                        metavar="1..120", help="整个项目的容量上限，十进制 GB")
    parser.add_argument("--reserve-gb", type=int, default=30, help="Ubuntu 系统盘保留空间，最低 30 GB")
    parser.add_argument("--plan", action="store_true", help="查看实际资源与计划")


def setup(args):
    args.out = MULTI_DATA if args.multi_handle else DATA if args.legacy else SCENE_DATA
    if args.reserve_gb < 30:
        raise ValueError("--reserve-gb 最低为 30 GB。")
    for path in (PROJECT, PROJECT / ".git", DATA, args.out.parent, args.out, args.out / "episodes", args.out / "full"):
        if path.is_symlink() or (path.exists() and path.stat().st_dev != Path("/").stat().st_dev):
            raise ValueError(f"项目、Git 和输出必须直接位于 Ubuntu 系统分区：{path}")
    if not (PROJECT / ".git").is_dir():
        raise ValueError("请从包含本地 .git 目录的项目运行，以便计入 Git 对象占用。")
    print(f"系统盘可用 {disk_free(PROJECT)/GB:.2f} GB，项目已用 {project_bytes()/GB:.2f} GB，"
          f"上限 {args.max_gb} GB，系统保留 {args.reserve_gb} GB，可用 RAM {available_ram()/GIB:.1f} GiB")


def project_bytes():
    # du counts allocated filesystem blocks, including hidden Git objects and the virtual environment.
    return int(subprocess.check_output(["du", "-sx", "-B1", PROJECT]).split()[0])


@contextmanager
def pipeline_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    # Reuse the pilot lock so older running collectors also protect the shared disk budget.
    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA / ".pipeline.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("已有采集或训练进程正在使用项目磁盘配额，请待其结束后运行。") from None
        yield


def available_ram():
    available = psutil.virtual_memory().available
    # On Linux, a process may have less headroom than reported by /proc/meminfo.
    cg = Path("/sys/fs/cgroup")
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        if line.startswith("0::"):
            directory = cg / line[3:].lstrip("/")
            for path in (directory, *directory.parents):
                if path == cg.parent:
                    break
                limit = path / "memory.max"
                if limit.exists() and (value := limit.read_text().strip()) != "max":
                    available = min(available, int(value) - int((path / "memory.current").read_text()))
    return max(available, 0)


def disk_free(path):
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free


def require_space(args, extra):
    if disk_free(args.out) < args.reserve_gb * GB + extra:
        raise ValueError(f"空间不足，系统盘需保留 {args.reserve_gb} GB，操作另需 {extra/GB:.2f} GB。")
    if project_bytes() + extra > args.max_gb * GB:
        raise ValueError(f"项目即将达到 {args.max_gb} GB 上限，已有完整文件可复用。")


def split_for(index):
    # Stable when extending a collection, including small pilot datasets.
    return {1: "val", 2: "test"}.get(index % 10, "train")


def protocol(index, legacy):
    position = index if legacy else index // 10 + index % 10
    return "early_pull" if position % 4 == 3 else "expert"


def episode_path(root, index):
    return root / "episodes" / f"ep_{index:06d}.h5"


def handle_placement(index, seed):
    # Independent balanced permutations per scene and 100-episode block.
    rng = np.random.default_rng([seed-index, index % 10, index // 1000])
    slot = index // 10 % 100
    grids = ((-40,-20,0,20,40), (-40,-20,0,20,40), (-20,-10,0,10,20), (-40,-20,0,20,40))
    return [int(rng.permutation(np.repeat(grid,20))[slot]) for grid in grids]


def collect_one(path, index, seed, args):
    from door_task import make_env
    from door_task.environment import TASK_STATE_FIELDS
    from door_task.scripted_policy import ScriptedDoorPolicy
    from door_task.sensors import training_observation

    scene = None if args.legacy else scene_for(index)
    placement = handle_placement(index, seed) if args.out == MULTI_DATA else None
    env = make_env(handle_height_offset=placement[3]/1000 if placement else None, scene=scene.name if scene else None, training_sensors=True, camera_obs=True, randomize_placement=True,
                   seed=seed, horizon=HORIZON)
    try:
        if placement:
            x, y, yaw, height = placement
            sampler = env.placement_initializer
            sampler.x_range = [(80+x)/1000]*2
            sampler.y_range = [y/1000]*2
            sampler.rotation = np.deg2rad(-90+yaw)
            scene = env.scene_config
        obs = env.reset()
        policy = ScriptedDoorPolicy(env, obs)
        variant = protocol(index, args.legacy)
        with h5py.File(path, "w", rdcc_nbytes=1024**2) as f:
            if placement:
                f.attrs.update(placement_xy_mm_yaw_deg_height_mm=placement,
                               initial_pregrasp_xyz_m=obs["handle_pos"] - .09*policy.grasp_rotation[:,2],
                               initial_grasp_rotation=policy.grasp_rotation,
                               hinge_xyz_m=policy.hinge, hinge_axis=policy.hinge_axis)
            if scene:
                f.attrs.update(scene=scene.name, scene_config=json.dumps(asdict(scene), sort_keys=True))
            f.attrs.update(version=MULTI_VERSION if placement else SCENE_VERSION if scene else VERSION, index=index, seed=seed,
                           split=scene.split if scene else split_for(index),
                           protocol=variant, control_hz=env.control_freq, randomize=True,
                           initial_handle_xyz_m=obs["handle_pos"], mechanism="downward_lever_slide_v1",
                           diagnostic_fields=json.dumps(TASK_STATE_FIELDS),
                           action_frame="world; normalized xyz, axis-angle, gripper")
            frames = f.create_group("obs")
            for key, value in training_observation(obs).items():
                arr = np.asarray(value)
                frames.create_dataset(key, shape=(HORIZON+1, *arr.shape),
                                      maxshape=(None, *arr.shape), dtype=arr.dtype,
                                      chunks=(1 if arr.ndim == 3 else 32, *arr.shape),
                                      compression="lzf", shuffle=arr.dtype.itemsize > 1)
                frames[key][0] = arr
            truth = f.create_dataset("diagnostics", (HORIZON+1, len(TASK_STATE_FIELDS)),
                                     maxshape=(None, len(TASK_STATE_FIELDS)), dtype="f4")
            truth[0] = obs["task_state"]
            actions = f.create_dataset("action", (HORIZON, 7), maxshape=(None, 7), dtype="f4")
            stages = f.create_dataset("stage", (HORIZON,), maxshape=(None,), dtype="S16")
            events = f.create_dataset("events", (HORIZON,), maxshape=(None,),
                                      dtype=h5py.string_dtype())
            probe_steps = 0
            for t in range(HORIZON):
                action = policy.action(obs)
                stage = policy.stage
                if variant == "early_pull" and stage == "turn" and probe_steps < 10:
                    # Attempt a gentle pull on the closed latch, then return control to the expert.
                    action = np.r_[-0.12 * policy.lever_axis, np.zeros(3), 1.0]
                    stage = "early_pull"
                    probe_steps += 1
                obs, _, done, info = env.step(action)
                actions[t], stages[t] = action, stage.encode()
                for key, value in training_observation(obs).items():
                    frames[key][t+1] = value
                truth[t+1] = obs["task_state"]
                events[t] = json.dumps([info["events"], info["physics_events"]])
                if t % 16 == 0 and disk_free(args.out) < args.reserve_gb * GB + 17 * FRAME_BOUND + TRAIN_HEADROOM:
                    raise ValueError("系统盘余量不足，已保留此前完成的回合。")
                if done or info["success"]:
                    break
            steps = t + 1
            for ds in (*frames.values(), truth):
                ds.resize(steps+1, axis=0)
            for ds in (actions, stages, events):
                ds.resize(steps, axis=0)
            f.attrs.update(steps=steps, success=bool(info["success"]),
                           stop="success" if info["success"] else "horizon")
    finally:
        env.close()


def episode_record(path, root):
    with h5py.File(path, "r") as f:
        legacy = root == DATA
        if f.attrs.get("version") != (MULTI_VERSION if root == MULTI_DATA else VERSION if legacy else SCENE_VERSION):
            raise ValueError(f"不支持的数据版本: {path}")
        n = int(f.attrs["steps"])
        if n < 3 or f["action"].shape != (n, 7) or any(
            ds.shape[0] != n + 1 for ds in (*f["obs"].values(), f["diagnostics"])
        ):
            raise ValueError(f"轨迹长度错误: {path}")
        row = {k: f.attrs[k] for k in ("index", "seed", "split", "protocol", "steps", "success")}
        index = int(row["index"])
        expected_split = split_for(index)
        if not legacy:
            scene = scene_for(index)
            row["scene"] = f.attrs["scene"]
            config = asdict(scene)
            if root == MULTI_DATA:
                placement = handle_placement(index, int(row["seed"]))
                np.testing.assert_array_equal(f.attrs["placement_xy_mm_yaw_deg_height_mm"], placement)
                config["height_offset"] = placement[3]/1000
                row.update(version=MULTI_VERSION, dx_mm=placement[0], dy_mm=placement[1],
                           yaw_deg=placement[2], height_mm=placement[3])
            if row["scene"] != scene.name or json.loads(f.attrs["scene_config"]) != config:
                raise ValueError(f"场景配置不匹配：{path}")
            expected_split = scene.split
        if path != episode_path(root, index) or row["split"] != expected_split:
            raise ValueError(f"回合编号或划分错误：{path}")
        return dict(path=str(path.relative_to(root)), **row)


def records(root):
    return [episode_record(path, root) for path in sorted((root / "episodes").glob("ep_*.h5"))]


def write_manifest(root, rows):
    temp = root / "manifest.csv.partial"
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(root / "manifest.csv")


def collect(args):
    directory = args.out / "episodes"
    directory.mkdir(exist_ok=True)
    rows = records(args.out)
    used = sum((args.out / row["path"]).stat().st_size for row in rows)
    for row in rows:
        if row["seed"] != args.seed + row["index"]:
            raise ValueError("已有数据与 --seed 不匹配，请使用采集时的起始种子。")
    for index in range(args.episodes):
        path = episode_path(args.out, index)
        if path.exists():
            continue
        temp = path.with_suffix(".h5.partial")
        # The directory lock ensures that an interrupted trial can be replaced safely.
        temp.unlink(missing_ok=True)
        upper = (HORIZON + 2) * FRAME_BOUND
        require_space(args, upper + TRAIN_HEADROOM)
        if available_ram() < GIB:
            raise ValueError("可用内存不足 1 GiB，暂停采集。")
        print(f"采集 {index+1}/{args.episodes}，seed={args.seed+index}，{protocol(index, args.legacy)}", flush=True)
        try:
            collect_one(temp, index, args.seed + index, args)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
        used += path.stat().st_size
        rows.append(episode_record(path, args.out))
        rows.sort(key=lambda row: row["index"])
        write_manifest(args.out, rows)
        print(f"已保存 {path.name}，数据共 {used/GIB:.3f} GiB")
    write_manifest(args.out, rows)


def inspect(args):
    require_space(args, 32 * 1024**2)
    from PIL import Image, ImageDraw
    rows = records(args.out)
    if not rows:
        raise ValueError("没有完整轨迹。请先运行 ./create_dataset.sh。")
    # Display a complete episode using at most 32 frames in memory.
    with h5py.File(args.out / rows[0]["path"], "r") as f:
        steps = int(f.attrs["steps"])
        times = f["obs/time_s"][:]
        if not np.allclose(np.diff(times), 1/f.attrs["control_hz"]):
            raise ValueError("传感器时间戳与控制周期不匹配")
        names = json.loads(f.attrs["diagnostic_fields"])
        frames = []
        for t in np.linspace(0, steps, min(32, steps+1), dtype=int):
            canvas = Image.new("RGB", (512, 292))
            for x, key in ((0, "pixels"), (256, "pixels_wrist")):
                canvas.paste(Image.fromarray(f[f"obs/{key}"][t]), (x, 0))
            state = f["diagnostics"][t]
            door, handle = np.rad2deg([state[names.index(k)] for k in ("door_angle","handle_angle")])
            pad = f["obs/fingerpad_normal_force"][t]
            cmd = f["action"][t, -1] if t < steps else None
            stage = f["stage"][t].decode() if t < steps else "end"
            draw = ImageDraw.Draw(canvas)
            draw.text((4,256), f"{times[t]:.2f}s  step {t}  {stage}  grip cmd {cmd}")
            draw.text((4,273), f"door {door:.1f} deg  lever {handle:.1f} deg  pads {pad[0]:.1f}/{pad[1]:.1f} N")
            frames.append(canvas)
        frames[0].save(args.out / "alignment.gif", save_all=True, append_images=frames[1:],
                       duration=max(50, int(1000*times[-1]/len(frames))), loop=0)
    print(f"已核对 {len(rows)} 个回合的数组长度；首回合时间轴预览 {args.out/'alignment.gif'}")


def remove_old_data():
    # Delete only known data artifacts. Keep model checkpoints and experiment reports.
    for root in (DATA, SCENE_DATA):
        if root.is_symlink() or (root / "episodes").is_symlink():
            raise ValueError(f"Refusing symlinked dataset: {root}")
        for pattern in ("episodes/ep_*.h5", "episodes/ep_*.h5.partial", "manifest.csv",
                        "manifest.csv.partial", "alignment.gif"):
            for path in root.glob(pattern):
                path.unlink()
    for directory, patterns in (("approach_pose", ("approach_frames*.h5","approach_labels*.h5","candidates_*.npz")),
                                ("branch_pilot", ("parent_*.h5","parent_*.partial"))):
        folder = DATA / directory
        if folder.is_symlink():
            raise ValueError(f"Refusing symlinked directory: {folder}")
        for pattern in patterns:
            for path in folder.glob(pattern):
                path.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    storage_options(parser)
    parser.add_argument("--episodes", type=int, default=1000, help="目标总回合数，含已有轨迹")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--inspect", action="store_true", help="只检查已有轨迹并生成回放")
    parser.add_argument("--replace-old-data", action="store_true")
    parser.add_argument("--explore-cache", action="store_true", help="生成离策略探索和恢复轨迹缓存")
    args = parser.parse_args()
    if args.replace_old_data and (not args.multi_handle or args.inspect or args.plan):
        parser.error("--replace-old-data requires --multi-handle collection")
    if args.episodes < 1 or args.seed < 0:
        parser.error("回合数必须为正，种子非负。")
    setup(args)
    if args.plan:
        rows = records(args.out)
        print(f"已有 {len(rows)} 条完整轨迹，目标 {args.episodes} 条，数据目录 {args.out}")
        if rows:
            avg = sum((args.out / row["path"]).stat().st_size for row in rows) / len(rows)
            print(f"按已有轨迹均值 {avg/10**6:.1f} MB 估算，目标数据约 {avg*args.episodes/GB:.1f} GB。")
        return
    with pipeline_lock(args.out):
        if args.replace_old_data:
            # Verify a complete new episode before freeing the legacy raw data.
            from copy import copy
            first = copy(args)
            first.episodes = 1
            collect(first)
            remove_old_data()
        if not args.inspect:
            collect(args)
        if args.explore_cache:
            from door_lewm import ensure_exploration_cache

            require_space(args, 2 * GB)
            print(f"探索轨迹缓存 {ensure_exploration_cache(args.out)}")
        inspect(args)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
