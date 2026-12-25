"""Create or extend local door datasets on the project disk or a user-selected volume."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
import csv
import fcntl
from functools import lru_cache
from itertools import islice
import json
from multiprocessing import get_context
import os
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
# 192 KiB of RGB8, plus gzip expansion, telemetry, events and HDF5 overhead.
WRIST_FRAME_BOUND = 208 * 1024
GB = 10**9
PROJECT = Path(__file__).resolve().parent
DATA = PROJECT / "outputs" / "door_v1"
SCENE_DATA = DATA.with_name("door_scenes_v1")
SCENE_VERSION = "door-rgbd-scenes-v1"
MULTI_DATA = DATA.with_name("door_handles_v2")
MULTI_VERSION = "door-handles-v2"
JAKA_DATA = DATA.with_name("door_jaka_v1")
JAKA_VERSION = "door-jaka-right-v1"
JAKA_V2_DATA = PROJECT / "outputs" / "door_jaka_v2"
JAKA_ZU5_DATA = PROJECT / "outputs" / "door_jaka_zu5_v2"
PANDA_V2_DATA = PROJECT / "outputs" / "door_panda_v2"
JAKA_V2_VERSION = "door-jaka-right-v2"
DATASET_VERSIONS = {DATA: VERSION, SCENE_DATA: SCENE_VERSION, MULTI_DATA: MULTI_VERSION,
                    JAKA_DATA: JAKA_VERSION, JAKA_V2_DATA: JAKA_V2_VERSION}
JAKA_V2_ENV_OPTIONS = dict(door_hand="right", right_base_layout="hinge_side",
                           wrist_gaze_init=True, compliant_osc=True)
JAKA_ENV_OPTIONS = dict(door_hand="right", wrist_gaze_init=True)
TRAIN_HEADROOM = 2 * GB


def storage_options(parser):
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--multi-handle", action="store_true")
    modes.add_argument("--legacy", action="store_true", help="使用原有单场景数据和断点")
    modes.add_argument("--jaka-preset", "--jaka", action="store_true", help="使用右侧门把手和腕部相机初始姿态")
    modes.add_argument("--jaka-v2", action="store_true", help="右门铰链侧布局、柔顺控制和腕部 RGB-D")
    parser.add_argument("--data-root", type=Path, help="自定义数据目录（可跨盘）")
    parser.add_argument("--max-gb", type=int, default=120,
                        help="项目或自定义数据目录的容量上限，十进制 GB（默认 120）")
    parser.add_argument("--reserve-gb", type=int, default=30, help="数据盘保留空间（默认 30 GB，项目模式最低 30 GB）")
    parser.add_argument("--plan", action="store_true", help="查看实际资源与计划")


def setup(args):
    if getattr(args, "jaka_v2", False):
        args.preset = JAKA_V2_DATA
    elif args.jaka_preset:
        args.preset = JAKA_DATA
    else:
        args.preset = MULTI_DATA if args.multi_handle else DATA if args.legacy else SCENE_DATA
    args.out = args.preset
    if args.preset == JAKA_V2_DATA and hasattr(args, "robot"):
        args.out = JAKA_ZU5_DATA if args.robot == "JakaZu5" else PANDA_V2_DATA
    if args.max_gb < 1:
        raise ValueError("--max-gb 必须为正。")
    if getattr(args, "data_root", None) is not None:
        args.out = args.data_root.expanduser().resolve()
        if args.out in DATASET_VERSIONS and args.out != args.preset:
            raise ValueError("数据目录与选择的采集模式不匹配。")
        if args.reserve_gb < 0:
            raise ValueError("--reserve-gb 必须非负。")
        for name in ("episodes", "manifest.csv.partial", "alignment.gif", ".pipeline.lock", "full"):
            if (args.out / name).is_symlink():
                raise ValueError(f"拒绝写入符号链接：{args.out / name}")
        print(f"数据盘可用 {disk_free(args.out)/GB:.2f} GB，数据目录 {args.out}")
        return
    if args.max_gb > 120:
        raise ValueError("项目容量上限为 120 GB，可用 --data-root 指定独立数据目录。")
    if args.reserve_gb < 30:
        raise ValueError("--reserve-gb 最低为 30 GB。")
    for path in (PROJECT, PROJECT / ".git", DATA, args.out.parent, args.out, args.out / "episodes", args.out / "full"):
        if path.is_symlink() or (path.exists() and path.stat().st_dev != Path("/").stat().st_dev):
            raise ValueError(f"项目、Git 和输出必须直接位于 Ubuntu 系统分区：{path}")
    if not (PROJECT / ".git").is_dir():
        raise ValueError("请从包含本地 .git 目录的项目运行，以便计入 Git 对象占用。")
    print(f"系统盘可用 {disk_free(PROJECT)/GB:.2f} GB，项目已用 {project_bytes()/GB:.2f} GB，"
          f"上限 {args.max_gb} GB，系统保留 {args.reserve_gb} GB，可用 RAM {available_ram()/GIB:.1f} GiB")


def project_bytes(root=PROJECT):
    # du counts allocated filesystem blocks, including hidden Git objects and the virtual environment.
    return int(subprocess.check_output(["du", "-sx", "-B1", root]).split()[0])


@contextmanager
def pipeline_lock(root, *, local=False):
    root.mkdir(parents=True, exist_ok=True)
    # Reuse the pilot lock so older running collectors also protect the shared disk budget.
    lock_root = root if local or root not in DATASET_VERSIONS else DATA
    lock_root.mkdir(parents=True, exist_ok=True)
    with (lock_root / ".pipeline.lock").open("a") as lock:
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
        raise ValueError(f"空间不足，数据盘需保留 {args.reserve_gb} GB，操作另需 {extra/GB:.2f} GB。")
    used = project_bytes(args.out) if getattr(args, "data_root", None) is not None else project_bytes()
    if used + extra > args.max_gb * GB:
        raise ValueError(f"项目即将达到 {args.max_gb} GB 上限，已有完整文件可复用。")


def split_for(index):
    # Stable when extending a collection, including small pilot datasets.
    return {1: "val", 2: "test"}.get(index % 10, "train")


def protocol(index, legacy):
    position = index if legacy else index // 10 + index % 10
    return "early_pull" if position % 4 == 3 else "expert"


def episode_path(root, index):
    return root / "episodes" / f"ep_{index:06d}.h5"


@lru_cache(maxsize=32)
def _placement_block(base_seed, scene, block):
    # Each scene reuses the same four permutations for 100 episodes.
    rng = np.random.default_rng([base_seed, scene, block])
    grids = ((-40,-20,0,20,40), (-40,-20,0,20,40), (-20,-10,0,10,20), (-40,-20,0,20,40))
    return [rng.permutation(np.repeat(grid, 20)) for grid in grids]


def handle_placement(index, seed):
    permutations = _placement_block(seed - index, index % 10, index // 1000)
    return [int(values[index // 10 % 100]) for values in permutations]


def collection_options(args):
    # The preset determines the data schema even when the destination is moved.
    preset = getattr(args, "preset", args.out)
    options = dict(JAKA_V2_ENV_OPTIONS if preset == JAKA_V2_DATA else
                   JAKA_ENV_OPTIONS if preset == JAKA_DATA else {})
    options["robot"] = getattr(args, "robot", "Panda")
    options.setdefault("right_base_layout", "legacy")
    options.setdefault("compliant_osc", False)
    options["camera_depths"] = preset != JAKA_DATA
    for name in ("right_base_layout", "compliant_osc", "camera_depths"):
        if getattr(args, name, None) is not None:
            options[name] = getattr(args, name)
    return options


def frame_bound(args):
    if getattr(args, "preset", args.out) in (JAKA_DATA, JAKA_V2_DATA):
        return WRIST_FRAME_BOUND + (256 * 256 * 4 if collection_options(args)["camera_depths"] else 0)
    return FRAME_BOUND


def peak_wrench(frames, robot):
    from robot_hal import _external_wrench

    mass = 0.52
    if robot == "JakaZu5":
        from door_task.jaka_robot import JAKA_TOOL_MASS_KG
        mass = JAKA_TOOL_MASS_KG
    force = torque = 0.
    for frame in frames:
        external, _ = _external_wrench(frame["wrist_wrench"], frame["proprio"], mass, 0.)
        if not np.isfinite(external).all():
            return dict(max_force_n=float("inf"), max_torque_nm=float("inf"))
        force = max(force, float(np.linalg.norm(external[:3])))
        torque = max(torque, float(np.linalg.norm(external[3:])))
    return dict(max_force_n=force, max_torque_nm=torque)


def collect_one(path, index, seed, args):
    retries = args.max_retries if getattr(args, "quality_filter", False) else 0
    for retry in range(retries + 1):
        _collect_attempt(path, index, seed + retry * 100_000, args, placement_seed=seed)
        if not getattr(args, "quality_filter", False):
            return
        with h5py.File(path, "r+") as episode:
            attrs = episode.attrs
            passed = bool(attrs["success"] and attrs["max_force_n"] <= args.max_force_filter
                          and attrs["max_torque_nm"] <= args.max_torque_filter)
            attrs.update(quality_passed=passed, retries=retry)
            if passed:
                return
    # Preserve the slot and actual outcome for audits and held-out testing.
    print(f"Episode {index} failed quality checks after {retries} retries", flush=True)


def _collect_attempt(path, index, seed, args, *, placement_seed):
    from door_task import make_env
    from door_task.environment import TASK_STATE_FIELDS, camera_observation
    from door_task.scripted_policy import ScriptedDoorPolicy

    scene = None if args.legacy else scene_for(index)
    preset = getattr(args, "preset", args.out)
    wrist_only = preset in (JAKA_DATA, JAKA_V2_DATA)
    placement = handle_placement(index, placement_seed) if wrist_only or preset == MULTI_DATA else None
    env_options = collection_options(args)
    bound = frame_bound(args)

    wrench_frames = []

    def observe(obs):
        sample = camera_observation(obs)
        wrench_frames.append(dict(proprio=sample["proprio"], wrist_wrench=sample["wrist_wrench"]))
        # Older dual-camera episodes use H x W x 1. Preserve that default.
        if (not wrist_only and getattr(args, "camera_depths", None) is True
                and sample["depth_m_wrist"].ndim == 3):
            sample["depth_m_wrist"] = sample["depth_m_wrist"].squeeze(-1)
        return sample

    env = make_env(handle_height_offset=placement[3]/1000 if placement else None,
                   scene=scene.name if scene else None, training_sensors=True, camera_obs=True,
                   randomize_placement=True, seed=seed, horizon=HORIZON, wrist_only=wrist_only, **env_options)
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
            f.attrs.update(env_options)
            if placement:
                f.attrs.update(placement_xy_mm_yaw_deg_height_mm=placement,
                               initial_pregrasp_xyz_m=obs["handle_pos"] - .09*policy.grasp_rotation[:,2],
                               initial_grasp_rotation=policy.grasp_rotation,
                               hinge_xyz_m=policy.hinge, hinge_axis=policy.hinge_axis)
            if scene:
                f.attrs.update(scene=scene.name, scene_config=json.dumps(asdict(scene), sort_keys=True))
            f.attrs.update(version=DATASET_VERSIONS.get(preset, SCENE_VERSION), index=index, seed=seed,
                           placement_seed=placement_seed, split=scene.split if scene else split_for(index),
                           protocol=variant, control_hz=env.control_freq, randomize=True,
                           initial_handle_xyz_m=obs["handle_pos"], mechanism="downward_lever_slide_v1",
                           diagnostic_fields=json.dumps(TASK_STATE_FIELDS),
                           action_frame="world; normalized xyz, axis-angle, gripper")
            frames = f.create_group("obs")
            streams = {}
            for key, value in observe(obs).items():
                arr = np.asarray(value)
                compression = (dict(compression="gzip", compression_opts=4)
                               if wrist_only and key == "pixels_wrist" else dict(compression="lzf"))
                if key == "depth_m_wrist":
                    compression = {}
                stream = frames.create_dataset(key, shape=(HORIZON+1, *arr.shape),
                                               maxshape=(None, *arr.shape), dtype=arr.dtype,
                                               chunks=(1 if arr.ndim >= 2 else 32, *arr.shape),
                                               shuffle=bool(compression) and arr.dtype.itemsize > 1, **compression)
                stream[0] = arr
                streams[key] = stream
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
                    if policy.smooth_align and probe_steps == 10:
                        # Resume the turn ramp from rest after ten overridden commands.
                        policy.stage_steps = 0
                        policy.integral.fill(0)
                obs, _, done, info = env.step(action)
                actions[t], stages[t] = action, stage.encode()
                for key, value in observe(obs).items():
                    streams[key][t+1] = value
                truth[t+1] = obs["task_state"]
                events[t] = json.dumps([info["events"], info["physics_events"]])
                if t % 16 == 0 and disk_free(args.out) < args.reserve_gb * GB + 17 * bound + TRAIN_HEADROOM:
                    raise ValueError("数据盘余量不足，已保留此前完成的回合。")
                if done or info["success"]:
                    break
            steps = t + 1
            for ds in (*streams.values(), truth):
                ds.resize(steps+1, axis=0)
            for ds in (actions, stages, events):
                ds.resize(steps, axis=0)
            f.attrs.update(steps=steps, success=bool(info["success"]), **peak_wrench(wrench_frames, env_options["robot"]),
                           stop="success" if info["success"] else "horizon")
    finally:
        env.close()


def episode_record(path, root, *, partial=False, options=None):
    with h5py.File(path, "r") as f:
        attrs = f.attrs
        version = DATASET_VERSIONS.get(root, attrs.get("version"))
        legacy = version == VERSION
        if version not in DATASET_VERSIONS.values() or attrs.get("version") != version:
            raise ValueError(f"不支持的数据版本: {path}")
        if version in (JAKA_VERSION, JAKA_V2_VERSION) and any(
                attrs.get(key) != value for key, value in JAKA_ENV_OPTIONS.items()):
            raise ValueError(f"JAKA 环境配置不匹配：{path}")
        if options is not None:
            defaults = dict(robot="Panda", right_base_layout="legacy", compliant_osc=False, camera_depths=version != JAKA_VERSION)
            if any(attrs.get(k, defaults.get(k)) != v for k, v in options.items()):
                raise ValueError(f"已有回合与采集配置不匹配：{path}")
        row = {k: attrs[k] for k in ("index", "seed", "split", "protocol", "steps", "success")}
        row.update(robot=str(attrs.get("robot", "Panda")), placement_seed=int(attrs.get("placement_seed", row["seed"])),
                   max_force_n=attrs.get("max_force_n"), max_torque_nm=attrs.get("max_torque_nm"),
                   retries=int(attrs.get("retries", 0)), quality_passed=attrs.get("quality_passed"))
        n = int(row["steps"])
        # Read metadata only. Constructing high-level Dataset objects for every
        # sensor adds significant contention on h5py's process-wide lock.
        obs = f["obs"]
        if version == JAKA_V2_VERSION and not attrs.get("camera_depths", False):
            raise ValueError(f"JAKA v2 缺少深度数据：{path}")
        if version in (JAKA_VERSION, JAKA_V2_VERSION):
            depth = obs.get("depth_m_wrist")
            enabled = attrs.get("camera_depths", version == JAKA_V2_VERSION)
            if enabled != (depth is not None) or (depth is not None and (
                    depth.shape != (n + 1, 256, 256) or depth.dtype != np.float32)):
                raise ValueError(f"腕部深度格式不匹配：{path}")
        if (n < 3 or h5py.h5d.open(f.id, b"action").shape != (n, 7)
                or h5py.h5d.open(f.id, b"diagnostics").shape[0] != n + 1
                or any(h5py.h5d.open(obs.id, name).shape[0] != n + 1 for name in obs.id)):
            raise ValueError(f"轨迹长度错误: {path}")
        index = int(row["index"])
        expected_split = split_for(index)
        if not legacy:
            scene = scene_for(index)
            row["scene"] = attrs["scene"]
            config = asdict(scene)
            if version in (MULTI_VERSION, JAKA_VERSION, JAKA_V2_VERSION):
                placement = handle_placement(index, row["placement_seed"])
                if not np.array_equal(attrs["placement_xy_mm_yaw_deg_height_mm"], placement):
                    raise ValueError(f"把手位置不匹配：{path}")
                config["height_offset"] = placement[3]/1000
                row.update(version=version, dx_mm=placement[0], dy_mm=placement[1],
                           yaw_deg=placement[2], height_mm=placement[3])
            if row["scene"] != scene.name or json.loads(attrs["scene_config"]) != config:
                raise ValueError(f"场景配置不匹配：{path}")
            expected_split = scene.split
        final = path.with_suffix("") if partial else path
        if final != episode_path(root, index) or row["split"] != expected_split:
            raise ValueError(f"回合编号或划分错误：{path}")
        return dict(path=str(final.relative_to(root)), **row)


def records(root, *, args=None):
    options = None
    if args is not None:
        options = collection_options(args)
        options["version"] = DATASET_VERSIONS.get(getattr(args, "preset", root), SCENE_VERSION)

    paths = sorted((root / "episodes").glob("ep_*.h5"))
    if len(paths) > 64:
        with ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 4)) as pool:
            return list(pool.map(lambda path: episode_record(path, root, options=options), paths))
    return [episode_record(path, root, options=options) for path in paths]


def write_manifest(root, rows):
    temp = root / "manifest.csv.partial"
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(root / "manifest.csv")


def collect(args):
    directory = args.out / "episodes"
    directory.mkdir(parents=True, exist_ok=True)
    rows = records(args.out, args=args)
    used = sum((args.out / row["path"]).stat().st_size for row in rows)
    for row in rows:
        if row.get("placement_seed", row["seed"]) != args.seed + row["index"]:
            raise ValueError("已有数据与 --seed 不匹配，请使用采集时的起始种子。")

    missing = [index for index in range(args.episodes) if not episode_path(args.out, index).exists()]
    saved = args.episodes - len(missing)
    unsaved = 0
    progress_interval = 1 if args.episodes <= 1000 else 25

    def flush_manifest():
        nonlocal unsaved
        rows.sort(key=lambda row: row["index"])
        write_manifest(args.out, rows)
        unsaved = 0

    def finish(temp):
        nonlocal used, saved, unsaved
        row = episode_record(temp, args.out, partial=True)
        path = args.out / row["path"]
        size = temp.stat().st_size
        temp.replace(path)
        rows.append(row)
        unsaved += 1
        used += size
        saved += 1
        if unsaved >= 50:
            flush_manifest()
        if saved % progress_interval == 0 or saved == args.episodes:
            print(f"已保存 {saved}/{args.episodes}，数据共 {used/GIB:.3f} GiB", flush=True)

    workers = min(args.workers, len(missing))
    if not workers:
        write_manifest(args.out, rows)
        return
    upper = (HORIZON + 2) * frame_bound(args)
    executor = (ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"))
                if workers > 1 else nullcontext())
    indices = iter(missing)
    partials = set()
    futures = {}
    error = None
    try:
        with executor as pool:
            while True:
                batch = [] if error is not None else list(islice(indices, workers - len(futures)))
                if not batch and not futures:
                    break
                paths = [episode_path(args.out, index).with_suffix(".h5.partial") for index in batch]
                if batch:
                    for temp in paths:
                        temp.unlink(missing_ok=True)
                    require_space(args, (len(futures) + len(batch)) * upper + TRAIN_HEADROOM)
                    if available_ram() < GIB:
                        raise ValueError("可用内存不足 1 GiB，暂停采集。")
                for index, temp in zip(batch, paths):
                    partials.add(temp)
                    seed = args.seed + index
                    if pool is None:
                        collect_one(temp, index, seed, args)
                        finish(temp)
                        partials.remove(temp)
                    else:
                        futures[pool.submit(collect_one, temp, index, seed, args)] = temp
                if futures:
                    completed, _ = wait(futures, return_when=FIRST_COMPLETED)
                    for future in completed:
                        temp = futures.pop(future)
                        failure = future.exception()
                        if failure is None:
                            finish(temp)
                            partials.remove(temp)
                        elif error is None:
                            error = failure
            if error is not None:
                raise error
    finally:
        if unsaved:
            flush_manifest()
        # The executor has stopped writing before interrupted episodes are removed.
        for temp in partials:
            temp.unlink(missing_ok=True)


def inspect(args):
    require_space(args, 32 * 1024**2)
    from PIL import Image, ImageDraw
    rows = records(args.out, args=args)
    if not rows:
        raise ValueError("没有完整轨迹。请先运行 ./create_dataset.sh。")
    # Display a complete episode using at most 32 frames in memory.
    with h5py.File(args.out / rows[0]["path"], "r") as f:
        steps = int(f.attrs["steps"])
        times = f["obs/time_s"][:]
        if not np.allclose(np.diff(times), 1/f.attrs["control_hz"]):
            raise ValueError("传感器时间戳与控制周期不匹配")
        names = json.loads(f.attrs["diagnostic_fields"])
        cameras = [f["obs/pixels_wrist"]]
        if "obs/pixels" in f:
            cameras.insert(0, f["obs/pixels"])
        frames = []
        for t in np.linspace(0, steps, min(32, steps+1), dtype=int):
            canvas = Image.new("RGB", (256 * len(cameras), 292))
            for column, camera in enumerate(cameras):
                canvas.paste(Image.fromarray(camera[t]), (256 * column, 0))
            state = f["diagnostics"][t]
            door, handle = np.rad2deg([state[names.index(k)] for k in ("door_angle","handle_angle")])
            pad = f["obs/fingerpad_normal_force"][t]
            cmd = format(f["action"][t, -1], ".2g") if t < steps else "-"
            stage = f["stage"][t].decode() if t < steps else "end"
            draw = ImageDraw.Draw(canvas)
            draw.text((4,256), f"{times[t]:.2f}s  #{t}  {stage}  grip {cmd}")
            draw.text((4,273), f"Door {door:.1f}°  lever {handle:.1f}°  pads {pad[0]:.1f}/{pad[1]:.1f} N")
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
    parser.add_argument("--robot", choices=("Panda", "JakaZu5"), default="Panda")
    parser.add_argument("--quality-filter", action="store_true")
    parser.add_argument("--max-force-filter", type=float, default=42.)
    parser.add_argument("--max-torque-filter", type=float, default=11.)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--right-base-layout", choices=("legacy", "hinge_side"))
    parser.add_argument("--compliant-osc", action="store_true", default=None)
    parser.add_argument("--camera-depths", action=argparse.BooleanOptionalAction)
    parser.add_argument("--episodes", type=int, default=1000, help="目标总回合数，含已有轨迹")
    parser.add_argument("--workers", type=int, default=1, help="并行采集进程数")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--inspect", action="store_true", help="只检查已有轨迹并生成回放")
    parser.add_argument("--replace-old-data", action="store_true")
    parser.add_argument("--explore-cache", action="store_true", help="生成离策略探索和恢复轨迹缓存")
    args = parser.parse_args()
    if args.jaka_v2 and args.camera_depths is False:
        parser.error("--jaka-v2 requires wrist depth")
    if args.data_root is not None and args.replace_old_data:
        parser.error("--replace-old-data cannot be used with --data-root")
    if args.max_retries < 0 or any(not np.isfinite(v) or v < 0 for v in
                                   (args.max_force_filter, args.max_torque_filter)):
        parser.error("Quality thresholds and retry count must be finite and nonnegative.")
    if args.replace_old_data and (not args.multi_handle or args.inspect or args.plan):
        parser.error("--replace-old-data requires --multi-handle collection")
    if min(args.episodes, args.workers) < 1 or args.seed < 0:
        parser.error("回合数和进程数必须为正，种子非负。")
    setup(args)
    if args.plan:
        rows = records(args.out, args=args)
        print(f"已有 {len(rows)} 条完整轨迹，目标 {args.episodes} 条，采集进程 {args.workers}，数据目录 {args.out}")
        if rows:
            avg = sum((args.out / row["path"]).stat().st_size for row in rows) / len(rows)
            print(f"按已有轨迹均值 {avg/10**6:.1f} MB 估算，目标数据约 {avg*args.episodes/GB:.1f} GB。")
        return
    with pipeline_lock(args.out, local=args.data_root is not None):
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
            env_options = collection_options(args)
            env_options.update(wrist_only=args.preset in (JAKA_DATA, JAKA_V2_DATA), workers=args.workers)
            print(f"探索轨迹缓存 {ensure_exploration_cache(args.out, **env_options)}")
        inspect(args)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
