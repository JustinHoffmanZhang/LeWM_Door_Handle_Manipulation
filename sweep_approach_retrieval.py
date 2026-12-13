"""Paired pregrasp stress test with a frozen demonstration library. See --help."""
import argparse
import csv
from dataclasses import replace
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from approach_geometry_control import goal_bank
from branch_pilot import ROOT, model_cost
from door_task.environment import DoorHandleEnv
from door_task.scripted_policy import ScriptedDoorPolicy
from evaluate_approach_ranking import frame, pose_error

OUT = ROOT / "retrieval_sweep"
SEEDS = range(8300, 8308)
LEVELS = dict(x=(10,20,30,40,60), y=(10,20,30,40,60),
              yaw=(5,10,15,20,30), height=(10,15,20,25,30,40,60))
REFINEMENT = dict(x=(15,25,80), y=(15,25), yaw=(7,12), height=(17,18,19,21,22,23))
COMBOS = ((10,5,10),(20,10,20),(40,20,40))


class HeightEnv(DoorHandleEnv):
    def __init__(self, height):
        self.delta_height = height / 1000
        super().__init__(scene="door01", seed=8300, randomize_placement=False,
                         training_sensors=True, camera_obs=False, horizon=65)
        self.has_offscreen_renderer = True

    def _load_model(self):
        self.scene_config = replace(self.scene_config, height_offset=self.delta_height)
        super()._load_model()


def designs(i, refine=False):
    if not refine:
        yield "base", 0, (0,0,0,0)
    grid = REFINEMENT if refine else LEVELS
    for col,(axis,levels) in enumerate(grid.items()):
        for value in levels:
            for sign in (-1,1):
                delta = [0]*4
                delta[col] = sign*value
                yield axis, sign*value, delta
    if refine:
        return
    for level,(distance,yaw,height) in enumerate(COMBOS,1):
        dx = (1 if i & 1 else -1)*distance/np.sqrt(2)
        dy = (1 if i & 2 else -1)*distance/np.sqrt(2)
        yield "combined", level, (dx, dy, (1 if i & 4 else -1)*yaw,
                                  (1 if i.bit_count()%2 else -1)*height)


def reset(env, base, delta):
    x, y, yaw = base + np.asarray(delta[:3])
    sampler = env.placement_initializer
    sampler.x_range = [(80+x)/1000]*2
    sampler.y_range = [y/1000]*2
    sampler.rotation = np.deg2rad(-90+yaw)
    obs = env.reset()
    body = env.sim.model.body_name2id(env.door.root_body)
    np.testing.assert_allclose(env.sim.data.body_xpos[body][:2],
                               np.asarray(env.table_offset[:2]) + [(80+x)/1000, y/1000], atol=1e-8)
    actual_yaw = Rotation.from_matrix(env.sim.data.body_xmat[body].reshape(3,3)).as_euler("xyz",degrees=True)[2]
    np.testing.assert_allclose(actual_yaw,-90+yaw,atol=1e-7)
    return obs


@torch.inference_mode()
def run(shard, shards, refine):
    if not 0 <= shard < shards:
        raise ValueError("Expected 0 <= shard < shards")
    torch.set_num_threads(1)
    model = model_cost()
    bank, points, rotations, library_seeds = goal_bank()
    OUT.mkdir(parents=True,exist_ok=True)
    for i, seed in enumerate(SEEDS):
        if i%shards != shard:
            continue
        prefix = "refine" if refine else "seed"
        path = OUT/f"{prefix}_{seed}.csv"
        if path.exists():
            continue
        base = np.random.default_rng(seed).uniform([-10,-10,-np.rad2deg(.15)],
                                                  [10,10,np.rad2deg(.15)])
        rows = []
        env = None
        try:
            for axis,level,d in sorted(designs(i,refine), key=lambda c:c[2][3]):
                if env is None or env.delta_height != d[3]/1000:
                    if env is not None:
                        env.close()
                    env = HeightEnv(d[3])
                obs = reset(env,base,d)
                expert = ScriptedDoorPolicy(env,obs)
                initial_handle = obs["handle_pos"].copy()
                target = initial_handle - .09*expert.grasp_rotation[:,2]
                orientation = Rotation.from_matrix(expert.grasp_rotation)
                pos = np.linalg.norm(points-target, axis=1)*1000
                ang = (rotations * orientation.inv()).magnitude()*180/np.pi
                query = model.encode(frame(env)[None])[0].numpy()
                idx = int(np.square(bank-query).mean(1).argmin())
                row = dict(seed=seed,axis=axis,level=level,dx_mm=d[0],dy_mm=d[1],
                           dyaw_deg=d[2],dh_mm=d[3],base_x_mm=base[0],base_y_mm=base[1],
                           base_yaw_deg=base[2],handle_z=float(initial_handle[2]),
                           retrieved_seed=library_seeds[idx],retrieved_mm=pos[idx],
                           retrieved_deg=ang[idx],bank_has_goal=int(np.any((pos<=20)&(ang<=15))))
                for mode in ("visual","expert"):
                    if mode == "expert":
                        obs = reset(env,base,d)
                        np.testing.assert_allclose(obs["handle_pos"],initial_handle,atol=1e-10)
                        expert = ScriptedDoorPolicy(env,obs)
                    integral = np.zeros(3)
                    for _ in range(65):
                        if mode == "expert":
                            a = expert.action(obs)
                        else:
                            err = points[idx]-obs["robot0_eef_pos"]
                            integral = np.clip(integral+.08*err,-.045,.045)
                            wrist = Rotation.from_quat(obs["robot0_eef_quat_site"])
                            a = np.clip(np.r_[(1.4*err+integral)/.05,
                                              (rotations[idx]*wrist.inv()).as_rotvec()*4,-1],-1,1)
                        obs = env.step(a)[0]
                    p, angle = pose_error(env,expert,obs)
                    row[mode+"_mm"], row[mode+"_deg"] = float(p),float(np.rad2deg(angle))
                    row[mode+"_ok"] = int(p<=20 and np.rad2deg(angle)<=15)
                rows.append(row)
        finally:
            if env is not None:
                env.close()
        tmp = path.with_suffix(".partial.csv")
        with tmp.open("w") as f:
            writer = csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(path)
        print(f"Completed {seed}: {len(rows)} paired cases",flush=True)


def report():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    rows = []
    for i,seed in enumerate(SEEDS):
        for refine, prefix in ((False,"seed"), (True,"refine")):
            with (OUT/f"{prefix}_{seed}.csv").open() as f:
                group = list(csv.DictReader(f))
            expected = {(axis,level) for axis,level,_ in designs(i,refine)}
            assert {(r["axis"],int(r["level"])) for r in group} == expected and len(group)==len(expected)
            for row in group:
                assert int(row["seed"]) == seed
                assert abs(float(row["handle_z"])-1.075-float(row["dh_mm"])/1000) < 1e-8
            rows.extend(group)

    def count(data,key):
        return sum(int(r[key]) for r in data)

    def median(data,key):
        return float(np.median([float(r[key]) for r in data]))

    names = dict(x="世界 X 平移", y="世界 Y 平移", yaw="门框摆放偏航", height="把手安装高度")
    lines = ["# 单门视觉检索的范围测试", "",
             "冻结原有 800 条训练示范、固定相机、LeWM 编码器和末端反馈控制。8 个新基准摆放从原训练范围内抽取，种子 8300–8307。原采样器的 X、Y 均在中心 ±10 mm 内，门框偏航为 −90° ±8.59°，初始把手高度 1.075 m。下列偏移均叠加在每个基准摆放上。同一个基准的所有条件互相关联。", "",
             "每个场景分别运行视觉检索和真值脚本专家各 65 步。位置误差 ≤20 mm 且朝向误差 ≤15° 记为到位。库覆盖指原有示范中至少有一个目标同时满足初始预抓取位姿的两项容差；这是用仿真真值计算的事后诊断，控制器只看到首帧及自身位姿。", ""]
    base = [r for r in rows if r["axis"]=="base"]
    lines.append(f"原范围基线：视觉 {count(base,'visual_ok')}/8，专家 {count(base,'expert_ok')}/8。")
    lines.extend(["", "## 最先观察到的失效", "",
                  "按偏移绝对值从小到大查找第一个未能全部到位的档位，每个方向每档 8 个场景。最后全通过档和首个失败档之间的连续边界未测。", "",
                  "| 变化方向 | 前一个全通过档 | 首个失效档 | 视觉到位 | 专家到位 |",
                  "|---|---:|---:|---:|---:|"])
    for axis,name in names.items():
        for sign in (-1,1):
            last = 0
            for magnitude in sorted((*LEVELS[axis], *REFINEMENT[axis])):
                value = magnitude * sign
                data = [r for r in rows if r["axis"]==axis and int(r["level"])==value]
                if count(data,"visual_ok") < len(data):
                    unit = "°" if axis=="yaw" else " mm"
                    lines.append(f"| {name} {'负向' if sign<0 else '正向'} | {last}{unit} | {value}{unit} | {count(data,'visual_ok')}/8 | {count(data,'expert_ok')}/8 |")
                    break
                last=value
    fig, axs = plt.subplots(2,2,figsize=(10,6.7),sharey=True)
    for (axis,levels),ax,title in zip(LEVELS.items(),axs.flat,("World X","World Y","Frame yaw","Handle height")):
        lines.extend(["",f"## {names[axis]}","","| 偏移绝对值 | 负向到位 /8 | 正向到位 /8 | 专家 /16 | 库覆盖 /16 | 检索末端位置误差中位数 mm |",
                      "|---:|---:|---:|---:|---:|---:|"])
        levels = sorted((*levels,*REFINEMENT[axis]))
        subsets = []
        for level in levels:
            data = [r for r in rows if r["axis"]==axis and abs(int(r["level"]))==level]
            neg = [r for r in data if int(r["level"])<0]
            pos = [r for r in data if int(r["level"])>0]
            subsets.append((level,neg,pos))
            lines.append(f"| {level}{'°' if axis=='yaw' else ' mm'} | {count(neg,'visual_ok')} | {count(pos,'visual_ok')} | {count(data,'expert_ok')} | {count(data,'bank_has_goal')} | {median(data,'visual_mm'):.1f} |")
        for sign,label,color in [(1,"Negative offset","#c4552a"),(2,"Positive offset","#216d9d")]:
            xs = [0]+list(levels)
            ys = [count(base,"visual_ok")]+[count(s[sign],"visual_ok") for s in subsets]
            ax.plot(xs,np.array(ys)*12.5,"o-",label=label,color=color)
        ax.set_title(title)
        ax.set_xlabel("Offset magnitude ("+("degrees" if axis=="yaw" else "mm")+")")
        ax.set_ylim(-4,104)
        ax.grid(alpha=.2)
    axs[0,0].legend(fontsize=8)
    for ax in axs[:,0]:
        ax.set_ylabel("Pregrasp success (%)")
    fig.tight_layout()
    fig.savefig(OUT/"success_curves.png", dpi=165)
    plt.close(fig)
    lines.extend(["","## 组合变化","","平移沿对角线；表中数值为水平合位移。八个基准分配不同变化方向，每个基准每档一个组合。", "",
                  "| 水平平移 / 偏航 / 高度 | 视觉 /8 | 专家 /8 | 库覆盖 /8 | 位置误差中位数 mm |","|---|---:|---:|---:|---:|"])
    for i,(d,y,h) in enumerate(COMBOS,1):
        data=[r for r in rows if r["axis"]=="combined" and int(r["level"])==i]
        lines.append(f"| {d} mm / {y}° / {h} mm | {count(data,'visual_ok')} | {count(data,'expert_ok')} | {count(data,'bank_has_goal')} | {median(data,'visual_mm'):.1f} |")
    misses=[r for r in rows if not int(r["visual_ok"])]
    lines.extend(["",f"共 {len(rows)} 个场景、{2*len(rows)} 条闭环轨迹。视觉失败 {len(misses)} 次，其中 {len(misses)-count(misses,'bank_has_goal')} 次库内没有满足初始位姿双容差的目标。", "",
                  "复现命令（项目根目录，使用原权重和 approach_pose 缓存）", "",
                  "```bash","export PYTHONPATH=. MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1",
                  ".venv/bin/python sweep_approach_retrieval.py",".venv/bin/python sweep_approach_retrieval.py --refine",".venv/bin/python sweep_approach_retrieval.py --report","```","",
                  "每种子一个 CSV，保留基准与偏移、所选示范、库覆盖、检索目标及实测末端误差。运行会跳过已完成的种子文件。"])
    (OUT/"report.md").write_text("\n".join(lines)+"\n")
    with (OUT/"all_cases.csv").open("w") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--shards",type=int,default=1)
    parser.add_argument("--refine",action="store_true")
    parser.add_argument("--report",action="store_true")
    args = parser.parse_args()
    if args.report:
        report()
    else:
        run(args.shard,args.shards,args.refine)
