"""Verify the fixed splits and generate the approach pilot report from the saved artifacts."""
import json

import h5py
import numpy as np

from branch_pilot import KINDS, NEW_SEEDS, ROOT, parent_rows
from evaluate_approach_ranking import load_ranking_report

MODES = {"image": "整图 CEM", "old": "原位姿头 CEM", "demo_control": "等量专家帧 CEM",
         "observed": "观测分岔头 CEM", "mixed": "观测＋预测分岔头 CEM",
         "fixed_goal": "固定目标＋末端反馈", "visual_goal": "视觉检索目标＋末端反馈", "expert": "脚本专家"}


def closed(mode, seeds, planner):
    path = ROOT / "icem" if planner == "icem" and mode in PLANNED else ROOT
    rows = [json.loads((path/f"approach_{seed}_{mode}.json").read_text()) for seed in seeds]
    assert all(len(r["trace"]) == 65 and r["seed"] == s and r["start"] == mode for s,r in zip(seeds,rows))
    return (sum(r["reached"] for r in rows), np.mean([r["pregrasp_mm"] for r in rows]),
            np.mean([r["pregrasp_deg"] for r in rows]))


PLANNED = {"image", "old", "demo_control", "observed", "mixed"}


def main():
    planner = "icem" if (ROOT/"icem").is_dir() else "cem"
    rank = json.loads((ROOT/"ranking.json").read_text())
    test_seeds = {w["seed"] for w in load_ranking_report()["windows"]}
    for row in parent_rows():
        seed = int(row["seed"])
        assert seed not in test_seeds and seed not in range(7200,7224)
        with h5py.File(ROOT/f"parent_{seed}.h5") as f:
            assert f.attrs["parent"] == row["path"] and f.attrs["split"] == row["split"]
            assert len(f) == 3
            for stage in f.values():
                assert set(stage) == set(KINDS)
                for g in stage.values():
                    assert g["pixels"].shape == (13,256,256,3) and g["actions"].shape == (10,7)
                    assert g["labels"].shape == (10,2) and np.isfinite(g["labels"][:]).all()
                    assert g["observed"].shape == g["predicted"].shape == (10,192)
    lines = [
        "# 单门预抓取可行性实验", "",
        "本实验只评价接近阶段。闭环第 65 步的位置误差 ≤20 mm 且朝向误差 ≤15° 计作到位。", "",
        "## 五步动作排序", "",
        "训练和验证使用不同的 20 和 6 条父轨迹。每条从三个状态分出八种动作，前五步探索，后五步由脚本专家纠偏。"
        "每条分支保留父回合、起始步、动作、RGB、冻结观测特征、预测特征和真实位姿误差。"
        "三种新头使用相同的训练样本数和验证分岔；观测头与混合头各有一半样本来自原训练示范。"
        "预测特征由冻结 LeWM 滚动产生，每五步用真实历史重新初始化。", "",
        "沿用 9 个测试父回合的 27 个固定窗口，各有 13 条候选。以下使用预测的第五步评分。", "",
        "| 评分 | 靠近目标 /27 | 选中位姿最优 /27 | 平均秩相关 |",
        "|---|---:|---:|---:|"]
    base = json.loads((ROOT.parent/"approach_pose/pose_head_results.json").read_text())["ranking"]["summary"]
    variants = [("整图 CEM",base["old_predicted"]),("原位姿头",base["predicted"])]
    variants.extend((MODES[k],v["ranking"]["summary"]["predicted"]) for k,v in rank["heads"].items())
    for name,m in variants:
        lines.append(f'| {name} | {m["closer_count"]} | {m["best_pose_count"]} | {m["rho"]:.3f} |')
    lines.extend(["", "## 候选末态上的评分误差", "",
                  "将预测头输出与模拟器真实末态位姿误差比较，数值为 351 条候选上的平均绝对误差。", "",
                  "| 训练方式 | 真实第五帧 mm / ° | 预测第五步 mm / ° |",
                  "|---|---:|---:|"])
    previous = json.loads((ROOT.parent/"approach_pose/pose_head_results.json").read_text())
    errors = [("原位姿头", previous["ranking"]["candidate_mae"])]
    errors.extend((MODES[k],v["ranking"]["candidate_mae"]) for k,v in rank["heads"].items())
    for name,e in errors:
        p,a = e["observed"]
        q,b = e["predicted"]
        lines.append(f"| {name} | {p:.2f} / {a:.2f} | {q:.2f} / {b:.2f} |")
    for title, modes, seeds in [
        ("四个新种子的配对闭环对照", MODES, NEW_SEEDS),
        ("另外二十个新种子的几何控制对照", ["fixed_goal","visual_goal"],range(7204,7224))]:
        lines.extend(["",f"## {title}","","| 方法 | 到位 | 平均位置误差 mm | 平均朝向误差 ° |","|---|---:|---:|---:|"])
        for mode in modes:
            n,pos,ang = closed(mode,seeds,planner)
            label = MODES[mode].replace("CEM", "iCEM") if planner == "icem" else MODES[mode]
            lines.append(f"| {label} | {n}/{len(seeds)} | {pos:.2f} | {ang:.2f} |")
    lines.extend(["","几何控制仅用训练示范第 65 步的实际末端位姿作为近似目标。固定组用训练均值，视觉组按首帧 LeWM 特征选择最近的训练示范。两组每步都用夹爪本体位姿做反馈，不向控制器提供仿真把手位置。这个对照改变了控制方法，不能把其全部收益归因于分岔数据。", "",
                  "## 复现", "", "在项目根目录使用原单门数据、已有 approach_pose 缓存和权重。命令使用 Bash。", "",
                  "```bash","export MUJOCO_GL=egl PYTHONPATH=. OPENBLAS_NUM_THREADS=1",
                  ".venv/bin/python branch_pilot.py collect",".venv/bin/python branch_pilot.py fit",
                  "for mode in image old demo_control observed mixed expert; do",
                  '  .venv/bin/python branch_closed_loop.py "$mode"', "done",
                  ".venv/bin/python approach_geometry_control.py --seeds {7200..7223}",
                  ".venv/bin/python summarize_branch_pilot.py","```","",
                  "采集及闭环会复用同一输出目录的已完成文件。改变数据、权重或配置后应使用新的结果目录。"])
    (ROOT/("report_icem.md" if planner == "icem" else "report.md")).write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
