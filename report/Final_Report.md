# 基于 LeWorldModel 的机械臂杠杆式门把手操作期末总结报告

**历史代码基线** `main @ 0b7d7ce` · **第四阶段** `main @ 9061837` 上的本地工作区 · **核验日期** 2026-12-25

[1 成果摘要](#1-项目概述与核心成果摘要) · [2 仿真与数据](#2-仿真环境建模与多场景数据集演进) · [3 算法与诊断](#3-算法架构与两阶段核心问题攻关) · [4 实验结果](#4-实验结果与量化分析) · [5 真机适配](#5-真机移植架构设计与实验室硬件适配) · [6 文件索引](#6-仓库目录与核心文件索引) · [7 后续工作](#7-当前不足与后续工作路线图) · [期末汇报提纲](#附录期末汇报-ppt-建议提纲10-页)

## 1. 项目概述与核心成果摘要

机械臂能否在门的尺寸、阻力、外观和初始位姿变化时，连续完成接近、对准、抓握、下压解锁和外拉？本项目基于 LeWorldModel（LeWM）的联合嵌入预测架构（JEPA），学习七维动作如何改变潜在状态。控制器从参考轨迹中选取阶段目标，由策略头（actor）生成动作序列，可再用改进的交叉熵方法（iCEM）优化。每次只执行第一步，随后重新观测和规划。[项目说明](../README.md) · [LeWM 上游仓库](https://github.com/lucas-maes/le-wm) · [iCEM 原论文](https://proceedings.mlr.press/v155/pinneri21a.html)

**表 1　期末成果与证据范围**

| 方案 | 闭环结果或验收结果 | 解读 |
| --- | --- | --- |
| v2 固定视角 | 在 `door01` 上，ViT-Tiny 配合 CEM、iCEM 均为 **0/2**。 | 两种规划器使用相同权重和种子，见 §4.2。 |
| v3 双视角 | 标准条件下四门 **10/12（83.3%）**，其中两扇测试门合计 **5/6**。 | `door09` 为 3/3，`door10` 为 2/3。更换参考等附加试验单列，见表 4c。 |
| v3 右门单腕相机 · iCEM | ep15、`device="cuda"`，四门 **5/12（41.7%）**，其中 `door09` 为 **3/3**。 | 逐回合规划耗时的第 95 百分位数（p95）为 **28.32–29.45 ms**，力或力矩告警 **187** 次，工作空间告警 **0** 次，规划超时 **4** 次。 |
| v3 右门单腕相机 · actor | ep15、`device="cuda"`，四门 **3/12（25.0%）**，其中 `door09` 为 **2/3**。 | 逐回合规划 p95 为 **7.75–7.98 ms**，力或力矩告警 **139** 次，工作空间告警和规划超时均为 **0** 次。另测 CPU 的 `door09` 为 **2/3**，p95 为 **17.82–18.12 ms**。详见 §4.3。 |
| 第四阶段 · 原生 RGB-D · 6-DOF JakaZu5 | ep10 CUDA actor **11/12（91.7%）**，力保护触发 0 次，峰值 32.4 N，规划 p95 为 8.35–8.89 ms。 | CPU 另测 `door09` 为 **2/3**，p95 为 19.34–19.67 ms，力保护触发 0 次。 |
| 第四阶段 · 原生 RGB-D · 7-DOF Panda | CUDA actor 在 ep10 为 **11/12（91.7%）**，ep11 为 **12/12（100.0%）**。 | 两轮力保护均触发 0 次，峰值 24.9–25.0 N。分门结果见 §4.5。 |
| 工程验证 | 七个测试模块 **209/209** 通过，JAKA 合成自检通过。 | 已适配 JAKA Zu 5 与 PGI-140-80 的软件接口，实机验收计划见 §5、§7。 |

**第四阶段**在两种仿真本体上使用同一套 ep10 权重（`e2074aa01f90`）。严格启用 `--safety-abort`，阈值保持 45 N / 12 N·m，CUDA actor 合计成功 **22/24**，力保护触发 **0** 次。实机尚未验收。

**历史基线**（§2–§4.3）均使用 7-DOF Panda。第三阶段的“JAKA”指面向目标硬件的右置把手、单腕 RGB 和 `eef_only` 接口配置。四门评估包括训练门 `door01`、验证门 `door07` 和测试门 `door09`、`door10`，每门仅三个种子。历史两套 v3 方案的门方向、训练数据、输入模态及权重均有差异，成功率之差不能单独归因于相机数量。

### Git 里程碑与模型索引

| 提交或本地远端跟踪引用 | 内容 |
| --- | --- |
| [`f48a863`](https://github.com/JustinHoffmanZhang/LeWM_Door_Handle_Manipulation/commit/f48a863c1914fc64a4dca438555df6c5b25d8c8c) | 拆分数据采集及全量训练，加入磁盘限额与模型同步。 |
| [`90fd916`](https://github.com/JustinHoffmanZhang/LeWM_Door_Handle_Manipulation/commit/90fd91681caa717024566e27497870402f3ab7d3) | 建立十种物理门场景，按场景隔离训练、验证与测试。 |
| [`c05e9c7`](https://github.com/JustinHoffmanZhang/LeWM_Door_Handle_Manipulation/commit/c05e9c706d64ecdded1db403fdbcf0203043cd50)、[`7c4e52b`](https://github.com/JustinHoffmanZhang/LeWM_Door_Handle_Manipulation/commit/7c4e52b81d4381d10b5ac83b25ed5eda083d6ca1)、[`790d839`](https://github.com/JustinHoffmanZhang/LeWM_Door_Handle_Manipulation/commit/790d8396efe5e67f59793eee02d69759909f08ae) | 接入闭环 CEM，加入相机与门角监视，解决 SDL 窗口与 MuJoCo EGL 上下文冲突。 |
| [`f3c939f`](https://github.com/JustinHoffmanZhang/LeWM_Door_Handle_Manipulation/commit/f3c939f985a1288232d25ca2643f21bd4ce09966) | 多模态 DoorJEPA v3、闭环控制及 Sim-to-Real 软件层。 |
| [`main @ 0b7d7ce`](https://github.com/JustinHoffmanZhang/LeWM_Door_Handle_Manipulation/commit/0b7d7ce483241fef3b5545549b238462df586602) | JAKA Zu 5 与 PGI-140-80 软件接口、Panda 右门单腕相机流水线及对齐修复。 |
| [`origin/models/door-v1/5999d98061bdeb36-s1000-890930e8 @ f80288ecc171`](https://github.com/JustinHoffmanZhang/LeWM_Door_Handle_Manipulation/tree/f80288ecc171f379066be74d0203a31c82697189) | 固定视角 v2，`latest.pt` ep10，`best.pt` ep2。 |
| [`origin/models/door-v1/5999d98061bdeb36-v3-s1000-43b14faf @ 5785176ccc25`](https://github.com/JustinHoffmanZhang/LeWM_Door_Handle_Manipulation/tree/5785176ccc25942212a864255f4ae8d6e2cdabea) | 双视角 v3，`latest.pt` ep15，`best.pt` ep5。 |
| [`origin/models/door-v1/e81c4b434742817d-v3-s1000-4ebf4aac @ a7917bee31b7`](https://github.com/JustinHoffmanZhang/LeWM_Door_Handle_Manipulation/tree/a7917bee31b749e2391b311582af4ee0fd216e85) | JAKA 单腕相机 v3，`latest.pt` ep15，`best.pt` ep8。 |
| [`origin/models/door-v1/508160e086fb53f0-v3-s1000-efb18fcd @ e2074aa01f90`](https://github.com/JustinHoffmanZhang/LeWM_Door_Handle_Manipulation/tree/e2074aa01f90e68a5e603adbf11dd6c16c84af77) | 原生腕部 RGB-D 联合训练 ep10，CUDA actor 跨本体 **22/24**，力保护触发 0 次。 |
| [`origin/models/door-v1/508160e086fb53f0-v3-s1000-efb18fcd @ 2d7aa79c00c0`](https://github.com/JustinHoffmanZhang/LeWM_Door_Handle_Manipulation/tree/2d7aa79c00c0558c1934b4cbe806d4caa1fb5083) | 同分支 ep11，CUDA actor 在 JakaZu5 上 **9/12**、Panda 上 **12/12**，力保护触发 0 次。 |

以上为本地 Git 快照。前三条历史模型分支中的 `best.pt`、`latest.pt` 和 `metrics.json` 均与本地文件逐字节一致。ep 表示训练轮次，`best.pt` 按验证指标选择，`latest.pt` 保存末轮权重。`outputs/` 由 Git 忽略，文中的闭环 JSON 和 HDF5 路径均以仓库根目录为起点，临时参考文件另有说明。[训练与发布](../door_v1_train.py) · [忽略规则](../.gitignore)

## 2. 仿真环境建模与多场景数据集演进

### 2.1 门锁、机器人及动作定义

- 仿真采用 **MuJoCo 3.3.0 + robosuite 1.5.2**。桌面门模型由 `LeverDoorObject` 加载项目 MJCF。弹簧使把手和斜舌回位，单向传动约束（tendon）随把手旋转收回斜舌，门扣与斜舌接触时阻挡外拉。`HANDLE_PRESSED_RAD = 0.53` 是下压事件阈值。解锁后，`ScriptedDoorPolicy` 让末端沿铰链圆弧外拉。把手胶囊半径为 `0.013 m`，名义直径 **26 mm**。[依赖版本](../requirements.txt) · [门环境](../door_task/environment.py) · [门 MJCF](../door_task/assets/lever_door.xml) · [脚本策略](../door_task/scripted_policy.py)
- `door_hand="left"` 为默认的左置把手门，`door_hand="right"` 镜像门锁、把手与铰链几何，得到右置把手、左置铰链的外拉门。第三阶段 Panda 右门方案中，机械臂基座相对桌面模型基准位置的偏移为 `base_offset = [-0.02, 0.25, 0.0]` m。开启 `wrist_gaze_init=True` 时，Panda 七关节起姿为 `WRIST_GAZE_QPOS["right"] = (-0.3519, -0.4585, -0.2079, -2.8065, -1.5836, 2.2372, 1.4051)`。Zu 5 的六轴起姿需在现场示教。[环境实现](../door_task/environment.py)
- 策略以 **20 Hz** 输出七维归一化动作，依次为世界系三维平移、三维轴角及夹爪开合。仿真以连续 **5 个控制步（0.25 s）** 采样到门角 **≥60°** 为成功。报告按 JSON 的 `success` 计数，并区分最终角与最大角。[环境实现](../door_task/environment.py) · [采集实现](../door_v1.py)

### 2.2 十种物理门与场景留出

主回合由 `handle_placement` 采样平移、偏航和把手高度，`handle_height_offset` 会覆盖表中的名义高度。场景通过 `scene_for(index)` 轮转采集。仿真训练按验证门指标选权重，`door09` 与 `door10` 留作测试。[场景配置](../door_scenes.py) · [位置采样](../door_v1.py) · [环境覆盖规则](../door_task/environment.py)

**表 2a　十种门的名义物理参数与数据划分**

| 场景 | `split` | `height_offset`（m） | `lever_length`（m） | `spring`（N·m/rad） | `hinge_friction`（N·m） | `follower`（m/rad） | `panel_rgb` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| door01 | train | 0.000 | 0.130 | 3.0 | 0.020 | 0.0260 | `.25 .48 .61` |
| door02 | train | −0.020 | 0.120 | 2.4 | 0.015 | 0.0270 | `.57 .39 .23` |
| door03 | train | +0.020 | 0.140 | 3.5 | 0.035 | 0.0250 | `.48 .51 .45` |
| door04 | train | −0.010 | 0.140 | 2.8 | 0.050 | 0.0265 | `.37 .24 .17` |
| door05 | train | +0.010 | 0.122 | 3.3 | 0.025 | 0.0275 | `.72 .69 .61` |
| door06 | train | +0.015 | 0.135 | 2.5 | 0.045 | 0.0255 | `.34 .43 .36` |
| door07 | val | −0.015 | 0.125 | 3.1 | 0.032 | 0.0268 | `.45 .34 .27` |
| door08 | val | +0.018 | 0.138 | 2.7 | 0.040 | 0.0252 | `.58 .62 .65` |
| door09 | test | +0.005 | 0.118 | 3.4 | 0.047 | 0.0258 | `.44 .50 .55` |
| door10 | test | −0.018 | 0.142 | 2.6 | 0.022 | 0.0272 | `.61 .48 .33` |

### 2.3 三代数据集与存储取舍

**表 2b　主回合与探索缓存的存储开销**

| 数据集 | 主回合观测 | 主回合 / 探索回合 | 主回合均值 | 含探索缓存的总量 / 每回合均值 |
| --- | --- | ---: | ---: | ---: |
| `door_v1` | 早期单门固定视角基线，入口为 `--legacy` | 历史全量 1,000 / — | — | 主回合 HDF5 已清理 |
| `door_handles_v2` | 左置把手，固定与腕部双路 256×256 RGB-D | 1,000 / 120 | 94.78 MB | 95.70 GB / 85.45 MB |
| `door_jaka_v1` | 右置把手，单路 256×256 腕部 RGB，无损 `gzip` 级别 4 | 800 / 120 | 4.44 MB | 4.33 GB / 4.71 MB |

按 HDF5 实际字节数计算，1 GB 为 10⁹ 字节。两个多门数据集各含 96 条训练探索轨迹和 24 条验证探索轨迹。计入探索缓存后，单腕方案每回合平均占用约为双视角的 **1/18.2**。两者的主回合均保存 23 维本体状态、指垫力、腕部六维力与力矩及惯性测量数据。JAKA 的 `explore_v1.h5` 仍保存两个视角的缩放图像，训练只读取腕部图像。

主回合含 `expert` 和 `early_pull` 两种协议。前者由脚本示范，后者在 `turn` 阶段插入至多十步轻拉。执行 T 步产生 T+1 帧观测与诊断记录，以及 T 条动作、阶段和事件记录。探索缓存另存扰动、恢复动作和专家动作掩码 `expert_mask`。[采集脚本](../create_jaka_dataset.sh) · [主回合格式](../door_v1.py) · [探索缓存](../door_lewm.py)

**表 2c　JAKA 数据集按偏航分组的脚本采集结果**

| 相对偏航 | 成功 / 总数 | 成功率 | 其中训练集成功数 |
| ---: | ---: | ---: | ---: |
| −20° | 0/157 | 0.0% | 0 |
| −10° | 39/157 | 24.8% | 21 |
| 0° | 151/162 | 93.2% | 87 |
| +10° | 159/159 | 100.0% | 98 |
| +20° | 161/165 | 97.6% | 97 |
| **合计** | **510/800** | **63.75%** | **303** |

门框旋转角为 `−90° + yaw_deg`。表 2c 根据 `outputs/door_jaka_v1/manifest.csv` 统计，衡量脚本采集覆盖率。学习控制器的独立闭环结果见 §4.3。

资源预检显示项目已用 **115.23 GB**，默认上限为 **120 GB**，系统盘至少保留 **30 GB**，采集时另预留 **2 GB** 训练空间。按 §5.3 的扩容计划，需先为新增数据腾出空间。双视角主回合约占 94.78 GB，可在核验备份并保留参考轨迹、清单后归档。`replace_door_dataset.sh` 只清理 `door_v1` 与 `door_scenes_v1` 下的指定产物，不会清理双视角主回合。[资源预检与清理范围](../door_v1.py) · [替换入口](../replace_door_dataset.sh)

## 3. 算法架构与两阶段核心问题攻关

### 3.1 第一阶段：从固定视角基线到 DoorJEPA v3

固定视角基线以三帧 **112×112 RGB** 图像为历史输入，预测动作执行后的潜变量。朴素交叉熵方法（CEM）搜索七维动作序列，以预测与目标潜变量之间的距离评分。在 §4.2 的两个配对种子上，换用 iCEM 仍未开门。

在单门预抓取试验的四个新种子上，整图 CEM 与观测＋预测分岔头 CEM 均为 **0/4 到位**，视觉检索目标配末端反馈为 **4/4**。额外二十个种子上，固定目标反馈 **16/20**，视觉检索反馈 **20/20**。上述到位率仅评价第 65 步的预抓取位姿，判据为位置误差 ≤20 mm 且朝向误差 ≤15°，原始汇总位于 `outputs/door_v1/branch_pilot/report.md`。[预抓取实验实现](../branch_closed_loop.py) · [末端反馈对照](../approach_geometry_control.py) · [标签复现](../README.md#复现单门数据的接近阶段位姿标签)

**表 3a　基线的可能失效机制与改进措施**

| 可能失效机制 | DoorJEPA v3 中的处理 |
| --- | --- |
| 固定相机在近距离被机械臂和夹爪遮挡，把手小且局部运动难以区分。 | 增加腕部视角，结合当前图像与初始图像的差分和空间软关键点。 |
| 视觉基线缺少本体与接触信息，难分辨空抓、到位和锁舌释放。 | 编码末端状态、开度及速度。完整模态还使用指垫力、腕部力与力矩，控制器根据抓握状态推进参考帧。 |
| 视觉目标潜变量同时编码背景、颜色、摆放和操作阶段，跨门比较时目标失配。 | 将回合首帧作为上下文，分开任务与运动潜变量，并按抓握进度跨轨迹对齐 `z_task`。 |
| 只有专家分布时，离线模型缺少偏离后的接触与恢复动力学。 | 采集 `early_pull` 以及四阶段离策略探索与恢复，保存 `expert_mask` 供监督筛选。 |
| 每步七维，五步搜索为 35 个标量，无动作先验时有限采样难以找到接触阶段的有效动作。 | 使用目标条件 `actor_head` 提案及窄方差探索，结合 iCEM 时间相关采样、精英复用与 `idm_head` 一致性代价。 |

这些假设来自控制诊断与几何对照，各项改动的贡献仍需配对消融。[模型](../door_lewm.py) · [目标进度及训练损失](../door_v1_train.py) · [接近诊断](../diagnose_handle_approach.py) · [规划器](../door_planner.py)

**图 1　DoorJEPA v3 的多模态编码与闭环规划**

```mermaid
flowchart TD
    I["初始图像 crop0"] --> S["scene_tower"]
    F["当前图像、首帧与差分"] --> V["fixed_tower"]
    W["腕部 RGB"] --> R["wrist_tower"]
    P["当前状态、初态与差分"] --> T["state_tower"]
    S --> ZT["task_projector · 192 维任务状态"]
    V --> ZT
    R --> ZT
    T --> ZT
    S --> ZK["kin_projector · 64 维运动状态"]
    V --> ZK
    T --> ZK
    ZT --> Z["256 维潜变量 · 三帧历史"]
    ZK --> Z
    Z --> D["actor_head 动作提案"]
    G["参考轨迹与目标游标"] --> D
    D --> U["候选动作 · action_encoder"]
    Z --> A["ARPredictor · 五步残差预测"]
    U --> A
    A --> C["iCEM 评分与筛选"]
    G --> C
    A --> M["idm_head 动作一致性"]
    M --> C
    C --> E["执行首步并重新观测"]
    D -.-> E
```

图中虚线表示直接执行 actor 提案的路径。

`SpatialTower` 将坐标网格与图像一起送入卷积，在空间热图上求软关键点，再融合全局均值与最大值池化。`DoorJEPA` 以 `HISTORY=3`、`ROLLOUT=5` 组成八帧训练窗口，预测器为六层、八头的 `ARPredictor`，通过 `pred_proj` 预测潜变量增量。双视角指**固定相机与腕部相机**。双视角主回合虽存有深度，历史 v3 基线的视觉编码仅使用 RGB。第三阶段单腕相机模式复用腕部 RGB 构造 `crop_seq`、`crop0`、`wrist_seq`，保留三个逻辑分支。[编码器与预测器](../door_lewm.py) · [训练读图与模型构造](../door_v1_train.py)

**表 3b　机器人状态的输入模态**

| 模态 | 模型状态维数 | 组成 |
| --- | ---: | --- |
| `full` | 33 | 关节角与角速度 14D、末端位置 3D、旋转 6D、开度及速度 2D、双指法向力 2D、腕部力与力矩 6D。 |
| `no_tactile` | 31 | 保留腕部力与力矩，移除 2D 指垫力。 |
| `rgb_proprio` | 25 | 关节与末端本体状态。 |
| `eef_only` | 11 | 末端位置 3D、旋转 6D、开度及速度 2D。JAKA 适配器返回 9 维本体状态，其中 XYZW 四元数转为 6 维旋转表示后，状态共 11 维。 |

**训练目标。** 第三阶段单腕 RGB 基线的总损失为 `loss_pred + loss_sig + 0.5 * loss_align + 0.25 * loss_idm + 0.5 * loss_actor + 0.25 * loss_actor_paired`。其中 `loss_pred` 包括完整潜变量的预测误差和两倍的增量误差。SIGReg 对任务、运动及标准化任务增量的权重分别为 0.09、0.045、0.03。`idm_head` 根据相邻潜变量估计动作，`actor_head` 根据当前潜变量和任务目标生成动作。跨轨迹提案监督是后续加入的改进，早期双视角版本的损失中没有这一项。[状态构造](../door_lewm.py) · [当前损失](../door_v1_train.py) · [双视角版本](https://github.com/JustinHoffmanZhang/LeWM_Door_Handle_Manipulation/blob/f3c939f985a1288232d25ca2643f21bd4ce09966/door_v1_train.py)

**闭环控制。** `advance_target_cursor` 在对准和抓握阶段可暂停推进参考帧，以指垫力或夹爪开度及速度判断抓握，连续空抓时回退重试。控制入口预编码参考轨迹，在支持的 CUDA 设备上使用 bf16 自动混合精度。每步重新生成 actor 提案，`DoorICEM` 围绕提案搜索五步序列，使用功率谱与 1/f² 成正比的时间相关噪声，三轮候选数依次为 **32、16、12**，每轮保留 **6** 条精英并在轮间复用。

评分综合任务潜变量误差、逆动力学一致性、与 actor 提案的偏差及动作平滑性。只有候选比 actor 的代价降低超过 **5%**，控制器才替换原提案。直接使用 `ActorPlanner` 时仍按模型预测生成序列，省去候选搜索与评分。仿真规划计时从当前帧编码前开始，到首步动作转换完成为止，扣除界面等待时间，不含仿真步进或实机执行。[控制入口](../CEM_Control.py) · [规划器](../door_planner.py)

### 3.2 第二阶段：JAKA 右门单腕相机的四项排查

历史权重 ep14 在 `door09` 上为 0/3。以下区分代码中可确认的修复与仍需实验证明的性能影响。各轮权重与日志配置见 §4.3。

**表 3c　单腕相机训练与跨轨迹对齐的四项修复**

| 问题 | 定位与修复 |
| --- | --- |
| 两个分支对同一图像施加不同扰动 | 在旧版仿真到真机的数据增强中，固定与腕部的平移、旋转、尺度扰动分别为 `0.04 / 2.5° / 0.03` 和 `0.025 / 2.0° / 0.02`。单腕模式改为首帧与序列共用 `0.008 / 0.8° / 0.01` 的几何增强，两个时序分支复用同一结果，首帧上下文免于随机遮挡。平移按归一化网格计。训练窗口以 25% 概率将图像滞后一步。 |
| 早期进度权重偏低，actor 缺少跨轨迹目标 | 对齐权重在进度 `p=0` 时从 0 提至 0.25，现为 `0.25 + 0.75 * min(p / 0.25, 1)^2`。加入跨轨迹损失 `loss_actor_paired`。推理时，`DoorCost.get_action` 和 `DoorCost.get_cost` 均对目标加上 `0.5 * (z_task_current - anchor)`，其中 `anchor` 是参考游标处的任务潜变量。 |
| 失败回合多，部分成功协议无法发起对齐 | 主回合中 290/800 失败。启用 `--success-only` 后，训练集保留 227 条 `expert`、76 条 `early_pull` 和 81 条 `explore`。后两类占 **157/384（40.89%）**。现允许所有成功协议在当前动作属于专家时发起查询，配对参考仍限于其他成功的 `expert` 或 `real` 回合。 |
| 扰动动作被误判为首次闭爪 | 在 102 条成功探索轨迹中，100 条的首次正向夹爪动作早于专家首次闭爪，74 条的未过滤索引在 17–38。`episode_progress(actions, expert_mask)` 优先选取专家掩码内的首次正向动作，修正后全部落在 123–127，中位数为 125。 |

**错位实例。** 取 `outputs/door_jaka_v1/explore_v1.h5` 中的 `episodes/ep_0004` 和同一数据集的专家参考 `episodes/ep_000300.h5`。按零基索引，探索轨迹的首次闭爪从 17 修正为 123。首个训练窗口从 t=0 开始，查询帧是 t=2。固定上述参考并按全轨迹最近进度复算，匹配帧从 **t=68** 恢复为 **t=2**。两种算法的首帧进度均为 0。实际训练先按进度分桶，再选择其他参考轨迹。[修复提交](https://github.com/JustinHoffmanZhang/LeWM_Door_Handle_Manipulation/commit/0b7d7ce483241fef3b5545549b238462df586602) · [图像增强与进度计算](../door_lewm.py) · [配对与筛选](../door_v1_train.py) · [推理补偿](../CEM_Control.py)

## 4. 实验结果与量化分析

### 4.1 训练过程与权重选择

表 4a、4b 的浮点指标保留 4–5 位小数，完整精度保存在各次训练的 `metrics.json` 中。破折号表示未记录该指标。v2 按验证 `loss` 选权重，v3 按验证 `control_metric = prediction_mse + 0.5 * actor_mse + 0.25 * idm_mse` 选权重。v3 的 `prediction_mse` 衡量任务潜变量的多步预测误差，v2 的预测对象和损失定义不同，不宜跨版本直接比较绝对值。[v2 选权重实现](https://github.com/JustinHoffmanZhang/LeWM_Door_Handle_Manipulation/blob/790d8396efe5e67f59793eee02d69759909f08ae/door_v1_train.py) · [v3 训练与评估](../door_v1_train.py)

**表 4a　训练规模与验证集上的权重选择**

| 指标 | v2 固定视角 | v3 双视角 | v3 JAKA 单腕相机 |
| --- | ---: | ---: | ---: |
| 完成轮次 / 最优轮次 | 10 / 2 | 15 / 5 | 15 / 8 |
| 批大小 | 16 | 64 | 64 |
| 训练 / 验证 / 测试回合数 | 600 / 200 / 200 | 696 / 224 / 200 | 384 / 125 / 160 |
| 训练 / 验证 / 测试窗口数 | 142,622 / 46,450 / 47,484 | 161,352 / 50,956 / 46,684 | 76,161 / 24,585 / 37,908 |
| 首轮 `train_loss` | 0.1009 | 0.7737 | 0.8815 |
| 末轮 `train_loss` | 0.05802 | 0.2191 | 0.3816 |
| 最优轮验证 `loss` | 1.3916 | 0.2973 | 0.4008 |
| 最优轮验证 `prediction_mse` | 0.00163 | 0.00944 | 0.01235 |
| 验证 `control_metric`（首轮 → 最优 → 末轮） | — | 0.02262 → 0.01392 → 0.01487 | 0.02520 → 0.01697 → 0.01823 |

**表 4b　验证集最优权重的离线测试指标**

| 指标 | v2 固定视角 | v3 双视角 | v3 JAKA 单腕相机 |
| --- | ---: | ---: | ---: |
| `loss` | 1.4019 | 0.2998 | 0.7437 |
| `prediction_mse` | 0.00164 | 0.00822 | 0.02601 |
| `full_rollout_mse` | — | 0.00692 | 0.02091 |
| `actor_mse` | — | 0.00804 | 0.00530 |
| `idm_mse` | — | 0.00694 | 0.02299 |
| `sigreg_loss` | — | 0.2766 | 0.6958 |
| `control_metric` | — | 0.01398 | 0.03441 |

**数据来源。** 三组训练指标依次取自 `outputs/door_handles_v2/full/5999d98061bdeb36-s1000/metrics.json`、`outputs/door_handles_v2/full/5999d98061bdeb36-v3-s1000/metrics.json`、`outputs/door_jaka_v1/full/e81c4b434742817d-v3-s1000-eef_only-finetune-wrist_only/metrics.json`。

JAKA 模型从双视角 `best.pt` 初始化，训练配置为 `eef_only`、`wrist_only`、`sim2real=true`、`success_only=true`、`mirror_augment=false`、`lr=0.00025`，验证域为仿真。该配置仅对训练和验证回合做成功筛选，测试集保留全部 160 条主回合。表 4b 的 JAKA 数据来自 ep8，§4.3 另评估了 ep15 的闭环表现。[v2 指标](https://github.com/JustinHoffmanZhang/LeWM_Door_Handle_Manipulation/blob/f80288ecc171f379066be74d0203a31c82697189/metrics.json) · [双视角指标](https://github.com/JustinHoffmanZhang/LeWM_Door_Handle_Manipulation/blob/5785176ccc25942212a864255f4ae8d6e2cdabea/metrics.json) · [JAKA 指标](https://github.com/JustinHoffmanZhang/LeWM_Door_Handle_Manipulation/blob/a7917bee31b749e2391b311582af4ee0fd216e85/metrics.json)

### 4.2 固定视角基线与双视角闭环控制

v2 配对基线取自 `outputs/icem/door01_paired_3000_7200.json`，使用 ep2 `best.pt`、`door01`、种子 **3000、7200**。朴素 CEM 与 iCEM 各 **0/2**，配对记录最大门角约 **0.028°**。同用种子 3000 的另一份日志 `outputs/cem/door01_multi_handle.json` 也记录 v2 **0/1**，最大角约 **0.129°**。

下表均使用 v3 双视角 ep5 `best.pt`、iCEM、种子 **3000–3002**、最多 **320** 步。标准参考是成功训练回合 `outputs/door_handles_v2/episodes/ep_000000.h5`。角度列只列成功回合的最终门角，按种子顺序保留两位小数。p95 范围取各回合 p95 的最小与最大值，破折号表示源文件未记录。文件均在 `outputs/icem/`。

**表 4c　双视角 iCEM 的标准评估与附加试验**

| 场景与条件 | 成功 / 总数 | 成功终角（°） | 规划 p95（ms） | JSON 文件 |
| --- | ---: | --- | ---: | --- |
| door01 · train | 3/3 | 71.24 / 61.53 / 69.82 | — | `v3_door01.json` |
| door07 · val | 2/3 | 70.84 / 68.65 | — | `v3_door07.json` |
| door09 · test | 3/3 | 70.57 / 68.22 / 69.96 | — | `v3_door09.json` |
| door10 · test | 2/3 | 70.21 / 70.86 | — | `v3_door10.json` |
| door09 · 屏蔽在线指垫力 | 3/3 | 70.44 / 69.07 / 69.95 | — | `v3_door09_no_tactile.json` |
| door09 · HAL 图像滞后 1 步 | 3/3 | 68.81 / 66.12 / 68.74 | 31.35–33.38 | `v3_door09_hal_lag1.json` |
| door10 · 遥操作格式参考 | 3/3 | 71.00 / 67.02 / 68.48 | 30.47–40.05 | `v3_door10_teleop_ref.json` |

前四行合计 **10/12**，其中测试门为 **5/6**。后三行不计入标准评估。另以相同双视角权重和三个种子运行 CEM，`door09` 也达到 **3/3**（`outputs/cem/v3_door09.json`）。这一场景的结果不足以区分两种规划器。

- **触觉对照。** 屏蔽组沿用 `full` 权重，同时启用 `--no-tactile` 和 `--mask-tactile-input`，分别关闭触觉抓握判定和在线指垫力输入。参考编码仍可读取指垫力，腕部力与力矩仍参与编码。
- **参考与时延。** 遥操作格式参考来自仿真，日志指向的临时文件 `/tmp/mock_real_door10/episodes/ep_000000.h5` 已不在本机。滞后组和更换参考组均设 `safety_abort=false`，分别有 2 次和 1 次规划超时。逐回合 p95 低于预算仍可能出现单步超时。[控制标志与计时](../CEM_Control.py)

### 4.3 JAKA 右门单腕相机闭环与失败分析

**主试验。** 八份 JSON 均显式记录 `device="cuda"`、`epoch=15`、`sim_camera_lag=0`、`wrist_only=true`、`door_hand="right"` 和 `wrist_gaze_init=true`。两组均使用表 4a 对应的 JAKA `latest.pt`（`eef_only`），参考为成功的 `door01` 训练回合 `outputs/door_jaka_v1/episodes/ep_000300.h5`。每个控制器在每扇门上分别用种子 3000、3001、3002 各运行一次，每次最多 320 步。下列 JSON 均位于 `outputs/icem/`。

**表 4d　ep15 四门配对仿真结果（`device="cuda"`，无图像滞后）**

| 控制器 | 场景 | 成功 / 总数 | 成功终角（°） | 规划 p95（ms） | `force_trips` | `workspace_trips` | `overruns` | JSON 文件 |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| iCEM | door01 | 0/3 | — | 28.57–29.45 | 51 | 0 | 1 | `jaka_ep15_door01_icem.json` |
| iCEM | door07 | 2/3 | 61.17 / 64.75 | 28.41–28.55 | 73 | 0 | 1 | `jaka_ep15_door07_icem.json` |
| iCEM | door09 | 3/3 | 64.14 / 64.29 / 65.46 | 28.45–29.14 | 39 | 0 | 1 | `jaka_ep15_door09_icem.json` |
| iCEM | door10 | 0/3 | — | 28.32–28.91 | 24 | 0 | 1 | `jaka_ep15_door10_icem.json` |
| iCEM | 合计 | **5/12（41.7%）** | — | 28.32–29.45 | 187 | 0 | 4 | 四门汇总 |
| actor | door01 | 0/3 | — | 7.75–7.82 | 36 | 0 | 0 | `jaka_ep15_door01_actor.json` |
| actor | door07 | 1/3 | 63.32 | 7.88–7.98 | 40 | 0 | 0 | `jaka_ep15_door07_actor.json` |
| actor | door09 | 2/3 | 62.70 / 68.07 | 7.82–7.87 | 5 | 0 | 0 | `jaka_ep15_door09_actor.json` |
| actor | door10 | 0/3 | — | 7.80–7.94 | 58 | 0 | 0 | `jaka_ep15_door10_actor.json` |
| actor | 合计 | **3/12（25.0%）** | — | 7.75–7.98 | 139 | 0 | 0 | 四门汇总 |

**计时与告警。** 角度列取成功回合的 `final_angle_deg`，按种子顺序保留两位小数。p95 列为逐回合 `p95_plan_ms` 的最小值至最大值。后三个计数列依次为力或力矩检查告警、工作空间告警、规划超过 50 ms 的次数，可在同一回合重复累计。全部运行均设 `safety_abort=false`，告警不会自动终止仿真。成功回合中，iCEM 有 4/5、actor 有 2/3 出现力或力矩告警。开门成功率不能替代安全验收。[计数定义](../robot_hal.py) · [控制循环](../CEM_Control.py)

<details>
<summary>展开表 4d 的 24 条逐回合记录（保留 JSON 角度原值）</summary>

| 控制器 | 场景 | 种子 | 成功 | `final_angle_deg` | `p95_plan_ms` | `force_trips` | `workspace_trips` | `overruns` |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| iCEM | door01 | 3000 | 否 | 3.224875526082088e-10 | 28.57 | 38 | 0 | 1 |
| iCEM | door01 | 3001 | 否 | 0.04460100810909895 | 29.45 | 0 | 0 | 0 |
| iCEM | door01 | 3002 | 否 | -1.2149030005389697e-10 | 28.99 | 13 | 0 | 0 |
| iCEM | door07 | 3000 | 是 | 61.171030363115634 | 28.55 | 2 | 0 | 1 |
| iCEM | door07 | 3001 | 是 | 64.75172440199653 | 28.49 | 6 | 0 | 0 |
| iCEM | door07 | 3002 | 否 | 0.0032266556655657754 | 28.41 | 65 | 0 | 0 |
| iCEM | door09 | 3000 | 是 | 64.1399230018861 | 29.07 | 21 | 0 | 1 |
| iCEM | door09 | 3001 | 是 | 64.2884814583216 | 28.45 | 0 | 0 | 0 |
| iCEM | door09 | 3002 | 是 | 65.4551706967461 | 29.14 | 18 | 0 | 0 |
| iCEM | door10 | 3000 | 否 | 0.013398345052325539 | 28.77 | 1 | 0 | 1 |
| iCEM | door10 | 3001 | 否 | 0.37771568698784636 | 28.32 | 1 | 0 | 0 |
| iCEM | door10 | 3002 | 否 | -2.732827709194416e-10 | 28.91 | 22 | 0 | 0 |
| actor | door01 | 3000 | 否 | 0.010238158230132074 | 7.82 | 3 | 0 | 0 |
| actor | door01 | 3001 | 否 | -3.986658316218332e-12 | 7.75 | 4 | 0 | 0 |
| actor | door01 | 3002 | 否 | -0.048201583880243384 | 7.76 | 29 | 0 | 0 |
| actor | door07 | 3000 | 否 | -3.645865557331745e-16 | 7.88 | 4 | 0 | 0 |
| actor | door07 | 3001 | 否 | 0.04714714843167928 | 7.90 | 35 | 0 | 0 |
| actor | door07 | 3002 | 是 | 63.32351966661725 | 7.98 | 1 | 0 | 0 |
| actor | door09 | 3000 | 是 | 62.69986274165759 | 7.87 | 1 | 0 | 0 |
| actor | door09 | 3001 | 是 | 68.07002067581998 | 7.82 | 0 | 0 | 0 |
| actor | door09 | 3002 | 否 | 41.421160332567396 | 7.83 | 4 | 0 | 0 |
| actor | door10 | 3000 | 否 | 0.08786386913446985 | 7.94 | 2 | 0 | 0 |
| actor | door10 | 3001 | 否 | 0.01016681935117651 | 7.91 | 8 | 0 | 0 |
| actor | door10 | 3002 | 否 | 0.0019486387827723232 | 7.80 | 48 | 0 | 0 |

</details>

**结果解读。** 在相同的 12 个场景与种子组合中，两种控制器均成功 2 次，仅 iCEM 成功 3 次，仅 actor 成功 1 次，均失败 6 次。两扇测试门上，iCEM 成功 **3/6**，actor 成功 **2/6**。四门各 12 个回合的规划 p95 算术均值分别为 **28.76 ms** 和 **7.855 ms**。两者在 `door01` 和 `door10` 均未成功，每门三个种子的结果仍不足以判定稳定优势。

**表 4e　其他权重、设备与图像滞后对照**

| 权重 · 规划器 · 设备设置 · 滞后步数 | door01 | door07 | door09 | door10 | 合计 | JSON 文件 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| ep8 · iCEM · auto · 0 | 0/3 | 1/3 | 2/3 | 1/3 | **4/12** | `jaka_door01_icem.json`、`jaka_door07_icem.json`、`jaka_door09_icem.json`、`jaka_door10_icem.json` |
| ep15 · actor · cpu · 0 | — | — | 2/3 | — | **2/3** | `jaka_door09_cpu_actor.json` |
| ep15 · iCEM · auto · 1 | — | — | 0/3 | — | **0/3** | `jaka_door09_lag1.json` |
| 历史 ep14 · iCEM · auto · 0 | 0/3 | 0/3 | 0/3 | 0/3 | **0/12** | `jaka_door01.json`、`jaka_door07.json`、`jaka_door09.json`、`jaka_door10.json` |
| 历史 ep14 · actor · cpu · 0 | — | — | — | 0/3 | **0/3** | `jaka_door10_cpu_actor.json` |
| 历史 ep14 · iCEM · auto · 1 | — | — | — | 0/3 | **0/3** | `jaka_door10_lag1.json` |

破折号表示该组无对应记录。ep8、ep15 的运行均显式指定右门、腕部起姿和单腕相机。表中 `auto` 表示日志未注明最终设备。历史 ep14 日志中 `wrist_only=false`，`door_hand` 与 `wrist_gaze_init` 均为 `null`。这些参数可能由权重和路径推断，且同名 `best.pt` 当前为 ep8，不能把旧日志视作只改变轮次的配对对照。

- **ep8 iCEM。** 12 回合的规划 p95 范围为 29.16–29.71 ms，均值为 29.47 ms。力或力矩告警 200 次，工作空间告警 0 次，规划超时 4 次。`door09` 成功终角为 64.12°、63.50°，`door10` 成功终角为 63.08°，最大角为 63.23°。
- **ep15 CPU actor。** `door09` 的三个种子依次得到终角 62.81°、67.61°、8.66°，规划 p95 分别为 18.12、17.95、17.82 ms。前两次成功，第三次失败并出现 35 次力或力矩告警。三次均无工作空间告警和规划超时。
- **ep15 图像滞后。** `door09` 滞后一步时，最大门角不足 0.49°，规划 p95 为 32.49–33.67 ms。无滞后组在 CUDA 上为 3/3，滞后组设置为 `auto`，需锁定设备后复测。[滞后注入](../robot_hal.py)

**内联诊断消融（未独立归档）。** 历史 ep15 iCEM 的 anchor 系数扫描记录为 `0.0 → 1/12`、`0.5 → 5/12`、`0.75 → 3/12`、`1.0 → 2/12`。当时的代码将系数固定为 0.5，命令行未暴露此参数。扫描缺少各档配置与逐回合日志，仅供诊断，不计入表 4d、4e，也不能据此认定 0.5 最优。

**失败分析与验证重点。** 每轮 76,161 个窗口，批大小为 64，每轮向上取整为 1,191 批，15 轮共更新 **17,865** 次。训练损失继续下降，但验证控制指标在 ep8 后未刷新最优值。表 2c 中 −20° 和 −10° 的训练成功样本分别只有 0 和 21 条。该组闭环试验使用环境默认随机摆放，偏航为基准角 ±0.15 rad，范围小于采集网格，不能把这些失败直接归因于负偏航。分析这组历史失败时，需分阶段记录末端与把手的相对位姿、开度及执行动作，区分对准、抓握和拉门失败。[训练循环](../door_v1_train.py) · [摆放范围](../door_task/environment.py)

### 4.4 工程质量与单元测试

**表 4f　七个模块的本地回归测试（2026-12-25）**

| 测试文件 | 通过 / 总数 | 覆盖内容 |
| --- | ---: | --- |
| [`door_task/test_jaka_robot.py`](../door_task/test_jaka_robot.py) | 7/7 | 六轴连杆与限位、夹爪及腕部相机、十门视野、柔顺卸力及力保护回退。 |
| [`door_task/test_scripted_policy.py`](../door_task/test_scripted_policy.py) | 7/7 | 固定与偏移门开门、右门几何、腕部起姿、截断接近失败。 |
| [`door_task/test_sensors.py`](../door_task/test_sensors.py) | 4/4 | 抓握和环境重置时的训练传感器输出。 |
| [`test_door_planner.py`](../test_door_planner.py) | 83/83 | 模态、镜像、探索选项、进度标签、数据分割与混训窗口、单腕编码、iCEM、actor、目标游标与代价。 |
| [`test_robot_hal.py`](../test_robot_hal.py) | 45/45 | 安全限幅与告警、时间戳同步、仿真滞后、真实接口持位及镜像。 |
| [`test_jaka_adapter.py`](../test_jaka_adapter.py) | 32/32 | 位姿转换、伺服插值和异常清理、夹爪报文及读回、RealSense 流与硬件 CLI 路由。 |
| [`test_teleop_collect.py`](../test_teleop_collect.py) | 31/31 | 采集输入、回合保存和撤销、原子 HDF5、单腕数据、QA 与训练窗兼容。 |
| **合计** | **209/209** | 七个模块全部通过。 |

```bash
MUJOCO_GL=egl PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 \
  .venv/bin/python -m unittest -v \
  door_task.test_jaka_robot door_task.test_scripted_policy door_task.test_sensors \
  test_door_planner test_robot_hal test_jaka_adapter test_teleop_collect
```

JAKA `--dry-run` 合成检查通过，PGI 预设下输出 **10** 个控制步、**60** 次模拟伺服调用、**14** 帧 Modbus 报文，单腕 RGB 形状为 `[256, 256, 3]`，各保护及超时计数均为 0。伺服与力保护实机状态仍须现场验证。[合成自检](../jaka_adapter.py)

### 4.5 第四阶段：真实 6-DOF JAKA Zu 5 + 7-DOF Panda 跨本体原生 RGB-D 联合训练与零超力验收

**本体与控制。** 在 MuJoCo / robosuite 中，按 `JAKARobotics/jaka_ros2` 的官方 URDF 和 7 个 STL 网格构建六轴 `JakaZu5`，配备大寰 DH-Robotics PGI-140-80 平行夹爪（工具质量 1.16 kg，行程 80 mm，哑黑外壳 95×61.7×86 mm）和支架式 RealSense 腕部 RGB-D 相机。右置把手门采用铰链侧基座布局（`hinge_side`）。柔顺 OSC 使用 `kp=75`、`dr=1.2`，对准阶段用 20 个控制步将目标位置从把手前方 90 mm 平滑推进至抓取点。`WristForceLimiter` 以 500 Hz 监测腕部载荷，通过雅可比投影卸力，必要时回退到 `torque_compensation`。力与力矩触发阈值保持 **45.0 N / 12.0 N·m**。[本体](../door_task/jaka_robot.py) · [腕力保护](../door_task/sensors.py)

**脚本验收。** [`verify_jaka.py`](../door_task/verify_jaka.py) 在四扇门的 −20°、−10°、0°、+10°、+20° 五档偏航下完成 **20/20** 次开门。机械臂与门板碰撞 **0** 次，在 **138,825** 个物理子步中力保护触发 **0** 次，峰值 **25.20 N / 3.22 N·m**。最小可操作度为 0.0315，最小关节限位余量为 0.720 rad（41.3°）。HAL 的 1.16 kg 静态重力补偿检查残差为 0.000 N。另在[十门复位视野测试](../door_task/test_jaka_robot.py)中，腕部相机可见把手 **50/50**。

**表 4g　原生腕部 RGB-D 数据集**

| 数据目录 | 主回合质检通过 | 主回合 >45 N | 主回合峰值力 / 力矩 | 柔顺探索成功 |
| --- | ---: | ---: | ---: | ---: |
| `outputs/door_jaka_zu5_v2` | 453/500 | 0/500 | 32.2 N / 6.17 N·m | 88/120 |
| `outputs/door_panda_v2` | 500/500 | 0/500 | 39.3 N / 2.03 N·m | 114/120 |

主回合采用上述等间距五档偏航网格，两个本体各档实际采集数依次均为 99、106、98、91、106。训练按本体和偏航均衡采样。主回合保存 256×256 `float32` 深度和 256×256×3 `uint8` RGB。每套数据另含 120 条柔顺探索轨迹，每条最多 320 步，成功可提前结束。统计分别来自 `manifest.csv` 与 `explore_v1.h5`。

**联合训练。** DoorJEPA v3 共享 `wrist_rgbd` 视觉编码和 11 维 `eef_only` 状态。`depth_tower` 单独编码原生腕部深度。接近把手时，机械臂一旦停住，相邻帧差 `wrist_t - wrist_{t-1}` 就趋近于零。恢复首帧 `wrist_0` 作为参照后，模型仍可观测相对起点的位移，解除了预抓取位置的零速度死锁。Sim-to-Real 增强对 RGB 和深度使用同一像素变换，另对 RGB 做颜色扰动与通道混合。跨本体配对采用较低比例，参数为 `cross_embodiment_prob=0.10`、`align_weight=0.5`、`same_actor_weight=0.50`、`paired_actor_weight=0.35`、`xyz_jitter=0.004`。[编码与增强](../door_lewm.py) · [训练配置](https://github.com/JustinHoffmanZhang/LeWM_Door_Handle_Manipulation/blob/e2074aa01f90e68a5e603adbf11dd6c16c84af77/metrics.json)

**表 4h　严格 `--safety-abort` 闭环验收（45.0 N / 12.0 N·m）**

| 权重 · 本体 · 规划器 · 设备 | 成功率 | 分门成功数（`door01`、`door07`、`door09`、`door10`） | 力保护 | 工作空间保护 | 超时 | 峰值力 / 力矩 | 规划 p95（ms） |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| ep10 · JakaZu5 · actor · CUDA | **11/12（91.7%）** | 3/3、3/3、2/3、3/3 | 0 | 0 | 0 | 32.4 N / 3.10 N·m | 8.35–8.89 |
| ep10 · JakaZu5 · actor · CPU | 2/3（66.7%） | 仅 `door09` 2/3 | 0 | 0 | 0 | 32.5 N / 3.08 N·m | 19.34–19.67 |
| ep10 · Panda · actor · CUDA | **11/12（91.7%）** | 3/3、2/3、3/3、3/3 | 0 | 0 | 0 | 25.0 N / 4.06 N·m | 8.45–9.36 |
| ep11 · Panda · actor · CUDA | **12/12（100.0%）** | 3/3、3/3、3/3、3/3 | 0 | 0 | 0 | 24.9 N / 3.74 N·m | 8.45–8.99 |
| ep11 · JakaZu5 · actor · CUDA | 9/12（75.0%） | 2/3、2/3、2/3、3/3 | 0 | 0 | 0 | 32.1 N / 3.30 N·m | 8.43–9.00 |
| ep11 · JakaZu5 · actor · CPU | 2/3（66.7%） | 仅 `door09` 2/3 | 0 | 0 | 0 | 29.0 N / 2.78 N·m | 19.18–19.34 |
| ep11 · JakaZu5 · iCEM · CUDA | 6/12（50.0%） | 2/3、2/3、2/3、0/3 | 0 | 0 | 4 | 35.3 N / 5.55 N·m | 29.77–30.96 |

数据来自 `outputs/icem/v3_cross_embodiment/`。每门使用种子 3000–3002，保护与超时列分别累加 `force_trips`、`workspace_trips`、`overruns`，时延列为逐回合规划 p95 的范围。CPU 只测 `door09`，单独统计。

**权重与规划器选择。** 同一套 ep10 权重在两种本体合计成功 **22/24**，优于 ep11 的 21/24。ep11 在 Panda 上全胜，但 JakaZu5 少成功两次。在 ep11 的 JakaZu5 CUDA 对照中，柔顺 RGB-D 控制下 actor 比 iCEM 多成功 3 次，规划超时从 4 次降至 0 次。按逐回合 p95 的最高值比较，iCEM 耗时约为 actor 的 **3.4 倍**（30.96 / 9.00）。

## 5. 真机移植架构设计与实验室硬件适配

### 5.1 实验室配置与选型

**表 5a　目标硬件与适配条件**

| 部件 | 拟用配置 | 适配依据与现场核验项 |
| --- | --- | --- |
| 机械臂 | **JAKA Zu 5**，六轴，额定负载 5 kg，臂展 954 mm。 | 上位机通过 `jkrc` 调用笛卡尔伺服接口 `servo_p`，基础周期 8 ms。实验室记录的设备标识 `5121720` 待与铭牌核对，现场还需确认固件、SDK 版本和工具负载。[机械臂参数](https://www.jaka.com/zh/productDetails/JAKA_Zu5) · [Python SDK](https://www.jaka.com/docs/documents/SDK/en/python.html) |
| 腕部相机 | 优先使用 **RealSense L515**，备选 **D455**。 | 两款均提供 RGB 与深度。驱动按枚举顺序优先选择这两款中的首个匹配设备，可用 `--serial` 指定相机。T265 缺少 RGB，驱动会拒绝接入。现场核验安装刚度、视野和近场遮挡。[L515](https://support.realsenseai.com/hc/en-us/articles/360051646094-Intel-RealSense-LiDAR-Camera-L515-User-Guide) · [D455](https://www.realsenseai.com/products/450-series/) · [驱动](../jaka_adapter.py) |
| 平行夹爪 | 首选 **大寰 DH-Robotics PGI-140-80**，行程 80 mm，单爪夹持力 40–140 N，适配器名义开度 0.08 m。 | 拟用工具端 RS-485，项目预设为 Modbus RTU 115200 8N1。夹爪额定电压 24 V DC，峰值电流 1.6 A。需按实机手册核对工具端引脚、模式及供电能力。[厂商规格](https://en.dh-robotics.com/product/pgia) · [夹爪预设](../jaka_adapter.py) |
| 备选夹爪 | `dh_ag_145` 预设开度 145 mm，与 AG-105-145 行程相符。 | 更换型号后需重新标定手指几何、工具中心点（TCP）与开度。行程仅 26 mm 的夹爪对名义直径 26 mm 的把手缺少对准余量。[AG 系列](https://en.dh-robotics.com/product/ag) · [预设表](../jaka_adapter.py) |
| 接触传感 | 首轮使用平行夹爪和 11 维 `eef_only` 状态。 | 模型输入无需视触觉或灵巧手。仓库保留 `BrainCoRevo2Gripper` 接口。力保护仍需真实传感或机器人保护信号。[状态定义](../door_lewm.py) · [夹爪接口](../jaka_adapter.py) |
| 目标门 | 面向门时把手在右、铰链在左，下压后向操作者外拉。 | 对应 `door_hand="right"`。现场测量把手尺寸、铰链相对机器人位姿和门锁阻力。[门环境](../door_task/environment.py) |

### 5.2 软件分层、安全与待接线接口

**图 2　仿真控制、真机适配与数据回流**

实线表示已有模块的调用或数据流，虚线表示仍需集成或现场验证的真机链路。硬件抽象层（HAL）以统一的观测与动作接口连接两种环境。

```mermaid
flowchart TD
    SIM["MuJoCo · SimDoorAdapter"] --> HAL["DoorRobotAdapter · 观测与动作接口"]
    CAM["RealSenseWristStream"] --> BUF["TimestampedSensorBuffer"]
    STATE["TCP 位姿与夹爪开度"] --> BUF
    BUF --> REAL["JakaZu5DoorAdapter"]
    REAL -.-> HAL
    HAL --> MODEL["DoorCost · DoorJEPA v3 · 参考游标"]
    MODEL --> PLAN["ActorPlanner 或 DoorICEM"]
    PLAN --> GUARD["SafetyGuard · 动作限幅与观测检查"]
    GUARD --> SIM
    GUARD -.-> REAL
    REAL --> SERVO["jkrc · servo_p"]
    REAL --> GRIP["JakaTioModbusGripper"]
    HAL --> COLLECT["teleop_collect · 遥操作与记录"]
    COLLECT --> H5["HDF5 与质量检查"]
    H5 --> TRAIN["door_v1_train · 混合训练"]
    TRAIN --> MODEL
```

**表 5b　接口实现与实机验收要点**

| 层 | 已有实现 | 真机验收重点 |
| --- | --- | --- |
| HAL | `DoorRobotAdapter` 统一 `reset`、`step` 和 `close` 接口。`SimDoorAdapter` 提供仿真与摄像头滞后注入。`RealRobotAdapter` 管理控制周期、保护检查和告警持位。`MirrorDoorAdapter` 镜像图像、状态与动作。 | 验证世界系运动方向、右门策略和阈值来源。真机基线使用右门原生模型。 |
| 传感同步 | `TimestampedSensorBuffer(require_fixed_rgb=False)` 将最新机器人状态与最近腕部图像配对，JAKA 默认 `max_skew_s=0.08`。`RealSenseWristStream` 使用主机单调时钟，默认取 **640×480、30 fps** RGB，中心裁切后缩放至 **256×256**，深度为可选同帧对齐输出。 | 检查图像采集至使用的延迟、状态与图像时差及丢帧情况，同时记录端到端闭环周期。 |
| 位姿与伺服 | `jaka_tcp_to_world_pose` / `world_pose_to_jaka_tcp` 在 SDK 位姿（毫米、固定轴 XYZ 欧拉角，单位为弧度）与策略位姿（米、XYZW 四元数）之间转换。`JakaZu5DoorAdapter` 默认六个子步，平移线性插值、姿态 SLERP，相邻命令间的等待时间为 **8 ms**。 | 基座变换仅含偏航和平移。每步名义周期为 **50 ms**，六次发送之间有五次 8 ms 等待，另需计入规划和 SDK 耗时，实机频率须实测。 |
| 夹爪 | `JakaTioModbusGripper` 发送 `0x06` 写寄存器，支持通过 `0x03` 回调读取 `0x0201` 抓取状态与 `0x0202` 位置。`read_state` 无可用回读时按指令估算开度与速度，CLI `--check-gripper` 也明确报告 `feedback="estimated"`。 | 通过实机 `read_callback` 验证闭合受阻时的实测开度。开度用于无触觉抓握判定，估算值仅用于通信及动作链路初检。 |
| 防护 | `SafetyConfig` / `SafetyGuard` 实现末端工作空间围栏、动作范数和变化率限幅、合力与合力矩检查、可选去皮及周期监控。默认力阈值 **45 N**、力矩阈值 **12 N·m**、规划预算 **50 ms**。HAL 默认 `max_action_delta=0.65`，仿真 CLI 默认传入 **0.80**。真机接口默认告警触发持位。 | 阈值按现场任务核定并验证机器人原生急停与保护。JAKA 适配器当前发布 TCP 位姿、开度与开合速度，缺失的腕部力与力矩、指垫力和 IMU 数据会补零，须显式接入并验证真实力源。规划超时目前只计数，实机超时停机策略纳入验收。 |
| 采集与 QA | `collect_teleop_episodes` 可接入单腕或双视角适配器，支持键盘、手柄及仿真 `ScriptedDemoInput`，保存实际执行动作及扰动掩码。`validate_teleop_dataset` 核验形状、类型、有限值、时间和帧对齐，并生成 `alignment.gif`，默认对间隔超过 **0.10 s** 的回合给出警告。 | 确认首帧能看到目标把手、开度来自读回、参考回合标有正确的划分与成功状态。自动采集需要由真机门角测量或操作员提供成功标签。 |

`CEM_Control.py` 的现有 CLI 构造 `SimDoorAdapter`。真机闭环应复用 `DoorCost`、参考编码、`advance_target_cursor` 和规划器，通过实验室入口连接 `JakaZu5DoorAdapter`，并独立记录门角成功条件。`teleop_collect.py` 的内建 CLI 采集使用仿真，真机采集通过 Python API 传入实际适配器。现有 `--teach-home` 命令开启拖拽模式，读取关节与 TCP 并打印 `home_joints_rad`，多关键点记录和自动回放属于部署工作。[HAL](../robot_hal.py) · [JAKA 适配](../jaka_adapter.py) · [采集 API](../teleop_collect.py) · [仿真控制入口](../CEM_Control.py)

### 5.3 实机采集、少样本混训与首次调试

**适用范围。** 本节保留第三阶段 `door_jaka_v1` 单腕 RGB 的容量估算和调试命令。第四阶段已补齐负偏航覆盖，原生 RGB-D 的数据规模与评估权重见 §4.5。实机部署前需核对 §7 的标定项。

**采集策略。** 首次标定时记录安全起姿、接近点、预抓取、闭爪、下压解锁及外拉终点。先用手柄或键盘录制少量可复查的成功演示，再根据关键点编写分段脚本。从核准的小范围起点偏移开始，利用末端反馈跟踪目标，以实测开度判断抓握，以门角或操作员标签确认成功。回放时保留安全限幅、异常持位和人工接管，先验证空行程，再采接触轨迹。每个回合保存起点、光照或反光条件、传感时差、开度及失败原因，用独立采集批次留出真机验证和测试。脚本采集可通过 `TeleopInput` 扩展复用记录和 QA。[采集接口](../teleop_collect.py) · [JAKA 示教接口](../jaka_adapter.py)

**表 5c　采集预算与验证计划（拟议）**

| 数据预算 | 计划用途 | 验证方式 |
| --- | --- | --- |
| **15–30 条真机标定回合** | 覆盖腕部外参、TCP 与开度刻度，观察金属反光、真实锁舌阻力及近场抓取的偏差。 | 核查时序与关键帧，按起点和照明评估重复性。 |
| **20–30 条有效真机演示** | 最小可用微调计划，优先覆盖抓握、解锁、外拉的完整成功轨迹。标定回合满足 QA 且具备成功标签时可纳入。 | 按回合留出独立真机验证集，比较微调前后的闭环完成率与抓握失败类型。 |
| **50–80 条有效真机演示** | 推荐采集预算，覆盖不同起点、朝向、光照及接触条件，增强低成功率区域。 | 分批增加数据，查看留出场景性能及误差区间。 |
| **2,000–2,500 条仿真主回合** | 第三阶段单腕 RGB 扩容预算，原计划补齐负偏航和抓握恢复。按主回合 **4.44 MB/条** 推算约 **8.9–11.1 GB**，加现有探索缓存约 **9.7–11.9 GB**，可按 **10–12 GB** 规划数据空间。 | 使用 `--plan` 检查资源与已有回合，分组比较增加有效成功样本对测试门的贡献。 |

表 5c 的预算分阶段使用，不直接相加。设置 `--real-ratio 0.3` 后，每轮抽取的仿真与真机窗口数之比约为 7∶3。`MixedWindows` 在真机窗口不足时重复采样。`--real-data` 模式按真机验证集选权重，仿真测试集用于回归检查。

**数据划分与配对限制。** 真机训练集与验证集都需有成功回合。若缺少验证集且训练回合不足五条，`load_real_rows` 会复用训练回合验证，不能据此报告独立验证成绩。遥操作默认写入 `real_teleop` 或 `real_recovery`，而 `Windows` 仅将成功的 `expert` 或 `real` 回合列为参考。混合训练在各域内配对，若真机数据只有默认协议，真机窗口仍可训练，但没有域内配对参考。[采集协议](../teleop_collect.py) · [混训与验证](../door_v1_train.py)

**首次调试顺序**

1. 在仓库根目录确认依赖、合成闭环与仿真资源。`jkrc`、`pyrealsense2` 按上位机系统、控制器及相机版本准备，手柄输入使用 `pygame`。[依赖清单](../requirements.txt) · [适配器入口](../jaka_adapter.py)

   ```bash
   PYTHONPATH=. .venv/bin/python jaka_adapter.py --dry-run --gripper-preset dh_pgi_140_80
   ./create_jaka_dataset.sh --plan
   ./train_jaka.sh --jaka-preset --plan
   ```

2. 以下为现场操作示例。先核对控制器与相机，录入正确的 TCP 和基坐标。`JAKA_IP` 和 `RS_SERIAL` 由实验室设置。确认工具供电、急停和运动空间，清空夹爪与运动路径后再执行后两条命令。`--check-gripper` 会实际开合夹爪。`--teach-home` 要求机器人已启用，选定并核准的起姿写入真机入口的 `JakaConfig.home_joints_rad`。[JAKA SDK](https://www.jaka.com/docs/documents/SDK/en/python.html) · [现场 CLI 实现](../jaka_adapter.py)

   ```bash
   .venv/bin/python jaka_adapter.py --check-robot --ip "${JAKA_IP:?请设置机器人 IP}"
   .venv/bin/python jaka_adapter.py --check-camera --serial "${RS_SERIAL:?请设置腕部相机序列号}"
   .venv/bin/python jaka_adapter.py --check-gripper --ip "$JAKA_IP" --gripper-preset dh_pgi_140_80
   .venv/bin/python jaka_adapter.py --teach-home --ip "$JAKA_IP" --duration 10
   ```

3. 以下命令在仿真中复跑 CPU actor，另存结果。现场应先核验观测同步、保护信号和策略输出，再开展受监护的点动与夹爪回读验证。[控制入口](../CEM_Control.py)

   ```bash
   sim_root=outputs/door_jaka_v1
   sim_run="$sim_root/full/e81c4b434742817d-v3-s1000-eef_only-finetune-wrist_only"
   ./CEM_Control --scene door09 --seed 3000 --episodes 3 --steps 320 \
     --checkpoint "$sim_run/latest.pt" --reference "$sim_root/episodes/ep_000300.h5" \
     --planner actor --device cpu --wrist-only --door-hand right --wrist-gaze-init \
     --report outputs/icem/day1_door09_cpu_actor.json
   ```

4. 真机入口应显式传入交互设备，如 `collect_teleop_episodes(real_root, teleop_input=provider, env=adapter)`。省略输入会选用仿真脚本。构造 `JakaZu5DoorAdapter` 时默认上电并使能，`reset()` 会发起返回示教起姿的运动，须先核准起姿与路径。采集写入 `outputs/jaka_real_day1/episodes/` 后，先做质量检查和训练预检，确认通过后再微调。`--finetune-out` 使用新目录，`--no-sync` 将微调结果保留在本地。沿用上一步的 `sim_run`，从验证指标最优的仿真 ep8 权重初始化。[采集格式](../teleop_collect.py) · [JAKA 训练入口](../train_jaka.sh) · [训练参数](../door_v1_train.py)

   ```bash
   real_root=outputs/jaka_real_day1
   real_run=outputs/jaka_real_day1_finetune
   .venv/bin/python teleop_collect.py --out "$real_root" --validate-only
   ./train_jaka.sh --jaka-preset --pretrained "$sim_run/best.pt" \
     --real-data "$real_root" --real-ratio 0.3 --finetune-out "$real_run" --no-sync --plan
   ./train_jaka.sh --jaka-preset --pretrained "$sim_run/best.pt" \
     --real-data "$real_root" --real-ratio 0.3 --finetune-out "$real_run" --no-sync
   ```

## 6. 仓库目录与核心文件索引

**表 6　按功能查找实现与复现入口**

| 层级 | 文件或目录 | 入口与职责 |
| --- | --- | --- |
| 项目总览 | [`README.md`](../README.md)、[`requirements.txt`](../requirements.txt)、[`.gitmodules`](../.gitmodules)、[`.gitignore`](../.gitignore)、[`pyrightconfig.json`](../pyrightconfig.json) | 项目与基线复现、依赖、子模块、产物忽略及静态分析配置。 |
| 上游模型 | [`lewm/`](../lewm) | 依赖 LeWM 子模块，`module.py` 提供 `ARPredictor`、`SIGReg` 等组件，`jepa.py` 支持 v2，`train.py` 与 `eval.py` 为上游入口。 |
| 门与场景 | [`door_scenes.py`](../door_scenes.py)、[`door_task/environment.py`](../door_task/environment.py)、[`door_task/assets/lever_door.xml`](../door_task/assets/lever_door.xml) | `DoorScene`、`SCENES`、`scene_for`、`LeverDoorObject`、`DoorHandleEnv`、`make_env`，以及把手、斜舌与铰链 MJCF。 |
| 六轴本体与工具 | [`door_task/jaka_robot.py`](../door_task/jaka_robot.py)、[`door_task/assets/jaka_zu5/`](../door_task/assets/jaka_zu5/)、[`door_task/assets/grippers/pgi_140_80.xml`](../door_task/assets/grippers/pgi_140_80.xml) | 注册 JakaZu5，加载 URDF、STL 对应的 MJCF 模型及 PGI-140-80 夹爪与腕部相机。 |
| 六轴验收 | [`door_task/verify_jaka.py`](../door_task/verify_jaka.py)、[`door_task/test_jaka_robot.py`](../door_task/test_jaka_robot.py) | `.venv/bin/python -m door_task.verify_jaka` 复跑四门五档偏航。单元测试另覆盖十门视野及力保护。 |
| 仿真脚本与传感 | [`door_task/scripted_policy.py`](../door_task/scripted_policy.py)、[`door_task/sensors.py`](../door_task/sensors.py)、[`door_task/check.py`](../door_task/check.py)、[`door_task/__init__.py`](../door_task/__init__.py) | `ScriptedDoorPolicy`、`install_sensors`、`training_observation`、门锁夹具及环境验证和环境导出入口。 |
| 环境说明 | [`door_task/README.md`](../door_task/README.md)、[`door_task/NOTICE.md`](../door_task/NOTICE.md)、[`door_task/LICENSE.robosuite`](../door_task/LICENSE.robosuite) | 环境使用、传感格式与许可证。 |
| 主采集 | [`door_v1.py`](../door_v1.py)、[`create_dataset.sh`](../create_dataset.sh)、[`create_jaka_dataset.sh`](../create_jaka_dataset.sh)、[`replace_door_dataset.sh`](../replace_door_dataset.sh) | `collect_one`、`collect`、`inspect`、存储预检及恢复采集。JAKA 入口默认采集 **800** 条，使用至多 **16** 个工作进程。 |
| 训练 | [`door_lewm.py`](../door_lewm.py)、[`door_v1_train.py`](../door_v1_train.py)、[`train_full.sh`](../train_full.sh)、[`train_jaka.sh`](../train_jaka.sh) | `DoorJEPA`、`SpatialTower`、`episode_progress`、探索缓存、`Windows`、`MixedWindows`、`objective`、`fit` 和模型发布。 |
| 跨本体流水线 | [`run_jaka_v2_tonight.sh`](../run_jaka_v2_tonight.sh) | 双本体采集、原生腕部 RGB-D 联合训练与严格保护下的四门 actor 评估。脚本默认规模与表 4g 有差异，本次训练参数见 §1 对应提交的 `metrics.json`。 |
| 控制 | [`CEM_Control`](../CEM_Control)、[`CEM_Control.py`](../CEM_Control.py)、[`door_planner.py`](../door_planner.py)、[`cem_viewer.py`](../cem_viewer.py) | 启动脚本，`DoorCost`、`advance_target_cursor`、`DoorICEM`、`ActorPlanner`、`CEMViewer`。 |
| HAL 与设备 | [`robot_hal.py`](../robot_hal.py)、[`jaka_adapter.py`](../jaka_adapter.py)、[`teleop_collect.py`](../teleop_collect.py) | 安全、传感缓冲、真机 SDK 适配、手柄与键盘输入、HDF5 采集和 QA。 |
| 接近阶段标签与可行性 | [`prepare_approach_pose.py`](../prepare_approach_pose.py)、[`train_approach_pose.py`](../train_approach_pose.py)、[`approach_candidates.py`](../approach_candidates.py)、[`train_frozen_pregrasp.py`](../train_frozen_pregrasp.py) | 位姿误差标签、接近位姿头、候选动作采样、冻结特征的预抓取训练。 |
| 接近诊断与评分 | [`diagnose_handle_approach.py`](../diagnose_handle_approach.py)、[`evaluate_oracle_cem.py`](../evaluate_oracle_cem.py)、[`evaluate_approach_ranking.py`](../evaluate_approach_ranking.py)、[`evaluate_pregrasp_goals.py`](../evaluate_pregrasp_goals.py) | 诊断潜在代价、对照真值目标、候选排序和预抓取目标评价。 |
| 分岔与检索对照 | [`branch_pilot.py`](../branch_pilot.py)、[`rank_pregrasp_branches.py`](../rank_pregrasp_branches.py)、[`branch_closed_loop.py`](../branch_closed_loop.py)、[`approach_geometry_control.py`](../approach_geometry_control.py)、[`sweep_approach_retrieval.py`](../sweep_approach_retrieval.py)、[`summarize_branch_pilot.py`](../summarize_branch_pilot.py) | 分岔采集与评分、接近闭环、几何反馈、视觉检索适用范围扫描及汇总。 |
| 测试 | [`door_task/test_jaka_robot.py`](../door_task/test_jaka_robot.py)、[`door_task/test_scripted_policy.py`](../door_task/test_scripted_policy.py)、[`door_task/test_sensors.py`](../door_task/test_sensors.py)、[`test_door_planner.py`](../test_door_planner.py)、[`test_robot_hal.py`](../test_robot_hal.py)、[`test_jaka_adapter.py`](../test_jaka_adapter.py)、[`test_teleop_collect.py`](../test_teleop_collect.py) | 七个模块的覆盖明细和复现命令见 §4.4。 |
| 本地实验档案 | `outputs/door_v1/`、`outputs/door_handles_v2/`、`outputs/door_jaka_v1/`、`outputs/door_jaka_zu5_v2/`、`outputs/door_panda_v2/`、`outputs/{icem,cem}/` | 历史基线、双本体数据与控制结果。第四阶段闭环 JSON 在 `outputs/icem/v3_cross_embodiment/`，训练产物在 `outputs/*/full/*/`，三文件模型快照见 §1。 |
| 研究与期末材料 | [`report/Meeting1/`](Meeting1)、[`biweeklyreport.md`](../biweeklyreport.md)、[`report/Final_Report.md`](Final_Report.md) | 项目启动资料、双周进展、期末总结报告与期末汇报提纲。 |

## 7. 当前不足与后续工作路线图

**仿真已完成。** 六轴 JAKA Zu 5 建模、负偏航覆盖、原生腕部深度和零超力闭环控制均已通过第四阶段验收。§4.5 所测 MuJoCo 轨迹可达，未遇到关节限位、奇异点或臂与门板碰撞。上述结论限于已测场景，真机仍需独立验证。

**实机标定与域差异。** [`JakaZu5DoorAdapter.from_sim_calibration()`](../jaka_adapter.py) 使用 `JakaConfig`，其中 `tool_mass_kg=1.16` 与 80 mm 行程已和仿真一致。[仿真夹爪](../door_task/assets/grippers/pgi_140_80.xml)的法兰至 TCP 偏移为 **160 mm**，`JakaConfig.tcp_offset_z_m` 默认值为 **150 mm**。后者仅作元数据，须现场核对控制器实际启用的 TCP。剩余光学差异包括相机外参、反光与近距深度缺测，接触差异包括指垫摩擦、夹爪受阻时的实际开度和锁舌阻力。

**表 7　后续任务与验收依据**

| 阶段 | 优先工作 | 可交付的验收证据 |
| --- | --- | --- |
| **实验室标定** | 实测基座变换、TCP、夹爪有效开度与回读、腕部相机外参。核对实际工具负载、腕力信号、原生保护及软件持位。 | 标定记录、开度与腕力实测曲线、保护与接管日志。 |
| **实机部署与验收** | 接通真机闭环、示教点回放及门角标签。按表 5c 采集目标域数据，比较 ep10 actor 与少样本混训后的表现，记录各操作阶段的失败原因。 | HDF5 质检、独立留出真机回合的开门成功率、端到端周期、图像延迟与保护计数。 |
| **长期研究** | 检验真实腕部深度的近距可用区间、反光缺测与 RGB-D 对齐，比较相同起点的 Y/Z 定位误差。研究跨实体门泛化、夹爪反馈对抓握时序的影响和受限在线残差适配。 | 同硬件的 RGB / RGB-D 对照、跨门和跨光照测试、残差关闭与开启的配对结果及回退记录。 |

下一阶段以 **ep10 跨本体 actor** 为仿真对照。实机验收重点是**真实开度与保护信号、端到端闭环周期、独立真机回合的开门成功率**。

## 附录：期末汇报 PPT 建议提纲（10 页）

| 页码 | 建议页标题 | 报告取材位置 | 讲解重点 |
| ---: | --- | --- | --- |
| 1 | 机械臂能否跨门开锁并拉开门？ | [§1 表 1](#1-项目概述与核心成果摘要) | 展示五个操作阶段，明确所有开门成绩来自仿真。 |
| 2 | 如何判定开门成功？ | [§2.1 动作与判据](#21-门锁机器人及动作定义)、[§2.2 表 2a](#22-十种物理门与场景留出) | 区分把手下压与门角达标，标出两扇测试门。 |
| 3 | 数据采集覆盖了哪些情况？ | [§2.3 表 2b、2c](#23-三代数据集与存储取舍) | 并排展示存储开销与偏航成功率，标明这是脚本采集。 |
| 4 | 固定视角基线为何失效？ | [§3.1 表 3a](#31-第一阶段从固定视角基线到-doorjepa-v3)、[§4.2 配对基线](#42-固定视角基线与双视角闭环控制) | 从两组 0/2 引出预抓取对照，区分到位与开门。 |
| 5 | DoorJEPA 如何选择动作？ | [§3.1 图 1、表 3b](#31-第一阶段从固定视角基线到-doorjepa-v3) | 沿图讲解多模态编码、五步预测、actor 提案与 iCEM 筛选。 |
| 6 | 双视角模型在测试门上表现如何？ | [§4.1 表 4a、4b](#41-训练过程与权重选择)、[§4.2 表 4c](#42-固定视角基线与双视角闭环控制) | 说明 ep5 的选择依据，分列四门 10/12 与测试门 5/6。 |
| 7 | 单腕相机如何对齐抓握进度？ | [§3.2 表 3c 与错位实例](#32-第二阶段jaka-右门单腕相机的四项排查) | 用首次闭爪索引 17 → 123 解释参考帧 68 → 2。 |
| 8 | 两阶段的搜索收益和时延有何差异？ | [§4.3 表 4d、4e](#43-jaka-右门单腕相机闭环与失败分析) | 对照第三阶段 Panda 代理仿真与 §4.5 表 4h 的六轴仿真，分别比较同权重下的 actor 和 iCEM。 |
| 9 | 从仿真到真机还缺什么？ | [§5.1 表 5a](#51-实验室配置与选型)、[§5.2 图 2、表 5b](#52-软件分层安全与待接线接口) | 沿虚线指出待集成接口，说明开度回读、力保护与周期限制。 |
| 10 | 本学期完成了什么，下一步如何验收？ | [§4.4 表 4f](#44-工程质量与单元测试)、[§5.3 表 5c](#53-实机采集少样本混训与首次调试)、[§7 表 7](#7-当前不足与后续工作路线图) | 总结 ep10 跨本体 22/24、零超力、209 项测试和合成自检，给出真机采集预算与独立验收指标。 |
