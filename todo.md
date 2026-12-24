# TODO

## P0：第三阶段仿真本体仍为 7-DOF Panda，未替换为 6-DOF JAKA Zu 5

**发现日期**：2026-12-24

### 1. 问题描述与代码核实
第三阶段“单腕实机适配（JAKA）”方案（`--jaka-preset` / `outputs/door_jaka_v1`）在仿真环境中**并未替换为实验室目标硬件 6 自由度 JAKA Zu 5 与大寰 PGI-140-80 夹爪**，全程仍硬编码使用 **7 自由度 Franka Emika Panda** 及 Panda 默认平行夹爪，仓库内目前也不包含 JAKA Zu 5 / PGI-140-80 的 MJCF 或 URDF 模型资产。

关键代码位置：
- `door_task/environment.py`（L162–L166）：硬编码 `load_composite_controller_config(robot="Panda")` 与 `super().__init__(robots="Panda", ...)`。
- `door_task/environment.py`（L31–L34）：`WRIST_GAZE_QPOS["right"]` 为 7 维关节角（Panda 7-DOF），而真机接口 `jaka_adapter.py` 中 `JakaConfig.home_joints_rad` 为 6 维（JAKA Zu 5 6-DOF）。
- `door_v1.py`（L40）与 `train_jaka.sh`（L28–L29）：`--jaka-preset` 仅将门改为右置把手（`door_hand="right"`）、启用 `wrist_gaze_init=True`、切换为单腕 RGB（`wrist_only`）和 11 维末端状态（`eef_only`），未更换仿真机械臂本体。

### 2. 架构影响评估
- **已在接口层面跨本体解耦的部分**：
  - 状态输入：`door_lewm.py` 的 `eef_only`（11 维）去掉了前 14 维的 7 轴关节角/角速度，仅保留世界系末端位置（3）+ 旋转 rot6d（6）+ 夹爪开度与开合速度（2）。
  - 动作输出：策略输出世界系 7 维末端笛卡尔增量（平移 3 + 旋转 3 + 夹爪 1），真机侧由 `JakaZu5DoorAdapter` 调用 JAKA SDK `servo_p` 执行 6-DOF 逆解。
- **仍存在的真实 Sim-to-Real 风险**：
  1. **6-DOF 可达性与奇异点未验证**：7 轴 Panda 具备 1 维零空间冗余，易于避开肘部限位和奇异区；6 轴 JAKA Zu 5 无冗余自由度，在相同相对位姿下能否完整走完“接近 → 对准 → 抓握 → 下压解锁 → 沿铰链圆弧拉门至 60°”轨迹尚未经过 6-DOF 运动学验证。
  2. **腕部相机视觉域与外参差距**：单腕相机视野底部可见 Panda 白色指尖夹爪，与真机大寰 PGI-140-80 夹爪外观、厚度及 RealSense L515/D455 相对 TCP 的安装外参、FOV 均不一致。
  3. **夹爪接触几何与行程差异**：Panda 夹爪手指几何、接触面与 TCP 偏移不同于 PGI-140-80，对 26 mm 门把手的对准余量与受力特性存在差异。
  4. **基座偏移与起姿不可复用**：仿真中的 `base_offset` 和 7 轴 `WRIST_GAZE_QPOS` 不能直接迁移到 6 轴 JAKA Zu 5；同时当前脚本与汇报中的“JAKA 适配”命名容易引发评审误解。

### 3. 待办事项

#### 工程与仿真修复
- [ ] 获取并导入 **JAKA Zu 5（6-DOF）** 官方 URDF/MJCF 模型，以及 **大寰 PGI-140-80 平行夹爪** 与 **RealSense L515 / D455 腕部相机** 的几何和安装外参，在 MuJoCo / robosuite 中构建真实 6-DOF 仿真环境。
- [ ] 在 6-DOF JAKA Zu 5 仿真中核验机械臂基座相对门体的安装位姿、`home_joints_rad` 6 轴起姿，以及下压解锁与沿铰链圆弧外拉至 ≥60° 全过程的**可达性、关节限位、奇异点与碰撞余量**。
- [ ] 使用真实 JAKA Zu 5 + PGI-140-80 仿真环境重新采集单腕数据集（同步补齐负偏航 `-20° / -10°` 样本），验证单腕视觉域对齐效果并重新训练/微调 `DoorJEPA v3` 模型。
- [ ] 核对仿真 `JakaZu5DoorAdapter` 与真机标定参数（基座坐标变换、TCP、夹爪实测开度读回与腕部相机外参）的一致性。

#### 汇报与文档口径同步
- [ ] 在 `report/期末汇报_门把手操作_定稿.pptx`（第 4、8、9、10 页）及 `report/Final_Report.md` 中明确表述：当前第三阶段属于**基于 7-DOF Panda 代理仿真的跨本体（11 维末端空间 + 单腕 RGB）接口适配**，尚未完成 6-DOF JAKA Zu 5 仿真本体建模。
- [ ] 将“6-DOF 可达性/奇异点未验证”与“夹爪外观/腕部相机外参域差异”明确纳入现存问题与下一阶段优先事项。
