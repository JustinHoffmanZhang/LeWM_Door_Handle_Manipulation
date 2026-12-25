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
- [x] 在 MuJoCo / robosuite 中导入 `JAKARobotics/jaka_ros2` 的官方 6-DOF JAKA Zu 5 URDF 与 7 个 STL 网格，集成大寰 DH-Robotics PGI-140-80 平行夹爪（工具质量 1.16 kg，行程 80 mm，哑黑外壳 95×61.7×86 mm）和支架式 RealSense 腕部 RGB-D 相机。见 `door_task/jaka_robot.py`、`door_task/assets/jaka_zu5/`、`door_task/assets/grippers/pgi_140_80.xml`。
- [x] 完成六轴运动学、可达性、限位、奇异点、碰撞与 500 Hz 腕力核验。`door_task/verify_jaka.py` 在四门 × 五档偏航（−20° 至 +20°）下开门 **20/20**，臂与门板碰撞 0 次，138,825 个物理子步中力保护触发 0 次，峰值 25.20 N / 3.22 N·m。最小可操作度 0.0315，最小关节限位余量 0.720 rad（41.3°）。十门腕部视野检查 **50/50** 可见，静态重力补偿残差 0.000 N。
- [x] 重新采集两套原生腕部 RGB-D 数据，按 −20°、−10°、0°、+10°、+20° 等间距网格采样，保存 256×256 `float32` 深度与 256×256×3 `uint8` RGB。每套另有 120 条柔顺探索回合，每条最多 320 步。
  - `outputs/door_jaka_zu5_v2` 主回合质检通过 453/500，超过 45 N 的回合 0/500，峰值 32.2 N，探索成功 88/120。
  - `outputs/door_panda_v2` 主回合质检通过 500/500，超过 45 N 的回合 0/500，峰值 39.3 N，探索成功 114/120。
- [x] 联合训练 DoorJEPA v3（`wrist_rgbd`、`eef_only`）。`origin/models/door-v1/508160e086fb53f0-v3-s1000-efb18fcd @ e2074aa01f90`（ep10）在严格 `--safety-abort` 下沿用 45.0 N / 12.0 N·m 阈值，以下各组力保护均未触发。
  - 六轴 JakaZu5 的 CUDA actor 成功 **11/12（91.7%）**，峰值 32.4 N / 3.10 N·m，规划 p95 为 8.35–8.89 ms。CPU 单测 `door09` 成功 2/3，p95 为 19.34–19.67 ms。
  - 七轴 Panda 的 CUDA actor 在 ep10 成功 **11/12（91.7%）**，ep11 达 **12/12（100.0%）**，后者峰值 24.9 N / 3.74 N·m。
- [ ] 进实验室后标定基座变换、TCP、夹爪实际开度回读与相机外参。`JakaZu5DoorAdapter.from_sim_calibration()` 使用 `JakaConfig`，其中 `tool_mass_kg=1.16` 和 80 mm 行程与仿真一致。仿真 TCP 偏移为 160 mm，配置默认值为 150 mm，须按实测值核对控制器的活动 TCP。

#### 汇报与文档口径同步
- [x] 已更新 [期末报告](report/Final_Report.md)，区分第三阶段 Panda 代理仿真与第四阶段双本体仿真。若使用 `report/期末汇报_门把手操作_定稿.pptx`，汇报前仍需手动刷新第 4、8、9、10 页。
- [x] 已更新报告 §7 风险清单。在已测 MuJoCo 场景中，六轴可达性、奇异点和超力风险已通过验收。剩余 Sim-to-Real 风险集中在硬件标定及光学、接触域差异。

### 4. 解决进度更新（2026-12-25）

**仿真问题已解决，实机验收待完成。** §1–2 保留 2026-12-24 的原始排查记录。第四阶段已用同一套 ep10 权重在两种本体上完成四门闭环，合计 **22/24**，力保护触发 **0** 次，七个测试模块 **209/209** 通过。分门结果与实机计划见 [期末报告 §4.5、§7](report/Final_Report.md)。
