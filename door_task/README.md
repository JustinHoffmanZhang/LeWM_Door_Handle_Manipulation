# 门把手操作环境

使用 MuJoCo 3.3.0、robosuite 1.5.2 和 Python 3.10，建立可供脚本策略和 LeWM 使用的 `reset()` / `step(action)` 环境。
当前支持 RGB 观测、状态与接触事件记录和脚本开门。HDF5 轨迹导出和首版视觉模型训练见[创建数据集与全量训练](../README.md#创建数据集与全量训练)。CEM 闭环规划待接入。

## 场景与任务

默认场景由 Panda 七自由度机械臂、双指夹爪、桌面、固定门框、门板、圆座执手及滑动弹簧斜舌组成。
下压执手带动方轴，单向传动将斜舌缩回门边，随后可拉门；水平或上抬时，斜舌平面被门框扣板挡住。松手后把手与斜舌分别由弹簧复位。关门时，斜舌的斜面受扣板挤压而退让，越过扣板后再次弹出。三个关节都由物理作用驱动。

| 参数 | 当前设置 |
| --- | --- |
| 门板尺寸 | 0.44 × 0.04 × 0.58 m |
| 门板质量 | 约 2.43 kg，沿用上游参数 |
| 门铰链范围 | 0～90°，MuJoCo 软约束可能产生少量越界 |
| 把手关节范围 | 水平 0° 至下压约 40°，带回位弹簧、摩擦和阻尼 |
| 物理步长 | 0.002 s，500 Hz |
| 策略频率 | 20 Hz，每次动作推进 25 个物理步 |
| 默认初始状态 | 固定门的位置、方向和机器人姿态；Panda 基座相对原桌面配置沿世界 X、Y 平移 −0.14、−0.15 m，为下压后拉门留出空间 |
| 成功条件 | 连续 5 个控制步采样到门角度 ≥60° |
| 回合长度 | 默认 1000 个控制步，即 50 s |

成功标记在本回合内保持为真，`reset()` 后清零；`done` 表示达到回合时长，不会因成功而提前结束。
这是基于 robosuite 门机构的简化台架模型，尚未按真实门锁标定，来源和差异见 [NOTICE.md](NOTICE.md)。

## JAKA Zu 5 与 PGI-140-80

`make_env(robot="JakaZu5", door_hand="right", right_base_layout="hinge_side", wrist_gaze_init=True, compliant_osc=True)` 选用六轴机械臂、平行夹爪和腕部相机。右开门基座位于铰链侧，支架底部世界坐标为 (0.335, 0.290, 0) m，偏航角为 0。六轴默认起姿即腕部取景姿态。两种机械臂共用世界坐标系的七维 OSC 位姿增量与夹爪动作接口。

机械臂的关节变换、位置和力矩范围、惯性参数及网格来自 `assets/jaka_zu5/jaka_zu5.urdf` 和同目录下的 STL 文件。减速器折算惯量和关节阻尼采用仿真值。夹爪外壳质量为 1 kg，两个滑指各按 0.08 kg 建模，沿相反方向各移动 40 mm。法兰到夹持点的距离为 160 mm。夹指、接触参数、相机支架及 D455 外参为仿真假设，未做实机标定。

`inner_force_limit=True` 或 `compliant_osc=True` 时，每 2 ms 采样一次腕力和力矩。利用工具子树的质量和实时质心补偿重力，预测上升载荷，并在积分前用 MuJoCo 前向动力学估计和修正超限方向上的控制力矩。若四次修正后预测值仍达到 45 N 或 12 N·m，控制器会逐步将指令向补偿力矩靠拢，优先采用首个满足目标的指令。若均未达标，则选择力和力矩相对各自限值的最大比例最低的候选指令。仿真继续积分，仅在积分后实测值达到任一限值时计入 `trips`。可通过 `env.force_limiter` 的 `peak_force`、`peak_torque`、`interventions` 和 `trips` 查看本回合统计。该机制只适用于仿真。

从项目根目录运行 20 回合验证并生成重置和抓握预览图。去掉 `--preview` 可仅运行物理验证。

```bash
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python -m door_task.verify_jaka --preview
```

## 启动

从项目根目录 `LeWM_Door_Handle_Manipulation/` 运行。依赖版本见 [项目 requirements.txt](../requirements.txt)。

```bash
PYTHONPATH= .venv/bin/python -m door_task.scripted_policy
PYTHONPATH= .venv/bin/python -m door_task.check
```

`PYTHONPATH=` 为本次命令清空 ROS 等环境提供的包搜索路径。采集 RGB 图像时可用 `MUJOCO_GL=egl` 启用离屏渲染。

## 脚本开门

脚本在无窗口模式运行，达到环境的成功条件就结束，400 个控制步内未达到则报告失败。

```bash
PYTHONPATH= .venv/bin/python -m door_task.scripted_policy --randomize --seed 100 --episodes 50 --report outputs/scripted/randomized.json
MUJOCO_GL=egl PYTHONPATH= .venv/bin/python -m door_task.scripted_policy --gif outputs/scripted/opening_preview.gif
```

每个回合使用 `--seed` 加回合序号作为种子。报告记录初始把手位置、各阶段起始步、最终角度和成功标记。任一回合超时，命令返回非零退出码。GIF 记录首个回合。

脚本用仿真提供的关节轴和锚点计算末端目标。Panda 先张开夹爪斜向接近把手，再闭合夹爪。连续检测到双指接触后，夹爪沿把手转轴向下压。下压角达到 0.53 rad（约 30°）且仍有双指接触时，策略开始沿铰链圆弧拉门，直至门角连续 5 个控制步达到 60°。报告的 `pull_start` 保存开始拉门时的下压角、抓取点下降距离、斜舌缩回量和门角。

若要接入轨迹采集，在每次 `env.reset()` 后用初始观测创建策略，然后在每个控制步调用一次：

```python
from door_task.scripted_policy import ScriptedDoorPolicy

obs = env.reset()
policy = ScriptedDoorPolicy(env, obs)
while True:
    action = policy.action(obs)
    next_obs, reward, done, info = env.step(action)
    # 在这里记录 obs、action、next_obs 和 info
    obs = next_obs
    if done or info["success"]:
        break
```

## 策略接口

在内层项目目录导入：

```python
import numpy as np
from door_task import make_env

env = make_env(camera_obs=True, seed=0)
try:
    obs = env.reset()
    action = np.zeros(7)
    action[-1] = -1.0
    next_obs, reward, done, info = env.step(action)
    image = next_obs["agentview_image"]  # uint8，256 × 256 × 3
    state = info["task_state"]
    events = info["physics_events"]
finally:
    env.close()
```

七维动作依次为 `[dx, dy, dz, drx, dry, drz, gripper]`，范围均为 `[-1, 1]`。
`OSC_POSE` 将平移缩放至每步最大 0.05 m、轴角旋转分量缩放至 0.5 rad；旋转分量不是欧拉角。
夹爪指令 −1 表示张开，+1 表示闭合。控制器显式使用世界坐标系。

观测包含机器人关节位置、速度、末端位置和四元数、夹爪位置，以及 `handle_pos`、`handle_qpos`、`hinge_qpos`。
`task_state` 的字段顺序由 `environment.TASK_STATE_FIELDS` 给出，末尾新增斜舌缩回量 `bolt_retraction_m`（米，向内为正），其余字段包含门和把手的角度 / 角速度、双指接触数、锁舌接触数和法向力、阶段标签及成功标记。
`info["task_state"]` 提供同一组数据的命名字典及仿真时间。角度单位为 rad，角速度为 rad/s，法向力为 N。

默认图像遵循 robosuite 的 OpenGL 行方向；需要通常的上到下图像时使用 `image[::-1].copy()`，或统一设置 robosuite 的图像约定。
脚本策略导出的 GIF 已做方向转换。物体真值和接触状态可用于调试和评估。视觉 LeWM 实验应显式选择图像与机器人自身状态作为模型输入，避免把评估标签混入输入。

设置 `make_env(randomize_placement=True, seed=...)` 或为脚本策略传入 `--randomize --seed 3`，可在每次重置时对门的位置、朝向做小范围随机化。
相同种子对应相同随机序列；默认关闭随机化，便于先调试操作策略。

## 训练传感器

`make_env(training_sensors=True)` 启用低维传感器，支持无图形环境。加上 `camera_obs=True` 可同时获取固定相机和腕部相机的 RGB 与配准深度。默认的 `camera_obs=True` 单独使用时仍只渲染固定 RGB。以上观测在重置时刻以及每个控制步结束时采样，频率为 20 Hz。

在内层项目目录用 `MUJOCO_GL=egl PYTHONPATH= .venv/bin/python` 启动 Python：

```python
from door_task import make_env
from door_task.scripted_policy import ScriptedDoorPolicy
from door_task.sensors import training_observation

env = make_env(camera_obs=True, training_sensors=True)
try:
    obs = env.reset()
    expert = ScriptedDoorPolicy(env, obs)
    before = training_observation(obs)
    action = expert.action(obs)
    next_obs, reward, done, info = env.step(action)
    after = training_observation(next_obs)
    # 一条转移为 (before, action, after)，info 可另存为仿真评估标签。
finally:
    env.close()
```

| 训练样本字段 | 形状与含义 |
| --- | --- |
| `pixels`、`pixels_wrist` | 两个视角各自的 256×256×3 RGB，uint8，左上角为原点 |
| `depth_m`、`depth_m_wrist` | 与 RGB 对齐的光轴深度，float32，米。单腕模式及 JAKA 腕部深度为 256×256，其余为 256×256×1 |
| `proprio` | Panda 为 23 维，JAKA 为 21 维。依次为各关节角（rad）、各关节速度（rad/s）、世界系夹持点位置（m，3）、夹持点姿态（xyzw，4）、夹爪总宽度（m）及开合速度（m/s，正值为张开） |
| `wrist_wrench` | 6 维，夹爪 `ft_frame` 局部坐标系的原始力 Fx/Fy/Fz（N）与力矩 Tx/Ty/Tz（N·m）；包括负载、重力和运动响应 |
| `fingerpad_normal_force` | 2 维，左、右指垫各自感知区域内的总法向接触力（N），可感知任意物体或对侧指垫 |
| `wrist_imu` | 6 维，同一腕部局部系的加速度计读数（含重力效应，m/s²）和角速度（rad/s） |
| `time_s` | 回合内仿真时间（秒），用于对齐图像、状态和动作，reset 后回到零 |

原始 `obs` 的深度键为 `agentview_depth_m`、`robot0_eye_in_hand_depth_m`，图像行方向遵循 robosuite 的设置。`training_observation` 统一 RGB 与深度的行方向，只选取上表中的观测。门角、锁舌缩回量、接触对象身份、成功标记继续从任务诊断接口读取。腕部力与触觉为控制步末端的瞬时值，区间内的力峰值可能出现在两次采样之间。

LeWM 纯视觉基线可先使用 `pixels` 和对应的七维动作。融合腕部画面、深度、触觉或本体状态需要在数据加载与模型中显式接入这些字段。真机对应的腕力需统一载荷补偿与坐标系，指垫触觉、IMU 和深度则取决于实际安装的传感器。

## 接触与阶段标签

`info["physics_events"]` 在每个物理步检测左指、右指与把手，以及锁舌与门框的接触开始 / 结束，附带仿真时间戳。
这里的接触指 MuJoCo 中进入约束求解的几何接触，不是基于距离或把手角度猜测的抓握成功。
接触力只在控制步结束时作为状态输出；当前没有保存每个物理步的力曲线。

`info["events"]` 是控制步上的阶段和接触变化。主要标签：

| 标签 | 定义与限制 |
| --- | --- |
| `handle_turned` | 正向下压角 ≥0.53 rad，是可调的阶段阈值，不能单独证明解锁 |
| `door_released` | 门角度 >0.05 rad，超过本模型在检查力矩下的锁舌阻挡区间 |
| `door_motion_started` | 门角度 >0.04 rad 且角速度绝对值 >0.02 rad/s 时的上升沿 |
| `success` | 达到开门角度并满足连续控制步数量 |

闭门但未施加拉力时，锁舌可能没有接触门框。因此“没有接触”或“接触结束”都不能独立作为解锁真值。
研究接触状态突变时，应结合物理步事件、把手角度与门运动，而不是把这些阶段阈值当成真实门锁传感器。
左、右指同时接触只是接触证据，不等同于已经稳定抓住把手。

## 输出与验证

`python -m door_task.check` 将检查报告写到 `outputs/door_task/validation.json`，重复运行会更新该文件。脚本策略通过 `--report` 输出回合汇总，通过 `--gif` 输出首回合的相机画面。
采集训练数据时，可逐步调用脚本策略，保存对齐的 `(obs_t, action_t, obs_t+1)` 和事件标签。

检查程序验证：完整场景稳定步进、固定初始状态可重现、末端沿世界 X 方向移动、夹爪闭合、非法动作拒绝、成功保持时间及重置、物理步接触事件和法向力。
它还直接加载同一份门 MJCF，对隔离的门机构施加诊断力矩，比较未压、上抬、浅压和充分下压后的门角，并验证松手回位、斜舌退让以及关门后重新入扣。
隔离机构检查使用诊断力矩。完整环境中的成功保持时间通过 Panda 执行脚本策略验证。

开门策略的回归测试覆盖固定门位、随机偏移门位和回合提前截断。

```bash
PYTHONPATH= .venv/bin/python -m unittest door_task.test_scripted_policy
```

实现参考：[robosuite 自定义环境](https://robosuite.ai/docs/tutorials/add_environment.html)、[MuJoCo 接触模型](https://mujoco.readthedocs.io/en/3.3.0/computation/index.html#collision-detection)。

旧版向上抬把手的轨迹具有不同的动力学。采集时请用独立目录，并保存本版机构标识 `downward_lever_slide_v1`。
