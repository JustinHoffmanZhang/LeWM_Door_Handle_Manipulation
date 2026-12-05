# LEWM 机械臂开门研究

基于 LeWorldModel（LEWM）开展机械臂操作门把手与开门任务的研究。

项目首先在 MuJoCo 中搭建包含门板、杠杆式把手与末端执行器的仿真环境，通过脚本化策略采集操作轨迹，训练 LeWM 的编码器与预测器，在潜在空间中学习动作条件下的状态转移规律，并利用 CEM 规划实现闭环控制。关键研究问题包括接触状态突变（把手解锁、门开始移动）的预测能力，以及 SIGReg 正则化对潜在状态分离度的影响。

当前的[门把手操作环境](door_task/README.md)支持 RGB 观测、七维动作和接触事件记录。启用[训练传感器](door_task/README.md#训练传感器)可同步读取固定与腕部 RGB-D、腕部六维力/力矩、左右指垫触觉和腕部 IMU。[脚本开门策略](door_task/README.md#脚本开门)控制 Panda 抓住并下压执手，使弹簧斜舌缩回，再沿铰链轨迹拉开门。采集脚本生成 HDF5 回合及传感器回放，训练脚本用固定相机观测训练视觉基线。闭环规划待接入。

在本目录运行：

```bash
PYTHONPATH= .venv/bin/python -m door_task.scripted_policy  # 自动开门
PYTHONPATH= .venv/bin/python door_demo.py                  # 交互窗口
PYTHONPATH= .venv/bin/python door_demo.py --headless --steps 200
PYTHONPATH= .venv/bin/python -m door_task.check            # 物理与接口检查
```

若当前位于外层工作区 `~/projects/LeWM_Door_Handle`，运行 `./LeWM_Door_Handle_Manipulation/run_door.sh`，脚本会选择正确的解释器路径。在本目录可直接运行 `./run_door.sh`。

官方夹爪抓取演示及运行说明见 [mujoco_gripper_demo](mujoco_gripper_demo/README.md)。

## 创建数据集与全量训练

在 Ubuntu 的项目目录运行下面两个脚本。它们使用项目的 Python 3.10 虚拟环境 `.venv` 和固定的系统盘输出目录。新克隆需先按 `requirements.txt` 安装依赖，并运行 `git submodule update --init lewm`。

```bash
./create_dataset.sh       # 续采到总计 1000 条轨迹，检查对齐并生成回放
./train_full.sh           # 用当前已完成的全部轨迹划分数据，训练到第 5 个完整 epoch
```

**十个场景。** 全部使用 Panda、桌面比例门和弹簧锁舌，改变执手安装高度、杆长、回位弹簧、铰链摩擦、下压到锁舌行程的传动比和门板颜色。door01–door06 用于训练，door07–door08 用于验证，door09–door10 用于测试。每十条轨迹轮流覆盖全部十种门；默认 1000 条对应每种门 100 条。HDF5 属性保存场景编号和完整配置，清单含场景编号。可在配置文件 `door_scenes.py` 查看具体数值。

单独运行一种门并导出回放：

```bash
PYTHONPATH= MUJOCO_GL=egl .venv/bin/python -m door_task.scripted_policy --scene door09 --randomize --seed 1000 --gif outputs/door09.gif
```

旧单门数据和断点仍在 `outputs/door_v1/`，两个脚本均可加 `--legacy` 使用。旧版采集正在运行时，请等它结束或在原终端按 Ctrl+C，再启动新采集。

**数据。** 每回合一个无损压缩的 HDF5 文件。每个控制步记录双视角 256×256 RGB-D、23 维本体状态、腕力、指垫触觉、IMU、时间、七维动作、专家阶段和事件。观测及仿真诊断各有 T+1 行，动作及事件各有 T 行。每四条轨迹有一条在下压阶段插入十步提前轻拉；成功和超时都保留。采集中断后，原命令按种子和编号补齐缺少的回合。数据、清单及首回合预览位于 `outputs/door_scenes_v1/{episodes,manifest.csv,alignment.gif}`，整个输出目录被 Git 忽略。

**空间。** 两个入口都以十进制 GB 计量：整个项目最多 120 GB，包括虚拟环境、所有输出、本地模型、优化器以及 `.git` 中累计的模型版本。系统分区至少保留 30 GB。采集每条轨迹前按最坏体积预检，还为训练及 Git 留出 2 GB。达到任一限制会提示并停止，已完成的轨迹或 epoch 可复用。按本机已有轨迹约 78 MB/条估计，1000 条 HDF5 约 78 GB；实际压缩体积取决于轨迹。可先查看本机实时读数或调低规模。

```bash
./create_dataset.sh --plan
./create_dataset.sh --episodes 100
./create_dataset.sh --inspect
./train_full.sh --plan
./train_full.sh --epochs 10 --batch-size 8
```

**全量训练。** 按完整回合划分，同一门配置的全部轨迹固定归入同一个集合。每轮无放回打乱并遍历训练集的每一个四帧窗口，保留最后一个小批量。每轮遍历全部验证窗口选最优模型，在目标轮数结束时用最优权重评估全部测试窗口。模型使用固定相机 RGB（缩放至 112×112）及三个七维动作，动作归一化只用训练集。模型为 ViT-Tiny、LeWM 动作预测器与 SIGReg（权重 0.09）。测试报告的 prediction MSE 衡量潜变量预测误差。采集了腕部相机、深度和力觉，可用于后续模型。

**内存与续训。** 按窗口从 HDF5 读图，数据加载子进程数为 0。根据可用 RAM、CUDA 空闲显存和桌面预留量选择批量，PyTorch 显存预算最高 5 GiB；显存不足会减小批量并从上一个完整 epoch 重试。每轮原子保存本机断点 `outputs/door_scenes_v1/full/<数据签名>-s<训练种子>/resume.pt`，包含模型、优化器和历史。相同数据和种子再次运行会续训；新增轨迹后自动创建独立训练目录。可用 `--epochs` 增加目标总轮数。

**Git 同步。** 两个入口和实现随源码分支同步。每个完整 epoch 将当前权重 `latest.pt`、验证最优权重 `best.pt` 和 `metrics.json` 提交并推送到独立分支 `origin/models/door-v1/<运行编号>`，终端会显示分支名；完成测试后更新同一分支的指标。模型在该分支根目录，演示数据和优化器只存在本机。同步使用仓库的 `origin`、Git 身份和现有推送凭据，保持当前工作分支和暂存区不变。普通 Git 会保留历轮权重历史，空间预检会计入这些对象。推送失败会暂停，重跑训练命令即可补传并继续，也可单独重试同步。

```bash
./train_full.sh --sync-only
git ls-remote --heads origin 'models/door-v1/*'
```

## CEM 控制可视化

在 Ubuntu 桌面终端运行：

```bash
./CEM_Control --gui --scene door01 --report outputs/cem/door01.json
```

窗口并排显示固定相机、腕部相机和本次规划末步的参考目标。下方曲线显示最近 120 步门角，横线为成功角度阈值。点击按钮或按空格暂停、继续；按 Esc 或关闭窗口退出。最终画面保留到关闭窗口。报告中的成功率只统计已完成回合。批量无窗口评估时省略 `--gui`。
