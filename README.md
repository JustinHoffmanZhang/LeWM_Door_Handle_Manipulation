# LEWM 机械臂开门研究

基于 LeWorldModel（LEWM）开展机械臂操作门把手与开门任务的研究。

项目首先在 MuJoCo 中搭建包含门板、杠杆式把手与末端执行器的仿真环境，通过脚本化策略采集操作轨迹，训练 LeWM 的编码器与预测器，在潜在空间中学习动作条件下的状态转移规律，并利用 iCEM 规划实现闭环控制。关键研究问题包括接触状态突变（把手解锁、门开始移动）的预测能力，以及 SIGReg 正则化对潜在状态分离度的影响。

当前的[门把手操作环境](door_task/README.md)支持 RGB 观测、七维动作和接触事件记录。启用[训练传感器](door_task/README.md#训练传感器)可同步读取固定与腕部 RGB-D、腕部六维力/力矩、左右指垫触觉和腕部 IMU。[脚本开门策略](door_task/README.md#脚本开门)控制 Panda 抓住并下压执手，使弹簧斜舌缩回，再沿铰链轨迹拉开门。采集脚本生成 HDF5 回合及传感器回放，训练脚本用固定相机观测训练视觉基线。门控入口 `./CEM_Control` 每执行一步便根据新图像重新规划。

在项目根目录使用 Python 3.10 环境。完整依赖版本见 [requirements.txt](requirements.txt)。已有项目虚拟环境时，可运行以下命令。

```bash
PYTHONPATH= .venv/bin/python -m door_task.scripted_policy
PYTHONPATH= .venv/bin/python -m door_task.check
PYTHONPATH= .venv/bin/python -m unittest door_task.test_scripted_policy
```

上游 LeWM 的训练入口是 `lewm/train.py`，评估与规划入口是 `lewm/eval.py`。基准数据准备、训练和评估方法见 [LeWM README](lewm/README.md)。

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

## iCEM 门控与可视化

门控默认使用 iCEM。LeWM 的实时控制实验采用了带时间相关噪声和精英复用的 iCEM，在部分困难任务上也观察到成功率下降。本项目沿用原始 iCEM 的逐轮缩减采样和跨步精英记忆，适合检验有限推演预算下的开门表现。[LeWM 控制器对比，附录 C.2](https://arxiv.org/html/2609.36305v1#A3.SS2) · [iCEM 原论文](https://proceedings.mlr.press/v155/pinneri21a.html)

默认时域为 5 步。每次规划从 32 条七维动作序列中选出 6 条精英，后两轮分别评估 16 和 12 条。扰动采用 β=2 的时间相关噪声。控制器执行代价最低序列的首个动作，再把剩余序列和精英轨迹对齐到新观测。模型评分和仿真执行使用相同的 `tanh` 动作映射。

使用当前多把手数据的权重和成功训练回合作为参考，在项目目录运行：

```bash
data=outputs/door_handles_v2
./CEM_Control --gui --scene door01 --seed 3000 \
  --checkpoint "$data/full/5999d98061bdeb36-s1000/best.pt" \
  --reference "$data/episodes/ep_000000.h5" --report outputs/icem/door01.json
```

配对评估时保持权重、参考、种子和步数一致，添加 `--planner cem` 并指定独立的报告路径即可复现原规划器。JSON 报告的 `settings.planner` 标识本次使用的算法。

窗口并排显示固定相机、腕部相机和本次规划末步的参考目标。下方曲线显示最近 120 步门角，横线为成功角度阈值。点击按钮或按空格暂停、继续；按 Esc 或关闭窗口退出。最终画面保留到关闭窗口。报告中的成功率只统计已完成回合。批量无窗口评估时省略 `--gui`。

### 复现单门数据的接近阶段位姿标签

在项目根目录运行。保留原始 `outputs/door_v1/manifest.csv`、其列出的 `episodes/*.h5`、对应的门模型 XML、环境和脚本策略代码。本次使用 Python 3.10.22、NumPy 1.26.4、SciPy 1.15.3、MuJoCo 3.3.0、robosuite 1.5.2 和 h5py 3.16.0。其余依赖见 `requirements.txt`。本批 manifest 的 SHA-256 为 `8da9cd02f0bcc5f7f1e87e2aa39f3ecc340444f7db9f6c99e30415a4deba45df`。

```bash
MUJOCO_GL=egl PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 .venv/bin/python prepare_approach_pose.py --labels-only
```

输出为 `outputs/door_v1/approach_pose/approach_labels.h5`。每个回合的 `ep_XXXXXX.h5/labels[t]` 对应原始观测第 t 帧，按顺序存储位置误差（毫米）和朝向误差（度），类型为 float32。原回合的 seed 和 split 随组保存。默认模式（省略 `--labels-only`）还会用冻结的 LeWM 编码 RGB，写出 `approach_frames.h5`。只生成几何标签时无需权重文件。中断后同一输入可以续跑；更换输入或代码时应先移走旧的同名 partial 文件再从头生成。

1. 用 HDF5 中的 seed 恢复门的摆放随机数状态，执行两次 reset。第一次对应采集时创建环境消耗的摆放抽样，第二次对应回合起点。将此时的把手位置与归档的 `initial_handle_xyz_m` 核对。
2. 使用 `ScriptedDoorPolicy` 在该起点计算抓握朝向，沿抓握坐标系的负 Z 方向从把手抓握点偏移 9 cm 得到预抓取点。用每帧保存的门角绕铰链旋转该点及朝向，得到该帧的目标位姿。
3. 实际夹爪位置取 `obs/proprio[t,14:17]`，朝向取 `obs/proprio[t,17:21]` 的 xyzw 四元数。位置标签为目标与实际位置的欧氏距离乘 1000；角度标签为相对旋转 `R_goal @ R_wrist.T` 的最小转角，弧度转度。
4. 只选从回合起点开始连续标为 approach 的动作。若有 N 个动作，取第 0 至 N 帧，共 N+1 个观测，含最后一个动作执行后的观测。

在项目根目录运行以下核验。本批预期 1000 个回合、66000 帧。摘要按回合名排序，涵盖回合名、seed、split、起始帧、帧数以及小端 float32 标签字节，可与已有全量缓存或另一台机器的结果核对。

```bash
.venv/bin/python - <<'PY'
import hashlib
import h5py

digest = hashlib.sha256()
frames = 0
with h5py.File("outputs/door_v1/approach_pose/approach_labels.h5") as f:
    for name in sorted(f):
        g = f[name]
        labels = g["labels"][:].astype("<f4")
        frames += len(labels)
        digest.update(f"{name}|{g.attrs['seed']}|{g.attrs['split']}|{g.attrs['start_frame']}|{len(labels)}\n".encode())
        digest.update(labels.tobytes())
    assert (len(f), frames) == (1000, 66000)
print(digest.hexdigest())
assert digest.hexdigest() == "34ce8d665a9cecc526bc451eb719ea3040af566a231062ed2fc0774a8f242e72"
PY
```

该摘要用于逐位一致性验证。不同数值库或硬件可能产生末位差异；此时应按回合和帧比较两列标签的最大绝对差，并分别以毫米和度报告。
