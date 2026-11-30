# F1 SuperMimic 实验正文

<a id="exp_sm_f1_1"></a>
## exp_sm_f1_1 · F1-29 首次接入（2026-11-30）

**运行状态**：冒烟中（正式训练未开始）　**技能结论**：待验收　**任务**：`TASK_20261130_239`
**训练提交**：分支 `f1` @ `d5a0d42`　**账号**：limxeea21ezy989z@maxxspace.com

### 1. 上一轮结论与教训

上一轮是 G1 SuperMimic（见 `archive/g1_supermimic_archive.md`）：63 条 / 37.2 min 行走数据，
世界模型 + 多槽 actor 已能训练与回放，`g1_walk_velocity_30k` 做过速度任务与 ONNX 部署验证。
F1 没有任何可引用的实验数值，本轮只有准备基线：

| 准备项（接入前状态） | 结论 |
|---|---|
| F1 资产 | 只有厂商 MJCF（29 个 `<motor>`、无 site、mesh 路径不可移植），未进 mjlab |
| 训练数据 | 只有 UMR 原始 npz（120 Hz qpos），未转 50 Hz、未做接地校正 |
| 机器人常数 | 只有上一代 kp/kd（`f1_wbt` / `humanoid_f1.yaml`），armature 全 0.01 占位 |
| 云端 | `cloud/launch.py` 只有 G1 任务；bootstrap 冒烟固定用 G1 |

教训（来自 G1）：接地不做滚动校正会让脚底整段悬空；`soft_joint_pos_limit_factor=0.9`
在参考动作贴限位时会让惩罚项误触发。这两条在 F1 上直接沿用修正后的做法。

### 2. 本轮目标

只回答三个问题，**不验收走路质量**：

1. F1 资产能否在 mjlab 里被实例化（29 关节 ↔ 29 执行器、编译期无报错）；
2. 147 条数据集能否被 `MotionLoader` 接受（关节序、packed 目录契约）；
3. 20 iter 冒烟是否稳定（无 NaN、reward 有限、能量出 `it/s` 与显存峰值）。

验收范围止于“能训”。

### 3. 修改内容

- **修改一：资产 mjlab 化**（`tools/build_f1_mjlab_asset.py`）。删掉厂商 `<actuator>` 里的
  29 个 `<motor>`（mjlab 只**追加**执行器，两套并存会让 `nu=58`）；重写 `<sensor>` 为
  `imu_ang_vel`/`imu_lin_vel`/`imu_accelerometer`；mesh 路径改 `visual/`、`collision/` 并设
  `meshdir="assets"`；**删掉 joint 上的 `damping=`**（MuJoCo 的 joint damping 与执行器 kd 是
  两个通道，留着会和 PD 叠加），保留 `frictionloss`；补 `left_foot`/`right_foot` site。
  产物 `nq=36 nv=35 nu=0 njnt=30 nbody=54 ngeom=72 nsensor=3`。
- **修改二：数据管线**（`tools/f1_umr_to_mjlab_npz.py`）。UMR qpos(36) → 50 Hz mjlab npz：
  位置/关节线性重采样、四元数 slerp、`dof_vel` 取真实角速度、脚底四个 geom 做**滚动接地**
  （rolling min）后抬到 z≈0。类别取源目录名，跳过非行走类（`100style_locomotion`、
  `lafan1_dance`、`hiphi_getting_up`、`omnicontact_kick`、`_deferred`）。
- **修改三：从 G1 数据集补 29 条**（`tools/f1_retarget_g1_sources.py`）。按 SMPL-X 源文件
  stem 去重后，G1 的 63 条里只有 29 条是 F1 真正没有的（G1 的 30 条 UMR/ACCAD 中 28 条
  已在 F1；`A14/A15 stand↔skip` 是单脚跳，不转；`HDM_dg_03-01-01_120` 的原始源已缺失），
  用 UMR 重定向到 F1（4 进程 × 4 线程，单条 279–873 s）。
- **修改四：机器人常数换权威源**（`f1_constants.py`）。PD/armature 不再用 `f1_wbt` 的上一代值，
  改为 `E:/F1/F1_ase_h/czy/data/exp_f1_7.6|7.7/launch.json` 里**实际跑过**的 `pdGains` 与
  `dofArmature`，并用 `czy/encos/HW-SPEC-0003`（电机手册）解释来源；踝 roll 力矩按并联
  **菱形包络**从 218.4 砍到 144 N·m；action scale 改为 `0.25·effort/kp` 逐组、踝单独压到 0.25。
- **修改五：任务与云端入口**。`supermimic/tasks/env_cfgs.py` 把 gencoord 工厂抽成
  `_apply_gencoord(cfg, anchor)`，G1 用 `pelvis`、F1 用 `base_link`；注册
  `SuperMimic-GenCoord-F1`；`cloud/launch.py` 加 `--task-id` 并按它选数据集；
  `cloud/bootstrap.sh` 按 `SMOKE_TASK` 选冒烟对象，并在 F1 时先跑 `tools/preflight_f1.py`。

### 4. 修改文件

| 文件 | 作用 |
|---|---|
| `mjlab_research/src/mjlab/asset_zoo/robots/weichai_f1_29/{f1_constants.py,xmls/*}` | F1 资产与常数（75 个文件，含 72 个 STL） |
| `mjlab_research/src/mjlab/asset_zoo/robots/__init__.py` | 导出 `get_f1_robot_cfg` / `F1_ACTION_SCALE` |
| `mjlab_research/src/mjlab/tasks/tracking/config/f1/{__init__,env_cfgs}.py` | F1 tracking 任务（anchor `base_link`，14 个跟踪 body） |
| `supermimic/src/supermimic/tasks/{env_cfgs,__init__}.py` | gencoord 工厂支持 anchor 参数；注册 F1 |
| `cloud/launch.py`、`cloud/bootstrap.sh` | `--task-id`、按任务选数据集与冒烟对象、F1 preflight |
| `tools/{build_f1_mjlab_asset,f1_umr_to_mjlab_npz,f1_retarget_g1_sources,check_f1_motion_dataset,preflight_f1}.py` | 资产构建 / 数据转换 / 批量重定向 / 数据体检 / 上云前置检查 |
| `docs/f1_onboarding.md` | 工程说明书 |
| `datasets/f1_umr/npz/*` | 147 条数据集 |

训练提交：`b2dc38a`（首提交）→ `d5a0d42`（preflight 修正，实际用于 TASK_20261130_239）。
推送体量：235 文件 / 65.03 MB 原始 / ≈40 MB 传输（数据集 34.7 MB 几乎压不动，资产 30.2 MB 压到 5.3 MB）。

### 5. 训练参数

**机器人常数快照**（与上一代增益的差异见 §3 修改四）：

| 关节组 | kp | kd | armature | effort | action scale |
|---|---:|---:|---:|---:|---:|
| hip_pitch | 65 | 8.0 | 0.063828 | 130 | 0.500 |
| hip_roll | 70 | 8.0 | 0.063828 | 130 | 0.464 |
| hip_yaw | 90 | 4.2 | 0.063828 | 130 | 0.361 |
| knee_pitch | 90 | 6.9 | 0.063828 | 130 | 0.361 |
| ankle_pitch | 60 | 4.3 | 0.174286 | 241.875 | 0.250 |
| ankle_roll | 49 | 2.4 | 0.0648 | 144.0 | 0.250 |
| lumbar yaw/roll | 120 | 8.0 | 0.01* | 150 | 0.312 |
| lumbar pitch | 120 | 8.0 | 0.01* | 180 | 0.375 |
| shoulder ×3 / elbow ×2 | 35 | 2.0 | 0.01* | 20 | 0.143 |
| wrist ×2 | 20 | 1.0 | 0.01* | 10 | 0.125 |

\* 上肢/lumbar 仍是占位值（R52/R86-2 无同口径转子惯量）。`soft_joint_pos_limit_factor=1.0`，
自碰撞关闭（18 个整连杆凸包，相邻连杆在关节处穿插）。

**数据**：`datasets/f1_umr/packed`，147 条 / 130,276 帧 / 43.43 min @ 50 Hz
（117 条来自 UMR 原始 F1 树 11.5 min + 29 条从 G1 源重定向 31.91 min）。
单条时长 p50 7.1 s / p75 10.9 / max 106.6；`<3 s` 31 条（占 2.8% 帧）。

**数据体检**（`tools/check_f1_motion_dataset.py`，PASS）：
脚底 p50 +0.0026 m / min −0.0000；触地 85.2%；root 高 p5 0.574 / p50 0.607 / p95 0.625；
关节角速度 p99.9 22.8 / 峰值 47.2（单关节最大 33.4）；根线速度 p99.9 3.76 / 峰值 5.79 m/s。

**云端**：

| 项 | 值 |
|---|---|
| startScript | `gm-run supermimic_g1/cloud/launch.py --task-id SuperMimic-GenCoord-F1 --num-envs 1024 --iters 30000 --save-interval 1000` |
| 镜像 / 算力 | `BJX00000093`/`V000136`；`ESKU000001` 1×4090D 24G（5.76 单位/h） |
| 世界模型/actor | rep_state 68、latent 32、decoder 100（history 1）、full_state 71、goal 670、actor 93、critic 286 |
| 控制 | 50 Hz（物理步 0.005 × decimation 4），episode 10 s |
| 训练超参 | 沿用 G1 配方：`num_envs=1024`、iters 30000、save 1000；其余（lr/horizon/minibatch/epochs/BPTT、`slot_mix` 0.5/0.5）与 `train.py` 默认一致，未单独改动 |

### 6. 预期与验收

| 指标 | 预期 | 观察方式 |
|---|---|---|
| preflight 五阶段 | 全 PASS（`goal` 维度只 WARN） | pod 日志 `=== preflight ===` 段 |
| 冒烟 20 iter | reward 有限、无 NaN、无 OOM | bootstrap 第 7 步日志 |
| 吞吐 | 记下 `it/s` 与显存峰值；驱动 12.2 无 CUDA graph，预期偏低 | 冒烟日志 |
| 站姿 | 零动作 5 步后 root 高接近 0.61（实测 0.583/0.587，塌 2.4 cm，先记为观察值） | preflight 输出 |
| 技能 | **本轮不验收**；不拿“训练跑完”当走得好 | — |

### 7. 实验结果

**当前摘要**：F1 已在云端完整实例化——资产、常量、147 条数据全部被 mjlab 接受，
preflight 的“能不能构造”问题已确认（`action_dim=29`、`full_state=71`、5 步零动作无 NaN）。
第一次任务因 **preflight 自身的两处类型比较 bug 与一个猜错的 goal 维度**被拦下（这是设计意图：
preflight 不就绪就不烧 GPU），修正后已重新提交，正在 bootstrap。

| 时间 | 阶段 | 结果 |
|---|---|---|
| 16:37 | `TASK_20261130_217` 提交（`f1@b2dc38a`） | 排队 → 16:43 分到 pod |
| 16:52–17:16 | bootstrap 1–6 步 | 驱动 535.183.01、磁盘剩 81 G、`torch 2.14.1+cu126`（`cuda_available True`）、`mjlab==1.6.0` + `mujoco-warp==4.0.1`、`warp-lang==1.17.0` |
| 17:16 | preflight 实测输出 | `stiffness groups {20,35,49,60,65,70,90,120}`（8 组，与常数一一对应）；`env 2 / physics 0.005 / step 0.02`；`groups: actor 93, critic 286, full_state 71, goal 670`；root 高 5 步后 0.583/0.587；`PASS`：action_dim=29、obs 有限、full_state=71、reward 有限 |
| 17:16 | preflight 报 FAIL 3 项 | ①`action scale covers 29/29` ②`joint_names ==` ③`goal 670 ≠ 700`。**①②是我用 `list` 比 `tuple`；③是常数猜错（实测 670）** |
| 17:18:10 | `TASK_20261130_217` 失败 | bootstrap 按设计 exit 1；`runtime=2070 s`（34.5 min），花费约 3.3 单位 |
| 17:26 | 修正并推送 `f1@d5a0d42` | `goal` 降级为 WARN；两处比较改为 `list(...)` |
| 17:37 | 尝试重跑旧任务 | 平台返回“任务状态不可运行”（失败任务不可重跑）→ 新建任务 |
| 17:43:11 | `TASK_20261130_239` 启动（`f1@d5a0d42`） | 17:45 进 pod，17:46 开始装 torch；**训练中** |

**已确认的环境事实**（后续实验不必再查）：镜像驱动 12.2 → `CUDA Graphs disabled`；
mujoco-warp 4.0.1 + warp 1.17.0 可用；RTX 4090 24 GiB。

**待补**：`TASK_20261130_239` 的冒烟结果、真实 `it/s`、显存峰值、30k 能否在预算内跑完
（本账号 50 单位 ≈ 8.7 h，pod 启动已消耗约 1 h）。产物下载后放
`czy/sm_exp/artifacts/exp_sm_f1_1/`。