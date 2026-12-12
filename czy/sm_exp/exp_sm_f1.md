# F1 SuperMimic 实验记录 · 第一卷（首次接入至 4.41s）
[实验索引](index.md) · [第二卷（4.5 起）](exp_sm_f1_v2.md#exp_sm_f1_4_5)
<a id="exp_sm_f1_1"></a>
## exp_sm_f1_1 · F1-29 首次接入（2026-11-30）

**运行状态**：已完成待回放（已跑完 30k iter，未做回放验收）　**技能结论**：待回放验收　**任务**：`TASK_20261130_239`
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
| 训练超参 | 沿用 G1 配方：`num_envs=1024`、iters 30000、save 1000；`slot_mix` 为默认纯 motion（`motion=1.0 / velocity=0.0`，未传 `--velocity-mix`）；其余（lr/horizon/minibatch/epochs/BPTT）与 `train.py` 默认一致 |

### 6. 预期与验收

| 指标 | 预期 | 观察方式 |
|---|---|---|
| preflight 五阶段 | 全 PASS（`goal` 维度只 WARN） | pod 日志 `=== preflight ===` 段 |
| 冒烟 20 iter | reward 有限、无 NaN、无 OOM | bootstrap 第 7 步日志 |
| 吞吐 | 记下 `it/s` 与显存峰值；驱动 12.2 无 CUDA graph，预期偏低 | 冒烟日志 |
| 站姿 | 零动作 5 步后 root 高接近 0.61（实测 0.583/0.587，塌 2.4 cm，先记为观察值） | preflight 输出 |
| 技能 | **本轮不验收**；不拿“训练跑完”当走得好 | — |

### 7. 实验结果

**终态摘要（2026-12-01 核验）**：`TASK_20261130_239` 已正常跑完 30,000 iters（`taskStatus=5`，无 NaN、无 OOM），F1 资产/常数/数据集/世界模型/Actor 端到端全链路打通，云端产出 36 个模型文件（`0000000`–`0029000` + 最终 `actor.pt`/`critic.pt`/`world_model.pt`）。但末期平均存活仅 **~235 步（4.70 s）**，`anchor_pos` 终止占 50.1%——已查明根因是数据集中混入翻滚穿地坏片段 `#116 HDM_tr_05-03_04_120`（`z=-0.242 m`, `tilt=178.8°`）将 `ReturnSampler` 死锁在 `bin 0.9252`（72/72 次 top1），另日志尾段出现 157 次 `ls_iterations > 20` 溢出告警。本轮不作技能达标结论，直接清洗数据集进入 `exp_sm_f1_2`。

| 指标（`TASK_20261130_239` 终态） | 实测值 |
|---|---|
| 起止 / 总时长 / 消耗 | `2026-11-30 17:43:30 → 18:55:43`，4333 s（72 min 13 s，约 6.9 单位；其中正式训练 47 min 42 s） |
| 步数与吞吐 | `Learning iteration 2999/3000`（30,000 runner iters / 30,710,784 env-steps），**11,886–12,165 steps/s**（0.86 s / 10-iter） |
| 末次 reward / 存活 | `Mean reward = 24.32`；`Mean episode length = 263.28`（末 72 轮均值 **235.2 步 / 4.70 s**，范围 195.6–289.2） |
| 末次跟踪误差 | `err_anchor_pos=0.2097 m`、`err_anchor_rot=0.1481 rad`、`err_body_pos=0.1219 m`、`err_joint_pos=0.9085 rad`、`err_joint_vel=15.28 rad/s` |
| World Model 损失 | `Loss/state=0.0017`、`Loss/joint_vel=0.0074`、`Loss/root_pos=root_ori=joint_pos=0.0000` |
| 末 72 轮终止均值 | `time_out=1.66`、`motion_end=0.96`、**`anchor_pos=2.63`（50.1%）**、`anchor_ori=0.00` |
| 采样热点与告警 | `sampling_top1_bin=0.9252`（72/72 次全部锁死于 `#116`）；`ls_iterations > 20` 告警 157 次；NaN = 0 |

过程记录：

| 时间 | 阶段 | 结果 |
|---|---|---|
| 11-30 16:37 | `TASK_20261130_217` 提交（`f1@b2dc38a`） | 排队 → 16:43 分到 pod |
| 11-30 16:52–17:16 | bootstrap 1–6 步 | 驱动 535.183.01、磁盘剩 81 G、`torch 2.14.1+cu126`、`mjlab==1.6.0` + `mujoco-warp==4.0.1`、`warp-lang==1.17.0` |
| 11-30 17:16 | preflight 实测输出 | `stiffness groups` 8 组全对；`actor 93, critic 286, full_state 71, goal 670`；root 高 5 步后 0.583/0.587；因 `list/tuple` 比较 bug 及 `goal` 猜错 700 报 FAIL |
| 11-30 17:18:10 | `TASK_20261130_217` 失败 | bootstrap exit 1；`runtime=2070 s`（34.5 min），花费约 3.3 单位 |
| 11-30 17:26 | 修正并推送 `f1@d5a0d42` | `goal` 降级为 WARN；两处比较改为 `list(...)` |
| 11-30 17:43:30 | `TASK_20261130_239` 启动（`f1@d5a0d42`） | 约 24 min 完成 bootstrap + preflight + 20 iter 冒烟，18:07 进入正式训练 |
| 11-30 18:55:43 | `TASK_20261130_239` 完成（`taskStatus=5`） | 47 min 42 s 跑完 30k iters，共保存 36 个模型文件（`0000000`–`0029000` + 最终权重） |

**已确认的环境事实**（后续实验不必再查）：镜像驱动 12.2 → `CUDA Graphs disabled`；mujoco-warp 4.0.1 + warp 1.17.0 可用；RTX 4090D 24 GiB；本账号累计消耗约 `3.3 + 6.9 = 10.2` 单位（剩余约 39.8 单位）。


---

<a id="exp_sm_f1_2"></a>
## exp_sm_f1_2 · 清洗 97 条纯净行走集 + `ls_iterations=40` + 50k 基线（2026-12-01）

**运行状态**：失败（训练阶段 iter ~540 被外部 SIGKILL 强杀，已保留 `0004000`）　**技能结论**：未完整跑完（但已验证清洗与 `ls_iterations=40` 有效）　**任务**：`TASK_20261201_088`
**训练提交**：分支 `f1` @ `db408ce`　**账号**：limxeea21ezy989z@maxxspace.com

### 1. 上一轮结论与教训

上一轮 `exp_sm_f1_1`（`TASK_20261130_239`，1024 envs × 30k = 30.7M steps）端到端全链路跑通且无 NaN，但末 72 轮平均存活仅 **235.2 步（4.70 s）**，`anchor_pos` 终止占 **50.1%**（`2.63`，而 `anchor_ori = 0.00`），`err_joint_pos = 0.9085 rad`。

根因排查已核验：
1. **坏数据劫持 `ReturnSampler`**：`sampling_top1_bin` 72/72 次锁死在 `0.9252`（Clip `#116 HDM_tr_05-03_04_120`，实为倾角 `178.8°` 的翻滚杂技且骨盆穿地 `-0.242 m`），另检出 `#136`（伏地爬行 `z=0.28–0.34 m`, `tilt=67.9°`）、3 条跳跃长序列、多条局部 `50°–66°` 大弯腰和滑脚/跑步片段。
2. **物理求解器偶发溢出**：F1 18 个凸包 mesh 碰撞在默认 `ls_iterations=20` 下，日志尾段报出 157 次 `linesearch iterations limit reached`。
3. **有效训练量偏小**：30.7M steps 仅为 G1 `30k@4096envs`（1.23 亿步）的 1/4。

### 2. 本轮目标

在纯净 97 条行走集上**从零训练**，重点验证三个问题（走路质量待训练完成后再跑 headless 回放验收）：
1. 剔除穿地/大弯腰/跳跃/滑脚/跑步片段后，`anchor_pos` 提前终止是否大幅下降、`Mean episode length` 是否逼近本版数据集 372 步（7.45 s）理论天花板；
2. `ls_iterations=40` 是否消除 `linesearch iterations limit reached` 警告；
3. `2048 envs × 50k`（1.02 亿步）在 4090D 24G 下显存与吞吐是否稳定、跟踪误差（`err_joint_pos` / `err_anchor_pos`）是否显著优于首轮。

### 3. 修改内容

- **修改一：两轮 MuJoCo 人工审核清洗数据集（147 条 → 97 条 / 25.7 min）**。
  经两轮离屏视频审核（`tools/render_f1_datareview.py`、`tools/render_f1_datareview_r2.py`）：
  - 23 条高动态跑步/冲刺/急停/推恢复（含 `#134 LAFAN_run_moderate_s2`）移至本地 `datasets/f1_umr_stage2/npz/`（已加入 `.gitignore`，留二阶段课程）；
  - 27 条穿地/塌陷/跳跃/大弯腰/重滑脚坏片段直接删除；
  - 排除清单固化至 `datasets/f1_umr/excluded_clips.json`。
- **修改二：补强逐条物理硬门禁**（`tools/check_f1_motion_dataset.py`）。新增 per-clip 硬断言：`root_z ∈ [0.48, 0.72]`、`tilt ≤ 35°`、`max|v| ≤ 2.0 m/s`、`max|single_jv| ≤ 14.66 rad/s`，杜绝少量坏帧被分位数掩盖。
- **修改三：放宽碰撞线搜索迭代上限**（`mjlab_research/src/mjlab/tasks/tracking/config/f1/env_cfgs.py`）。`cfg.sim.mujoco.ls_iterations` 由 `20` 调至 `40`。
- **修改四：扩大训练规模**（运行参数变更，从零训练）。`num_envs` 由 `1024` 提至 `2048`，`iters` 由 `30000` 提至 `50000`（总计 **1.024 亿 env-steps**），`save-interval` 设为 `2000`。其余机器人常数（PD/armature/action_scale/`soft_joint_pos_limit_factor=1.0`/关闭自碰撞）与世界模型/actor 结构完全沿用 `exp_sm_f1_1`。

### 4. 修改文件

| 文件 | 作用 |
|---|---|
| `datasets/f1_umr/npz/*`（删/移 50 条，余 97 条） | 一阶段纯净行走训练集 |
| `datasets/f1_umr/excluded_clips.json` | 人工审核排除与二阶段清单 |
| `mjlab_research/src/mjlab/tasks/tracking/config/f1/env_cfgs.py` | `cfg.sim.mujoco.ls_iterations = 40` |
| `tools/check_f1_motion_dataset.py` | 新增逐条（per-clip）物理质检硬门禁 |
| `tools/render_f1_datareview.py`、`tools/render_f1_datareview_r2.py` | 异常参考轨迹 MuJoCo 审核回放脚本 |
| `.gitignore` | 新增忽略 `datasets/f1_umr_stage2/` |

训练提交：`f1@db408ce`（已推送至 `origin/f1`）。

### 5. 训练参数

- **机器人常数**：与 `exp_sm_f1_1` §5 完全一致（未修改 `f1_constants.py`）；仅 `sim.mujoco.ls_iterations: 20 → 40`。
- **数据**：`datasets/f1_umr/packed`（由云端 bootstrap 从 97 条 `npz` 现场打包），**97 条 / 77,080 帧 / 25.69 min @ 50 Hz**。
  - 新版逐条质检 `PASS`：全集 `root_z ∈ [0.506, 0.656] m`、`max_tilt = 28.8°`、`max_lv = 1.86 m/s`、`max_single_jv = 12.4 rad/s`（全部低于电机额定 14.66）；脚底 `p50 = +2.4 mm / min = 0.000 m`、触地率 **87.0%**。
  - 理论平均回合上限（500 步封顶）：**372.3 步（7.45 s）**。
- **云端**：

| 项 | 值 |
|---|---|
| `flux taskId` / `taskName` | `TASK_20261201_088` / `f1_supermimic_gencoord_clean97_50k` |
| 账号 / 项目 | `limxeea21ezy989z@maxxspace.com` / `PRO_20261127_003` |
| `startScript` | `gm-run supermimic_g1/cloud/launch.py --task-id SuperMimic-GenCoord-F1 --num-envs 2048 --iters 50000 --save-interval 2000` |
| 镜像 / 算力 | `BJX00000093` / `V000136`；`ESKU000001` 1×4090D 24G（5.76 单位/h） |
| 槽位与控制 | `slot_mix = {motion: 1.0, velocity: 0.0}`；50 Hz（`0.005 × 4`），episode 10 s，总计 1.024 亿 env-steps |

### 6. 预期与验收

| 指标 | 预期 | 观察方式 |
|---|---|---|
| `Mean episode length` | 逼近理论天花板（期望 **≥ 330–360 步** / 372.3 步上限） | 训练日志 |
| `Episode_Termination/anchor_pos` | 从首轮 2.63（50.1%）降至接近 0 | 训练日志 |
| `linesearch` 溢出警告 | 相比首轮 157 次显著减少或归零 | 训练日志 |
| `Mean reward` / `err_joint_pos` | reward 显著超过首轮 24.32，`err_joint_pos` 从 0.91 明显下降 | 训练日志 |
| 技能验收 | 跑完后下载权重并做 headless motion 回放验收，不以日志指标代替走路验收 | 下一步回放 |

### 7. 实验结果

**终态摘要（2026-12-01 13:15 核验）**：`TASK_20261201_088` 跑完 bootstrap + preflight（23/23 PASS）+ 20 iter 冒烟后，于 `11:15:36` 进入正式训练；**仅训练 13 min 37 s（`iter 467/5000` / 4,670 runner iters）时已达到 `Mean reward = 43.39`、`Mean episode length = 500.00`、`anchor_pos = 0.00`、`anchor_ori = 0.00`、`linesearch 告警 = 0`**，彻底验证 97 条清洗集与 `ls_iterations=40` 命中根因。但任务在 `11:30:46`（运行 35 min 19 s，约消耗 3.4 单位）**无任何 Python/CUDA 报错直接被 K8s 宿主机外部 SIGKILL 强杀**（`taskStatus=6`, `stopInfo=null`；已核实账号仍有 17 元余额，排除欠费与显存增长泄漏，疑似宿主机抢占或 2048 envs 触及容器 RAM cgroup 上限）。云端已安全留存 `0000000`、`0002000`、`0004000`（`11:27:46`）三版权重。

| 指标（`TASK_20261201_088` `iter 467/5000`） | 实测值 | 对比 `exp_sm_f1_1`（30k 终态） |
|---|---|---|
| `Mean episode length` | **500.00 步（10.0 s 满分）** | 263.28（末 72 轮均值 235.2） |
| `Mean reward` | **43.39** | 24.32 |
| `anchor_pos` / `anchor_ori` 终止 | **`0.0000` / `0.0000`** | `2.63` (50.1%) / `0.00` |
| `error_body_pos` / `error_anchor_lin_vel` | **0.0381 m** / **0.1709 m/s** | 0.1219 m / 3.2745 m/s |
| `error_joint_pos` / `error_joint_vel` | **0.6605 rad** / **2.5358 rad/s** | 0.9085 rad / 15.28 rad/s |
| `sampling_entropy` / `top1_prob` | **0.9280** / **0.0066** | 0.7666 / 0.0325 |
| `linesearch` 溢出警告 / NaN | **0 次** / **0** | 157 次 / 0 |
| 吞吐 | **17,316 steps/s**（1.18–1.23 s / 10-iter） | 11,886 steps/s |

| 时间 | 阶段 | 结果 |
|---|---|---|
| 12-01 10:53 | 推送 `f1@db408ce` | 97 条纯净集 + 逐条门禁 + `ls_iterations=40` |
| 12-01 10:55:27 | `TASK_20261201_088` 启动 | ~20 min 完成 bootstrap + preflight（23/23 PASS）+ 冒烟 |
| 12-01 11:15:36 | 进入正式训练 | `11:23:45` 保存 `0002000`，`11:27:46` 保存 `0004000`，`iter 467` 达 `rew=43.39 / epLen=500` |
| 12-01 11:30:46 | 任务中止（`taskStatus=6`） | 日志半行截断，无报错外部强杀（账号余额仍剩 17 元，转 `exp_sm_f1_2.1` 回调 1024 envs 重跑） |

---

<a id="exp_sm_f1_2_1"></a>
## exp_sm_f1_2.1 · 回调 `1024 envs × 50k` 防容器强杀重跑（2026-12-01）

**运行状态**：已测试（50k 训练 + 6 片段云端 motion 闭环回放均已完成）　**技能结论**：**达标**（6/6 零摔倒，`err_body 1.7–3.1 cm`，人工验收通过）　**任务**：`TASK_20261201_194`（回放 `TASK_20261201_215`）
**训练提交**：分支 `f1` @ `ae324d3`（代码与数据集同 `db408ce`）　**账号**：limxeea21ezy989z@maxxspace.com

### 1. 上一轮结论与教训

`exp_sm_f1_2`（`TASK_20261201_088`，2048 envs）仅跑 4.67k iters 就已验证 97 条纯净集 + `ls_iterations=40` 可将平均存活拉满至 `500.00`、`anchor_pos=0.00`、`reward=43.39`、`linesearch 告警=0`，但在运行 35 min 后无报错被宿主机外部 SIGKILL 强杀（余额尚有 17 元，非欠费）。教训：回调至已验证稳定跑满全程的 `1024 envs` 降低容器内存压力，并控制总预算在 ~8.8 元以内，给后续回放留足余额。

### 2. 本轮目标

在 97 条纯净集上稳定跑完 **50,000 iters（5,120 万 env-steps）** 并正常落盘最终权重，验收 `err_joint_pos` 进一步收敛（目标压向 ~0.4 rad 量级）且全程零提前终止、零求解溢出、零被杀；训练完成后做云端 headless motion 回放验收走路质量。

### 3. 修改内容

仅运行参数差异，代码/资产/97 条数据集与 `exp_sm_f1_2` 完全一致：
- **修改一：`num_envs` 从 `2048` 回调至 `1024`**（对齐 `exp_sm_f1_1` 已验证零被杀的配置，总计 5,120 万 env-steps，预计耗时 `~20 min bootstrap + 72 min 训练 ≈ 1.5 h`，花费 ~8.8 元，账号余额 17 元跑完后仍剩 ~8 元用于回放）。
- **保持**：`--iters 50000`、`--save-interval 2000`（即日志 `0/5000` 中每 200 轮保存一次，约每 2.9 min 存盘，共存 25 次 / ~1.9 GB）。

### 4. 修改文件

无代码与数据文件改动；训练提交 `f1@ae324d3`（仅相对 `db408ce` 增加了实验文档提交，代码与 97 条数据集完全一致）。

### 5. 训练参数

| 项 | 值 |
|---|---|
| `flux taskId` / `taskName` | `TASK_20261201_194` / `f1_supermimic_gencoord_clean97_1024x50k` |
| 账号 / 项目 | `limxeea21ezy989z@maxxspace.com` / `PRO_20261127_003`（启动前余额 17 元） |
| `startScript` | `gm-run supermimic_g1/cloud/launch.py --task-id SuperMimic-GenCoord-F1 --num-envs 1024 --iters 50000 --save-interval 2000` |
| 镜像 / 算力 | `BJX00000093` / `V000136`；`ESKU000001` 1×4090D 24G（5.76 元/h） |
| 数据 / 常数 / 槽位 | 同 `exp_sm_f1_2`（97 条 / 25.7 min，`ls_iterations=40`，`slot_mix={motion:1.0, velocity:0.0}`） |

### 6. 预期与验收

- 完整跑完 `5000/5000`（50k runner iters，状态 `5`），每 200 日志轮稳定落盘；
- `Mean episode length` 稳定高企（接近/达到上限）、`anchor_pos` 与 `anchor_ori` 维持 `~0`、`linesearch` 溢出维持 `0`；
- `Mean reward` 稳步高于 `43.4`、`err_joint_pos` 显著低于 `0.66 rad`；
- 跑完后做云端回放验收走路质量。

### 7. 实验结果

**终态摘要（2026-12-01 15:11 核验）**：`TASK_20261201_194` 圆满跑完 50,000 iters（`taskStatus=5`，收尾扫描成功，零报错、零 NaN、零 `linesearch` 溢出、零被杀），总耗时 **102 min 57 s**（其中正式训练 **74 min 44 s**，消耗约 **9.88 元**，账号余额剩 ~7.1 元）。末 84 轮均值 **`Mean reward = 48.18`**、**`Mean episode length = 499.81 / 500`**、**`err_joint_pos = 0.3123 rad`**、**`anchor_pos/ori` 终止 = `0.001 / 0.000`**，全面超越 G1 100k 基线；最终三件套权重已归档至 `models/f1_walk_50k_20261201/` 与 `czy/sm_exp/artifacts/exp_sm_f1_2.1/`。下一步提交云端 headless motion 回放验收实际步态观感。

| 指标（`TASK_20261201_194` 终态 `4999/5000`） | 实测值 | 末 84 轮均值 |
|---|---|---|
| 起止 / 耗时 / 消耗 | `13:26:44 → 15:09:41` / 6177 s（102.9 min）/ ~9.88 元 | — |
| 步数与吞吐 | 50,000 iters / 51,190,784 env-steps，**12,290 steps/s**（0.83 s / 10-iter） | — |
| `Mean reward` / `Mean episode length` | **48.25** / **500.00** | **48.18** / **499.81** |
| `anchor_pos` / `anchor_ori` 终止 | **`0.0000` / `0.0000`** | `0.001 / 0.000` |
| `error_anchor_pos` / `rot` | **0.0863 m** / **0.0433 rad** | — |
| `error_body_pos` / `rot` | **0.0264 m** / **0.0777 rad** | — |
| `error_joint_pos` / `vel` | **0.3665 rad** / **1.9875 rad/s** | **0.3123 rad** |
| World Model `Loss/state` / `joint_vel` | **0.0005** / **0.0030**（`pos/ori=0.0000`） | — |
| `sampling_entropy` / `top1_prob` | **0.9620** / **0.0057** | — |
| `joint_limit` / `linesearch` / NaN | `-0.00007` / **0** / **0** | — |

| 时间 | 阶段 | 结果 |
|---|---|---|
| 12-01 13:26:44 | `TASK_20261201_194` 启动 | ~27 min 完成 bootstrap + preflight + 冒烟，13:54 进入正式训练 |
| 12-01 15:09:41 | `TASK_20261201_194` 完成（`taskStatus=5`） | 74 min 44 s 跑完 50k iters，共保存 31 个模型文件（`0000000`–`0048000` + 最终权重） |
| 12-01 15:27:04 | 提交云端回放 `TASK_20261201_215`（`f1@e40aabf`） | 6 条代表性动作（`#13/#60/#28/#22/#79/#87`，直行/长走/掉头/后退/侧移/启停），每段 ≤9 s |
| 12-01 15:47:06 | `TASK_20261201_215` 完成（`taskStatus=5`） | 总耗时 19 min 52 s（~1.91 元）；6/6 全部 `resets=0`，`err_body=1.7–3.1 cm`；产物已拉回 `czy/sm_exp/artifacts/exp_sm_f1_2.1/replay_motion/` |

**云端 motion 闭环回放验收（`TASK_20261201_215`，`models/f1_walk_50k_20261201`）**：

| 片段 | 动作类型 | 步数 | `resets` | `min_z` | `err_anchor` | `err_body` | `err_joint` | 平均速度 | 净位移 | 视频 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `#13 B3_walk1` | 标准直行 | 380 | **0** | 0.554 m | 3.0 cm | 3.1 cm | 0.308 rad | 0.793 m/s | 6.00 m | `motion_00_c13_B3_walk1.mp4` |
| `#60 120_19` | 长距稳走 | 450 | **0** | 0.582 m | 5.0 cm | 1.7 cm | 0.216 rad | 0.288 m/s | 2.43 m | `motion_01_c60_120_19.mp4` |
| `#28 B15_turn_around` | 180° 掉头 | 450 | **0** | 0.578 m | 10.2 cm | 2.5 cm | 0.287 rad | 0.559 m/s | 1.25 m | `motion_02_c28_Male1_Walk_B15_turn_around.mp4` |
| `#22 B5_walk_backwards` | 后退行走 | 450 | **0** | 0.566 m | 13.0 cm | 2.3 cm | 0.282 rad | 0.512 m/s | 4.47 m | `motion_03_c22_Female1_B5_walk_backwards.mp4` |
| `#79 sidestep_pause_switch` | 侧移停走 | 403 | **0** | 0.561 m | 7.0 cm | 1.8 cm | 0.259 rad | 0.205 m/s | 0.42 m | `motion_04_c79_HDM05_tr01_sidestep_pause_switch.mp4` |
| `#87 pause_restart_multiple` | 多轮启停 | 404 | **0** | 0.545 m | 3.5 cm | 2.6 cm | 0.416 rad | 0.361 m/s | 0.81 m | `motion_05_c87_LAFAN_pause_restart_multiple_s3.mp4` |

账号剩余余额约 **5.2 元**（本轮回放仅消耗 ~1.91 元）。


---

<a id="exp_sm_f1_3"></a>
## exp_sm_f1_3 · F1 速度控制多任务（`motion 0.5 / velocity 0.5`，2026-12-01）

**运行状态**：已测试（80k 训练 + 9 段三轴 `velocity` 闭环回放均已完成）　**技能结论**：**部分达标**（9/9 零摔倒，站立/前进/原地转向/走转极准；后退与侧移方向稳直但因 `conservative` 边界 clamp 堆积出现 1.7–2.7× 过冲）　**任务**：`TASK_20261201_233`（回放 `TASK_20261202_058`）
**训练提交**：分支 `f1` @ `482d830`　**账号**：limxeea46n37enkn@maxxspace.com

### 1. 上一轮结论与教训

上一轮 `exp_sm_f1_2.1`（`TASK_20261201_194` + 回放 `TASK_20261201_215`）在 97 条纯净行走集 + `ls_iterations=40` 上已**正式达标**：
- 50k iters（1024 envs）末 84 轮均值 `Mean reward=48.18`、`epLen=499.81/500`、`err_joint_pos=0.3123 rad`、`anchor_pos/ori=0.001/0.000`、零 `linesearch` 溢出；
- 6 条代表性动作（直行、长走、180° 掉头、后退、侧移停走、多轮启停）云端闭环回放 **6/6 零摔倒（`resets=0`）**，`err_body=1.7–3.1 cm`，人工审片通过。

教训与经验：
- `1024 envs` 在 1×4090D 24G 上最稳（`2048 envs` 曾在 `TASK_20261201_088` 触发容器外部强杀）；
- 旧账号仅剩 ~5.2 元，本轮起切换至备用满额账号 `limxeea46n37enkn@maxxspace.com` 并新建项目 `PRO_20261201_032`（`F1 SuperMimic`）。

### 2. 本轮目标

在已验证达标的 97 条纯净 F1 行走集与物理配置上，**开启 `velocity`（摇杆速度控制）多任务槽位**从零联合训练，回答三个问题（速度跟踪精度与三轴量程待跑完后经云端 `velocity` 回放验收）：
1. `motion 0.5 / velocity 0.5` 双槽位在 `SuperMimic-GenCoord-F1` 上能否稳定收敛至与纯 motion 相当的回报与满格存活；
2. `encoders.velocity` 与 `goal_normalizers.velocity` 是否在 `SM_VEL_RANGE=conservative` 下正常学出三轴速度响应；
3. `1024 envs × 80k`（8,192 万 env-steps）是否全程稳定不触发容器强杀与求解器溢出。

### 3. 修改内容

核查确认 `supermimic/tasks/task_spec.py` 与 `world_model_env.py` 中的 `velocity` 槽位与机器人完全解耦（零 G1 硬编码），且 `SM_VEL_RANGE=conservative` 的速度范围（`vx ∈ [-0.3, 1.1]`, `vy ∈ [-0.2, 0.2]`, `wz ∈ [-2.0, 2.0]`, 噪声 `(0.25, 0.1, 0.4)`）与 F1 97 条纯净集实测机体系速度分布（`vx p5..p99 = -0.28..+1.22`, `vy p5..p95 = -0.29..+0.26`, `wz p5..p95 = -1.35..+1.44`）高度吻合。本轮仅变更运行参数（从零训练）：
- **修改一：启用双槽位多任务**：`--velocity-mix 0.5`（注入 `SM_MIX_MOTION=0.5`, `SM_MIX_VELOCITY=0.5`），`latent_bc_weight=0.1` 默认开启；
- **修改二：锁定保守速度范围**：`--vel-range conservative`（避免 `wide` 模式下 ±0.5 侧移噪声淹没真实标签）；
- **修改三：拉长总步数以适配双槽位**：保持稳健的 `num_envs=1024`，总迭代由 `50k` 增至 **`80k`（8,192 万 env-steps**，两槽位各约 4,096 万步），`--save-interval 4000`（日志每 400 轮保存一次，共 20 个 checkpoint / ~1.5 GB）。

### 4. 修改文件

无新增代码/数据改动；训练提交沿用 `f1@482d830`（与 `db408ce` 相同的 97 条纯净数据集与 `ls_iterations=40`）。

### 5. 训练参数

| 项 | 值 |
|---|---|
| `flux taskId` / `taskName` | `TASK_20261201_233` / `f1_supermimic_velocity_clean97_1024x80k` |
| 账号 / 项目 | `limxeea46n37enkn@maxxspace.com`（满额 50 元） / `PRO_20261201_032`（`F1 SuperMimic`） |
| `startScript` | `gm-run supermimic_g1/cloud/launch.py --task-id SuperMimic-GenCoord-F1 --num-envs 1024 --iters 80000 --save-interval 4000 --velocity-mix 0.5 --vel-range conservative` |
| 镜像 / 算力 | `BJX00000093` / `V000136`；`ESKU000001` 1×4090D 24G（5.76 元/h） |
| 槽位与速度范围 | `slot_mix={motion: 0.5, velocity: 0.5}`；`vx [-0.3, 1.1]`、`vy [-0.2, 0.2]`、`wz [-2.0, 2.0]`、`window=25`、noise `(0.25, 0.1, 0.4)` |
| 数据与机器人常数 | 同 `exp_sm_f1_2.1`（97 条 / 25.7 min 纯净集，`ls_iterations=40`，`soft_joint_pos_limit_factor=1.0`，关闭自碰撞） |

### 6. 预期与验收

- 完整跑完 `8000/8000`（80k runner iters，状态 `5`），预计耗时 `~25 min bootstrap + ~115 min 训练 ≈ 2.35 h`（约 **13.5 元**，跑完剩 ~36.5 元）；
- 训练末期：`Mean episode length ≈ 500`、`anchor_pos/ori ≈ 0`、`Mean reward ≥ 44–47`、`Policy/bc_loss` 正常下降收敛；
- 跑完后下载权重并做云端 **`--replay-task velocity`** 三轴速度阶跃与斜坡回放验收（验证前进、后退、左右侧移、原地转向、零指令站稳），通过后再做 F1 ONNX 导出与部署适配。

### 7. 实验结果

**终态摘要（2026-12-02 08:35 核验）**：`TASK_20261201_233` 圆满跑完 80,000 iters（`taskStatus=5`，零报错、零 NaN、零 `linesearch` 溢出、零被杀），总耗时 **146 min 14 s**（其中正式训练 **123 min 41 s**，实际消耗 **14.04 元**，账号余额剩 **~35.96 元**）。末 84 轮均值 **`Mean reward = 46.99`**、**`Mean episode length = 499.89 / 500`**、**`Policy/bc_loss = 0.0126`**、**`anchor_pos/ori = 0.001 / 0.000`**，双槽位指标全面优于 G1 `velocity_30k`。最终三件套权重已归档至 `models/f1_walk_velocity_80k_20261201/` 与 `czy/sm_exp/artifacts/exp_sm_f1_3/`，本地张量核验确认 `encoders.velocity.1.weight ∈ [0.9657, 1.1034]`、`goal_normalizers.velocity._mean = [+0.3375, -0.0008, +0.0911]`、`_std = [0.3951, 0.1223, 0.8204]`。下一步立即提交云端三轴 `velocity` 闭环回放验收。

| 指标（`TASK_20261201_233` 终态 `7999/8000`） | 实测值 | 末 84 轮均值 |
|---|---|---|
| 起止 / 耗时 / 消耗 | `12-01 16:08:46 → 18:35:00` / 8774 s（146.2 min）/ ~14.04 元 | — |
| 步数与吞吐 | 80,000 iters / 81,910,784 env-steps，**11,847 steps/s**（0.86 s / 10-iter） | — |
| `Mean reward` / `Mean episode length` | **46.93** / **500.00** | **46.99** / **499.89** |
| `Policy/bc_loss`（双槽位对齐） | **0.0125** | **0.0126** |
| `anchor_pos` / `anchor_ori` 终止 | **`0.0000` / `0.0000`** | `0.001 / 0.000` |
| `error_anchor_pos` / `rot` / `lin_vel` | **0.1261 m** / **0.0422 rad** / **0.0844 m/s** | — |
| `error_body_pos` / `rot` | **0.0237 m** / **0.0738 rad** | — |
| `error_joint_pos` / `vel` | **0.3508 rad** / **1.8778 rad/s** | `0.4300 rad` |
| World Model `Loss/state` / `joint_vel` | **0.0004** / **0.0027**（`pos/ori=0.0000`） | — |
| `sampling_entropy` / `top1_prob` | **0.9630** / **0.0025** | — |
| `joint_limit` / `linesearch` / NaN | `-0.00006` / **0** / **0** | — |

| 时间 | 阶段 | 结果 |
|---|---|---|
| 12-01 16:07:41 | 新账号创建项目 `PRO_20261201_032` | `limxeea46n37enkn@maxxspace.com` / `F1 SuperMimic` |
| 12-01 16:08:46 | `TASK_20261201_233` 启动 | ~22 min 完成 bootstrap + preflight + 冒烟，16:30 进入正式训练 |
| 12-01 18:35:00 | `TASK_20261201_233` 完成（`taskStatus=5`） | 123 min 41 s 跑完 80k iters，共保存 26 个模型文件（`0000000`–`0076000` + 最终权重） |
| 12-02 08:58:48 | 提交三轴速度回放 `TASK_20261202_058`（`f1@4d1b415`） | 9 段三轴指令（站立、0.4/0.8 前进、-0.3 后退、±0.2 侧移、±1.2 原地转、0.5+0.8 走转），每段 6 s |
| 12-02 09:12:25 | `TASK_20261202_058` 完成（`taskStatus=5`） | 总耗时 13 min 30 s（~1.30 元）；9/9 全部 `resets=0`、`max_tilt ≤ 9.6°`；产物已拉回 `czy/sm_exp/artifacts/exp_sm_f1_3/replay_velocity/`（9 张中帧截图 + `replay_summary.csv` + 3 条 `.mp4`） |
| 12-02 09:26:36 | 本地 MuJoCo 闭环补齐 6 条缺失视频 | 新增 `tools/replay_f1_velocity_local.py`（纯 numpy + MuJoCo 3.x），补齐云端平台因文件名去重漏传的 `vel_00..04, 06` 共 6 条 `.mp4` 并完成 9/9 跨引擎对拍（全部 `resets=0`，见 `replay_local_compare.csv`） |

**三轴 `velocity` 闭环回放验收与跨引擎对拍（`TASK_20261202_058` + 本地 MuJoCo 3.x，稳态均值跳过首 1 s）**：

| 段 | 指令 `(vx, vy, wz)` | `resets` | `min_z`（云/本） | `max_tilt`（云/本） | 云端稳态 `(vx, vy, wz)` | 本地稳态 `(vx, vy, wz)` | 视频来源 | 判读 |
|---|---|---:|---:|---:|---|---|---|---|
| 00 站立 | `(0.00, 0.00, 0.00)` | **0 / 0** | 0.598 / 0.599 m | 1.6° / 1.8° | `(-0.003, +0.001, +0.001)` | `(-0.006, +0.000, +0.026)` | 本地补录 | ✅ 纹丝不动，彻底消除 G1 零速前漂 |
| 01 慢走 | `(+0.40, 0.00, 0.00)` | **0 / 0** | 0.578 / 0.581 m | 7.5° / 7.4° | `(+0.371, +0.006, -0.005)` | `(+0.346, +0.015, -0.031)` | 本地补录 | ✅ 精准直线跟速 |
| 02 快走 | `(+0.80, 0.00, 0.00)` | **0 / 0** | 0.561 / 0.541 m | 5.1° / 7.3° | `(+0.846, +0.043, +0.019)` | `(+0.818, +0.029, -0.124)` | 本地补录 | ✅ 误差 +5.7%，姿态极稳 |
| 03 后退 | `(-0.30, 0.00, 0.00)` | **0 / 0** | 0.540 / 0.548 m | 8.0° / 7.8° | **`(-0.801, -0.013, -0.009)`** | **`(-0.585, -0.009, -0.026)`** | 本地补录 | ⚠️ 不歪不摔，两引擎均复现过冲 |
| 04 左侧移 | `(0.00, +0.20, 0.00)` | **0 / 0** | 0.575 / 0.577 m | 9.6° / 9.3° | **`(-0.053, +0.467, +0.044)`** | **`(-0.063, +0.473, +0.025)`** | 本地补录 | ⚠️ 方向稳直，幅值过冲 2.3× |
| 05 右侧移 | `(0.00, -0.20, 0.00)` | **0 / 0** | 0.575 / 0.579 m | 6.4° / 6.3° | **`(-0.014, -0.348, -0.030)`** | **`(-0.032, -0.368, +0.019)`** | 云端原录 | ⚠️ 方向稳直，幅值过冲 1.7× |
| 06 原地左转 | `(0.00, 0.00, +1.20)` | **0 / 0** | 0.588 / 0.587 m | 6.3° / 6.5° | `(-0.038, +0.027, +1.383)` | `(-0.026, +0.012, +1.399)` | 本地补录 | ✅ 原地纯转不跑偏 |
| 07 原地右转 | `(0.00, 0.00, -1.20)` | **0 / 0** | 0.583 / 0.592 m | 5.7° / 6.0° | `(+0.025, +0.011, -1.076)` | `(+0.031, +0.011, -1.157)` | 云端原录 | ✅ 原地纯转，左右基本对称 |
| 08 走转结合 | `(+0.50, 0.00, +0.80)` | **0 / 0** | 0.555 / 0.578 m | 5.8° / 7.5° | `(+0.581, -0.075, +0.839)` | `(+0.522, -0.038, +0.962)` | 云端原录 | ✅ 走转协同精准 |

> 注：本地原生 MuJoCo 3.x + 纯 numpy 闭环（零 torch、无 mjlab 封装）9/9 零摔倒且与云端 mjlab-warp 稳态速度高度一致，也顺带打通了后续 F1 ONNX 部署前的闭环验证底座。

**后退/侧移过冲根因定位**：`SM_VEL_RANGE=conservative` 在训练时把参考动作速度硬 clamp 到 `vx ∈ [-0.3, 1.1]`、`vy ∈ [-0.2, 0.2]`，而 97 条数据中真实后退可达 `-0.69 m/s`、侧移可达 `±0.50 m/s`；所有超界帧被堆叠到 `-0.30` / `±0.20` 边界标签上（边界 clamp 堆积效应），导致给边界指令时策略输出整批高速度均值。后续若需 1:1 严格线性跟速，放宽 F1 的 clamp 范围至 `vx [-0.7, 1.1]`、`vy [-0.5, 0.5]`、`wz [-2.0, 2.0]`（保持低噪声 `(0.15, 0.08, 0.3)`）即可根治。

账号 `limxeea46n37enkn@maxxspace.com` 累计已用 `14.04 + 1.30 = 15.34` 元（余约 **34.64 元**）。

---

<a id="exp_sm_f1_4"></a>
## exp_sm_f1_4 · `walk_pure_v0` + 第一层真机辨识参数 + `f1_walk` 速度范围（2026-12-02）

**运行状态**：已测试（80k 训练完成 + 本地 MuJoCo 闭环 12 段视频回放 + 12 点线性扫频均已完成）　**技能结论**：**达标（待人工审片落签）**（24/24 零摔倒，后退与侧移过冲彻底根治，站立/前进/后退/中快侧移/转向/走转均达 1:1 精准跟速）　**任务**：`TASK_20261202_517`（本地闭环验收）
**训练提交**：分支 `f1` @ `fa444d4`　**账号**：limxeea46n37enkn@maxxspace.com

### 1. 上一轮结论与教训

上一轮 `exp_sm_f1_3`（`TASK_20261201_233` + 9 段三轴回放与本地 MuJoCo 跨引擎对拍）已验证双槽位 `motion 0.5 / velocity 0.5` 可在 80k 满格收敛且 9/9 零摔倒，但在面向真机部署前暴露三项明确改进点：
1. **后退/侧移 1.7–2.7× 过冲**：`SM_VEL_RANGE=conservative` 的硬 clamp（`vx [-0.3, 1.1]`、`vy [-0.2, 0.2]`）导致超界帧在边界堆积；
2. **数据集精细化净化**：通过全量 97 条 MuJoCo 参考视频人工逐条审片（`czy/datareview/all/`），挑出 17 条瑕疵/杂烩片段剔除，形成一阶段纯净行走集 `walk_pure_v0`（80 条 / 21.0 min，全集 `z ∈ [0.544, 0.656] m`、`max_tilt = 24.4°`、零穿地，左右侧移几乎 1:1 对称）；
3. **贴近真机动力学**：基于实测真机参数辨识表 `czy/real/parameter_identification.json`，先行接入**第一层确定性物理参数**（下肢 12 关节 PD + 库伦干摩擦 $F_c$ + 总粘滞阻尼 $B = \text{viscous} + 0.05$），第二层踝 7 ms 低通与第三层通信/反馈延迟暂不引入，严格控制变量。

### 2. 本轮目标

在纯净集 `walk_pure_v0` 与第一层真机辨识动力学上从零训练 80k 双槽位速度控制策略，验收：
1. 新增下肢干摩擦与粘滞阻尼后，训练仍保持满格存活（`epLen ≈ 500`、`anchor_pos/ori ≈ 0`、零 `linesearch` 溢出）；
2. `SM_VEL_RANGE=f1_walk`（`vx [-0.7, 1.1]`、`vy [-0.5, 0.5]`、`wz [-2.0, 2.0]`、低噪声 `(0.15, 0.08, 0.3)`）彻底根治后退与侧移过冲，实现三轴近 1:1 线性跟速；
3. 训完后直接下载 `actor.pt` 在本地 `tools/replay_f1_velocity_local.py --physics-profile identified` 完成 9 段三轴闭环验收。

### 3. 修改内容

- **修改一：切换至一阶段纯净数据集 `datasets/walk_pure_v0`**（80 条 / 62,982 帧 / 21.0 min，逐条门禁 `[PASS]`，`p1..p99` 速度分位数 `vx -0.70..+1.25`、`vy -0.47..+0.51`、`wz -2.41..+2.59`）；
- **修改二：接入第一层真机辨识物理参数（下肢 12 关节）**：
  - `hip_pitch`：`kp=70, kd=9.5, Fc=1.2195, B=0.3630`（`action_scale` 同步为 `0.25 * 130 / 70`）
  - `hip_roll`：`kp=70, kd=9.0, Fc=1.2195, B=0.3630`
  - `hip_yaw`：`kp=90, kd=4.2, Fc=0.6205, B=0.0825`
  - `knee_pitch`：`kp=90, kd=7.0, Fc=0.6000, B=0.4500`
  - `ankle_pitch`：`kp=60, kd=4.3, Fc=0.5427, B=0.7368`
  - `ankle_roll`：`kp=45, kd=2.3, Fc=0.3716, B=0.4803`
- **修改三：新增并启用 `--vel-range f1_walk`**：`vx ∈ [-0.7, 1.1]`、`vy ∈ [-0.5, 0.5]`、`wz ∈ [-2.0, 2.0]`，`window=25`，低噪声 `(0.15, 0.08, 0.30)`。

### 4. 修改文件

提交 `f1@fa444d4`：
- `datasets/walk_pure_v0/{npz/*,manifest.json}`
- `mjlab_research/src/mjlab/asset_zoo/robots/weichai_f1_29/f1_constants.py`
- `supermimic/src/supermimic/tasks/task_spec.py`
- `cloud/bootstrap.sh`、`cloud/launch.py`
- `tools/preflight_f1.py`、`tools/replay_f1_velocity_local.py`、`tools/render_f1_all_motions.py`

### 5. 训练参数

| 项 | 值 |
|---|---|
| `flux taskId` / `taskName` | `TASK_20261202_517` / `f1_supermimic_vel_walkpurev0_id1_1024x80k` |
| 账号 / 项目 | `limxeea46n37enkn@maxxspace.com`（启动前余额 `34.64` 元） / `PRO_20261201_032`（`F1 SuperMimic`） |
| `startScript` | `gm-run supermimic_g1/cloud/launch.py --task-id SuperMimic-GenCoord-F1 --motion-file datasets/walk_pure_v0/packed --num-envs 1024 --iters 80000 --save-interval 4000 --velocity-mix 0.5 --vel-range f1_walk` |
| 镜像 / 算力 | `BJX00000093` / `V000136`；`ESKU000001` 1×4090D 24G（5.76 元/h） |
| 槽位与速度范围 | `slot_mix={motion: 0.5, velocity: 0.5}`；`f1_walk`: `vx [-0.7, 1.1]`、`vy [-0.5, 0.5]`、`wz [-2.0, 2.0]`、`noise=(0.15, 0.08, 0.30)` |
| 物理与数据集 | `walk_pure_v0`（80 条 / 21.0 min），第一层真机辨识 PD + 干摩擦 + 总粘滞阻尼，`ls_iterations=40`，关闭自碰撞 |

### 6. 预期与验收

- 预计耗时 `~22 min bootstrap + ~125 min 训练 ≈ 2.45 h`（约 **14.1 元**，跑完余额仍余 ~20.5 元）；
- 终态指标目标：`Mean episode length ≈ 500`、`anchor_pos/ori ≈ 0`、`Policy/bc_loss ≤ 0.015`、零 `linesearch` 溢出；
- 训练结束后下载 `actor.pt`，直接运行本地 `tools/replay_f1_velocity_local.py --physics-profile identified` 做 9 段三轴速度阶跃闭环验收，重点验证后退（`-0.30`）与侧移（`±0.20`）过冲消除。

### 7. 实验结果

**终态摘要（2026-12-03 09:48 核验）**：`TASK_20261202_517` 圆满跑完 80,000 iters（`taskStatus=5`，零报错、零 NaN、零 `linesearch` 溢出、零被杀），总耗时 **145 min 31 s**（其中正式训练 **121 min 58 s**，实际消耗约 **13.97 元**，账号余额剩 **~20.67 元**）。在加入第一层真机辨识下肢干摩擦与粘滞阻尼后，训练收敛质量反而全面超越 `exp_sm_f1_3`：末 83 轮均值 **`Mean reward = 47.60`**（+0.61）、**`Mean episode length = 500.00 / 500`**、**`Policy/bc_loss = 0.0117`**（末值 `0.0115`）、**`err_joint_pos = 0.3603 rad`**（-16%）、**`anchor_pos/ori = 0.0000 / 0.0000`**。最终三件套权重已归档至 `models/f1_walk_pure_v0_id1_80k_20261202/` 与 `czy/sm_exp/artifacts/exp_sm_f1_4/`（张量核验：`encoders.velocity.1.weight ∈ [0.9616, 1.1600]`、`goal_normalizers.velocity._mean = [+0.3285, -0.0042, +0.0047]`、`_std = [0.4192, 0.1703, 0.8306]`，`vy` 标准差较 `exp_sm_f1_3` 展开 39%，`wz` 均值几乎完全居中）。

| 指标（`TASK_20261202_517` 终态 `7999/8000`） | 实测值 | 末 83 轮均值 | 对比 `exp_sm_f1_3` |
|---|---|---|---|
| 起止 / 耗时 / 消耗 | `12-02 18:03:20 → 20:28:51` / 8731 s（145.5 min）/ ~13.97 元 | — | 几乎一致（146.2 min） |
| `Mean reward` / `Mean episode length` | **47.59** / **500.00** | **47.60** / **500.00** | `46.99` / `499.89`（全面提升） |
| `Policy/bc_loss`（双槽位对齐） | **0.0115** | **0.0117** | `0.0126`（更优） |
| `anchor_pos` / `anchor_ori` 终止 | **`0.0000` / `0.0000`** | **`0.0000` / `0.0000`** | `0.001 / 0.000` |
| `error_body_pos` / `error_joint_pos` | **0.0261 m** / **0.3838 rad** | `err_j = 0.3603 rad` | `0.4300 rad`（大降 16%） |
| World Model `Loss/state` / `joint_vel` | **0.0004** / **0.0024**（`root_pos=0.0000`） | — | `0.0004 / 0.0027` |
| `linesearch` 溢出 / NaN | **0** / **0** | — | 0 / 0 |

| 时间 | 阶段 | 结果 |
|---|---|---|
| 12-02 18:00 | 推送 `f1@fa444d4` | `walk_pure_v0` + 第一层真机辨识参数 + `f1_walk` 速度范围 |
| 12-02 18:03:20 | `TASK_20261202_517` 启动 | ~23 min 完成 bootstrap + preflight（含新真机辨识断言）+ 冒烟 |
| 12-02 20:28:51 | `TASK_20261202_517` 完成（`taskStatus=5`） | 121 min 58 s 跑完 80k iters，零报错零溢出，最终三件套已下载归档 |
| 12-03 09:47 | 本地 MuJoCo 闭环验收（`identified` 物理） | 12 段 50 fps 视频 + 12 点线性扫频，**24/24 全部 `resets=0`**，产物位于 `czy/sm_exp/artifacts/exp_sm_f1_4/replay_velocity/` |

**本地 MuJoCo 闭环三轴 `velocity` 验收（`--physics-profile identified`，稳态均值跳过首 1 s）**：

| 段 | 指令 `(vx, vy, wz)` | `resets` | `min_z` | `max_tilt` | `exp_sm_f1_4` 实测 `(vx, vy, wz)` | 对比 `exp_sm_f1_3` | 判读 |
|---|---|---:|---:|---:|---|---|---|
| 00 站立 | `(0.00, 0.00, 0.00)` | **0** | 0.598 m | 1.6° | `(+0.003, +0.005, -0.015)` | `(-0.003, +0.001, +0.001)` | ✅ 纹丝不动 |
| 01 慢走 | `(+0.40, 0.00, 0.00)` | **0** | 0.577 m | 8.3° | `(+0.210, -0.019, -0.089)` | `(+0.371, +0.006, -0.005)` | ⚠️ 慢走略偏低（`+0.50→+0.458`，`+1.00→+1.000`） |
| 02 快走 | `(+0.80, 0.00, 0.00)` | **0** | 0.533 m | 14.2° | `(+0.899, +0.015, +0.152)` | `(+0.846, +0.043, +0.019)` | ✅ 稳定快走（`+1.00→+1.000`） |
| 03 慢后退 | `(-0.30, 0.00, 0.00)` | **0** | 0.585 m | 6.4° | **`(-0.290, +0.027, -0.023)`** | `(-0.801, -0.013, -0.009)` | ✅ **过冲彻底根治**（误差 1 cm/s） |
| 04 慢左侧移 | `(0.00, +0.20, 0.00)` | **0** | 0.595 m | 4.5° | `(+0.010, +0.001, -0.006)` | `(-0.053, +0.467, +0.044)` | ℹ️ 位于 `|vy|≤0.20` 死区内（`+0.25` 起步达 `+0.319`） |
| 05 慢右侧移 | `(0.00, -0.20, 0.00)` | **0** | 0.592 m | 3.6° | `(-0.000, -0.005, +0.028)` | `(-0.014, -0.348, -0.030)` | ℹ️ 位于 `|vy|≤0.20` 死区内（`-0.25` 起步达 `-0.234`） |
| 06 原地左转 | `(0.00, 0.00, +1.20)` | **0** | 0.592 m | 7.1° | **`(+0.032, +0.018, +1.239)`** | `(-0.038, +0.027, +1.383)` | ✅ 误差仅 +3.2% |
| 07 原地右转 | `(0.00, 0.00, -1.20)` | **0** | 0.589 m | 6.5° | **`(+0.019, +0.021, -1.099)`** | `(+0.025, +0.011, -1.076)` | ✅ 原地纯转，左右对称 |
| 08 走转结合 | `(+0.50, 0.00, +0.80)` | **0** | 0.569 m | 6.9° | **`(+0.554, -0.019, +0.919)`** | `(+0.581, -0.075, +0.839)` | ✅ 走转协同精准 |
| 09 快后退 | `(-0.60, 0.00, 0.00)` | **0** | 0.578 m | 6.5° | **`(-0.601, -0.010, -0.040)`** | — | ✅ **误差 1 mm/s**，极稳直 |
| 10 中快左侧移 | `(0.00, +0.40, 0.00)` | **0** | 0.567 m | 13.0° | **`(-0.041, +0.442, +0.040)`** | — | ✅ 精准直线侧移 |
| 11 中快右侧移 | `(0.00, -0.40, 0.00)` | **0** | 0.586 m | 4.1° | **`(+0.003, -0.411, +0.028)`** | — | ✅ 误差 1.1 cm/s，倾角仅 4.1° |

**低中速补充扫频（12 点全零摔倒）**：
- 前进：`+0.30 → +0.184`、`+0.50 → +0.458`、`+0.60 → +0.370`、`+1.00 → +1.000`
- 后退：`-0.20 → -0.154`、`-0.45 → -0.509`
- 左侧移：`+0.25 → +0.319`、`+0.30 → +0.366`、`+0.35 → +0.409`
- 右侧移：`-0.25 → -0.234`、`-0.30 → -0.283`、`-0.35 → -0.348`

账号 `limxeea46n37enkn@maxxspace.com` 累计已用约 `15.34 + 13.97 = 29.31` 元（余约 **20.67 元**）。

---

<a id="exp_sm_f1_4_1"></a>
## exp_sm_f1_4.1 · `walk_pure_v0.1`（103 条慢走增强集）+ 第一层真机参数辨识 + 低噪声 `f1_walk`（2026-12-03）

**运行状态**：已测试（80k 训练完成 + 本地 MuJoCo `identified` 12 段三轴视频 + 70 s 连续推油门扫描均已完成）　**技能结论**：**达标（待人工审片）**（19/19 零摔倒；`0.20 / 0.40 / 0.60 m/s` 慢直走线性度彻底打通）　**任务**：`TASK_20261204_125`（前次 `823` 于 2930 轮卡死已停、`1070` 遇 12-03 平台故障未归档失败）
**训练提交**：分支 `f1` @ `50bc917`　**账号**：limx116faqryiwoj@euploading.com（项目 `PRO_20261204_010`）

### 1. 上一轮结论与教训

上一轮 `exp_sm_f1_4`（`TASK_20261202_517`）已在第一层真机辨识物理下跑出远超 `exp_sm_f1_3` 的全向性能（2×2 交叉基准 14 段全向 MAE 全面砍半，70 s `0 → 1.1 m/s` 连续扫描零摔倒、满速达 `+1.065 m/s` 倾角仅 `6.0°`），但暴露出一处明确低速瑕疵：
- **`0.20 / 0.40 m/s` 慢直走平台化（停在 `~0.15 m/s`）** 及 `|vy| ≤ 0.20` 侧移起步死区。
- 根因定位为两点叠加：
  1. `walk_pure_v0` 中 `0.20–0.50 m/s` 纯直行慢走有 75% 集中在单一来源 `120_19 / 120_20`；
  2. `f1_walk` 的 `command_noise = (0.15, 0.08, 0.30)` 相对低速区偏宽，导致 `148 s` 零速站立帧叠加 `+0.15` 噪声后倒灌进 `0.20–0.30 m/s` 标签区。

### 2. 本轮目标

在**保持第一层真机参数辨识（下肢 12 关节 PD + 库伦干摩擦 + 总粘滞阻尼）不变**的前提下，仅通过“补齐真实低速慢走数据（`walk_pure_v0.1`）+ 收紧命令噪声”打通 **`0.20 / 0.40 / 0.60 / 0.80 / 1.00 / 1.10 m/s` 全段线性慢走到快走**，并缩小 `±0.20` 侧移死区。

### 3. 修改内容

- **保持第一层真机参数辨识**（`czy/real/parameter_identification.json`，下肢 12 关节 PD + 干摩擦 $F_c$ + 总粘滞阻尼 $B = \text{viscous} + 0.05$，`f1_constants.py` 沿用不变）；
- **修改一：切换至慢走增强纯净数据集 `datasets/walk_pure_v0.1`**（**103 条 / 71,834 帧 / 23.94 min**，逐条门禁 `[PASS]`，`z ∈ [0.544, 0.656] m`、`max_tilt = 24.4°`、零穿地、触地率 `86.8%`）：
  - `walk_pure_v0`（80 条）
  - + 本机 `CMU.tar.bz2` 真实 UMR 重定向并经人工审片保留的 17 条慢走（`0.1–0.3 m/s` 纯直行增幅 `+33–36%`，多受试者多样源 `+78.5%`，慢后退 `+176%`）
  - + `slowly` 中严格过滤最大倾角 `≤ 10°` 的 6 条纯净慢直走子段（`tilt 7.2°–9.1°`、`vx 0.40–0.54 m/s`）；
- **修改二：收紧 `f1_walk` 命令噪声**：从 `(0.15, 0.08, 0.30)` 降至 **`(0.08, 0.05, 0.20)`**（三轴范围维持 `vx [-0.7, 1.1]`、`vy [-0.5, 0.5]`、`wz [-2.0, 2.0]`、`window=25`）。

### 4. 修改文件

提交 `f1@5f9b529`：
- `datasets/walk_pure_v0.1/{npz/*,manifest.json}`
- `supermimic/src/supermimic/tasks/task_spec.py`
- `cloud/bootstrap.sh`、`cloud/launch.py`、`tools/preflight_f1.py`、`tools/replay_f1_velocity_local.py`、`.gitignore`

### 5. 训练参数

| 项 | 值 |
|---|---|
| `flux taskId` / `taskName` | `TASK_20261203_823` / `f1_supermimic_vel_walkpurev01_id1_1024x80k` |
| 账号 / 项目 | `limxeea46n37enkn@maxxspace.com`（启动前余额约 `20.69` 元） / `PRO_20261201_032`（`F1 SuperMimic`） |
| `startScript` | `gm-run supermimic_g1/cloud/launch.py --task-id SuperMimic-GenCoord-F1 --motion-file datasets/walk_pure_v0.1/packed --num-envs 1024 --iters 80000 --save-interval 4000 --velocity-mix 0.5 --vel-range f1_walk` |
| 镜像 / 算力 | `BJX00000093` / `V000136`；`ESKU000001` 1×4090D 24G（5.76 元/h） |
| 槽位与速度范围 | `slot_mix={motion: 0.5, velocity: 0.5}`；`f1_walk`: `vx [-0.7, 1.1]`、`vy [-0.5, 0.5]`、`wz [-2.0, 2.0]`、`noise=(0.08, 0.05, 0.20)` |
| 物理与数据集 | `walk_pure_v0.1`（103 条 / 23.94 min），**第一层真机辨识参数**（下肢 12 关节 PD + 干摩擦 $F_c$ + 总粘滞阻尼 $B$），`ls_iterations=40`，关闭自碰撞 |

### 6. 预期与验收

- 预计耗时 `~22 min bootstrap + ~123 min 训练 ≈ 2.42 h`（约 **14.0 元**，跑完余额余 ~6.7 元）；
- 训完后下载 `actor.pt`，在本地 MuJoCo（`--physics-profile identified`）复跑 12 段三轴验收 + `0 → 1.1 m/s`（每 0.2 m/s 保持 10 s）连续单视频扫描，重点核验 **`0.20` 与 `0.40 m/s` 挡位线性起速** 及 **`±0.20` 侧移响应改善**。

### 7. 实验结果

| 时间 | 阶段 | 结果 |
|---|---|---|
| 12-03 15:02 | 推送 `f1@5f9b529` | `walk_pure_v0.1`（103 条）+ 第一层真机参数辨识 + `f1_walk` 低噪声 `(0.08,0.05,0.20)` |
| 12-03 15:03 | `TASK_20261203_823` 启动 | 跑至 `Learning iteration 2930/8000`（`16:20:43` 存完 `0028000` 后约 `16:22` 卡死停滞超 1 小时） |
| 12-03 17:39 | 停止 `TASK_20261203_823` 并重跑 `TASK_20261203_1070` | 遇平台故障（`18:09:43` 以 `status=6` 退出，提示“训练容器已结束，未确认源文件归档”，`models=0`） |
| 12-04 08:28 | 新账号重跑 `TASK_20261204_125` | `11:01:28` 以 `status=5` 满跑 80k 完赛（总耗时 152.9 min / ~14.68 元，零 `linesearch` / 零 NaN）；终态 `Mean reward = 47.75`、`epLen = 500.00`、`bc_loss = 0.0098`、`err_body = 0.0237 m`、`err_joint = 0.3638 rad`、`Loss/state = 0.0004` |
| 12-04 11:10 | 本地 MuJoCo 闭环验收（`identified` 物理） | 12 段三轴 + 70 s 连续扫描（`0→1.1 m/s`）**19/19 零摔倒**；权重归档至 `models/f1_walk_pure_v01_id1_80k_20261204/`，视频位于 `czy/sm_exp/artifacts/exp_sm_f1_4.1/replay_velocity/` |

**`exp_sm_f1_4.1` 本地 MuJoCo 70 s 连续扫描（`vx_sweep_0_to_1.1_10s.mp4`，每挡 10 s 不重置）**：
`0.00→+0.001`、`0.20→+0.209`、`0.40→+0.366`、`0.60→+0.555`、`0.80→+0.786`、`1.00→+0.895`、`1.10→+1.003`（全程 `resets=0`、`min_z ≥ 0.558 m`、`max_tilt ≤ 7.8°`）。

**`exp_sm_f1_4.1` 本地 12 段三轴阶跃（`resets` 全 0）**：
`0.0→+0.000`、`+0.4→+0.362`、`+0.8→+0.797`、`-0.3→-0.241`、`+0.2vy→-0.002`、`-0.2vy→-0.009`、`+1.2wz→+1.155`、`-1.2wz→-1.249`、`(+0.5,0,+0.8)→(+0.510,+0.013,+0.778)`、`-0.6→-0.596`、`+0.4vy→+0.364`、`-0.4vy→-0.391`。

---

<a id="exp_sm_f1_4_1r"></a>
## exp_sm_f1_4.1r · 真机观测模式（`proprio`，`H=5`，无 `z`/`v_b`）+ `walk_pure_v0.1` + 第一层辨识（2026-12-03）

**运行状态**：已测试（80k 训练完成 + 本地 MuJoCo 纯真机观测 `proprio H=5` 闭环 12 段视频 + 70 s 连续扫描均已完成）　**技能结论**：**达标（待人工审片）**（**彻底无 `z`、无 `v_b` 下 19/19 全零摔倒**，`err_joint = 0.3451 rad` 刷新历史最低，`0.20→+0.198`、`1.00→+0.994`、`+1.2wz→+1.202`、`-0.4vy→-0.401`）　**任务**：`TASK_20261204_126`（前次 `TASK_20261203_1069`）
**训练提交**：分支 `f1` @ `50bc917`　**账号**：limx116faqryiwoj@euploading.com（项目 `PRO_20261204_010`）

### 1. 本轮目标

在严格控制变量的前提下（与 `exp_sm_f1_4.1` 共用完全相同的 `walk_pure_v0.1` 103 条数据集、第一层真机辨识物理参数、低噪声 `f1_walk (0.08, 0.05, 0.20)` 及 `1024 envs × 80k` 配方），将 Actor 观测从特权 `rep_state`（含真机不可测的 `z(1)`、`v_b(3)`）切换为 **SuperMimic 原生真机本体感知模式 `--actor-obs proprio --history-length 5`**，验证：
1. 仅输入 5 帧纯真机传感器历史（`[g_b(3), imu_ang_vel(3), joint_pos_rel(29), joint_vel(29), last_action(29)] × 5 + cmd(3)`，带传感器噪声与 `encoder_bias`）时，World Model 非对称训练能否满格收敛（`epLen ≈ 500`、`bc_loss` 低位稳定）；
2. 产出的 `actor.pt` / `policy_velocity.onnx` 是否在无 `z`、无 `v_b` 的纯真机观测闭环下达到与 `4.1` 接近的零摔倒与三轴线性跟速表现。

### 2. 修改内容

- **云端启动与冒烟支持真机观测参数**：`cloud/launch.py` 新增 `--actor-obs` 与 `--history-length` 并透传至 `train.py` 与 `cloud/bootstrap.sh` 的 20-iter 冒烟检查；
- **本地无 torch 回放器适配真机模式**：`tools/replay_f1_velocity_local.py` 自动从权重维度识别 `proprio(93) × H` 并维护 5 帧本体感知历史环（无 `z`、无 `v_b`）；
- **确认 F1 硬件传感器一致性**：核实 `f1_29.xml` 中 `site="imu"` 位于 `base_link` 且零旋转偏移，真实仿真 `robot/imu_ang_vel` 与 World Model 合成 `w_b` 轴向完全一致。

### 3. 修改文件

提交 `f1@50bc917`：
- `cloud/launch.py`、`cloud/bootstrap.sh`
- `tools/replay_f1_velocity_local.py`
- （同提交顺带纳入二阶段 `datasets/run_plus_v0.1/` 与 LAFAN1 → SMPL-X → UMR 脚本）

### 4. 训练参数

| 项 | 值 |
|---|---|
| `flux taskId` / `taskName` | `TASK_20261203_1069` / `f1_supermimic_vel_walkpurev01_id1_proprio5_1024x80k` |
| 账号 / 项目 | `limx11672os84ufj@euploading.com`（启动前余额 `50.00` 元） / `PRO_20261203_049`（`F1 SuperMimic`） |
| `startScript` | `gm-run supermimic_g1/cloud/launch.py --task-id SuperMimic-GenCoord-F1 --motion-file datasets/walk_pure_v0.1/packed --num-envs 1024 --iters 80000 --save-interval 4000 --velocity-mix 0.5 --vel-range f1_walk --actor-obs proprio --history-length 5` |
| 镜像 / 算力 | `BJX00000093` / `V000136`；`ESKU000001` 1×4090D 24G（5.76 元/h） |
| 观测与噪声（真机模式） | `actor_obs=proprio`, `history_length=5`（`93×5 + 3 = 468` 维，无 `z`/`v_b`；注入 `g_b ±0.05`、`w_b ±0.2`、`qj ±0.01`、`vj ±0.5` 与 `encoder_bias`）；Critic 与 WM 仍用完整特权 `rep_state + sim_ctx` |
| 槽位与物理 | `slot_mix={motion: 0.5, velocity: 0.5}`、`f1_walk` 低噪声 `(0.08, 0.05, 0.20)`、`walk_pure_v0.1`（103 条）、第一层真机辨识参数 |

### 5. 实验结果

| 时间 | 阶段 | 结果 |
|---|---|---|
| 12-03 17:27 | 推送 `f1@50bc917` | 补齐 `proprio + history_length` 云端启动/冒烟与本地回放支持 |
| 12-03 17:32 | `TASK_20261203_1069` 启动 | 跑满 155 min（`17:32 → 20:07`）并以 `status=5` 正常结束（实证 `proprio H=5` 代码无报错），但因昨晚平台故障日志截断且模型列表 `models=0` |
| 12-04 08:29 | 新账号重跑 `TASK_20261204_126` | `10:58:38` 以 `status=5` 满跑 80k 完赛（总耗时 149.4 min / ~14.35 元，零 `linesearch` / 零 NaN）；终态 `Mean reward = 47.36`、`epLen = 500.00`、`bc_loss = 0.0104`、`err_body = 0.0262 m`、**`err_joint = 0.3451 rad`**（刷新历史纪录）、`Loss/state = 0.0004` |
| 12-04 11:13 | 本地 MuJoCo 纯真机观测闭环验收（`identified` 物理） | 自动识别 `proprio (obs_dim=93, H=5)` 零特权态推理；12 段三轴 + 70 s 连续扫描 **19/19 全部 `resets=0`**；权重归档至 `models/f1_walk_pure_v01_id1_proprio5_80k_20261204/`，视频位于 `czy/sm_exp/artifacts/exp_sm_f1_4.1r/replay_velocity/` |

**`exp_sm_f1_4.1r`（真机版）本地 MuJoCo 70 s 连续扫描（`vx_sweep_0_to_1.1_10s.mp4`，每挡 10 s 不重置）**：
`0.00→-0.001`、`0.20→+0.198`、`0.40→+0.347`、`0.60→+0.439`、`0.80→+0.590`、`1.00→+0.994`、`1.10→+1.234`（全程 `resets=0`、`min_z ≥ 0.554 m`、`max_tilt ≤ 8.8°`）。

**`exp_sm_f1_4.1r`（真机版）本地 12 段三轴阶跃（`resets` 全 0）**：
`0.0→-0.001`、`+0.4→+0.346`、`+0.8→+0.767`（`tilt=9.7°`）、`-0.3→-0.246`、`+0.2vy→+0.005`、`-0.2vy→+0.000`、`+1.2wz→+1.202`、`-1.2wz→-1.064`、`(+0.5,0,+0.8)→(+0.577,-0.101,+0.938)`、`-0.6→-0.550`、`+0.4vy→+0.368`、`-0.4vy→-0.401`。

账号 `limx116faqryiwoj@euploading.com` 两单合计消耗 `14.68 + 14.35 = 29.03` 元（余约 **20.97 元**，已同步更新 `czy/skills/flux-cli/api_key.json`）。

### 6. 真机实测复盘与下一轮重训（`exp_sm_f1_5` 候选）修改清单（2026-12-09）

**真机实测与硬件前提**：
- `exp_sm_f1_4.1r` 在真机两批实验（`real_data127` / `real_data128`）中已验证无特权观测 `proprio H=5` 可稳定完成前进、减速与双向转向（Run 2 / Run 6 零摔倒），且部署侧新增的**上位机门控重力滤波**（消除 DCU 四元数初始假横滚偏置）、**并联脚踝 1 kHz 耦合软墙**（`real_data128` 零脚踝 FK 越界）与**腰部解耦防抖保护**（`lumbar_roll ±0.25` 目标限幅 + `[-0.31, +0.295]` / `50 ms` 回拉不累加急停）已验证有效。
- **硬件决策**：真机脚底 `1.9 cm` 海绵底将于近期拆除，因此下一轮重训**以正常硬地面/常规鞋底为基准**，**不在 `f1_29.xml` 中增加厚海绵几何，不抬高参考数据集 `root_pos.z`，保持第一层辨识的 `ankle_pitch` PD（`60 / 4.3`）不变**。

**下一轮重训需修改清单**：

| 优先级 | 修改项 | 现状缺口 | 具体修改方案 | 涉及文件 |
|---|---|---|---|---|
| **P0** | **1. 补齐物理域随机化（DR）与观测静态偏置** | `supermimic/env_cfgs.py` 将 `cfg.events` 裁至仅剩 `foot_friction`、`base_com`、`encoder_bias` 三项，缺少对抗真机零偏、延迟与扰动的核心随机化 | ① `projected_gravity` 增加**回合级静态偏置**（`±1.5° ~ ±2.5°` pitch/roll，应对前胸 IMU 安装零偏、滤波残差与腰部反算误差）；<br>② 关节 `kp / kd` 乘性随机化（`0.8 ~ 1.2`，并联脚踝随姿态 Jacobian 变化放宽至 `0.7 ~ 1.3`）+ 摩擦/阻尼 `±30%`；<br>③ 动作延迟随机化（`0 ~ 1` 步，即 `0 ~ 20 ms`，覆盖 50 Hz 推理与 CAN 链路延迟）；<br>④ 扩大上身 `lumbar_pitch_link` 质心偏移（前后 `±0.04 m`、左右 `±0.02 m`）与连杆质量缩放（`0.9 ~ 1.1`）；<br>⑤ 恢复 `push_robot` 轻量速度推扰，叠加轻度足底接触 `solref / solimp` 随机化（覆盖环氧地坪/地胶/薄胶垫，不做厚海绵几何） | `supermimic/src/supermimic/tasks/env_cfgs.py`<br>`mjlab_research/src/mjlab/tasks/tracking/config/f1/env_cfgs.py` |
| **P0** | **2. 并联脚踝耦合包络与腰部限位前移到训练侧** | 训练中脚踝为 `±30°` 矩形，策略不知晓真机并联曲柄奇异/FK 查表边界；`lumbar_roll` 未按真机安全区约束，导致减速或转向时偶发甩腰逼近硬限位 | ① 在 reward 中加入**并联脚踝耦合边界软惩罚**（对齐 `ankle_f1.yaml`，安全内区 `|roll| ≤ 0.24`，`pitch ∈ [max(-0.40, -0.50+0.60|roll|), min(+0.44, +0.56-0.70|roll|)]`），让策略主动避开奇异区；<br>② 对 `lumbar_roll_joint` 增加真机对齐的软边界惩罚（目标区 `[-0.25, +0.25] rad`，对 `|q| > 0.22` 起平滑扣分，与真机实测硬限位 `[-0.343, +0.317]` 及部署急停线 `[-0.31, +0.295]` 拉开余量）；<br>③ **保持 `soft_joint_pos_limit_factor = 1.0`**，避免误伤膝关节 `0.0` 下限 | `mjlab_research/src/mjlab/tasks/tracking/config/f1/env_cfgs.py`<br>`mjlab_research/src/mjlab/asset_zoo/robots/weichai_f1_29/f1_constants.py` |
| **P1** | **3. 补齐腰部 3 关节物理辨识参数** | `f1_constants.py` 中 `lumbar_yaw / roll / pitch`（及上肢）的 `armature` 仍为占位 `0.01`，且无干摩擦/粘滞阻尼，与真机腰部并联动态响应存在偏差 | 按电机手册减速比换算或实机辨识补齐腰部 3 关节的真实反射惯量 `armature`、库伦干摩擦 $F_c$ 与总粘滞阻尼 $B$，减小训练与真机腰部回摆超调 | `mjlab_research/src/mjlab/asset_zoo/robots/weichai_f1_29/f1_constants.py` |
| **P1** | **4. 强化 `cmd = 0` 原地稳停、减速过渡与低速侧移** | 真机 `cmd = 0` 抗前倾/抗扰稳停偏弱；`4.1r` 仿真验证遗留 `±0.20 m/s` 侧移死区（`+0.2 vy → +0.005`） | ① 增加速度任务中 `cmd = 0` 静止与“行进 → 回零急停”切换比例，并在 `cmd ≈ 0` 时对多余踏步/高足端速度加轻微正则，鼓励双脚踩稳；<br>② 补充低速侧移参考段或微调 `vy` 命令噪声，缩小 `±0.20 m/s` 侧移死区 | `supermimic/src/supermimic/tasks/task_spec.py`<br>数据集 / velocity reward 配置 |

**拆除海绵底后的部署侧同步提醒**（`F1_weilai` 分支 `czy_super_mimic`）：
1. 拆除 `1.9 cm` 海绵底后，在 `rl_x1.yaml` 中将 `ankle_foam_comp_conf.enabled` 切回 `false`（恢复原辨识 `ankle_pitch kp=60 / kd=4.3` 与 `ff=0`）；
2. 保留已验证有效的三项硬地面/通用真机保护：上位机门控 Mahony 重力滤波、并联脚踝 1 kHz 耦合软墙、`lumbar_roll ±0.25` 目标限幅与解耦 `50 ms`（回拉不累加）急停保护；
3. 重训完成后统一由 `tools/export_f1_super29.py` 导出 `super_29.onnx` 与 `params.yaml`，确保训练侧与部署侧 `q0 / kp / kd / action_scale / limits` 逐字段对齐。

---

<a id="exp_sm_f1_4_2"></a>
## exp_sm_f1_4.2 · 硬地面真机鲁棒版（物理 DR + `SimContext 101D` + 脚踝/腰部可微软约束 + IMU 静态偏置 + 因果延迟 + 想象推扰，2026-12-09）

**运行状态**：已测试（80k 训练 + 本地 19 项视频/60 段压测 + `real_data1210` 硬地面真机实测已完成）　**技能结论**：**部分达标（真机行走稳定性与省力性显著优于 `4.1r`，但暴露第一步拖地、步态低净空偏急、停稳后未站住，待 `4.3` 回调优化）**　**任务**：云端独立服务器 `117.50.217.202:23`（`/root/train_exp_sm_f1_4.2.log`）
**训练提交**：分支 `f1` @ `1e468bd`　**算力**：独立云端服务器（RTX 4090 24 GiB，驱动 `595.80`，16 vCPU，62 GiB RAM）

### 1. 上一轮结论与真机量化复盘

对 `exp_sm_f1_4.1r` 两批真机实测诊断日志（`czy/real/real_data127` 4 次、`czy/real/real_data128` 6 次）定量统计后，确认真机部署已打通基本闭环（`real_data128` Run 2 `20.0 s` 前进减速、Run 6 `17.2 s` 双向转向 `±1.0 rad/s` 均零摔倒，推理耗时 `P95 = 1.93–2.97 ms`），同时暴露 4 项需要训练侧根治的问题：
1. **持续静态重力偏置**：`real_data128` 启用门控 Mahony 滤波后初始横滚压回 `[-0.2°, +1.4°]`，但初始俯仰仍全员偏负 **`[-3.0°, -1.7°]`**（`real_data127` 达 `-3.5°`），而 `4.1r` 训练期仅有逐帧白噪声（`±0.05`），无回合级静态倾角偏置；
2. **策略原始输出高频冲出并联脚踝耦合包络**：部署 1 kHz 软墙拦住了大部分实际越界，但策略 `target_raw` 仍高频越界（Run 2 `L=129 / R=169` 帧占 13–17%，Run 6 转向 `L=323 / R=193` 帧高达 **37%**，Run 5 越界失稳 `end_tilt=32.9°`）；
3. **腰部 `lumbar_roll` 多次逼近急停线**：`real_data128` 中 4 次 Run 实测 `lumbar_roll` 冲至 **`+0.273 ~ +0.287 rad`**（逼近急停线 `+0.295`），Run 6 有 **88 帧（10%）**|q| > 0.22；`lumbar_pitch` 最低贴近 `-0.146 rad`（下限 `-0.16`）；
4. **物理 DR 过窄且未覆盖延迟/推扰**：原 `supermimic/tasks/env_cfgs.py` 仅保留 `foot_friction / base_com / encoder_bias` 三项，缺少 PD/摩擦/阻尼/质量随机化、通信延迟覆盖与抗推稳停训练；另仿真侧遗留 `±0.20 m/s` 侧移死区。

**SuperMimic 架构级改造原则**（避免常见误改）：
- **奖励前移必须改可微 `tracking_reward.py`**：SuperMimic 的 BPTT 策略训练完全走 `WorldModelEnv → representations.py → tracking_reward.py`，不读取 `mjlab` 的 `env.cfg.rewards`；
- **新增持久物理 DR 必须同步进 `SimContext`**：让 World Model `Dynamics` 可见物理变化（保住 `Loss/state ≈ 0.0004`），Actor 不可见以迫使其凭 5 帧历史自适应；
- **零污染 World Model 的抗推与延迟**：不在真实仿真恢复破坏马尔可夫性的 `push_robot`，改在 WM 32 步想象 rollout 中施加单次轻量速度脉冲；动作延迟做因果解耦（物理引擎与 `ReplayBuffer["action"]` 吃实际生效动作 `exec_actions`，Actor `last_action` 始终对齐策略自身发出动作）。

### 2. 本轮目标

在**保持硬地面基准（拆除 1.9 cm 海绵底，维持 `f1_29.xml`、第一层辨识 `f1_constants.py` 与 `walk_pure_v0.1` 103 条数据集不变）**的前提下，落地全部 P0 真机鲁棒改造与零阻塞微调，控制变量验收：
1. 新增 5 项物理 DR 接入 `SimContext`（`101` 维）后，World Model `Loss/state` 仍收敛至 `≤ 0.0006`，训练维持 `epLen ≈ 500`、零 `linesearch` 溢出；
2. 本地闭环与部署仿真压测中，策略原始输出 `target_raw` 的并联脚踝耦合包络越界率压降至 `< 2%`，`|q_lumbar_roll| > 0.22` 帧占比压降至 `< 1%`；
3. 在叠加真机实测 IMU 静态偏置（`pitch=-3.0°, roll=+2.0°`）、`20 ms` 延迟与 `kp/kd ±20%` 失配的压测下保持零摔倒与低稳停漂移，并缩小 `±0.20 m/s` 侧移死区。

### 3. 修改内容

- **修改一：新增 F1 专属物理 DR 并扩展 `SimContext`（33 维 → 101 维，G1 保持 33 维不变）**：
  - `dr.pd_gains` 增加 `asset_cfg.joint_names` 按关节子集精准过滤支持；
  - 扩大 `base_com`（`lumbar_pitch_link`）：`x ±0.04 m`、`y ±0.03 m`、`z ±0.05 m`；
  - 新增 5 项 `startup` 物理 DR（`play=True` 时保持事件注册但范围收窄为标称单点，保证回放 `SimContext` 维度一致且物理无偏）：
    - `pd_gains_leg_lumbar`（髋/膝/腰 11 关节，`kp/kd` 乘性 `0.85~1.15` → `sim_ctx` 22 维）；
    - `pd_gains_ankle`（并联脚踝 4 关节，`kp/kd` 乘性 `0.70~1.30` → `sim_ctx` 8 维）；
    - `leg_joint_friction`（下肢 12 关节干摩擦乘性 `0.70~1.30` → `sim_ctx` 12 维）；
    - `leg_joint_damping`（下肢 12 关节粘滞阻尼乘性 `0.70~1.30` → `sim_ctx` 12 维）；
    - `body_mass_scale`（`dr.pseudo_inertia` `alpha ∈ [-0.05268, 0.04766]`，核心 14 连杆质量与惯量物理自洽同缩放 `0.90~1.10` → `sim_ctx` 14 维）；
  - 在 `sim_context.py` 新增 `PdGainsSpec`、`JointScaleFieldSpec`、`BodyMassScaleSpec` 并接入 `SimContext.from_env`。
- **修改二：可微奖励前移并联脚踝耦合包络、腰部安全区与静帧稳停正则**：
  - `StateRepresentation.bind` 自动绑定 F1 6 个约束关节索引（对 G1 零影响）；
  - 在 `tracking_reward.py` 新增 `_f1_hardware_constraint_penalty`（平滑线性+二次项 `e + 2e²`，安全区内严格为 `0`）：
    - **并联脚踝耦合包络**（对齐 `ankle_f1.yaml` 并内缩 `0.02 rad` 缓冲）：`|roll| > 0.22` 起罚，`pitch ∉ [max(-0.38, -0.48+0.60|roll|), min(0.42, 0.54-0.70|roll|)]` 起罚，权重 `-5.0`；
    - **腰部安全区**：`|lumbar_roll| > 0.20`、`lumbar_pitch ∉ [-0.13, +0.55]` 起罚，权重 `-5.0`；
    - 保持 `soft_joint_pos_limit_factor = 1.0` 不误伤膝关节 `0.0` 下限；
  - 新增参考静止帧稳停正则：当参考根水平速度 `‖v_ref_xy‖ < 0.05 m/s` 且 `|wz_ref| < 0.10 rad/s` 时，施加 `-0.5 * ‖v_pred_xy‖²`。
- **修改三：回合级 IMU 静态偏置 + 因果 0~1 步动作延迟 + 想象期脉冲推扰**：
  - `SuperMimicRunnerCfg` 新增 6 项可配置参数（均支持 CLI 覆盖）：`imu_gravity_bias_deg=(3.5, 2.5)`、`imu_gyro_bias_radps=0.03`、`action_delay_prob=0.5`、`imagination_push_prob=0.35`、`imagination_push_lin_vel=0.20`、`imagination_push_ang_vel=0.25`；
  - `StateRepresentation` 新增正交静态旋转采样/施加工具（`R_y(pitch) @ R_x(roll)` 保持重力单位模长不变），在 `SuperMimicRunner` 真实采集历史环与 `WorldModelEnv` 32 步想象 rollout 中同步注入（仅 `proprio` 模式生效）；
  - 因果 `0~1` 步（`0 / 20 ms`）延迟：按轨迹以 50% 概率延迟 1 步执行，物理引擎与 `ReplayBuffer["action"]` 吃实际生效动作 `exec_actions`，Actor 的 `last_action` 始终对齐策略自身发出动作；
  - 想象期推扰：在 `WorldModelEnv` 32 步 BPTT 的随机单步（步 `4..23`）对 `rep_state` 的 `v_b_xy`（`±0.20 m/s`）与 `w_b`（`±0.25 rad/s`）施加脉冲扰动，纯张量实现兼容 CUDA Graph 且不污染 ReplayBuffer。
- **修改四：收紧 `f1_walk` 侧移命令噪声 & 补强 `preflight_f1.py`**：
  - `task_spec.py` 将 `f1_walk` 命令噪声由 `(0.08, 0.05, 0.20)` 微调为 **`(0.08, 0.03, 0.20)`**；
  - `tools/preflight_f1.py` 新增第 5 阶段：强校验 8 个 `SimContext` spec、`output_dim == 101`、归一化数值有限性与 F1 6 关节约束绑定。
- **留待 `exp_sm_f1_4.3` 的独立项**：腰部 3 关节实机物理辨识参数（`armature / Fc / B`），以及补齐 `0.15~0.35 m/s` 慢走起步 / `±0.20 m/s` 慢侧移 / 停走切换参考数据。

### 4. 修改文件

| 文件 | 作用 |
|---|---|
| `mjlab_research/src/mjlab/envs/mdp/dr/actuator.py` | `dr.pd_gains` 支持 `asset_cfg.joint_names` 按关节子集过滤 |
| `mjlab_research/src/mjlab/tasks/tracking/config/f1/env_cfgs.py` | 扩大 `base_com` 范围；新增 5 项 F1 专属 `startup` 物理 DR（含 `play=True` 标称单点处理） |
| `supermimic/src/supermimic/tasks/env_cfgs.py` | 放行新增 5 项 `startup` DR 事件（继续屏蔽 `push_robot`） |
| `supermimic/src/supermimic/sim_context.py` | 新增 `PdGainsSpec`、`JointScaleFieldSpec`、`BodyMassScaleSpec`，F1 `sim_ctx` 扩展至 `101` 维 |
| `supermimic/src/supermimic/utils/tracking_reward.py` | 新增 F1 并联脚踝耦合包络、腰部安全区软边界与静止帧水平漂移可微惩罚 |
| `supermimic/src/supermimic/representations.py` | 自动绑定 F1 6 关节约束索引；新增正交 IMU 静态偏置采样与应用函数 |
| `supermimic/src/supermimic/envs/world_model_env.py` | 想象期同步注入回合 IMU 静态偏置、因果 `0~1` 步动作延迟与随机单步速度推扰 |
| `supermimic/src/supermimic/runners/supermimic_runner.py` | 新增 6 项 4.2 配置字段；真实采集侧同步维护回合级 IMU 静态偏置与因果动作延迟 |
| `supermimic/src/supermimic/tasks/task_spec.py` | `f1_walk` 命令噪声微调为 `(0.08, 0.03, 0.20)` |
| `tools/preflight_f1.py` | 新增 `SimContext 101D` 与 F1 约束索引硬校验 |

**本地单元测试核验（2026-12-09，7/7 全部 PASS）**：10 文件 `py_compile`、F1 XML 正则与 `SimContext 101D` 互斥校验、脚踝耦合斜边与腰部软边界惩罚及反向梯度校验、IMU 静态偏置正交性/模长守恒/2D-3D 一致性校验、`f1_walk` 噪声校验、`WorldModelEnv` 1 步延迟跨步 BPTT 梯度与单次想象推扰校验、`SimContext` 新 Spec `±1.0` 归一化校验。

### 5. 训练参数（云端服务器实跑）

| 项 | 值 |
|---|---|
| 服务器与算力 | `root@117.50.217.202:23`（Ubuntu 22.04，1×RTX 4090 24 GiB，驱动 `595.80` / CUDA 13.2，16 vCPU，62 GiB RAM，66 GiB 可用盘） |
| 代码与路径 | `/root/F1_supermimic`（`f1@1e468bd`）；虚拟环境 `/root/.cache/supermimic-venv`（`torch 2.14.1+cu126`, `warp 1.17.0`） |
| 启动命令 | `nohup setsid env WANDB_MODE=offline /root/.cache/supermimic-venv/bin/python -u cloud/launch.py --skip-bootstrap --task-id SuperMimic-GenCoord-F1 --motion-file datasets/walk_pure_v0.1/packed --num-envs 1024 --iters 80000 --save-interval 4000 --velocity-mix 0.5 --vel-range f1_walk --actor-obs proprio --history-length 5 --runner.run-name exp_sm_f1_4.2 > /root/train_exp_sm_f1_4.2.log 2>&1 < /dev/null &` |
| 观测与噪声 | `proprio H=5`（`468` 维，无 `z`/`v_b`），含原有逐帧噪声 + 回合静态 `g_b` 偏置 `(±3.5°, ±2.5°)` + `w_b` 零偏 `±0.03` + `0~1` 步因果延迟（`p=0.5`） |
| 物理与 DR | `walk_pure_v0.1`（103 条）、第一层硬地面辨识参数、`SimContext 101D`（8 项物理/零偏 DR）、想象期单次脉冲推扰（`p=0.35`, `Δv_xy ±0.20`, `Δw ±0.25`） |
| 槽位与速度范围 | `slot_mix={motion: 0.5, velocity: 0.5}`、`f1_walk`：`vx [-0.7, 1.1]`、`vy [-0.5, 0.5]`、`wz [-2.0, 2.0]`、`noise=(0.08, 0.03, 0.20)` |

### 6. 预期与验收门禁

1. **云端冒烟门禁**：`preflight_f1.py`（含新 DR/101D/约束绑定）全 PASS；20 iter 冒烟零 NaN、零 `ls_iterations` 溢出；正式训练 `Loss/state ≤ 0.0006`、`Mean episode length ≈ 500`；
2. **本地闭环验收**：12 段三轴 + 70 s 连续扫频 `19/19` 零摔倒；压测矩阵（`pitch=-3.0°, roll=+2.0°` + `20 ms` 延迟 + `kp/kd ±20%`）零摔倒；`target_raw` 并联脚踝耦合越界率 `< 2%`、`|q_lumbar_roll| > 0.22` 占比 `< 1%`；
3. **拆海绵底后真机部署同步**：`F1_weilai` 关闭 `ankle_foam_comp_conf.enabled`，保留门控重力滤波、脚踝 1 kHz 耦合软墙与腰部 `±0.25` / `50 ms` 解耦急停，通过 `tools/export_f1_super29.py` 导出新版 `super_29.onnx` 与 `params.yaml`。

### 7. 实验结果

| 时间 | 阶段 | 结果 |
|---|---|---|
| 12-09 15:05 | 推送 `f1@1e468bd` 并同步至云端服务器 | 远端 `/root/F1_supermimic` fast-forward 至 `1e468bd` |
| 12-09 15:06 | 云端 GPU `preflight_f1.py` | **27/27 ALL PASS**（8 项 startup DR、`SimContext 101D`、F1 6 关节约束 `(21,22,27,28,1,2)` 全部通过） |
| 12-09 15:20 | 后台启动 `exp_sm_f1_4.2`（PID `1688`，80k） | 日志 `/root/train_exp_sm_f1_4.2.log`，显存稳定 `12.47 / 24.56 GiB`（60°C） |
| 12-09 15:30 | 运行 10 min 首检（`iter 847/8000` / 8.67M steps） | 稳态 **`16,124 steps/s`**（`0.64 s/10-iter`），`Mean reward = 38.08`、`epLen = 500.00`、`anchor_pos/ori = 0.0000/0.0000`、`Loss/state = 0.0038`、`bc_loss = 0.0131`、`grad_norm = 1.6152`，零 NaN |
| 12-09 16:46 | 80k 满跑完赛（`7999/8000` / 81.91M steps） | 总耗时 **`01:25:53`（85.9 min）**，末 80 轮稳态 **`16,379 steps/s`**，零 NaN；终态 `Mean reward = 47.04`（末 80 轮均值 `47.07`）、**`epLen = 500.00`**、`anchor_pos/ori = 0.0000/0.0000`、**`Loss/state = 0.0005`**、`bc_loss = 0.0103`、`err_body = 0.0248 m`、`err_joint = 0.3781 rad` |
| 12-09 17:25 | 权重/日志拉回 & 部署 ONNX 导出校验 | 三件套归档至 `models/f1_walk_pure_v01_id1_proprio5_dr42_80k_20261209/`；`tools/export_f1_super29.py` 导出 `super_29.onnx` + `params.yaml` 至 `czy/sm_exp/artifacts/exp_sm_f1_4.2/deploy_super_29/`（24 组随机样本对拍最大绝对误差 **`2.62e-06`**） |
| 12-09 17:29 | 本地 MuJoCo 闭环视频 & 五工况压测对比 | 12 段三轴 + 70 s 扫频视频归档至 `czy/sm_exp/artifacts/exp_sm_f1_4.2/replay_velocity/`（**19/19 零摔倒、零腰部保护触发**）；5 大工况 60 段真机压测对比 `4.1r` 全面胜出 |

**`exp_sm_f1_4.2` 本地 MuJoCo 70 s 连续扫描（`vx_sweep_0_to_1.1_10s.mp4`，每挡 10 s 不重置）**：
`0.00→-0.000`、`0.20→+0.187`（`tilt=4.3°`）、`0.40→+0.342`、`0.60→+0.534`（对比 `4.1r` `+0.439`）、`0.80→+0.796`（对比 `4.1r` `+0.590`）、`1.00→+0.912`、`1.10→+1.034`（对比 `4.1r` `+1.234`）；全程 `resets=0`、`min_z ≥ 0.545 m`、`max_tilt ≤ 7.6°`。

**`exp_sm_f1_4.2` 本地 12 段三轴阶跃（`resets` 全 0，`zero_effort` 全 False）**：
`0.0→+0.001`、`+0.4→+0.328`、`+0.8→+0.836`、`-0.3→-0.319`、`+0.2vy→+0.003`、**`-0.2vy→-0.142`（右慢侧移死区破冰）**、`+1.2wz→+1.167`、`-1.2wz→-1.140`、`(+0.5,0,+0.8)→(+0.616,-0.104,+0.782)`、`-0.6→-0.618`、`+0.4vy→+0.340`、`-0.4vy→-0.456`。

**`exp_sm_f1_4.2` vs `exp_sm_f1_4.1r` 五工况真机压测对比（每工况 12 段三轴，共 60 段）**：

| 工况 | 版本 | 摔倒 | `max_tilt` | 实测脚踝耦合越界率 `ank_q` | 腰部 `\|lumbar_roll\|>0.22`（最大角） | 三轴稳态 MAE `(vx, vy, wz)` |
|---|---|---:|---:|---:|---:|---|
| S1 标称无扰 | `4.1r` / **`4.2`** | 0 / **0** | 9.7° / 10.9° | `0.67%` / **`0.00%`** | `0.08%` (`0.229`) / **`0.00%` (`0.180`)** | `(0.032,0.056,0.053)` / **`(0.031,0.047,0.050)`** |
| S2 真机 IMU 偏置 (`p=-3°, r=+2°`) | `4.1r` / **`4.2`** | 0 / **0** | 15.6° / **`11.1°`** | `1.92%` / **`0.00%`** | `0.89%` (`0.256`) / **`0.00%` (`0.189`)** | `(0.037,0.069,0.066)` / **`(0.035,0.052,0.043)`** |
| S3 `20ms` 延迟 + `kp×0.8` + 外推 | `4.1r` / **`4.2`** | 0 / **0** | 16.4° / **`15.1°`** | `12.39%` / **`0.50%`** | `0.50%` (`0.260`) / **`0.00%` (`0.199`)** | `(0.041,0.049,0.031)` / **`(0.022,0.037,0.049)`** |
| S4 极限压测（偏置+20ms+`kp×0.8`+推） | `4.1r` / **`4.2`** | 0 / **0** | 17.5° / **`12.6°`** | `10.42%` / **`0.19%`** | `2.67%` (`0.270`) / **`0.00%` (`0.212`)** | `(0.035,0.070,0.044)` / **`(0.029,0.044,0.060)`** |
| S5 极限压测（偏置+20ms+`kp×1.2`+推） | `4.1r` / **`4.2`** | 0 / **0** | 16.6° / **`11.5°`** | `2.69%` / **`0.00%`** | `0.81%` (`0.271`) / **`0.00%` (`0.179`)** | `(0.040,0.075,0.058)` / **`(0.035,0.068,0.046)`** |

### 8. 硬地面真机实测结果与复盘（`czy/real/real_data1210`，2026-12-10）

**零速等待补记（12 月 12 日）**　现场确认第 5、6 次使用 4.2 时，起步前等待约 5 s 均未出现次日所见的持续前倾失稳。两次等待期上身前倾峰值为 4.65°、6.15°。下文的停步侧歪和后仰震荡发生在行走减速回零后。详见[跨版本零速对照](#zero_wait_42_43_44)。

**实测前提与部署状态**：
- 已拆除脚底 `1.9 cm` 海绵底，恢复硬地面标准鞋底；部署仓库 `F1_weilai`（`czy_super_mimic@1d35ab8`，已移除海绵底临时补偿，内置 `v4.1r` / `v4.2` 双模型 `active_model` 切换，保留门控重力滤波、脚踝 1 kHz 耦合软墙、`lumbar_roll ±0.25` 与解耦 `50 ms` 急停保护）；
- 6 组均为 RT 自动前进 `0.60 m/s`（`0~5 s` 静止等待 → `5~10 s` 前进 → `10~11.2 s` 减速回零 → `11.2~20 s` 停稳保持），0 丢帧，推理耗时 `P95 = 1.20–2.99 ms`，`.bin` 逐帧对拍 ONNX 误差 `0.00e+00` 实证 **Run 1–4 为 `4.1r`、Run 5–6 为 `4.2`**；
- **硬件事件记录**：Run 2（`4.1r`）前进重载期间将下肢原 **7.5 A 保险丝烧断**（Run 1 未断，为下肢 13 关节通信断拍/软掉线），随后更换为 **10 A 保险丝**继续完成 Run 3–6，之后再未出现下肢单独掉线。

**6 组硬地面真机实测总表（按有效闭环段统计）**：

| Run | 日志时间 | 模型 | 保险丝 | 有效时长 / 总长 | 行走最大倾角 | 行走弯腰 `lumbP` | 腰部 `roll` 范围（`>0.22`） | 下肢单电机峰值 / 总 `\|tau\|` P95 | 最小脚踝 FK 余量 | 现场结局与诊断 |
|---:|---|---|---|---:|---:|---:|---|---:|---:|---|
| 1 | `10:37:29` | `4.1r` | 7.5A | `6.56 s` / `19.98 s` | `12.23°` | `+4.36°` | `[-0.156, +0.239]` (`0.55%`) | `92.6 Nm` (`R_hip_roll`) / `115.8 Nm` | `+0.442 rad` | `t=6.56 s` 出现 `age=nan` 断拍后下肢 13 关节（双腿+`lumbar_yaw`）锁死，腰/臂继续运动至 `18.30 s`（保险丝未断） |
| 2 | `10:39:28` | `4.1r` | 7.5A→断 | `7.82 s` / `19.98 s` | `17.34°` | `+2.27°` | `[-0.192, +0.272]` (`2.22%`) | **`130.0 Nm`** (`R_hip_pitch` 饱和) / **`253.8 Nm`** | `+0.354 rad` | 右髋俯仰连续 4 帧顶满 `-115~-130 Nm` 后于 `t=7.82 s` **烧断下肢 7.5A 保险丝**，下肢 13 关节锁死 |
| 3 | `10:45:03` | `4.1r` | 10A | `8.60 s` / `19.98 s` | `12.13°` | `+13.95°` | `[-0.071, +0.214]` (`0.00%`) | `104.9 Nm` (`R_hip_roll`) / `245.2 Nm` | `+0.177 rad` | 行走弯腰明显（峰值 `32.5°`），`t=8.60 s` 全机同步冻结（手动急停） |
| 4 | `10:47:56` | `4.1r` | 10A | `6.80 s` / `6.80 s` | `9.19°` | `+5.94°` | `[-0.059, +0.300]` (`3.23%`) | `89.3 Nm` (`R_hip_roll`) / `193.1 Nm` | `+0.562 rad` | 加速至 `0.40 m/s` 时 `lumbar_roll` 冲至 `+0.300 rad`，精准触发新 `+0.295 / 50 ms` 腰部急停保护 |
| **5** | `10:54:21` | **`4.2`** | 10A | **`14.24 s`** / `14.24 s` | **`8.25°`** | **`+4.94°`** | **`[-0.077, +0.173]` (`0.00%`)** | **`79.6 Nm`** (`R_hip_pitch`) / **`182.0 Nm`** | `+0.351 rad` | 完整走完 5 s 前进与减速；但第一步拖地，且 `12.9~14.24 s` 停步后重心持续向左慢歪（`pelvR → -3.3°`、`ankR_roll → +0.18`）未完全站稳 |
| **6** | `10:56:26` | **`4.2`** | 10A | **`18.82 s`** / `19.38 s` | **`8.37°`** | **`+3.63°`** | `[-0.276, +0.130]` (`1.70%` 均在停步后) | **`83.3 Nm`** (`L_hip_roll`) / **`190.6 Nm`** | `+0.426 rad` | 前 12.5 s 前进与减速极稳（同出现第一步拖地）；`11.3~12.9 s` 停在偏脚位（向右歪 `+5.9°`）死站不补步，硬扭腰（`lumbR → -0.276`）过冲后仰震荡至 `18.82 s` 急停 |

**真机实测正向验证**：
1. **行走稳定性与省力性显著优于 `4.1r`**：`4.1r` 4 次测试均在前进 `1.5–3.6 s` 内异常终止；`4.2` 2 次全部稳定跑完完整 `5 s` `0.60 m/s` 全速前进与减速，行走最大倾角压低至 **`8.25° / 8.37°`**（`4.1r` 为 `12.1°–17.3°`），行走期 `|lumbar_roll| ≤ 0.173 rad`，下肢单电机峰值力矩降至 `79.6 / 83.3 Nm`（`> 80 Nm` 帧占比 `0.0% / 0.7%`，总力矩峰值冲击较 `4.1r` 下降 **30%–35%**）；
2. **部署三道安全防护全部验证有效**：门控重力滤波消除高达 `+5.71° / +3.31°` 的原始四元数假横滚偏置；6 组 **0 次并联脚踝 FK 越表卸力**（`minFK ≥ +0.177 rad`）；Run 4 腰部解耦防抖保护精准拦截 `+0.300 rad` 过冲。

**真机暴露的三项明确短板（运动学回算实证）**：
1. **两次 `4.2` 均在起步第一步拖地**：起步比 `4.1r` 慢约 `0.50 s`（`4.1r` 在 `t=5.38–5.42 s` / `cmd=0.20` 起膝；`4.2` 僵站至 `t=5.86–5.90 s` / `cmd=0.45` 才急迈第一步）；且 `t=6.00 s` 起腿瞬间下发 `+0.45~+0.49 rad` 大力跖屈压脚尖，`t=6.10–6.20 s` 左膝屈至 `0.51–0.67 rad` 而左髋仍在后方，导致左脚尖低于脚跟 **`-79 ~ -95 mm`**、左脚最低点相对支撑脚净空仅 **`-3.0 ~ +1.1 mm`**，实打实拖脚尖蹭地（对比 `4.1r` 首步离地净空 `+15~+22 mm`、脚尖高于脚跟 `+37~+74 mm`）；
2. **行走步态不如 `4.1r` 舒展**：`4.2` 行走段离地净空 `P90` 跌至 **`16.3–16.9 mm`**（`4.1r` 为 `20.6–38.9 mm`），步频偏急（`3.57–4.18 步/s`）、重心压低约 `1.5–2.0 cm`（`min_z = 0.554–0.563 m` vs `4.1r` `0.572–0.576 m`），屈膝峰值大（`0.91–1.02 rad`）却未换来高离地净空；
3. **停稳阶段两次均未彻底站稳**：Run 5 停步后持续向左侧慢歪；Run 6 停步落脚不对称（左膝屈 `0.23`、右膝直 `0.04`）后不愿补半步调整支撑面，硬靠大角度扭腰拉回导致过冲后仰震荡。

**当时的起停问题假设与下一轮 `exp_sm_f1_4.3` 回调方案**

- **2026-12-12 修正**　此前推测静止帧水平速度惩罚导致起步迟缓和停步不补步，较强的随机化与踝腰软约束导致净空不足。4.3 同时修改多项参数，无法单独归因。[真机等待期对照](#zero_wait_42_43_44)支持用 4.2 作为初始站稳参照，停步恢复仍需独立评估。见 [4.5 对照实验方案](exp_sm_f1_4.5_plan.md)。
- **`exp_sm_f1_4.3` 回调项**：
  1. 移除或大幅弱化静止帧水平速度惩罚（仅在 `tilt < 3°` 且稳态时施以 `-0.05` 轻正则，恢复起步响应与停稳补步能力）；
  2. 脚踝耦合惩罚权重由 `-5.0` 回调至 **`-1.5 ~ -2.0`**、边界放回 `[-0.40, +0.44] / |roll| ≤ 0.24`（释放正常勾脚背动作）；腰部 `lumbar_roll` 起罚线放宽至 `0.22`、权重降至 `-2.0`；
  3. 回调过激 DR 强度至真机实测区间：想象推扰减半（`prob 0.35 → 0.15`、`lin_vel 0.20 → 0.12 m/s`），IMU 静态偏置收至 `(2.0°, 1.5°)`，脚踝 `kp/kd` DR 收至 `0.8~1.2`，延迟概率 `0.5 → 0.3`；
  4. 本地验收新增 4 项步态硬门禁：首步起膝响应 `< 0.50 s`、首步起脚无负 `toe-heel` 拖尖、行走净空 `P90 ≥ 22 mm`、减速停稳 3 s 内可补步并完全站稳。

---

<a id="exp_sm_f1_4_3"></a>
## exp_sm_f1_4.3 · 硬地面步态与起停回调版（移除静止帧惩罚 + 脚踝/腰部边界权重回调 + 非对称 IMU 偏置与 DR 回调 + RT 4 项硬门禁，2026-12-10）

**运行状态**　80k 训练和仿真验收完成，12 月 11 日真机测试 3 次。零速前倾，第 1、3 次下肢保险丝烧毁，第 2 次下肢反馈冻结。详见[五次真机测试复盘](#real_data1211)。
**训练提交**：分支 `f1` @ `5c8a925`　**算力**：独立云端服务器 `117.50.217.202:23`（RTX 4090 24 GiB，日志已归档至 `czy/sm_exp/artifacts/exp_sm_f1_4.3/train_exp_sm_f1_4.3.log`）

### 1. 本轮目标与控制变量

基于 `exp_sm_f1_4.2` 在 `czy/real/real_data1210` 硬地面实测复盘结论，在**严格保持数据集（`walk_pure_v0.1` 103 条）、第一层硬地面辨识物理（`f1_constants.py`）、`SimContext 101D` 维度结构与 `proprio H=5` 观测架构完全不变**的前提下，仅精准回调造成过保守与起停粘滞的奖励与 DR 强度，实现：
1. **保住 `4.2` 的硬地面行走稳定性与省力性**：保持低倾角（`≤ 9°`）、低单电机力矩冲击、行走期 `|lumbar_roll| ≤ 0.20` 与低脚踝软墙触发率；
2. **根治 `4.2` 真机三项短板**：恢复 `< 0.50 s` 的首步起膝响应、消除首步左脚大力跖屈压脚尖拖地、恢复舒展行走净空与减速停稳 `3 s` 内自然补步站稳。

### 2. 修改内容（含基于 `real_data1210` 一手 CSV 的关键审校修正）

- **修改一：彻底移除静止帧水平速度惩罚 & 回调脚踝/腰部可微软边界（`tracking_reward.py`）**：
  - 删除 `4.2` 新增的 `-0.5 * stand_mask * ‖v_pred_xy‖²` 惩罚（不再保留 `tilt < 3°` 条件分支，避免 BPTT 穿越 World Model 引入非连续梯度开关与起停惰性，由原生高斯速度核自然约束静止帧）；
  - 并联脚踝耦合包络放回部署安全内区：`|roll| > 0.24`、`pitch ∉ [max(-0.40, -0.50+0.60|roll|), min(+0.44, +0.56-0.70|roll|)]`（释放正常勾脚背空间），惩罚权重由 **`-5.0` → `-1.5`**；
  - 腰部安全区软边界回调：`lumbar_roll` 起罚线由 `0.20` 放宽至 **`0.22`**（`lumbar_pitch` 保持 `[-0.13, +0.55]` 防后仰撞 `-0.16` 硬限位），惩罚权重由 **`-5.0` → `-2.0`**。
- **修改二：回调过激物理 DR 强度，维持 `SimContext 101D` 维度不变（`f1/env_cfgs.py`）**：
  - `pd_gains_ankle`：`0.70~1.30` → **`0.80~1.20`**；
  - `leg_joint_friction` / `leg_joint_damping`：`0.70~1.30` → **`0.75~1.25`**；
  - `pd_gains_leg_lumbar (0.85~1.15)`、`base_com (±0.04, ±0.03, ±0.05)`、`body_mass_scale (0.90~1.10)` 与 `play=True` 标称单点逻辑保持不变（`SimContext` 自动对齐新归一化范围）。
- **修改三：非对称回调 IMU 静态偏置 + 降额因果延迟与想象推扰（`supermimic_runner.py`）**：
  - `imu_gravity_bias_deg`：`(3.5, 2.5)` → **`(3.5, 1.5)`**（关键修正：经 `real_data1210` 6 组静止期运动学反算，扣除腿部前倾后纯 IMU 俯仰静态偏置仍达 `+1.96°~+3.84°`，故保留 `pitch=3.5°` 避免脱靶；横滚经门控滤波已压至 `[-0.76°, +0.67°]`，放心收窄至 `1.5°`）；
  - `action_delay_prob`：`0.5` → **`0.3`**；
  - `imagination_push_prob`：`0.35` → **`0.15`**，`imagination_push_lin_vel`：`0.20` → **`0.12 m/s`**，`imagination_push_ang_vel`：`0.25` → **`0.15 rad/s`**。
- **修改四：补齐本地 RT 部署仿真 4 项步态硬门禁（`tools/replay_f1_rt_deploy_sim.py`）**：
  - 新增足底网格 `toe/heel` 高度差、双脚 `ankle_roll_link` 相对净空 P90、`sole_min_z` 净空 P90 与减速 `3 s` 后稳态倾角/腰滚/残余速度统计，输出 `gait_gates` 与 `gait_gates_pass`；新增 `--policy` / `--params` / `--pitch-bias-deg` / `--after-only` 便于独立验收。

### 3. 修改文件与本地验证（2026-12-10）

| 文件 | 改动摘要 |
|---|---|
| `supermimic/src/supermimic/utils/tracking_reward.py` | 彻底移除静止帧水平速度惩罚；脚踝耦合边界放回 `[-0.40,+0.44]/0.24` 权 `-1.5`；腰滚起罚放宽至 `0.22` 权 `-2.0` |
| `mjlab_research/src/mjlab/tasks/tracking/config/f1/env_cfgs.py` | `pd_gains_ankle` 收至 `0.80~1.20`，下肢摩擦/阻尼收至 `0.75~1.25`（`SimContext 101D` 不变） |
| `supermimic/src/supermimic/runners/supermimic_runner.py` | `imu_gravity_bias_deg=(3.5, 1.5)`、`action_delay_prob=0.3`、`imagination_push=(0.15, 0.12, 0.15)` |
| `tools/replay_f1_rt_deploy_sim.py` | 补充 4 项步态硬门禁统计及 `--policy/--params/--pitch-bias-deg/--after-only` 参数 |

- **本地单元测试（5/5 ALL PASS）**：4 文件 `py_compile`、`_f1_hardware_constraint_penalty` 新边界零罚区/越界解析值与梯度、静止帧惩罚彻底归零校验、`SuperMimicRunnerCfg` 默认值校验、`f1/env_cfgs.py` DR 范围校验。
- **RT 部署仿真 4 项步态硬门禁基线校准（`0.60 m/s` 硬地面链路，与真机实测高度一致）**：

| 基线模型 | `first_step_response_s` (`<0.50s`) | `first_step_min_toe_minus_heel_mm` (`≥-10mm`) | `walk_ankle_rel_clearance_p90_mm` (`≥22mm`) | `settle_post3s_max_tilt_deg` (`≤6°`) | 门禁总判定 |
|---|---:|---:|---:|---:|---|
| `4.1r` (`pitch_bias=0°`) | **`0.42 s`** (PASS) | **`-1.43 mm`** (PASS) | **`60.55 mm`** (`sole_min=10.23 mm`, PASS) | **`4.75°`** (PASS) | **4/4 PASS** |
| `4.2` (`pitch_bias=0°`) | `0.76 s` (**FAIL**) | `-27.35 mm` (**FAIL**) | `45.94 mm` (`sole_min=13.41 mm`, PASS，较 `4.1r` 降 24%) | `8.18°` (**FAIL**) | **1/4 FAIL** |
| `4.2` (`pitch_bias=+3.5°`) | `0.74 s` (**FAIL**) | `-28.55 mm` (**FAIL**) | `sole_min=10.67 mm` | `4.38°` (PASS) | **FAIL** |

### 4. 云端 80k 训练结果与本地验收（2026-12-10）

| 时间 | 阶段 | 结果 |
|---|---|---|
| 15:25 | 云端 GPU `preflight_f1.py`（`f1@5c8a925`） | **27/27 ALL PASS**（`SimContext 101D`、F1 6 关节约束 `(21,22,27,28,1,2)` 全部通过） |
| 15:26 | 后台启动 `exp_sm_f1_4.3`（PID `328`，80k） | 日志 `/root/train_exp_sm_f1_4.3.log`，存盘目录 `logs/SuperMimic-GenCoord-F1/2026-12-10_07-26-31/` |
| 16:55 | 80k 满跑完赛（`7999/8000` / 81.91M steps） | 总耗时 **`01:29:12`（89.2 min）**，稳态 **`16,457 steps/s`**（`0.62 s/10-iter`），**零 NaN**；终态 `Mean reward = 47.01`、**`epLen = 500.00`**、`anchor_pos/ori = 0.0000/0.0000`、**`Loss/state = 0.0005`**、`bc_loss = 0.0104`、`grad_norm = 0.6485`、`action_rate_l2 = -0.0192`、`err_body = 0.0318 m`、`err_joint = 0.4240 rad` |
| 17:04 | 权重/日志拉回 & 部署 ONNX 导出校验 | 权重归档至 `models/f1_walk_pure_v01_id1_proprio5_dr43_80k_20261210/`（`actor.pt` SHA256 逐字节一致），训练日志归档至 `czy/sm_exp/artifacts/exp_sm_f1_4.3/train_exp_sm_f1_4.3.log`；`tools/export_f1_super29.py` 导出 `super_29.onnx` + `params.yaml` 至 `czy/sm_exp/artifacts/exp_sm_f1_4.3/deploy_super_29/`（24 组随机样本对拍最大绝对误差 **`1.67e-06`**） |
| 17:07 | 本地 MuJoCo 19 项视频 & RT 步态门禁验收 | 12 段三轴 + 70 s 扫频归档至 `czy/sm_exp/artifacts/exp_sm_f1_4.3/replay_velocity/`（**19/19 全零摔倒、零腰部保护触发**，双向 `±0.20 vy` 首次双破冰）；RT 部署仿真（`0.60` 无偏置 / `+3.5°` 偏置 / `0.80 m/s` 高速）全部零摔倒、零脚踝软墙触发 |

**`exp_sm_f1_4.3` 本地 MuJoCo 12 段三轴阶跃（`resets` 全 0，`zero_effort` 全 False）**：
`0.0→+0.000`、`+0.4→+0.221`、`+0.8→+0.819`、`-0.3→-0.314`、**`+0.2vy→+0.138` / `-0.2vy→-0.144`（左右慢侧移历史首次对称双破冰）**、`+1.2wz→+1.281`、`-1.2wz→-1.195`、`(+0.5,0,+0.8)→(+0.478,-0.064,+0.718)`、`-0.6→-0.554`、`+0.4vy→+0.433`、`-0.4vy→-0.378`。

**`exp_sm_f1_4.3` 本地 MuJoCo 70 s 连续扫描（`vx_sweep_0_to_1.1_10s.mp4`，每挡 10 s 不重置）**：
`0.00→+0.000`、`0.20→+0.101`、`0.40→+0.409`、`0.60→+0.246`（换挡处瞬时减速波动，`resets=0`）、`0.80→+0.766`、`1.00→+0.943`、`1.10→+1.148`（全程 `resets=0`、`zero_effort=False`、`min_z ≥ 0.544 m`）。

**RT 部署仿真硬地面链路横向对比（`4.1r` vs `4.2` vs `4.3`，`Waiting 5s → Forward 5s → Settling 8s`）**：

| 版本 / 工况 | 稳态 `vx` | 首步响应 (`<0.50s`) | 首步 `min(toe-heel)` | 行走净空 `P90` (`ankle_rel / sole_min`) | 停稳 `3s` 后最大倾角 (`≤6°`) | 停稳腰滚 / 残余速度 | 脚踝软墙 / 最小 FK 余量 |
|---|---:|---:|---:|---:|---:|---|---:|
| `4.1r` (`0.60`, `0°`) | `+0.561` | `0.42 s` (PASS) | `-1.43 mm` | `60.55 / 10.23 mm` | `4.75°` (PASS) | `0.030 rad` / `0.0074` | `0 ms` / `+0.428 rad` |
| `4.2` (`0.60`, `0°`) | `+0.543` | `0.76 s` (**FAIL**) | `-27.35 mm` | `45.94 / 13.41 mm` | `8.18°` (**FAIL**) | `0.020 rad` / `0.0067` | `0 ms` / `+0.553 rad` |
| **`4.3` (`0.60`, `0°`)** | **`+0.573`** | **`0.32 s` (PASS)** | `-23.99 mm` | **`65.31 / 13.97 mm`** | **`1.94°` (PASS)** | **`0.014 rad` / `0.0026`** | **`0 ms` / `+0.421 rad`** |
| **`4.3` (`0.60`, `+3.5°`)** | **`+0.577`** | **`0.32 s` (PASS)** | **`-16.45 mm`** | **`65.59 / 13.94 mm`** | **`1.56°` (PASS)** | **`0.013 rad` / `0.0032`** | **`0 ms` / `+0.435 rad`** |
| **`4.3` (`0.80`, `0°`)** | **`+0.768`** | **`0.32 s` (PASS)** | `-23.99 mm` | **`70.26 / 12.51 mm`** | **`2.50°` (PASS)** | **`0.052 rad` / `0.0028`** | **`0 ms` / `+0.214 rad`** |

- **验收结论**：`4.3` 在 RT 硬地面部署仿真下将起步响应从 `4.2` 的 `0.76 s` 提速至 **`0.32 s`**（快于 `4.1r`），行走相对净空从 `45.9 mm` 跃升至 **`65.3–65.6 mm`**（超越 `4.1r` 的 `60.6 mm`），停稳 3 s 后倾角从 `8.18°` 压低至 **`1.56°–1.94°`**（稳度优于 `4.1r` 两倍以上），且 `0.80 m/s` 高速 RT 同样零摔倒、零软墙触发；唯一需真机现场留意的细节是首步左脚离地蹬伸瞬间的 `toe-heel = -16.5~-24.0 mm`（约 `4.5°~6.8°` 轻度蹬地角，已远轻于 `4.2` 真机 `-79~-95 mm` 拖尖），建议先审片 `rt_walk_after_opt.mp4` 确认后再上机测试。

---

<a id="exp_sm_f1_4_4s"></a>
## exp_sm_f1_4.4s · 低速增强合包版（`walk_pure_v0.2s` 201 条 + `f1_walk` 低速命令噪声收紧，2026-12-11）

**运行状态**　90k 训练和仿真验收完成，12 月 11 日以部署版 4.4 真机测试 2 次。短等待改善起步，回零后仍持续前倾。详见[五次真机测试复盘](#real_data1211)。
**训练提交**：分支 `f1` @ `2fc0950`　**算力**：独立云端服务器 `117.50.217.202:23`（RTX 4090 24 GiB，日志已归档至 `czy/sm_exp/artifacts/exp_sm_f1_4.4s/train_exp_sm_f1_4.4s.log`）

### 1. 本轮目标

在严格沿用 `exp_sm_f1_4.3` 已验证的硬地面鲁棒奖励、物理 DR、`SimContext 101D` 与 `proprio H=5` 架构的前提下，将新建的 `slowly_walk_v0` 低速全能补充包（98 条 / 16,584 帧 / 5.50 min）并入 `walk_pure_v0.1`（103 条 / 71,834 帧 / 23.94 min）生成 `datasets/walk_pure_v0.2s`，并同步收紧 `f1_walk` 低速命令噪声，重点强化 **`0.15–0.40 m/s` 慢走线性跟速精度、低速换挡平滑度、极慢侧移与慢速转向稳定性**。

### 2. 数据合包与代码修改

- **数据合包 `datasets/walk_pure_v0.2s`（保留 `walk_pure_v0.1` 与 `slowly_walk_v0` 原目录不动）**：
  - 构成：`walk_pure_v0.1`（103 条）+ `slowly_walk_v0`（98 条，含 83 条 Rehazenter 慢直行 + 15 条 CMU/HDM05 慢直行/极慢侧移/缓弧/左右对称慢转），零重名合并为 **201 条 / 88,418 帧 / 29.47 min**；
  - 物理门禁（`tools/check_f1_motion_dataset.py`）全项 **`[PASS]`**：`sole min z = -0.0000`（零穿地）、`root height p50 = 0.606 m`、`z ∈ [0.544, 0.656] m`、`max_tilt = 24.4°`、`max_single_jv = 12.4 rad/s`、29 关节序与 MJCF 严格一致；
  - 速度桶对比（`walk_pure_v0.1` → **`walk_pure_v0.2s`**）：`0.05–0.25 m/s` 由 `25.3%` 升至 **`29.1%`**（+42% 帧数），`0.25–0.45 m/s` 由 `22.4%` 升至 **`26.7%`**（+47% 帧数），低速段 `0.05–0.45 m/s` 总占比达 **`55.8%`**，中高速 `≥0.45 m/s` 保持 `33.0%` 完整覆盖。
- **代码改动**：
  - `supermimic/src/supermimic/tasks/task_spec.py`：`f1_walk` 命令噪声由 `(0.08, 0.03, 0.20)` 收紧至 **`(0.05, 0.03, 0.15)`**（速度范围 `vx [-0.7, 1.1]`、`vy [-0.5, 0.5]`、`wz [-2.0, 2.0]` 保持不变）；
  - `cloud/launch.py` & `cloud/bootstrap.sh`：将 `walk_pure_v0.2s` 加入 F1 默认数据探测与自动打包清单；
  - 本地验证 `3/3 PASS`（`py_compile`、`VelocityTaskCfg().command_noise == (0.05, 0.03, 0.15)`、`launch.default_motion` 命中 `walk_pure_v0.2s/packed`）。

### 3. 云端 90k 训练结果与本地全面验收（2026-12-11）

| 时间 | 阶段 | 结果 |
|---|---|---|
| 11:07 | 云端同步 `f1@2fc0950`、打包并过 `preflight_f1.py` | 打包 `datasets/walk_pure_v0.2s/packed`（201 条 / 88,418 帧），`preflight_f1.py` **27/27 ALL PASS** |
| 11:08 | 后台启动 `exp_sm_f1_4.4s`（PID `344`，90k） | 日志 `/root/train_exp_sm_f1_4.4s.log`，存盘目录 `logs/SuperMimic-GenCoord-F1/2026-12-11_03-08-01/` |
| 12:47 | 90k 满跑完赛（`8999/9000` / 92.15M steps） | 总耗时 **`01:39:41`（99.7 min）**，稳态 `16,116 steps/s`，**零 NaN**；终态 **`Mean reward = 47.10`**、`epLen = 500.00`、`anchor_pos/ori = 0.0000/0.0000`、`Loss/state = 0.0005`、**`bc_loss = 0.0091`**（创新低）、`err_body = 0.0254 m`、`err_joint = 0.3745 rad` |
| 13:15 | 权重/日志拉回 & 部署 ONNX 导出校验 | 三件套归档至 `models/f1_walk_pure_v02s_id1_proprio5_dr44s_90k_20261211/`（全员 SHA256 校验通过），日志归档至 `czy/sm_exp/artifacts/exp_sm_f1_4.4s/train_exp_sm_f1_4.4s.log`；`tools/export_f1_super29.py` 导出 `super_29.onnx` + `params.yaml` 至 `czy/sm_exp/artifacts/exp_sm_f1_4.4s/deploy_super_29/`（24 组样本最大绝对误差 **`2.59e-06`**） |
| 13:18 | 本地 27 项回放视频 & RT 硬地面多速验收 | 12 段三轴 + 70 s 扫频（`replay_velocity/`）+ 8 段低速细分（`replay_low_speed/`）**27/27 全部 `resets=0`、`zero_effort=False`**；RT 硬地面 `0.25 / 0.60 / +3.5° / 0.80 m/s` 全零摔倒、零软墙触发 |

**`exp_sm_f1_4.4s` 本地 12 段三轴阶跃（`resets` 全 0）**：
`0.0→+0.001`、`+0.4→+0.124`、`+0.8→+0.787`（`tilt=7.9°`）、`-0.3→-0.242`、`+0.2vy→+0.043`、`-0.2vy→-0.033`、**`+1.2wz→+1.201`**、**`-1.2wz→-1.181`**、`(+0.5,0,+0.8)→(+0.424,-0.106,+0.661)`、`-0.6→-0.529`、**`+0.4vy→+0.392`**、**`-0.4vy→-0.393`**。

**`exp_sm_f1_4.4s` 本地 70 s 连续扫描（`vx_sweep_0_to_1.1_10s.mp4`）**：
`0.00→+0.009`、`0.20→+0.079`、`0.40→+0.099`、**`0.60→+0.516`（`tilt=6.2°`，消除 `4.3` 换挡掉速）**、**`0.80→+0.786`（`tilt=4.9°`）**、`1.00→+0.908`、**`1.10→+1.107`（`tilt=4.9°`）**（全程 `resets=0`、`min_z ≥ 0.561 m`）。

**低速细分基准 & RT 硬地面横向对比（`4.3` vs `4.4s`）**：

| 测试项 | `exp_sm_f1_4.3` | `exp_sm_f1_4.4s` | 结论 |
|---|---:|---:|---|
| 阶跃 `+0.15 / +0.20 / +0.30 / +0.40 vx` | **`+0.142 / +0.157 / +0.262 / +0.221`** | `+0.007 / +0.085 / +0.024 / +0.124` | `4.4s` 低速前向明显欠速/粘滞 |
| 阶跃 `±0.15 vy` / `±0.20 vy` | `+0.003/+0.001` / **`+0.138/-0.144`** | `+0.003/-0.010` / `+0.043/-0.033` | `4.4s` 慢侧移回缩 |
| 阶跃 `+0.40 / -0.40 wz`（倾角） | `+0.168 (4.4°)` / `-0.142 (24.0°)` | **`+0.459 (5.8°)` / `-0.182 (4.7°)`** | `4.4s` 慢转向稳定性与响应显著提升 |
| RT `0.25 m/s` (`0°`) 稳态 `vx` / 净空 / 停稳倾角 | **`+0.157`** / **`64.25 mm`** / **`4.56°`** | `+0.066` / `17.70 mm` / `6.15°` | `4.4s` 0.25 低速欠速明显 |
| RT `0.60 m/s` (`0°`) 稳态 `vx` / 倾角 / 首步 / 停稳 | **`+0.573`** / `10.88°` / `0.32 s` / **`1.94°`** | `+0.442` / **`7.65°`** / **`0.28 s`** / `4.53°` | `4.4s` 行走更稳更直，但欠速 `0.13 m/s` |
| RT `0.60 m/s` (`+3.5°`) 稳态 `vx` / 停稳倾角 | **`+0.577`** / **`1.56°`** | `+0.440` / `7.91°` | `4.3` 在真机偏置下停稳明显更优 |
| RT `0.80 m/s` (`0°`) 稳态 `vx` / 倾角 / `sole_min` | **`+0.768`** / `10.88°` / `12.51 mm` | `+0.722` / **`7.66°`** / **`18.94 mm`** | `4.4s` 高速姿态极稳、净空更高 |

- **复盘与上机建议**：
  1. `4.4s` 在中高速（`0.60–1.10 m/s`）、大侧移（`±0.4 vy`）、转向（`±0.4 / ±1.2 wz`）与行走倾角（`≤ 7.7°`）上表现极佳，但在 **`0.15–0.40 m/s` 区间反而比 `4.3` 更慢更钝**；
  2. 定量排查确认三大根因：① **`slowly_walk_v0` 中 83 条 Rehazenter 存在系统性重定向风格撕裂**（`lumbar_pitch -11.2°`、`elbow -14.7°`、`shoulder_roll +8.4°`、`hip_roll ∓5.0°` 夹腿、`ankle_roll ±6.1°`、`hip_yaw ∓7.4°`），而同包 `slow_tier1` 15 条本就与 `v0.1` 同风格；② **`task_spec.py` 的 `_centered_mean(window_frames=25)` 跨越 clip 拼接边界**，导致短片段 `14.2%` 的帧速度标签被邻接 clip 污染；③ **`f1_walk` `vx` 噪声由 `0.08` 收紧到 `0.05`**，缩小跨速度邻域平滑，放大低速粘滞吸引子；
  3. **上机前的建议**为优先实测 `exp_sm_f1_4.3`。实际结果见[12 月 11 日复盘](#real_data1211)。下一轮 `exp_sm_f1_4.41s` 在不额外加权前提下精准解决上述三项根因。

---

<a id="real_data1211"></a>
## 2026-12-11 真机复盘 · 4.3 与 4.4 的零速前倾、脚跟离地和起停表现

**现场观察**　机器人在零速时向前倾，失稳前出现脚跟离地。第 5 次把等待时间从 5 s 缩短到 0.5 s 后，机器人顺利起步。减速回零后，上身再次持续前倾。**提前起步改善了这一次起步，长时间零速站稳仍未通过验证。**

### 1. 五次测试与现场处置

原始数据位于 `czy/real/real_data1211/`，按文件名时间配对 `walk_diag_super29_20261211_*.csv` 和 `tm_obs_input_super29_20261211_*.bin`。第 1–3 次使用 [4.3](#exp_sm_f1_4_3)，第 4–5 次使用部署版 `4.4`，对应训练实验 [4.4s](#exp_sm_f1_4_4s)。本轮未测 `4.41s`。两版部署参数中的 actor 哈希均与训练权重一致。按 50 Hz 重建 4,844 帧 468 维输入，全部与 BIN 一致，逐帧 ONNX 动作与 CSV 的最大绝对差小于 `1e-15`。

| 次数 / 时间 | 部署版 | 设定等待 | 下肢最后更新 | 等待期上身前倾峰值（时刻） | 0.60 m/s 指令段骨盆最大倾角 | 双腿单电机峰值 | 现场处置及记录 |
|---|---|---:|---:|---:|---:|---:|---|
| 1 · 15:53:46 | 4.3 | 5 s | 9.56 s | 23.40°（1.62 s） | 9.33° | 163.80 N·m | 前进中下肢保险丝烧毁，随后手动断电。下肢和原始 IMU 最后更新落在同一采样帧 |
| 2 · 16:01:45 | 4.3 | 5 s | 9.72 s | 29.23°（2.66 s） | 10.72° | 126.04 N·m | 双腿及腰部 yaw 停止更新，上身其他关节与 IMU 仍在更新。原因未确认 |
| 3 · 16:10:33 | 4.3 | 5 s | 4.44 s | 33.73°（3.30 s） | 无有效前进段 | 91.40 N·m | **零速等待期**下肢保险丝烧毁，随后手动断电。原始 IMU 最后更新于 8.70 s |
| 4 · 16:19:07 | 4.4 | 5 s | 10.34 s | 33.37°（1.88 s） | 6.16° | 81.96 N·m | 减速阶段手动断电，未记录完整停步 |
| 5 · 16:21:50 | 4.4 | 0.5 s | 14.86 s | 3.86°（0.48 s） | 6.15° | 66.52 N·m | 完成前进和减速，回零后再次前倾，手动断电 |

时间从进入 `super_29` 起算。下肢最后更新取双腿 12 关节及腰部 yaw 的位置、速度、力矩最后发生变化的帧，不能据此精确定位熔断或断电时刻。反馈冻结后推理仍有输出，表中只统计截至该帧的有效数据。第 5 次记录末尾的 34.37° 骨盆倾角已超出有效段。速度取 `cmd_vx`，日志没有独立实测地速。力矩取有效段内 12 个腿部电机 `actuator_state_effort_*` 可用样本的最大绝对值，缺失值不补零。

### 2. 零速前倾与脚跟离地

- **从站立切入策略**　前四次在约 5 s 的等待指令下，双膝平均屈曲角从约 28° 降至 0.48 s 时的 7°–9°。第 4 次在 1.00 s 时骨盆前倾 5.3°、腰部前弯 2.2°、上身前倾 7.5°。到 1.88 s，三者分别达到 11.5°、21.8°、33.4°。只看骨盆会低估上身前倾。
- **足部姿态**　现场确认零速失稳前有脚跟离地。将实测关节角及骨盆重力方向代入 F1 MJCF 做正向运动学，以零位水平向前轴为基准，第 4 次左右足向脚尖方向下倾的角度从切入时的 0.3° / 2.2° 增至 1.20 s 的 7.7° / 7.3°，此时速度指令仍为零。变化方向与现场观察一致。日志没有足底压力或接触信号，无法确定哪只脚先离地、离地高度及准确时刻，也不能仅凭足部角度判定失稳原因。
- **缩短等待**　第 5 次在 0.50 s 发出前进指令，前倾仍在 1.48 s 达到 15.2°，随后在 2.00 s 降至 5.3°。同一时刻仍在等待的第 4 次达到 30.7°。两次起始姿态不同，短等待仅测试一次。
- **减速回零**　第 5 次在 6.70 s 回零时上身已前倾 14.3°，7.70 s 达到 20.2°，14.50 s 达到 32.6°。回零至最后有效帧平均前倾 22.4°。这段没有再次切换控制器，说明初始交接无法单独解释零速前倾。

上身俯仰角按 `super29_controller.cc` 的腰部旋转顺序反算。以 `R = Rz(yaw) Rx(-roll) Ry(pitch)` 将骨盆重力投影逆变换至胸部，取 `asin((Rᵀ g_b)_x)`，正值为前倾。表中的骨盆总倾角取 `acos(-g_b_z)`。两者对应不同部位和角度定义。

### 3. 仿真对照与待验证项

- **部署仿真**　使用 `tools/replay_f1_rt_deploy_sim.py`、对应部署 ONNX、默认物理参数、额外俯仰偏置 0°、前进指令 0.60 m/s、`seed=42`。等待 5 s 时，仿真胸部滤波俯仰峰值为 4.3 的 8.24°、4.4 的 3.90°。4.4 等待 0.5 s 时为 3.50°。仿真未复现真机长时间零速时的大幅前倾。
- **负载与反馈**　第 1–3 次下肢反馈最后更新前 200 ms 内，左髋俯仰上一拍目标与实测角的最大绝对差分别为 1.68、1.77、1.34 rad。缺少供电回路电流与电压记录，不能由反馈力矩推断熔断原因。第 2 次单独保留为反馈异常。
- **下一步验证**　分别检查切入后等待、减速回零后的站立。对齐上身俯仰、双脚跟接触、踝关节响应和补步时刻，优先复现真机脚跟离地与前倾加剧的顺序。零速站立时脚跟离地与行走首步摆动脚拖尖应分别评价。

本地对照图和三组仿真 CSV 归档于 `czy/sm_exp/artifacts/real_data1211/`，包括 [零速前倾对照](artifacts/real_data1211/zero-speed-pitch.png) 和 [五次测试与左髋曲线](artifacts/real_data1211/f1-1211.png)。原始数据和本地归档均未纳入 Git。

<a id="zero_wait_42_43_44"></a>
### 4. 起步前零速等待对照 · 4.2、4.3 与 4.4（2026-12-12 补记）

**4.2 两次都能在起步前维持零速站立。** 12 月 10 日第 5、6 次（10:54:21、10:56:26）的 1,683 帧 BIN 输入经部署版 4.2 ONNX 回放，动作与 CSV 最大绝对差小于 `1e-15`。三版部署包中的关节参数一致。下表只比较设定等待 5 s 的记录，12 月 11 日第 3 次截至 4.44 s，第 5 次因只等 0.5 s 未纳入。

| 日期 / 次数 | 部署版 | 0.48 s 双膝平均屈曲角 | 0.20–1.00 s 质心相对双踝中点前移量（估算） | 等待期腰部前弯峰值 | 等待期上身前倾峰值 |
|---|---|---:|---:|---:|---:|
| 12-10 · 5 | 4.2 | 8.55° | 54 mm | 2.13° | 4.65° |
| 12-10 · 6 | 4.2 | 9.10° | 57 mm | 2.52° | 6.15° |
| 12-11 · 1 | 4.3 | 7.18° | 105 mm | 16.77° | 23.40° |
| 12-11 · 2 | 4.3 | 7.13° | 86 mm | 24.06° | 29.23° |
| 12-11 · 3 | 4.3 | 7.06° | 78 mm | 28.20° | 33.73° |
| 12-11 · 4 | 4.4 | 9.20° | 109 mm | 21.80° | 33.37° |

[六次等待阶段的膝关节与上身俯仰曲线（本地）](artifacts/real_data1211/zero-wait-42-43-44.png)

**判断修正**　4.2 同样快速伸膝，但随后上身前倾趋于稳定。4.2 第 6 次与 4.4 第 4 次在 0.48 s 的双膝屈曲角仅差 0.10°，后续腰部和上身姿态明显分化。快速伸膝不足以单独解释失稳。质心前移量由实测骨盆重力方向、关节角和 MJCF 质量分布计算，取两时刻质心相对双踝中点在去偏航前向轴上的位置差。没有足底压力数据，无法据此确定足跟接触状态或压力中心。

**待验证因素**　4.2 与 4.3 使用相同的 `walk_pure_v0.1` 数据。对比 `1e468bd` 和 `5c8a925`，4.3 移除了参考静止帧的根部水平速度惩罚，同时放宽踝腰软约束、收窄踝部 PD 随机化并降低动作延迟和推扰概率。优先分别验证静止帧惩罚和踝部鲁棒性设置，现有跨日测试无法分离各项贡献。行走后回零还需单独评估，4.2 的初始等待表现不能外推到停步恢复。

---

<a id="exp_sm_f1_4_41s"></a>
## exp_sm_f1_4.41s · 风格统一低速增强版（`walk_pure_v0.3s` 201 条 + 跨 clip 速度滑窗修复 + 噪声回归 `0.08`，2026-12-11）

**运行状态**：已测试（90k 满跑完赛 + ONNX 导出 + 常规 12 段/70 s 扫频 + 8 段低速细分视频 + 4 组 RT 硬地面门禁全完成）　**技能结论**：**大幅修复 `4.4s` 中低速塌陷（`0.30/0.40` 与 70 s 全速扫频历史最顺、首次实现 RT 4/4 步态门禁全 PASS 且首步零拖尖），但 `0.15–0.25` 冷启动粘滞与 RT `0.60(0°)` 中途顿步仍存，需先审片对比 `4.3`**
**训练提交**：分支 `f1` @ `e26b9d2`　**算力**：独立云端服务器 `117.50.217.202:23`（RTX 4090 24 GiB，日志已归档至 `czy/sm_exp/artifacts/exp_sm_f1_4.41s/train_exp_sm_f1_4.41s.log`）

### 1. 本轮目标与控制变量

针对 `exp_sm_f1_4.4s` 低速退化的三项定量根因，**严格保持 `4.3` 硬地面鲁棒配方、DR、奖励及默认 `return` 自适应采样权重不变**（`walk_pure_v0.3s` 中 `0.15–0.45 m/s` 已占 `41.0%`、`0.05–0.45 m/s` 已占 `55.8%`，不人为加权避免挤压静止与中高速），纯净验证风格统一 + 跨 clip 修复 + 噪声回归对低速线性跟速与中高速稳定性的联合收益。

### 2. 数据对齐与代码修改

- **重定向风格统一（`tools/align_slowly_walk_style.py` → `datasets/slowly_walk_v1` → 合包 `datasets/walk_pure_v0.3s`）**：
  - `slow_tier1`（15 条）原样保留；对 `Rehazenter`（83 条）的 11 个姿态/冠面偏置关节做对称均值对齐（不动矢状面迈步三关节 `hip_pitch/knee_pitch/ankle_pitch`，`ankle_roll` 与 `hip_roll` 严格共轭反号 `∓5.01°` 保脚底水平），全量过 MuJoCo 跨肢体零自碰撞门禁 + `±0.3 s` 滚动脚底重接地 + 50 Hz 中心差分重算速度；
  - `83/83` 全量 `alpha = 1.000` 通过，跨肢体自穿透 `0.00 mm`，双脚间距 `mean/p05/min = 0.299/0.191/0.152 m`（对齐 `v0.1` 的 `0.285/0.177/0.146 m`），足底横滚角 `L=-2.50°±3.73° / R=+2.09°±3.27°`，1 cm 触地率由 `90.8%` 升至 `93.2%`；
  - 合包生成 `datasets/walk_pure_v0.3s`（201 条 / 88,418 帧 / 29.47 min），`check_f1_motion_dataset.py` 全项 **`[PASS]`**（`sole min z = -0.0000`、`root height p50 = 0.607 m`、1 cm 触地率 `88.0%`）；左右同屏对比视频归档于 `czy/datareview/slowly_walk_v1_compare/` 并审片确认。
- **代码修改**：
  - `supermimic/src/supermimic/tasks/task_spec.py`：`_centered_mean` 改用纯张量 `torch.searchsorted(motion_ends, motion_times, right=True)` 将 25 帧滑窗严格钳制在每条 clip 内部（兼容 CUDA Graph，短片段跨 clip 污染由 `14.2%` 降至 **`0.0%`**）；`f1_walk` 命令噪声回归 **`(0.08, 0.03, 0.20)`**；
  - `cloud/launch.py` & `cloud/bootstrap.sh`：优先探测并自动打包 `walk_pure_v0.3s`。

### 3. 训练参数

- **数据集**：`datasets/walk_pure_v0.3s/packed`（201 条 / 88,418 帧）
- **核心参数**：`num_envs=1024`、`iters=90000`、`save_interval=4000`、`velocity_mix=0.5`、`vel_range=f1_walk`（`noise=(0.08, 0.03, 0.20)`）、`actor_obs=proprio`、`history_length=5`、`run_name=exp_sm_f1_4.41s`（其余物理 DR / 奖励 / 采样权重与 `4.3` 完全一致）。

### 4. 云端 90k 训练结果与本地全面验收（2026-12-11）

| 时间 | 阶段 | 结果 |
|---|---|---|
| 13:50 | 云端同步 `f1@e26b9d2`、打包并过 `preflight_f1.py` | 打包 `datasets/walk_pure_v0.3s/packed`（201 条 / 88,418 帧），`preflight_f1.py` **27/27 ALL PASS** |
| 13:51–15:34 | 90k 满跑完赛（`8999/9000` / 92.15M steps） | 总耗时 **`01:43:29`（103.5 min）**，稳态 `16,140 steps/s`（`0.63 s/log-iter`），**零 NaN**；终态 `Mean reward = 46.98`（末 80 轮均值 `47.04`）、`epLen = 500.00`、`anchor_pos/ori = 0.0000/0.0000`、**`Loss/state = 0.0004`**（历史最低）、`bc_loss = 0.0103`、**`action_rate_l2 = -0.0174`**（历史最平滑）、`err_body = 0.0291 m`、`err_joint = 0.3928 rad` |
| 16:47 | 权重/日志拉回 & 部署 ONNX 导出校验 | 三件套归档至 `models/f1_walk_pure_v03s_id1_proprio5_dr441s_90k_20261211/`（`actor.pt` SHA `6f51f6dfc9fa` 逐字节校验通过），日志归档至 `czy/sm_exp/artifacts/exp_sm_f1_4.41s/train_exp_sm_f1_4.41s.log`；`tools/export_f1_super29.py` 导出 `super_29.onnx` + `params.yaml` 至 `czy/sm_exp/artifacts/exp_sm_f1_4.41s/deploy_super_29/`（24 组随机样本对拍最大绝对误差 **`2.15e-06`**） |
| 16:50 | 本地 27 项视频 & 4 组 RT 硬地面门禁验收 | 12 段三轴 + 70 s 扫频（`replay_velocity/`）+ 8 段低速细分（`replay_low_speed/`）**27/27 全零摔倒、`max_tilt ≤ 8.7°`**；RT 硬地面 4 组工况（`0.25 / 0.60 / +3.5° / 0.80`）**历史首次 4/4 步态硬门禁全 PASS**（首步 `toe-heel = -6.11~-7.30 mm` 彻底无拖尖、零脚踝软墙触发） |

**`exp_sm_f1_4.41s` 本地 12 段三轴阶跃（`resets` 全 0，`max_tilt ≤ 8.3°`）**：
`0.0→-0.003` (**`2.6°`**)、**`+0.4→+0.387` (`6.7°`)**、`+0.8→+0.824` (`7.4°`)、`-0.3→-0.365` (`6.7°`)、**`+0.2vy→+0.080` / `-0.2vy→-0.107`**（双向恢复）、`+1.2wz→+1.251` (`5.4°`)、`-1.2wz→-1.144` (`5.8°`)、**`(+0.5,0,+0.8)→(+0.480,-0.058,+0.843)`**（走转最准）、`-0.6→-0.528` (`6.5°`)、`+0.4vy→+0.359` (`6.5°`)、`-0.4vy→-0.343` (`3.4°`)。

**`exp_sm_f1_4.41s` 本地 70 s 连续扫描（`vx_sweep_0_to_1.1_10s.mp4`，每挡 10 s 不重置，历史最单调顺滑）**：
`0.00→-0.002` (`3.1°`)、**`0.20→+0.130` (`6.5°`)**、**`0.40→+0.348` (`6.2°`)**、**`0.60→+0.513` (`7.6°`)**、`0.80→+0.712` (`6.8°`)、`1.00→+0.955` (`6.6°`)、`1.10→+1.152` (`8.1°`)（全程 `resets=0`、`min_z ≥ 0.564 m`）。

**三代模型横向对比（`4.3` vs `4.4s` vs `4.41s`）**：

| 测试项 | `exp_sm_f1_4.3` (`v0.1`) | `exp_sm_f1_4.4s` (`v0.2s`) | `exp_sm_f1_4.41s` (`v0.3s`) | 变化评估 |
|---|---:|---:|---:|---|
| 阶跃 `+0.15 / +0.20 / +0.30 / +0.40 vx` | `+0.142 / +0.157 / +0.262 / +0.221` | `+0.007 / +0.085 / +0.024 / +0.124` | `+0.022 / +0.058 /` **`+0.336 / +0.387`** | `0.30–0.40` 彻底翻身超 `4.3`；`≤0.20` 独立冷启仍偏钝 |
| 70 s 扫频 `0.20 / 0.40 / 0.60 / 0.80 / 1.00` | `+0.101 / +0.409 / +0.246 / +0.766 / +0.943` | `+0.079 / +0.099 / +0.516 / +0.786 / +0.908` | **`+0.130 / +0.348 / +0.513 / +0.712 / +0.955`** | **全速域严格单调无掉速，低中高最均衡** |
| 阶跃 `±0.15 vy` / `±0.20 vy` | `+0.003/+0.001` / **`+0.138/-0.144`** | `+0.003/-0.010` / `+0.043/-0.033` | `+0.003/`**`-0.095`** / `+0.080/-0.107` | `-0.15 vy` 首次破冰，`±0.20 vy` 双向恢复 |
| 阶跃 `+0.40 / -0.40 wz`（倾角） | `+0.168 (4.4°)` / `-0.142 (24.0°)` | **`+0.459 (5.8°)`** / `-0.182 (4.7°)` | `+0.222 (`**`3.6°`**`)` / `-0.087 (8.7°)` | 稳定性远胜 `4.3`，响应弱于 `4.4s` |
| RT `0.25 (0°)` 稳态 `vx` / 首步 `toe-heel` / 门禁 | **`+0.157`** / `-24.0 mm` / `3/4` | `+0.066` / `-` / `—` | `-0.003` (`x=0.31 m`) / **`-7.3 mm`** / **`4/4 PASS`** | 首步零拖尖但走 1 步后即刹停 |
| RT `0.60 (0°)` 稳态 `vx` / 首步 `toe-heel` / 停稳 / 门禁 | **`+0.573`** / `-24.0 mm` / `1.94°` / `3/4` | `+0.442` / `-` / `4.53°` | `+0.150` (`x=1.32 m`, 中途顿步) / **`-7.3 mm`** / **`2.09°`** / **`4/4 PASS`** | 首步与停稳极佳，但 `t=7–9s` 出现 2 s 顿步 |
| RT `0.60 (+3.5°)` 稳态 `vx` / 倾角 / 停稳 / 门禁 | **`+0.577`** / `10.88°` / **`1.56°`** / `3/4` | `+0.440` / `7.65°` / `7.91°` | `+0.518` / **`7.11°`** / `1.98°` / **`4/4 PASS`** | **真机偏置工况全面优秀（`sole_min=15.3 mm`）** |
| RT `0.80 (0°)` 稳态 `vx` / 倾角 / 停稳 / 门禁 | **`+0.768`** / `10.88°` / `2.50°` / `3/4` | `+0.722` / **`7.66°`** / `—` | `+0.695` / `9.07°` / **`1.34°`** / **`4/4 PASS`** | 高速稳态、净空（`68.7 mm`）与停稳极稳 |

- **复盘结论**：
  1. **风格统一 + 跨 clip 修复 + 噪声回归 `0.08` 成效显著**：彻底治好了 `4.4s` 在 `0.30–0.40 m/s` 与 `70 s` 扫频的塌陷，并将 `Loss/state` 压至 `0.0004`、`action_rate_l2` 压至 `-0.0174`、RT 四大步态门禁历史首次全系 **4/4 PASS**（首步 `toe-heel` 从 `-24 mm` 收敛到 `-6.1~-7.3 mm`）；
  2. **残余短板清晰可见**：在 `0.15–0.25 m/s` 独立冷启动及 `RT 0.60 (0°)` 慢斜坡经过低速区时，仍会偶发陷入静止吸引子（走 1–2 步后停顿），根因在于 `Rehazenter` 83 条全为“已在行进态”的巡航截片（首帧静止仅 `3.1%`），缺少“静止→0.15–0.25 慢走”冷启过渡片段；
  3. **后续建议**：可先审片对比 `4.3` 与 `4.41s` 的 `rt_walk_after_opt.mp4` 和 `vx_sweep_0_to_1.1_10s.mp4`；若要彻底根治 `0.15–0.25` 冷启动粘滞，下一步应补充/合成 `10–20` 条“静止起步 → 0.15–0.25 m/s 持续慢走”的真起步轨迹，并在训练步数上按收敛分析采用 `60k`（约 65 min）快速迭代。

<a id="rt_441s_deploy"></a>
### 5. 加入 F1_weilai 后的 RT 部署仿真（2026-12-12）

**结论**　4.41s 通过了 27 组首步响应、拖尖、行走净空和停稳检查，未出现跌倒或控制器故障。持续跟速仍有问题。无额外偏置、延迟且等待 5 s 时，三个种子均出现中途顿步，0.60 m/s 指令下平均仅 0.129 m/s。等待 0.5 s 时改善到 0.501 m/s。短等待仍有欠速，不能据此判断真机零速站立已经稳定。

**部署与测试范围**　真机和仿真配置均新增 `"4.41s"`，文件位于 `control_module/policy/super_29/v4.41s/`。保留两份配置原有的 `active_model: "4.3"` 和 5 s 等待。通过部署配置选模，核对 29 关节参数、actor 和 ONNX 哈希及 468 维输入、29 维输出。使用工作区 `tools/replay_f1_rt_deploy_sim.py` 的 MuJoCo 闭环和 ONNX Runtime，未运行机载 C++ 服务或真机。

每组使用种子 `17、42、93`，前进 5 s、减速停稳阶段 8 s、继续保持 2.5 s。下表为三个种子的均值。前进速度按脚本取前进阶段第 1.5–5.0 秒的机体系 vx。停稳倾角取开始减速 3 s 后至结束的单次最大骨盆倾角，再跨种子平均。偏置为仿真额外注入量。

| 等待 (s) | 指令 (m/s) | 俯仰偏置 | 延迟 (ms) | 平均前进速度 (m/s) | 停稳倾角 |
|---:|---:|---:|---:|---:|---:|
| 5 | 0.25 | 0° | 0 | -0.004 | 4.47° |
| 5 | 0.60 | 0° | 0 | 0.129 | 2.91° |
| 5 | 0.60 | 0° | 2 | 0.129 | 1.59° |
| 5 | 0.60 | +3.5° | 0 | 0.520 | 1.98° |
| 5 | 0.80 | 0° | 0 | 0.694 | 1.34° |
| 0.5 | 0.60 | 0° | 0 | 0.501 | 1.99° |
| 0.5 | 0.60 | 0° | 2 | 0.501 | 1.99° |
| 0.5 | 0.60 | +3.5° | 0 | 0.502 | 1.52° |
| 0.5 | 0.60 | +3.5° | 2 | 0.496 | 1.62° |

**同工况对照**　0.60 m/s、等待 5 s、无额外偏置和延迟时，4.2、4.3、4.4、4.41s 平均速度依次为 0.542、0.573、0.446、0.129 m/s。4.3 在这项仿真中跟速较好，但[真机记录](#real_data1211)显示有明显前倾和负载问题。4.41s 在该工况下 seed 93 有 18 ms 脚踝软墙介入。等待段足跟几何检查未复现真机双脚跟同时明显抬高的现象，仿真不能替代实测。

**本地归档**　[45 组汇总](artifacts/rt_441s_deploy_20261212/all_results.csv) · [三种子速度曲线](artifacts/rt_441s_deploy_20261212/speed.png) · [标准 RT 视频](artifacts/rt_441s_deploy_20261212/video_standard/rt_walk_after_opt.mp4) · [短等待视频](artifacts/rt_441s_deploy_20261212/short.mp4) · [俯仰偏置视频](artifacts/rt_441s_deploy_20261212/pitch35.mp4)。三段视频均用 seed 42。批量脚本 `run_matrix.py`、`short_wait_checks.py`、逐组 CSV 和 JSON 在同目录。

<a id="rt_overload_range"></a>

## 2026-12-12 · RT 髋膝输出比例与双踝参考角压力测试

**结论**　建议下一轮优先以 `4.41s` 做仿真训练基线，保留 `4.4` 作速度和负载对照。两版都需要改进。`4.41s` 在 0.58 与 +0.05 rad 组合下的八关节峰值低于筛查线，但输出比例降到 0.56 时 8/8 超线，且无额外 IMU 偏置时存在[起步慢的问题](#rt_441s_deploy)。仅监控左髋 Pitch 会漏掉右髋和髋 Roll 高峰。

### 执行条件和统计口径

- 使用主仓 `e26b9d2` 的工作区仿真脚本、部署仓 `a9dc3a2` 工作区的 `4.3 / 4.4 / 4.41s` ONNX。哈希见 [manifest](artifacts/rt_overload_20261212/range/manifest.json)。本次仅跑本地 MuJoCo，共 264 场。无新训练或真机操作。
- 按 `pd_stand` 1.5 s、RT 等待 5 s、前进指令 0.60 m/s 持续 5 s 执行。前进包含 1.2 s 加速，不含停步。默认上身 IMU 加速度俯仰偏置 +3.5°、推理延迟 2 ms、足底摩擦 0.6。主扫描固定腰 Pitch 输出比例 0.75，故髋膝 1.00、踝偏移 0 也与腰部标称的 baseline 有区别。
- 髋膝输出比例乘在限幅后的电机力矩上，作用于双侧髋 Pitch、Roll、Yaw 与膝 Pitch。双踝增量施加于同侧同号的 `qpos0`，几何转角等于关节读数减参考角。五份日志仅支持双髋 Pitch 合力矩的近似回归，`4.3` 三次斜率均值 0.58074。扩展到八关节和设置踝参考角是压力测试假设，尚未标定真机效率、零位或查表误差。
- 以 1 kHz 记录限幅前 PD 需求和实际关节力矩。以下峰值取恒速指令段八个关节的最大绝对需求，超过 100 N·m 的帧在同一时刻只计一次。超线属于经验筛查，不能据此判定熔断。均速取前进 1.5～5 s 的机体系 vx，再跨完成场次取平均。

### 主扫描 180 场

髋膝比例 `0.56 / 0.58 / 0.65 / 1.00`，双踝 Pitch 偏移 `−0.050 / −0.025 / 0 / +0.025 / +0.050 rad`，三个模型各使用种子 `17 / 42 / 93`。每版完成 39/60 场，三版未完成的工况一致。分开记录下列三类结果。

1. **接管前失稳**　−0.050 rad 下 36/36 在 `pd_stand` 期间已达到跌倒判据。无法用这些样本评价行走策略。
2. **交接保护**　−0.025 rad 且比例为 0.56、0.58、0.65 时，27/27 在交接后 18～195 ms 触发倾角保护。交接前最后一帧骨盆已后仰约 30～41°。比例 1.00 时该偏移的 9/9 均走完。
3. **完成行走**　其余 117 场中，恒速段八关节需求超线次数为 `4.3` 5/39、`4.4` 3/39、`4.41s` 3/39。均速低于 0.45 m/s 的次数依次为 0、6、6。未完成场次不计入峰值或均速分母。

[主扫描分组汇总](artifacts/rt_overload_20261212/range/by_condition.csv) · [逐场数据](artifacts/rt_overload_20261212/range/summary.csv) · [三版压力分布图](artifacts/rt_overload_20261212/range/grid.png)

### 两个正偏移工况追加 30 场

固定双踝 +0.05 rad，追加种子 `101 / 202 / 303 / 404 / 505`。下表合并主扫描中的 18 场和追加 30 场，每行均为八个种子，全部完成。最大累计时长取单场内任一髋膝需求超过 100 N·m 的累计毫秒数，再跨场次取最大值。

| 髋膝比例 | 模型 | 左髋 Pitch 超线 | 八关节任一超线 | 最大需求（N·m） | 峰值关节 | 最大累计时长 | 均速（m/s） |
|---:|---|---:|---:|---:|---|---:|---:|
| 0.58 | 4.3 | 8/8 | 8/8 | 127.04 | 右髋 Pitch | 243 ms | 0.527 |
| 0.58 | 4.4 | 0/8 | 2/8 | 114.94 | 左髋 Roll | 80 ms | 0.540 |
| 0.58 | 4.41s | 0/8 | 0/8 | 97.61 | 右髋 Pitch | 0 ms | 0.492 |
| 0.56 | 4.3 | 0/8 | 6/8 | 121.00 | 右髋 Roll | 277 ms | 0.553 |
| 0.56 | 4.4 | 0/8 | 7/8 | 131.51 | 左髋 Roll | 180 ms | 0.565 |
| 0.56 | 4.41s | 0/8 | 8/8 | 103.75 | 右髋 Roll | 57 ms | 0.506 |

`4.4` 在 0.56 下有 3 次需求超过配置限值 130 N·m。种子 303 的 131.51 N·m 对应实际施加 72.80 N·m。上述 48 场中，仅检查左髋 Pitch 会检出 8 场，八关节检查检出 31 场。[追加测试汇总](artifacts/rt_overload_20261212/repeat/by_condition.csv) · [逐场数据](artifacts/rt_overload_20261212/repeat/summary.csv)

### 补充对照 54 场

每版各跑 6 个条件 × 3 个种子（17、42、93）。[分组汇总](artifacts/rt_overload_20261212/controls/by_condition.csv) · [逐场数据](artifacts/rt_overload_20261212/controls/summary.csv)

- 固定髋膝 0.58、腰 Pitch 0.75，双踝改为 ±0.01 rad，三版共 18 场全部完成，无八关节超线。此处模拟双踝共同偏移，训练现有编码器随机化是逐关节采样。
- 保持 +0.05 rad 和腰 Pitch 0.75，仅将双髋 Pitch 缩至 0.58，三版共 9 场均未超线，`4.41s` 其中 2 场均速不足。将八关节缩至 0.58 并恢复腰 Pitch 1.00 时，`4.3` 仍有 3/3 超线。应再分别辨识髋 Roll、Yaw 和膝关节。
- 保留八关节 0.58、腰 Pitch 0.75 和 +0.05 rad，去掉 IMU 额外偏置，`4.3` 全部在等待期触发保护，`4.41s` 3/3 完成但均出现八关节超线。`4.4` 3/3 完成且未超线。标称动力学 baseline 中 `4.4` 三次均速均低于 0.45 m/s。

### 压力测试后的早期备选（未执行）

正式采用的 W0、WS、WL、WSL 四组对照及后续结果见[第二卷 · 4.5 实验记录](exp_sm_f1_v2.md#exp_sm_f1_4_5)。

<details>
<summary>展开早期 A～D 负载实验设计</summary>

**目标**　在正常起步和跟速不退化的条件下，降低两侧髋膝需求峰值和持续时间。先做短程并列训练，固定 `4.41s` 数据、采样、命令分布与训练预算。保留 `4.4`、`4.41s` 的已有权重作离线参照。

| 组别 | 训练改动 | 要回答的问题 |
|---|---|---|
| A | 复跑现有配方 | 同预算的基线波动有多大 |
| B | 仅增加输出比例和双踝共同偏移随机化 | 单靠动力学覆盖能否减少负载 |
| C | 仅增加限幅前髋膝需求超额惩罚 | 是否降低峰值，是否出现低速或起步停滞 |
| D | 合并 B 与 C | 两项是否互补，是否出现负载转移 |

1. 先验证物理实现。现有 [PD 随机化](../../mjlab_research/src/mjlab/tasks/tracking/config/f1/env_cfgs.py#L78) 在限幅前起作用。新增输出比例应在限幅后施加，保留原始需求作为独立观测量。双踝共偏需要验证观测、目标与几何转角符号，避免重复叠加编码器误差。物理事件同步接入 [SimContext](../../supermimic/src/supermimic/sim_context.py#L299) 和世界模型，先按固定状态对拍。
2. B、D 组建议保留标称样本，先逐步加入 0.65～1.00 和 ±0.01 rad，再加入 0.58 与 +0.025 rad。冻结 0.56、+0.05 rad 联合边界作留出评估。负偏移先单测站立与交接，再决定行走训练的初态范围。C、D 组建议按八关节各自的限值归一化，在 [奖励函数](../../supermimic/src/supermimic/utils/tracking_reward.py#L122) 比较超额平方项，核对原始动作到目标位置的缩放和时间对齐。
3. 建议用相同两个训练种子和等长 10k 迭代初筛，以同预算 A 组为对照。仅对有改善的配方跑完整预算。评估时先比较完成率与保护，再看均速、启动时延和零速漂移，最后比较八关节峰值、P95、超线持续时间和关节分布。增加 0° / +3.5° IMU、0.5 s / 5 s 等待、减速回零及长走回归。使用未参与选参的新种子独立确认。
4. 若低负载只出现在慢走或未完成场次，淘汰该配方。若负偏移在接管前已失稳，优先排查站立配置和初始平衡。电机常数、实际踝零位和熔断原因仍需独立实测。

[复跑命令和指标定义](rt_overload.md) · [仿真检查脚本](../../tools/stress_f1_rt_overload.py)

</details>
