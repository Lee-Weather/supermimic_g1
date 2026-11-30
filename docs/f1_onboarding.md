# 把潍柴 F1-29 接进 SuperMimic：现状与操作手册

> 2026-11-30 · 目标机器人：Weichai F1-29（29 DoF）· 数据源：`E:\umr\umr_data\F1`
>
> 一句话：**F1 已经能在 mjlab 里被构造出来（29 关节 ↔ 29 执行器），参考动作也已经转成
> mjlab tracking 格式（147 条 / 43.4 min / 50 Hz / 接地合格）**；训练只能上云，本地没有 GPU 与 torch。

---

## 1. 已完成的四件事

| 交付物 | 位置 | 状态 |
|---|---|---|
| **机器人资产**（MJCF + 72 个 STL，已转成 mjlab 约定） | `mjlab_research/src/mjlab/asset_zoo/robots/weichai_f1_29/xmls/` | ✅ mujoco 3.15 加载通过：`nq=36 nu=0 njnt=30 ngeom=72` |
| **机器人常数**（PD、限幅、站姿、碰撞、动作比例） | `.../weichai_f1_29/f1_constants.py` | ✅ 已写，**未在 mjlab 里实例化过**（需 torch，只能上云验证） |
| **tracking 任务** | `.../tasks/tracking/config/f1/{env_cfgs.py,__init__.py}` | ✅ 注册 `Mjlab-Tracking-Flat-Weichai-F1` |
| **SuperMimic 任务** | `supermimic/src/supermimic/tasks/{env_cfgs.py,__init__.py}` | ✅ 注册 `SuperMimic-GenCoord-F1`（gencoord，motion 单任务） |
| **训练数据** | `datasets/f1_umr/{npz,packed}` | ✅ 147 条 / 130,276 帧 / 43.4 min @ 50 Hz |
| 生成器（可重跑） | `tools/build_f1_mjlab_asset.py`、`tools/f1_umr_to_mjlab_npz.py`、`tools/check_f1_motion_dataset.py` | ✅ 均有 `--help` 与幂等行为 |

---

## 2. 关键决策与理由（换机器人时最容易被忽略的 6 条）

| 决策 | 取值 | 为什么 |
|---|---|---|
| **执行器** | 删掉厂商 MJCF 里的 29 个 `<motor>`，全部改由 Python `BuiltinPositionActuatorCfg` 生成 `<position>` | mjlab 只**追加**执行器、不会覆盖 XML 的；两套并存会让 `nu` 变 58、ctrl 语义错乱。与 G1 的做法一致 |
| **被动阻尼** | 删掉 joint 上的 `damping=`，只保留 `frictionloss` | MuJoCo 的 joint damping 与执行器 `kv` 是两个通道，留着会与 PD 的 kd 叠加（髋 +1.0，约 +17%） |
| **armature** | 腿 6 个关节用 ENCOS 手册转子惯量折算（`J_rotor·N²`）：8116 → 0.063828、踝 pitch → 0.174286、踝 roll → 0.0648；上肢/lumbar 仍 0.01 占位 | 第一版全关节用 0.01 占位，后来在 `czy/encos/F1 下肢 kp_kd 选取` 里找到手册值；踝的 armature 占有效惯量 **98%**，用占位值算出的 kd 会让 ζ 只有 0.16 |
| **动作比例** | 按 mjlab 惯例 `0.25·effort/kp` 逐组给（髋 0.36–0.50、上肢 0.13–0.14），**踝单独压到 0.25** | 公式值给踝是 1.01 / 0.73，比踝行程 ±0.52 rad 还大；文档建议踝命令限在 ±0.25 rad，其余关节沿用标准公式 |
| **soft joint limit** | `1.0`（不是常规 0.9） | 参考动作本身贴着关节限位：**29 个关节里有 22 个**会越出 0.9 缩限（最大 0.18 rad），膝下限 0.0 就是站立姿态。用 0.9 会让 `joint_limit` 惩罚在“正确跟踪”时也触发，还会把 reset 姿态从参考帧上拉开 0.08 rad |
| **自碰撞** | 先关（`contype=0, conaffinity=1`） | F1 的 18 个碰撞体是**整连杆凸包**，相邻连杆在关节处互相穿插，一开自碰撞就会炸。要开先在 MJCF 里补 `<contact><exclude>` |

其余对照（G1 → F1）：anchor 由 `pelvis` → `base_link`；跟踪 body 由 14 个 G1 名字换成 F1 等价物（`*_knee_pitch_link`、`*_wrist_roll_link`、`lumbar_pitch_link`，取自已验证的 F1 WBT 配置）；站姿高度 0.76 → **0.61**（膝几乎伸直）；脚底只用于 condim/friction，不做 site。

### 2.1 PD / armature 的权威来源（2026-11-30 修订）

`f1_constants.py` 第一版用的是 `czy/f1_wbt/robots/f1.py` 与 `humanoid_f1.yaml` 里那一代增益，
后来在 `E:/F1/F1_ase_h/czy` 里找到更新的两条证据链，**已整体替换**：

| 来源 | hip_pitch | knee | ankle_pitch | 踝 kd | armature |
|---|---|---|---|---|---|
| `f1_wbt/robots/f1.py` + `humanoid_f1.yaml`（旧，第一版用的） | 70 / 5.8 | 115 / 11.5 | 75 / 1.25 | 1.25 | 全关节 0.01 占位 |
| `encos/F1 下肢 kp_kd 选取`（推导：`A=J_rotor·N²`，`kd=2ζ√(kp·I)`，目标 ζ 0.5–0.9） | 70 / 9.5 | 90 / 6.9 | 60 / 4.6 | 4.6 | 0.0638 / 0.1963 / 0.0683 |
| **`data/exp_f1_7.6|7.7/launch.json`（实际跑的配置，取它）** | **65 / 8.0** | **90 / 6.9** | **60 / 4.3** | **4.3** | **0.063828 / 0.1743 / 0.0648** |

最终表（`f1_constants.py` 现在的值）：

| 关节 | kp | kd | armature | effort 限 | velocity 限 | action scale |
|---|---:|---:|---:|---:|---:|---:|
| hip_pitch | 65 | 8.0 | 0.063828 | 130 | 14.66 | 0.500 |
| hip_roll | 70 | 8.0 | 0.063828 | 130 | 14.66 | 0.464 |
| hip_yaw | 90 | 4.2 | 0.063828 | 130 | 14.66 | 0.361 |
| knee_pitch | 90 | 6.9 | 0.063828 | 130 | 14.66 | 0.361 |
| ankle_pitch | 60 | 4.3 | 0.174286 | 241.9 | 7.57 | **0.250** |
| ankle_roll | 49 | 2.4 | 0.0648 | **144** | 8.05 | **0.250** |
| lumbar yaw / roll | 120 | 8.0 | 0.01 * | 150 | 8.9 | 0.312 |
| lumbar pitch | 120 | 8.0 | 0.01 * | 180 | 8.9 | 0.375 |
| shoulder ×3 / elbow ×2 | 35 | 2.0 | 0.01 * | 20 | 13.61 | 0.143 |
| wrist ×2 | 20 | 1.0 | 0.01 * | 10 | 2.50 | 0.125 |

\* 上肢/lumbar 的 armature 仍是 0.01 占位（R52 / R86-2 没有同口径的转子惯量数据）。

两处必须解释的偏离：

1. **踝 effort 218.4 → 144**。URDF 的 `ankle_roll 218.4 N·m` 是关节空间的矩形，真机做不到：
   踝是**两台 EC-A4315 并联**，每台峰值 ±70 N·m，经过连杆雅可比后可用力矩是个**菱形**，
   端点是 pitch ≈ 244、roll ≈ 144（`kp_kd 选取` 图 08）。pitch 保留 241.9，roll 砍到 144。
2. **踝 action scale 不用公式值**。`0.25·effort/kp` 给出 pitch 1.01 / roll 0.73，比踝行程 ±0.52 rad 还大，
   命令到头会要求关节外的目标；按该文档建议把踝命令压到 ±0.25 rad，其余关节仍用标准公式。

## 2.2 关节顺序（policy I/O = MJCF hinge 顺序 = UMR `qpos[7:]`，已逐项核对）

```
0-2   lumbar yaw / roll / pitch
3-9   left  shoulder pitch, roll, yaw, elbow pitch, elbow yaw, wrist pitch, wrist roll
10-16 right 同上
17-22 left  hip pitch, hip roll, hip yaw, knee pitch, ankle pitch, ankle roll
23-28 right 同上
```

⚠️ 与 G1 **不同构**：F1 手臂 7 关节是「肩 3 + 肘 2 + 腕 2」，G1 是「肩 3 + 肘 1 + 腕 3」；腰叫 `lumbar_*` 而非 `waist_*`；膝叫 `knee_pitch` 而非 `knee`。**世界模型维度不受影响**（都是 29 关节 → 68 维 rep_state / 71 维 ONNX 输入），但两边的权重、数据、常数**不能互换**。

---

## 3. 数据：从 UMR 的 qpos 到 mjlab 的 tracking npz

```bash
# 全量转换（自动跳过舞蹈/起身/踢球/_deferred）+ 打包
python tools/f1_umr_to_mjlab_npz.py --pack
# 只转几条试水
python tools/f1_umr_to_mjlab_npz.py --limit 6 --output datasets/f1_umr_smoke
# 质量门（形状/关节序/穿地/速度尖峰）
python tools/check_f1_motion_dataset.py --path datasets/f1_umr/packed --top 8
```

转换做了三件非平凡的事：

1. **重采样到 50 Hz**：UMR 原始帧率混杂（106 条 120 Hz、4 条 60、3 条 50、14 条 30、2 条 90），
   位置/关节线性插值、根四元数 slerp，**速度在重采样之后**再差分（描述控制器真正看到的信号）。
2. **滚动接地**（±0.3 s 局部最低脚底）：原始数据悬空严重——实测中位脚底 0–3.6 cm、
   30–78% 帧双脚都离地。处理后：**中位 1.5 mm、最小 0、86.7% 帧有脚在 1 cm 内**。
3. **XY 归零**：每条 clip 首帧平移到世界原点（不影响训练，便于目视与对比）。

数据体检结果（`check_f1_motion_dataset.py`）：

| 指标 | 值 |
|---|---|
| 条数 / 帧 / 时长 | 147 条 / 130,276 帧 / **43.4 min** @ 50 Hz |
| 构成 | 117 条 UMR 原始 F1 片段（11.5 min）+ **29 条从 G1 数据集补的 CMU/HDM05**（31.9 min）|
| 单条时长 | p50 **7.1 s** / p75 10.9 / max 106.6（仍 31 条 < 3 s）|
| 关节序 | 与 MJCF hinge 顺序**完全一致** |
| 脚底最低点 | p50 +0.0026 m，min 0.000（**无穿地**） |
| 骨盆高度 | p5 0.574 / p50 0.607 / p95 0.625（站姿 0.61）|
| 触地率 | 85.2% 帧有脚在 1 cm 内 |
| 关节角速度 | p99.9 22.8；峰值 47.2（29 维向量范数，单关节最大 33.4）|
| 根线速度 | p99.9 3.76 / 峰值 5.79 m/s |
| 帧分布 | 72.3% 的帧来自 29 条 ≥30 s 的长片段；<3 s 的 31 条只剩 2.8% 的帧 |
| 有效回合长度 | **7.8 s**（采样按帧均匀，episode 上限 10 s）；G1 的 37.2 min 约为 8.9 s |

分布说明：`MotionCommand` 是按**帧**（拼接时间轴上的 0.2 s bin）采样，不是按片段，所以长片段天然占大头。
SuperMimic 的 runner 默认 `sampling_mode="return"` → 环境用 `external` 模式、由 runner 按失败率回推每个 bin 的
概率，转向/pivot 这些难片段会被反复重采，不需要人工配平权重。

⚠️ **F1 电机额定角速度 14.66 rad/s**，而参考数据里有超速片段：跑/冲刺类单关节可达 43.6，
补进来的 `HDM_dg_01-03_02_120`（肩 pitch 33.4）与 `HDM_tr_05-03_04_120`（肘 yaw 26.4）是真实的快摆臂/摆胯，
逐帧平滑、不是数值毛刺。仿真不限制角速度所以能训，但真机跟不到，这些帧会有跟踪滞后。
第一版建议先只用走/转向/侧移，跑类与这两条快摆臂片段留到第二阶段课程。

### 3.1 从 G1 数据集补充（`from_g1_walk`，29 条 / +31.9 min）

G1 的 63 条 `walk_only` 拆开看，来源只有两批：

| G1 来源 | 条数 | 是否已在 F1 |
|---|---|---|
| UMR 重定向的 ACCAD（`E:/umr/umr_data/G1`） | 30 | **28 条已在 F1**（`batch_g1_walking_24.py` 当初就是照 F1 的任务表选的，逐条对齐）；另外 A1/A2/S007 也在 F1。只有 `A14_stand_to_skip` / `A15_skip_to_stand` 是新的，但那是单脚跳，不是行走 → **不转** |
| walk-gapfill 批次的 CMU/HDM05（`datasets/walk_gapfill`） | 30 | **0 条在 F1**（F1 的 CMU/HDM05 片段取自别的序列）→ 全部重定向 |
| 其中 1 条（`HDM_dg_03-01_01_120`） | 1 | 来自单独的 pilot 运行，**SMPL-X 原始源已不在盘上**（只剩 qpos）→ 跳过，29 条可转 |

`tools/f1_retarget_g1_sources.py` 按源文件 stem 去重后重定向这 29 条，输出到
`E:/umr/umr_data/F1/from_g1_walk/`，转换后成为 `datasets/f1_umr` 的新类别 `from_g1_walk`。

```bash
python tools/f1_retarget_g1_sources.py --dry-run          # 看去重结果与清单
python tools/f1_retarget_g1_sources.py --workers 4 --threads 4
python tools/f1_umr_to_mjlab_npz.py --clean --pack        # 合并后重新打包（--clean 会先删旧片段）
```

**实测结果（2026-11-30 14:00–15:00）**：29/29 全部成功，总耗时约 65 min（4 进程 × 4 线程，
单条 279–873 s）。代价参考：单条 106 s 的 CMU 片段约 13 min（~21 帧/s，CPU 求解）。

- 转换后总集：**147 条 / 130,276 帧 / 43.4 min**，`from_g1_walk` 一项就占 31.9 min（73%）
- 单条中位时长从 5.0 s 提到 **7.1 s**，p75 10.9 s —— "回合被 clip 末帧截断"的问题大幅缓解
- 接地质量：全集合 p50 脚底 +2.6 mm、无穿地；抽查 `120_19`（106.6 s）触地 94.5%，
  关节角速度峰值仅 5.7 rad/s（CMU 慢走，比现有 F1 片段干净得多）

---

## 4. 怎么跑

### 本地（这台机器）

能做的：资产构建、数据转换、数据体检、ONNX 后处理（numpy/onnx/onnxruntime/mujoco 都有）。
**不能做的**：`import mjlab`（缺 torch）→ 环境构造、训练、回放都必须上云。

```bash
python tools/build_f1_mjlab_asset.py --check      # 资产自检
python tools/check_f1_motion_dataset.py --path datasets/f1_umr/packed
```

### 云端（有 GPU 的 pod）

```bash
bash cloud/bootstrap.sh            # 一次性：py3.13 + torch + mjlab + supermimic + pack + 20 iter smoke
gm-run cloud/launch.py --task-id SuperMimic-GenCoord-F1 --num-envs 4096 --iters 30000
```

`cloud/launch.py` 现在按 `--task-id` 自动选数据集（F1 → `datasets/f1_umr/packed`），
`cloud/bootstrap.sh` 会把 `walk_only` 和 `f1_umr` 两个数据集分别打包。

**上云后第一件事不是训练，是这五个 gate**（前两个自动跑，后三个手动）：

```bash
# 0) bootstrap 现在会按 SMOKE_TASK 选择冒烟对象；launch.py 提交 F1 时会自动先跑 preflight
gm-run cloud/launch.py --task-id SuperMimic-GenCoord-F1 --num-envs 4096 --iters 30000

# 1) 前置检查（5 个阶段，1 分钟）：注册 → 实体 29↔29/PD/armature → env cfg 的
#    anchor/body/脚底正则/action scale → 构造 env 并走 5 步 → 观测维度 71/700
python tools/preflight_f1.py --motion-file datasets/f1_umr/packed

# 2) mjlab 侧单元测试
cd mjlab_research && uv run pytest tests/test_f1_constants.py -x -q

# 3) 能列出新任务
uv run list-envs | grep -i f1

# 4) 零动作空跑（不训练）：站姿是否稳、有没有穿地/NaN
uv run play Mjlab-Tracking-Flat-Weichai-F1 --agent zero --no-terminations \
  --motion-file ../datasets/f1_umr/packed --num-envs 1 --viewer native
```

`tools/preflight_f1.py` 是专门为"mjlab 里从没实例化过 F1"写的：它按顺序报 PASS/FAIL，
第一个断链就停下，不会让你等 10 分钟框架初始化才发现资产加载不了。

---

## 5. 还没验证的（按风险排序）

| # | 风险 | 说明 |
|---|---|---|
| 1 | **mjlab 里从未实例化过 F1** | `f1_constants.py` / `env_cfgs.py` 只做了静态检查。最大的未知是 `Entity` 构造时 `spec_fn` → 29 个 `<position>` 的展开，以及 `collision` 策略对 18 个 mesh 凸包的处理 |
| 2 | **网格碰撞的开销** | 18 个 mesh-mesh 代理比 G1 的 capsule 贵得多；`nconmax=35 / njmax=250` 可能不够，第一个症状是编译期或运行期报 `njmax` 不足 |
| 3 | **部署端 kd 会被静默截断** | A8116 的 MIT 协议 `kd` 量程默认 0~5，而新配置的 hip_pitch/hip_roll kd = 8.0。`kp_kd 选取` §09 明确写了 `WriteMitCmd` 会把超出的 kd 截断成 5（现有 `rl_walk_leg` 里 knee 的 damping 10 已被截成 5）。上真机前必须把主机常量与电机端 `kd_max` 同步改成 20，否则仿真里的阻尼和实机差 40% |
| 4 | **上肢/lumbar armature 仍是 0.01 占位** | R52 / R86-2 没有同口径的转子惯量；腿部已全部换成手册值（0.0638 / 0.1743 / 0.0648）|
| 5 | **踝 effort 已按菱形包络修正** | roll 218.4 → 144；但并联耦合的菱形（pitch/roll 共用两台电机）在单关节 position 执行器里表达不出来，仿真仍按单关节限幅，真机上同时出力时会比仿真更紧 |
| 6 | **跑/冲刺参考超出电机速度极限** | 见 §3 末 |
| 7 | **未做 velocity（摇杆）任务** | F1 只注册了 gencoord motion 任务；`slot_mix 0.5/0.5` 需要先把 motion 基线跑通 |
| 8 | **没有部署链路** | `deploy/G1_deploy` 已删；F1 的机载工程在 `E:\F1\F1_ase_h\czy\deploy\F1_weilai`（C++，有 git），ONNX 导出脚本 `tools/export_supermimic.py` 的关节常数与 clip 全是为 G1 硬编码的 |

---

## 6. 下一步建议顺序

0. **先跑 `tools/preflight_f1.py`**（1 分钟）。它过了才算"能训"，没过就按它报的 FAIL 修。
1. 上云过 gate 1–4（§4），把「能构造、能步进」确认下来——这是唯一还没被证明的环节。
2. **零动作 + 参考动作目视**：先 `--agent zero` 看站姿高度是否 0.61 附近、脚是否贴地、有没有因为 kd 从 1.25 提到 4.3 而抖；再让 motion 命令驱动参考影子，看是否有跳变。
3. **20 iter 冒烟 → 3k iter 基线**（先用全部 147 条，看 reward 曲线是否正常上升）。
4. **按类别裁剪课程**：走/转向/侧移先训，跑类后加。
5. 再谈 velocity 任务与部署。

前 200 iter 要盯的四个数：reward 是否单调上升、`terminations` 里 anchor/ee 的比例、`motion_end` 截断比例、有没有 NaN。
