# 把 SuperMimic 接到 `G1_deploy`：实现状态

配套文档：`docs/supermimic_deploy_plan.md`（改造方案与风险清单）。本文件只记录
**已经做完、验证到什么程度、还缺什么**。

## 1. 已完成

### 1.1 权重导出（无需 torch）

`tools/export_supermimic.py` + `tools/supermimic_ckpt.py`

- 直接从 `torch.save` 的 zip 里用 numpy 还原 66 个张量（本机 Python 3.11 没有 torch）；
- 按 `MultiEncoderAE.forward` 重建计算图并写成 ONNX：
  `goal → 归一化 → encoder(Linear/LayerNorm/GELU ×4) → tanh → latent(32)`，
  `[latent, rep_state_norm] → decoder → action(29)`；
- 两个 `EmpiricalNormalization` 折进图内，公式 **`(x - mean) / (std + 0.01)`**
  （从 `rsl_rl 5.5.2` 源码确认，`eps` 默认 `1e-2`）；
- 接口：单输入 `obs` `[1,71]`（`[vx,vy,wz]` + 68 维 `rep_state`）→ 单输出 `actions` `[1,29]`，
  与 `beyondmimic::Runner` 的校验逻辑完全一致，所以 C++ 侧只换常量不改架构。

**验证**：64 组随机采样，`max_abs_err = 3.5e-06`（numpy 参考实现 vs onnxruntime）。
产物 `models/deploy_supermimic/v1/`（与行走控制器 `config/policy/velocity/v0` 同构）：
`exported/policy.onnx`（23 MB）、`params/deploy.yaml`、`params/manifest.json`。
真机上的同一份：`config/policy/supermimic/v1/`。

`deploy.yaml` 里的机器人参数不是抄的，是按 `g1_constants.py` 的公式重算的
（`tools/g1_robot_constants.py`）：`kp = ARMATURE·(2π·10)²`、`kd = 2·2·ARMATURE·2π·10`，
再按 `_.*_elbow_joint` 等正则分配到 4 种电机；算出来与 BeyondMimic 的部署包
**逐位一致**（40.18 / 99.10 / 28.50 / 14.25 / 16.78，2.558 / 6.309 / 1.814 / 0.907 / 1.068）。

### 1.2 部署端代码

`deploy/supermimic_patch/`（`deploy/G1_deploy` 是独立 git 仓库，那里也已提交 `7e53e2d`）：

| 文件 | 说明 |
|---|---|
| `include/supermimic/core.h` | `rep_state` 68 维观测、速度指令钳位、`q_des = default + scale·a`、关节上下限 + 速率限幅、倾角健康检查 |
| `include/supermimic/package.h` | `deploy.yaml` 校验 + ONNX `Runner`（输入名/输出名/形状/dtype 全校验）+ 速度指令 clip |
| `robots/g1_29dof/src/State_SuperMimic.cpp` | 20 ms 策略线程、1 kHz 发布、100 ms 输出看门狗、超时/倾角 → 阻尼兜底、`REGISTER_FSM` |
| `robots/g1_29dof/config/supermimic_velocity.yaml` | `Passive` / `FixStand` / `SuperMimicVelocity` 三段 FSM |
| `robots/g1_29dof/config/velocity_cmd.yaml` | 速度指令：**摇杆回中时**才用（台架试） |
| `tools/supermimic_offline.cpp` | 无硬件对拍：CSV 快照 → 动作/目标 |

**复用而非重写**的部分：`beyondmimic::Snapshot/Config/Chain/forward_kinematics/LegOdometry`
（同一台机器人、同一套腿链），所以 `core.h` 只做「观测拼装 + 动作映射」，
里程计仍是 BeyondMimic 那套（IMU + 编码器，假设至少一只脚不打滑）。

### 1.3 训练/部署一致性

- **关节顺序**：policy 顺序 = mjlab `g1.xml` joint 顺序 = G1 SDK 电机顺序 →
  `sdk_indices = [0..28]` 恒等（BeyondMimic 需要置换，我们不需要）。
- **action**：`q_des = default_joint_pos + action_scale[j]·a[j]`，其中
  `action_scale = 0.25·effort_limit/kp`（髋 pitch/yaw、腰 yaw 0.5475；髋 roll、膝 0.3507；
  踝、腰 roll/pitch、肩/肘/腕 roll 0.4386；**腕 pitch/yaw 0.0745**）。
  这个值不是猜的：`world_model.pt` 的 `dynamics.action_scale` 就是它，最大偏差 1.2e-8。
  早期文档把它写成全局 0.5 是错的，真机上直接表现为腕部乱甩（见 2.7）。
- **`qj` 不减 default**（与 BeyondMimic 相反），已用归一化统计验证：
  `obs_normalizer._mean` 的 68 维重排后 `z≈0.772`、`g_b≈(0,0,-0.927)`、`v_b≈(0.308,0,0)`、
  `qj` 膝 0.342 / 踝 -0.122、`vj≈0` —— 与「直立行走」完全吻合，说明布局
  `[z, g_b, v_b, w_b, qj, vj]` 正确（`history_length=1`，没有历史环）。

## 2. 验证到哪一步

| 项目 | 状态 |
|---|---|
| ONNX vs numpy 参考实现 | ✅ `3.5e-06` |
| 观测布局 / 归一化公式 | ✅ 用 checkpoint 统计量反证 |
| C++ 编译 | ✅ 已在 `robot@10.12.201.5`（x86_64, Ubuntu 20.04, GCC 13.1）编译通过 |
| C++ 与 Python 对拍 | ❌ 未跑（`supermimic_offline` 已构建，还差一段快照 CSV） |
| 闭环回放（MuJoCo） | ⚠️ 云上 `--deploy-onnx` 正在跑；本机手搭场景不稳定，见下 |

### 本机手搭场景为什么不能用

本机用 `mujoco.MjSpec.from_file(g1.xml)` + 自建地板 + 自建位置伺服跑闭环时，
策略会前倾摔倒。已逐个排除并修正了：

1. **自由关节角速度**：MuJoCo 的 `qvel[3:6]` 已经是 **body 系**，再乘 `Rᵀ` 会让 `w_b` 错
   （已用 `mj_objectVelocity(flg=1)` 验证并改正）；
2. **`dof_armature`**：不设反射转子惯量时，1 kHz 位置伺服会把手腕/脚踝打成
   数百 rad/s 的数值爆炸（`Nan, Inf or huge value in QACC`）；
3. **出生高度**：弯腿姿势按参考高度直接落会插进地板，被接触力弹飞；
   改成用足底几何前向解算求高度；
4. **积分器/求解器**：改成 mjlab 的 `implicitfast` + newton + 100/50 迭代。

修完仍然不稳，说明还有**接触/关节参数**层面的差异（mjlab 的 `FULL_COLLISION`、
`condim`、`priority`、`solref` 等），继续猜成本太高。正确做法是
**把 mjlab 编译后的 MJCF 拿出来**做本地对拍 —— 为此已加
`replay_headless.py --dump-model`：一次云端回放就能导出 `mjlab_compiled.xml`
和解析后的 `mjlab_sim_options.txt`，之后本机 100% 复刻训练仿真。

## 2.5 编译结果（2026-11-30，`robot@10.12.201.5`）

机器：x86_64 / Ubuntu 20.04 / GCC 13.1 / CMake 4.3.1，**无 sudo 权限**，且未安装 Unitree SDK。

在 `~/sm_try` 里搭了一套不落系统的依赖链（编译完已按要求删除，释放 757 MB）：

| 依赖 | 来源 |
|---|---|
| yaml-cpp 0.8.0 / spdlog 1.14.1 / fmt 10.2.1 | 源码 clone 后 `cmake --install` 到私有 prefix（CMake 4 需要 `-DCMAKE_POLICY_VERSION_MINIMUM=3.5`） |
| Eigen3 3.3 | 系统自带 |
| Boost.program_options | 系统自带 |
| ONNX Runtime 1.22.0 | 仓库内 `deploy/thirdparty/` 已有 |
| Unitree SDK2 + vendored cyclonedds | `github.com/unitreerobotics/unitree_sdk2`（含预编译 `libunitree_sdk2.a`、`libddsc.so`、`libddscxx.so` 与 `thirdparty/include/ddscxx`） |

结果：

```text
supermimic/core.h + package.h   : PASS（-Wall -Wextra 无警告）
State_SuperMimic.cpp            : PASS
supermimic_offline (链接)       : PASS（464 KB）
g1_ctrl --target 全量编译+链接   : PASS（4.98 MB，ldd 无缺失库，--help 正常）
```

**编译抓到的真问题（已修）**：`lowstate->joystick` 必须取**非 const** 引用——
`unitree::common::Axis::operator()()` 是非 const 成员，写 `const auto&` 会报
`no match for call to '(const unitree::common::Axis) ()'`。这是只看代码看不出来的。

**顺带发现（不是我写的）**：`deploy/tools/beyondmimic_offline.cpp` 在 GCC 13 下报
`‘begin’/‘end’ was not declared in this scope`（缺 `#include <iterator>`），会让默认
`cmake --build` 整体失败。绕开办法：`cmake --build <build> --target g1_ctrl`，
或给那个文件补 `<iterator>`。

**真机上要用的编译命令**（SDK 已正常安装时不需要额外的 cyxlone 参数）：

```bash
cd ~/G1_deploy
bash tools/build_g1_deploy.sh                     # SDK 在 /usr/local
UNITREE_SDK_PREFIX=/opt/unitree_robotics bash tools/build_g1_deploy.sh
```

## 2.6 真机首测（2026-11-30，`czy_mimic` @ `8f631b3`）

已上真机跑通链路，现场修掉 3 个只在运行时暴露的问题：

1. **状态没注册**：`REGISTER_FSM` 写在 `State_SuperMimic.h` 里，但没有任何 TU 包含该头文件
   → `getFsmMap()` 查不到 `SuperMimic`。修法：`main.cpp` 加 `#include "State_SuperMimic.h"`
   （和其它状态一致；宏用的是 C++17 `inline` 变量，重复包含不会重复注册）。
2. **进态立刻超时退出**：`last_result_` 默认值是 epoch，`run()` 第一帧就认为超过 100 ms 看门狗
   → 直接 `stop("Policy output timeout")`。修法：`enter()` 里把 `last_result_` 置为当前时间，
   等工作线程产出第一帧再开表。
3. **部署包加载失败两处**：
   - `supermimic_velocity.yaml` 的 `policy_dir` 仍是旧目录 `velocity_v1`（生成器里的常量没跟着
     改，导致重新生成时回退）；
   - `manifest.json` 的 `deploy_yaml_sha256` 记的是 Windows CRLF 字节，Linux 检出后文件变 LF，
     哈希对不上——**同一份内容被判成损坏**。

   修法：`policy_dir` 改 `v1`；`deploy.yaml` 的哈希改为**换行无关**（`sha256(CRLF→LF)`），
   导出器写这个值，预检脚本同时接受归一化与原始哈希（旧包仍可校验）。

以上三条已同步到 `deploy/supermimic_patch/` 镜像与本仓库文档。

## 2.7 真机严重问题：手腕/小臂乱动 → 动作缩放搞错了（2026-11-30）

**现象**：`L2` 按住 2 s 再按 `→` 进入 `SuperMimicVelocity` 后，**手腕和小臂姿态异常**。

**根因（从 checkpoint 里证出来的，不是猜的）**：部署包把动作缩放写成了**全局 0.5**，
而训练用的是**每关节** `0.25 * effort_limit / kp`。`world_model.pt` 里存着
`dynamics.action_scale`，四个唯一值正好是公式值（最大偏差 1.2e-8）：

| 关节组 | 训练用的 scale | 我们原来用的 0.5 | 倍数 |
|---|---|---|---|
| 髋 pitch/yaw、腰 yaw | **0.5475** | 0.5 | 0.91× |
| 髋 roll、膝 | **0.3507** | 0.5 | **1.43×** |
| 踝、腰 roll/pitch、肩/肘/腕 roll | **0.4386** | 0.5 | 1.14× |
| **腕 pitch、腕 yaw** | **0.0745** | 0.5 | **6.7×** |

腕 pitch/yaw 被放大 6.7 倍 → 指令直接顶到关节限位（±1.61）反复打，看起来就是"手腕乱甩、
小臂扭曲/反向"。同时膝和髋 roll 也大了 43%（走路还能凑合，所以腿的问题被掩盖了）。

**同一个 checkpoint 还顺带验证了关节顺序**：`dynamics.action_offset` 与部署包
`default_joint_pos` 逐关节一致（最大 3e-8 rad），说明 29 维顺序与 `sdk_indices` 恒等是对的。

**修复**：`tools/export_supermimic.py` 现在从 `world_model.pt` 读 per-joint scale，
与 `0.25*effort/kp` 交叉校验后写进包（`action_scale_mode: per_joint`），
C++ 侧不需要改（`Core::targets` 早就是 `default + scale[i] * action[i]`）。
预检脚本新增两条断言：`action_scale_mode == per_joint`、`action_scale == 0.25*effort/kp`。

**连带解释**：本机手搭 MuJoCo 场景之前怎么调都摔，就是因为用了 0.5（膝 1.43×）；
云端 `--deploy-onnx` 回放是让 env 自己套动作项缩放，所以那些视频是**对的**。

## 2.8 入口站姿"张开双臂"的原因与修正（2026-11-30）

原来 `FixStand` 的目标站姿取的是**训练数据关节角均值**。但数据里的手臂本来就偏外：

| 关节 | 数据均值 | 数据 p5 / p95 | 说明 |
|---|---|---|---|
| 左肩 roll | **+0.459 rad** | +0.266 / +1.107 | 平均外展约 26°，极端可到 63° |
| 右肩 roll | **−0.499 rad** | −1.036 / −0.301 | 同上（镜像） |
| 左肘 | +1.059 rad | +0.455 / +1.361 | 平均弯曲约 61° |

这些数字来自 63 条行走/跑步片段（UMR 重定向），"平均值"把摆臂幅度也平均了进去，
所以生成出来的不是任何人真正站立时的姿态 —— 视觉上就是双臂张开、肘部抬着。

**修正**：入口姿态改为**策略的零动作姿态** `default_joint_pos`（mjlab 的 KNEES_BENT keyframe：
肩 roll ±0.2、肘 0.6、髋 pitch −0.312、膝 0.669、踝 pitch −0.363）。好处两条：

1. 视觉上是自然站姿（肘 34°、手臂贴身）；
2. `q_des = default + scale·a`，进态瞬间如果 a≈0，**目标就等于当前位置，没有跳变**；
   而且仍在训练分布内（膝 0.669 相对数据 θ̄=0.342/σ=0.386 约 +0.85σ）。

`deploy.yaml` 里 `entry_pose` 与 `FixStand.qs[1]` 现在**逐关节完全相同**（最大差 0.0），
两者都由同一份 `default_joint_pos` 生成，进态距离校验不会误报。

三个候选姿态的仿真站立测试（10 s、指令 0、per-joint 缩放）：

| 入口姿态 | mean_speed | z | 腕行程 |
|---|---|---|---|
| 数据均值（旧） | 0.012 m/s | 0.79 m | 0.09–0.22 rad |
| `default_joint_pos`（新） | 0.043 m/s | 0.79 m | 0.15–0.39 rad |
| 最静止 clip 首帧 | 0.026 m/s | 0.78 m | 0.11–0.24 rad |

三者都稳；选择 `default_joint_pos` 是为了**视觉自然 + 进态无跳变**，不是为了稳定性。

想回到旧行为（数据均值）或改成某条 clip 的首帧：

```bash
python tools/export_supermimic.py --entry-pose mean        # 或 default
python tools/gen_fsm_config.py --entry-pose mean           # 或 default / clip
```

## 2.9 量程二次收紧：vx 上限 1.0 → 0.8，wz 2.0 → 1.2（2026-11-30）

理由（本地 z 轴测试 + 云端极限测试共同指向"快速转向后收杆容易失稳"）：

| 轴 | 旧 | 新 | 依据 |
|---|---|---|---|
| vx | `[-0.3, 1.0]` | **`[-0.3, 0.8]`** | 云端 1.1 端能跟上但实测 1.146 m/s（+4% 过冲）、且反向段发散；0.8 以内跟踪最稳 |
| vy | `[±0.2]` | 不变 | 正向已过冲 1.55×（+0.2→+0.39），再放大没有意义 |
| wz | `[±2.0]` | **`[±1.2]`** | 1.0 rad/s 实测 0.71 rad/s、5 s 转 200°、漂移仅 0.23 m、倾角 7.7°；2.0 rad/s 时倾角 12°、漂移 0.42 m，且收杆后本地场景失稳 |

新量程仍在训练包络内（训练 `vx[-0.3,1.1] / vy[±0.2] / wz[±2.0]`），预检脚本三条 clip 断言全部 PASS。

## 3. 还缺什么（真机之前必须补）

1. **对拍**：`supermimic_offline` 已能构建，缺一份快照 CSV 与 Python 端对拍（格式见 `tools/supermimic_offline.cpp` 头注释，68 列）。
2. ~~摇杆接入~~ **已接**：`vx=+ly, vy=-lx, wz=-rx`，与 `velocity_commands` 观测逐字一致。
3. **里程计漂移**（速度指令现已按 2026-11-30 定的量程 vx[-0.3,1.0] / vy[±0.2] / wz[±2.0] 打包，后退与侧移虽在训练范围内但闭环不稳，见 `docs/supermimic_velocity_limits.md`）。**里程计漂移**：速度模式下 `v_b` 全靠 `LegOdometry`，训练时用的是**真值速度**；
   这是 sim2real 最大的未验证项，先低速、短时、吊带。
4. **进态姿态**：`enter()` 只检查倾角，没有检查「当前关节是否接近训练分布」；
   建议先 `FixStand` 站稳再切，否则第一帧观测就是分布外。
5. **安全**：`damping()` 只是 kp=0/kd=3，撑不住；真机首测必须吊带。