# G1 SuperMimic 实验归档（2026-11-30 收尾）

本文件是 **G1 阶段的唯一留档**：`docs/` 的 4 篇 G1 文档与 `replay_out/` 的回放产物已按计划清空，
关键结论在此压缩保留。目的只有一个——以后换机器人时能查到「G1 上到底做成了什么、卡在哪、哪些坑别重踩」。

- 阶段时间：2026-11-26 → 2026-11-30（52 个 commit，`.git` 已于 11-30 删除，历史不可追溯）
- 机器人：Unitree G1 EDU U2，29 DoF
- 算法：SuperMimic（可微 world model + 多槽位 actor），vendor 在 `supermimic/`，仿真基座 `mjlab_research/`

---

## 1. 训练 run（权重仍在 `models/`，是唯一副本）

| run | 能力 | 规模 | 数据 | 墙钟 | 末次指标 |
|---|---|---|---|---|---|
| `models/g1_walk_100k_20261126` | **纯 motion 跟踪**（`slot_mix {motion:1, velocity:0}`） | 1024 envs × 100000 iter，save-interval 2000，wandb offline | `datasets/walk_only` 63 条 / 37.2 min / 111,692 帧 @50 Hz | 11-26 13:46:33 → 17:02:15（3.26 h，exit 0） | reward 44.86；`err_joint_pos` 0.3769 rad；`err_anchor_pos` 0.1764 m；anchor 终止 0/0 |
| `models/g1_walk_velocity_30k_20261126` | **motion 0.5 / velocity 0.5 多任务**（部署用的就是它） | 4096 envs × 30000 步 = 1.23 亿 env-step，20,447 steps/s | 同上 | 11-26 17:47:28 → 19:46:47（1.99 h） | reward 44.19；episode 497.18/500；`err_joint_pos` 0.5325 rad；`err_anchor_pos` 0.1642 m |

权重事实（从 ckpt 张量直接读出来的，不是文档抄的）：

- 两个 `actor.pt` 都是 66 张量 / 9,839,797 参数，架构相同：`encoders.{motion,velocity}` + `decoder` + 3 个 `EmpiricalNormalization`。
- `100k` 的 velocity 槽位**完全没训**（`encoders.velocity.1.weight/bias` 严格 1/0，`goal_normalizers.velocity.count=0`）。
- `30k` 的 velocity 槽位已训（0.94–1.23 / ±0.046，统计 `mean=(0.325,-0.002,0.024)`、`std=(0.405,0.142,0.932)`）。
- `critic.pt` 输入 771 = 71 + 640 + 60（rot6d），可反证 motion goal 的 640 维构成。

**⚠️ 删除 `.git` 后 `models/**/*.pt` 是这两版权重的唯一副本。** 另一条获取途径是 flux 平台
（`flux task model list --task-id TASK_xxx` 再 `model download`，最后一次任务 `TASK_20261130_047`），
但任务是否还在平台上未核实。

---

## 2. 部署包与 C++ 接口

`models/deploy_supermimic/v1`（2026-11-30 09:13 由 `tools/export_supermimic.py` 生成）：

| 项 | 值 |
|---|---|
| ONNX | `exported/policy.onnx` 23.03 MB；`obs [1,71]` = `[vx,vy,wz] + rep_state(68)` → `actions [1,29]`；opset 17、76 节点；两个 normalizer 已折进图，`(x-mean)/(std+0.01)` |
| 对拍 | numpy 参考实现 vs onnxruntime，64 组随机采样，`max_abs_err = 3.5045e-06` |
| 动作映射 | `q_des = default_joint_pos + 0.5·action`，再限位 + 8 rad/s 速率限幅 + 力矩包络 |
| 关节顺序 | policy = mjlab MJCF = SDK 电机顺序，`sdk_indices = [0..28]` **恒等**（BeyondMimic 需要重排，这里不需要）|
| PD | kp 40.179 / 99.098 / 28.501 / 14.251 / 16.778；kd 2.558 / 6.309 / 1.814 / 0.907 / 1.068（五档电机族）|
| entry_pose | 29 个值 = `obs_normalizer._mean[10:39]`（训练数据 qj 均值）；进态校验偏差 > 0.6 rad 拒绝启动 |
| 真机副本 | 原在 `deploy/G1_deploy/.../config/policy/supermimic/v1/`（逐字节相同）——**已随 `G1_deploy` 整目录删除** |

C++ 侧（`deploy/supermimic_patch/` 是 9 文件可版本化镜像）：`core.h` 拼 68 维 `rep_state`
（**qj 用原始值、不减 default**，与 BeyondMimic 相反）、`package.h` 做 yaml+ONNX 双重校验
（输入名必须 `obs`、形状 `[1,71]`、float32、`sdk_indices` 恒等、三条运动学链、**部署 clip 必须是训练命令范围子集**）、
`State_SuperMimic.cpp` 50 Hz 策略线程 + 100 ms 输出看门狗 + 倾角/超时 → 阻尼兜底。

---

## 3. 速度量程实测（2026-11-30 定稿，clip 关闭跑外边界）

平台任务 `TASK_20261130_047`，18 s/轴，每段 3 s，全程 resets=0、未摔（minZ 0.74–0.78 m，maxTilt ≤ 11.3°）。

| 轴 | 训练范围 | 部署 clip | 实测 | 判读 |
|---|---|---|---|---|
| `vx` 前进 | 1.1 | **1.0** | 指令 1.1 → mean 1.146（+4%） | 能跟，留 0.1 余量 |
| `vx` 后退 | −0.3 | **−0.3** | 指令 −0.3 → 3 s 世界位移 −1.49 m、侧偏 +0.77 m（≈ −0.5 m/s）| **发散**，不是慢速后退 |
| `vy` | ±0.2 | **±0.2** | +0.2 → +0.39（2×）；−0.2 → −0.28（1.4×）| **过冲 + 不对称**，只能短时试探 |
| `wz` | ±2.0 | **±2.0** | 线速度 ≤0.15 m/s、位移 ≤0.07 m | 原地转不跑偏，可正常用 |
| 零指令 | 0 | — | 0.05 m/s 级缓慢前移 | 里程计漂移的直接症状 |

判读要点：判断「跟速好不好」看 `mean_speed`，不要看世界系 `dx/dy`（航向一旦歪了位移就是斜的）。

---

## 4. 验证状态（★ = 真机前必须补）

| 项 | 状态 |
|---|---|
| ONNX ↔ numpy 参考实现 | ✅ 3.5e-06 |
| 观测布局 / 归一化公式反证 | ✅ 用 ckpt 统计量（膝 0.342 / 踝 −0.122 / `g_b≈(0,0,−0.927)`）|
| 云端 MuJoCo 闭环（部署观测路径） | ✅ 30 s + 三轴限速，未摔 |
| C++ 编译链接 | ✅ x86_64 / Ubuntu 20.04 / GCC 13（`g1_ctrl` 4.98 MB，`ldd` 无缺失）——代码仓库 `deploy/G1_deploy` 已删除，只剩 `deploy/supermimic_patch/` 的 9 文件镜像 |
| ★ C++ ↔ Python 逐帧对拍 | ❌ 工具在，缺 68 列快照 CSV；且工具只打印 2 个关节 |
| ★ 真机 | ❌ 从未上机 |
| ★ ARM64 机载编译 | ❌ 未做（ONNX Runtime 需 aarch64 包）|
| motion（640 维）部署 | ❌ C++ 只有 velocity 状态，motion 包会被 `package.h` 拒绝 |

---

## 5. 遗留的 4 个具体问题（换机器人前值得先确认是否同样存在）

> 这些问题的证据原本在 `deploy/G1_deploy/`（已删除）。仍留存相关实现的是 `deploy/supermimic_patch/`
> 的 `core.h` / `package.h` / `State_SuperMimic.{h,cpp}`；而未纳入镜像的 `main.cpp` 已不可查，
> 第 1 条只能按本节描述复现（重新拉 `unitree_rl_lab` / `G1_deploy` 时请先验证）。

1. **`main.cpp` 缺 `#include "State_SuperMimic.h"`**：注册靠 `REGISTER_FSM` 宏在**每个包含该头文件的 TU** 生成静态注册器；
   `src/*.cpp` 被编进**静态库**，main 里没有任何符号引用该状态的目标文件 → 链接器会丢弃它 →
   运行期 `CtrlFSM` 抛 `FSM: Unknown FSM type`。之前只测了 `g1_ctrl --help`，正好不触发。
2. **低电平超时只在 `enter()` 查一次**（BeyondMimic 是每循环查）：DDS 掉线后会拿陈旧 q/dq/IMU 继续推理并发布；
   `set_timeout_ms(100)` 设了但没被后续使用。属安全缺口。
3. **`supermimic_offline` 只输出 `action[0..1]` / `target[0..1]`**，29 个关节只验 2 个，撑不起「换序会暴露」的说法。
4. **文档漂移**：`supermimic_patch/README.md` 指向已不存在的 `models/deploy_velocity_v1/policy_velocity.onnx`
   并说要手改 CMake（实际已改）；`core.h` 默认 `VelocityClip` 仍是 −0.1 而包里是 −0.3；runbook 记的 head 已落后。

---

## 6. 数据资产（保留在 `datasets/`，未随本次清理删除）

| 集合 | clips | 时长 | 说明 |
|---|---|---|---|
| `walk_only/npz` | 63 | 33.2 min 直行 + 2.6 转向 + 0.75 后退 + 0.44 起步 + 0.25 站立 = **37.2 min** | 训练集，111,692 帧 @50 Hz，29.4 MB，63/63 sha256 通过 |
| ↳ 来源 `walk_gapfill` | 30 | 33.1 min | UMR 重定向 LAFAN1/HDM05，用于补直行缺口；触地质量 0/30 有问题 |
| ↳ 来源 `g1_ase_45` 的 walk 类 | 33 | 4.2 min | UMR 重定向 ACCAD；原始 45 条含 run/跳跃 |
| `lafan1_g1` | 71 | 254.6 min | **本工作区为空目录**（原始 junction 指向 `E:\G1\datasets`），且接地质量不合格（走段触地 0.4%、5 条骨盆塌陷）|

格式契约：`joint_pos / joint_vel / root_pos_w / root_quat_w (wxyz) / root_lin_vel_w / root_ang_vel_w / joint_names`
+ `fps`，关节顺序 = mjlab G1 29-DoF 顺序。`packed/` 是派生物（`motion_ends.npy` 切段）。

接地修复的有效结论（重定向换机器人时会重踩）：**rolling 0.3 s 局部最低脚底**是唯一有效方案；
GMR 的 `human_scale ×0.89` 与 `offset_to_ground` 都被实测证否。

---

## 7. 复用指引：换机器人要重写什么

| 组件 | 换机器人时的可复用性 |
|---|---|
| `supermimic/`、`mjlab_research/` | ✅ 框架与表示/损失/训练调度与机器人无关，只需新机器人在 mjlab 里有 asset + tracking 任务配置 |
| `cloud/` | ✅ 平台入口、bootstrap、payload 分发基本可原样用（venv 放工作区外、清 PYTHONHOME、mp4 镜像成 `.pt` 三条约束别忘）|
| `datasets/tools/` 18 个脚本 | ⚠️ 流程可复用，但**脚底 geom / 关节序 / 膝踝阈值全部绑死 G1 MJCF**，需重参数化 |
| `tools/export_supermimic.py` + `supermimic_ckpt.py` | ⚠️ 「无 torch 解析 ckpt + 手搓 ONNX + 折进 normalizer」这套思路通用；但 `REP_STATE_DIM=68`、`GOAL_DIMS`、`ACTION_DIM=29`、`ACTION_SCALE=0.5` 全是硬编码 |
| `tools/g1_robot_constants.py` | ❌ 纯 G1（kp/kd 公式、4 种电机族、MJCF 限位、SDK 映射）|
| `deploy/` | ❌ G1 29-DoF 机载控制器；FSM 框架与 DDS 层可参考，`core.h`/`package.h`/`State_*` 要重写 |
| `models/` | ❌ G1 权重，与机器人强绑定 |

---

## 8. 本次清理记录（2026-11-30）

**删除**（12 个根/doc 文件 + `replay_out/` 51 个文件，共约 57.5 MB）：

- 根目录：`MUJOCO_LOG.TXT`、`run_payload.json`、`tid.txt`、`README.md`、`.gitignore`、`.gitattributes`、`archive_log.ps1`、`sample_metrics.ps1`
- `docs/`：`supermimic_deploy_plan.md`、`supermimic_deploy_status.md`、`supermimic_real_robot_runbook.md`、`supermimic_velocity_limits.md`
- `replay_out/`：全部（`g1_velocity_replay/`、`deploy_onnx_release/`、`supermimic_deploy_onnx/`、`supermimic_velocity_limits/`、`velocity_limits_release/` 与根下 mp4/`.pt` 镜像/`.csv`）

**保留**：`models/`、`tools/`、`datasets/`、`deploy/supermimic_patch/`、`czy/`、`supermimic/`、`mjlab_research/`、`cloud/`、`archive/`。

早前已由本人手动删除：全部 `.git`、`monitor_*.ps1`、`monitor_replay_*.log`、`metrics_TASK_*.csv`、
`cloud_training_eval.md`、以及 **`deploy/G1_deploy/` 整目录**（209 文件 / 60.7 MB，含其 `.git`）。

---

## 9. 平台任务索引（留作复盘线索）

| 任务 | 类型 | 结果 |
|---|---|---|
| `TASK_20261124_156` / `_226` | 早期训练 | 已消耗约 5.6 GPU-h ≈ 32 单位 |
| `TASK_20261126_328` | 训练（续）| iter 7404 → 9999，`iter_s` 1.00 → 0.93，reward 42.95 → 44.86 |
| `TASK_20261126_508` | 训练（新）| 从 0 重新开始，2.33 → 1.89 s/it |
| `TASK_20261127_485` | 回放（部署 ONNX）| 4 段 mean_speed 0.011 / 0.409 / 0.696 / 0.139 |
| `TASK_20261130_047` | 回放（三轴限速）| 18 s/轴，resets 0，见 §3 |