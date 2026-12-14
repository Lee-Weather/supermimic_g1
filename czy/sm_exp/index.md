# SuperMimic 实验索引（F1）

实验正文分为[第一卷（首次接入至 4.41s）](exp_sm_f1.md)与[第二卷（4.5 起）](exp_sm_f1_v2.md)。后续实验在第二卷续写。

F1 接入的工程事实（关节序、常量、数据契约、四个 gate）见 `../../docs/f1_onboarding.md`。
G1 时代的历史见 `../../archive/g1_supermimic_archive.md`，不在此重写。

## 索引

| 编号 | 日期 | 目标 | 运行状态 | 技能结论 | flux taskId | 账号 | 训练提交 |
|---|---|---|---|---|---|---|---|
| [exp_sm_f1_1](exp_sm_f1.md#exp_sm_f1_1) | 2026-11-30 | F1-29 首次接入：资产/数据/常量就位，跑通 preflight 与 30k 训练 | 已完成待回放 | 待回放验收（`#116` 穿地毒片段致平均存活 235 步） | `TASK_20261130_239`（前一次 `TASK_20261130_217` 失败） | limxeea21ezy989z@maxxspace.com | `f1@d5a0d42` |
| [exp_sm_f1_2](exp_sm_f1.md#exp_sm_f1_2) | 2026-12-01 | 清洗 97 条纯净行走集 + `ls_iterations=40` + 2048 envs × 50k，解决存活偏短问题 | 失败（训练中途强杀） | 中途 4.67k 已达 `rew=43.39 / epLen=500`（已留 `0004000`） | `TASK_20261201_088` | limxeea21ezy989z@maxxspace.com | `f1@db408ce` |
| [exp_sm_f1_2.1](exp_sm_f1.md#exp_sm_f1_2_1) | 2026-12-01 | 同 97 条集与 `ls_iterations=40`，回调 `1024 envs × 50k` 防容器强杀（每日志 200 轮存盘） | 已测试 | **达标**（6/6 零摔倒，`err_body 1.7–3.1cm`，人工验收通过） | `TASK_20261201_194`（回放 `TASK_20261201_215`） | limxeea21ezy989z@maxxspace.com | `f1@ae324d3`（回放 `e40aabf`） |
| [exp_sm_f1_3](exp_sm_f1.md#exp_sm_f1_3) | 2026-12-01 | F1 速度控制多任务（`motion 0.5 / velocity 0.5`，`conservative` 范围，1024 envs × 80k） | 已测试 | **部分达标**（9/9 零摔倒，站/前进/转向/走转极准；后退与侧移因边界 clamp 堆积过冲 1.7–2.7×） | `TASK_20261201_233`（回放 `TASK_20261202_058`） | limxeea46n37enkn@maxxspace.com | `f1@482d830`（回放 `4d1b415`） |
| [exp_sm_f1_4](exp_sm_f1.md#exp_sm_f1_4) | 2026-12-02 | `walk_pure_v0`（80 条纯净集）+ 第一层真机辨识参数 + `f1_walk` 放宽三轴速度范围，双槽位 1024 × 80k | 已测试 | **达标（待人工审片落签）**：24/24 本地闭环零摔倒，后退/侧移过冲彻底根治（`-0.3→-0.29`, `-0.6→-0.60`, `±0.4→+0.44/-0.41`, `+1.0→+1.00`） | `TASK_20261202_517`（本地闭环验收） | limxeea46n37enkn@maxxspace.com | `f1@fa444d4` |
| [exp_sm_f1_4.1](exp_sm_f1.md#exp_sm_f1_4_1) | 2026-12-04 | `walk_pure_v0.1`（103 条慢走增强集）+ **第一层真机参数辨识** + 收紧 `f1_walk` 命令噪声 `(0.08,0.05,0.20)`，双槽位 1024 × 80k | 已测试 | **达标（待人工审片）**：19/19 本地闭环零摔倒；`0.20→+0.209`、`0.40→+0.366`、`0.60→+0.555`、`0.80→+0.786` 慢走线性度彻底打通 | `TASK_20261204_125`（前次 `823` 卡死、`1070` 平台归档故障） | limx116faqryiwoj@euploading.com | `f1@50bc917` |
| [exp_sm_f1_4.1r](exp_sm_f1.md#exp_sm_f1_4_1r) | 2026-12-04 | **真机观测模式（`proprio`，`H=5`，彻底去掉 `z`/`v_b`）** + `walk_pure_v0.1` + 第一层真机辨识 + 低噪声 `f1_walk`，双槽位 1024 × 80k | 已测试（含真机实测） | **达标（真机跑通）**：本地 19/19 零摔倒、`err_joint=0.3451` 创新低；真机 `real_data128` Run 2（20 s 前进减速）与 Run 6（17.2 s 双向转向）零摔倒，暴露初始 pitch 偏置与脚踝/腰部边界问题 | `TASK_20261204_126`（前次 `1069` 平台未归档模型） | limx116faqryiwoj@euploading.com | `f1@50bc917` |
| [exp_sm_f1_4.2](exp_sm_f1.md#exp_sm_f1_4_2) | 2026-12-09 | **硬地面真机鲁棒版**：5 项物理 DR + `SimContext 101D` + 脚踝耦合/腰部可微软约束 + 回合 IMU 静态偏置 + 因果 `0~1` 步延迟 + 想象期抗推 + `vy` 噪声 `0.03` | 已测试（80k + 60 段压测 + `real_data1210` 硬地面真机实测） | **部分达标（真机行走稳/省力胜 `4.1r`，步态与起停待 `4.3` 回调）**：仿真 19/19 与 60/60 压测全零摔倒；真机 `real_data1210` 2/2 完整走完 5 s 前进（`tilt ≤ 8.4°`、下肢峰值冲击降 30–35%、行走腰滚 `≤ 0.173`），但暴露第一步拖地、低净空偏急步态与停稳未完全站住 | 云端服务器 `117.50.217.202:23` | 独立云端 RTX 4090 | `f1@1e468bd` |
| [exp_sm_f1_4.3](exp_sm_f1.md#exp_sm_f1_4_3) | 2026-12-10 | **硬地面步态与起停回调版**：彻底移除静止帧水平速度惩罚、回调脚踝/腰部边界权重与 DR 强度（保留 `pitch=3.5°` 非对称 IMU 偏置）、补齐 RT 仿真 4 项步态硬门禁 | 80k 训练、仿真、[3 次真机测试](exp_sm_f1.md#real_data1211) | 零速前倾、脚跟离地。第 1、3 次下肢保险丝烧毁，第 2 次下肢反馈冻结，原因待查 | 云端服务器 `117.50.217.202:23` | 独立云端 RTX 4090 | `f1@5c8a925` |
| [exp_sm_f1_4.4s](exp_sm_f1.md#exp_sm_f1_4_4s) | 2026-12-11 | **低速增强合包版**：`walk_pure_v0.2s`（201 条 = `walk_pure_v0.1` 103 + `slowly_walk_v0` 98，88,418 帧）+ 收紧 `f1_walk` 命令噪声 `(0.05,0.03,0.15)`，沿用 `4.3` 鲁棒配方 | 90k 训练、仿真、[2 次真机测试](exp_sm_f1.md#real_data1211) | 部署版 4.4 等待 5 s 时上身前倾峰值 33.4°。缩至 0.5 s 后起步改善，回零后前倾再达 32.6° | 云端服务器 `117.50.217.202:23` | 独立云端 RTX 4090 | `f1@2fc0950` |
| [exp_sm_f1_4.41s](exp_sm_f1.md#exp_sm_f1_4_41s) | 2026-12-11 | **风格统一低速增强版**：`walk_pure_v0.3s`（201 条 = `walk_pure_v0.1` 103 + 风格对齐 `slowly_walk_v1` 98，88,418 帧）+ 跨 clip 速度滑窗修复（14.2%→0%）+ 噪声回归 `(0.08,0.03,0.20)`，不加权 90k | 已加入部署列表，[RT 仿真 27 组](exp_sm_f1.md#rt_441s_deploy)，未上机 | 四项步态检查 27/27 通过。无额外偏置时 0.60 m/s 指令下，等待 5 s 平均 0.129 m/s，改等 0.5 s 后平均 0.501 m/s。0.25 m/s 仍难以持续行走 | 云端服务器 `117.50.217.202:23` | 独立云端 RTX 4090 | `f1@e26b9d2` |

### 第二卷 · 4.5 起

- [4.5 实验记录](exp_sm_f1_v2.md#exp_sm_f1_4_5)　2026-12-12 完赛，12-14 完成四组（`W0 / WS / WL / WSL` × `40k / 80k`）全套 18 项离线标准验收。**`WS-40k` 综合最佳**（18/18 零保护且唯一全项 `0 ms` 超 100 N·m，首步 `+0.09 mm` 零拖尖，60 s `0.519 m/s` 无停顿，压力 3/5 PASS），`40k` 全线优于 `80k`。[详细方案](exp_sm_f1_4.5_plan.md) · [48 场基准](artifacts/rt_45_reference_20261212/summary.csv)

### 训练前压力测试

- [2026-12-12 · 髋膝有效输出比例与双踝 Pitch 偏移](exp_sm_f1.md#rt_overload_range)　`4.3 / 4.4 / 4.41s` 共 264 场 MuJoCo 闭环，覆盖 0.58、正负踝偏移、八关节负载和站立交接。[复跑说明](rt_overload.md)

## 账号与项目

| 项 | 值 |
|---|---|
| 平台 | Flux / Gradmotion（`https://internal.limxdynamics.com/dev-api`） |
| 账号 | `limxeea21ezy989z@maxxspace.com`（`exp_sm_f1_1`–`2.1`，余 ~5.2 元）；`limxeea46n37enkn@maxxspace.com`（`exp_sm_f1_3`–`4`）；`limx11672os84ufj@euploading.com`（12-03 平台故障）；`limx116faqryiwoj@euploading.com`（12-04 `4.1` / `4.1r` 重跑，满额 50 元） |
| 项目 | `PRO_20261127_003`（`limxeea21ezy989z`）；`PRO_20261201_032`（`limxeea46n37enkn`）；`PRO_20261203_049`（`limx11672os84ufj`）；`PRO_20261204_010`（`limx116faqryiwoj`“F1 SuperMimic”） |
| 算力 | `ESKU000001` = 1×4090D 24G / 5.76 单位/h，`gpuNum=1` |
| 镜像 | `BJX00000093` / `V000136`（Ubuntu 24.04 系，裸机；bootstrap 自建 Python 3.13 venv） |
| 代码 | `https://github.com/Lee-Weather/supermimic_g1.git`，分支 `f1`；`main` 保持 G1 原样 |

## 提交对照

| SHA | 内容 | 体量 |
|---|---|---|
| `b2dc38a` | F1 接入首提交：资产、task 配置、cloud 入口、tools、docs、147 条数据集 | 235 文件 / 65.03 MB 原始 / ≈40 MB 传输 |
| `d5a0d42` | preflight 修正：list/tuple 比较、goal 维度由猜测 700 改为实测 670（降级为 WARN） | 1 文件 |
| `ab97476` | 更新 F1 `.gitignore`/`.gitattributes`、纳入 `czy/sm_exp/*.md` 与 G1 归档、清理 G1 历史产物 | 78 文件 |
| `db408ce` | F1 数据集清洗至 97 条、补逐条物理硬门禁、`ls_iterations=40`、回填 `exp_sm_f1_1` 结项 | 58 文件 |
| `e40aabf` | 归档 `models/f1_walk_50k_20261201/`、增强 `replay_headless.py --clip-indices` 与回放跳过冒烟 | 10 文件 |
| `482d830` | `exp_sm_f1_2.1` 达标落签（用作 `exp_sm_f1_3` 训练基线） | 2 文件 |
| `4d1b415` | 归档 `models/f1_walk_velocity_80k_20261201/` 与速度回放脚本更新 | 6 文件 |
| `fa444d4` | 新增 `walk_pure_v0`（80 条纯净集）、第一层真机辨识 PD/摩擦/阻尼、`f1_walk` 速度范围及本地回放/审片工具 | 90 文件 / ~16 MB |
| `5f9b529` | 新增 `walk_pure_v0.1`（103 条 = 80+17+6 慢走增强纯净集）、收紧 `f1_walk` 命令噪声至 `(0.08,0.05,0.20)` | 116 文件 |
| `50bc917` | `cloud/launch.py`、`bootstrap.sh` 与本地回放器补齐真机 `proprio + history_length` 模式；同步新增二阶段 `run_plus_v0.1`（47 条） | 56 文件 |
| `1e468bd` | `exp_sm_f1_4.2` 硬地面真机鲁棒版：5 项 F1 物理 DR + `SimContext 101D` + 脚踝耦合/腰部可微软约束 + 回合 IMU 静态偏置 + 因果延迟 + 想象推扰 + `vy` 噪声 `0.03` | 12 文件 |

## 共享说明

- **提交跟着任务走**：每个训练任务必须在 §4/索引里写清它实际用的 SHA；回放用另一个提交时另记。
- **失败的任务不能重跑**（平台返回“任务状态不可运行”），必须新建任务换 `taskName`。
- **每个新 pod 都重跑 bootstrap**（约 30–40 min），其中 preflight 与 20 iter 冒烟会自动执行；
  F1 的冒烟对象由 `SMOKE_TASK` 决定，`cloud/launch.py` 会按 `--task-id` 设置。
- 驱动 12.2 的镜像会让 mujoco-warp 打印 `CUDA Graphs disabled`，记 `it/s` 时注明。
- 记录里只写账号邮箱；不写 API key / token / 签名下载地址。
