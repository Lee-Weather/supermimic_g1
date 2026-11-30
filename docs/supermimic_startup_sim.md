# 在 MuJoCo 里完整走一遍真机启动流程

脚本：`tools/sim_startup_sequence.py`　视频：`replay_out/startup_sequence_release/startup_sequence.mp4`
（20.5 s / 1025 帧 / 640×480 / 50 fps，左上角实时显示状态、按键、CMD/ACT、z、倾角）

这不是换个姿势跑策略，而是**按 `State_*` 的 FSM 原样重演**一遍操作流程，用的都是部署包和
FSM 配置里的真值，不是脚本里另写一套常数：

| 环节 | 复刻方式 |
|---|---|
| 状态 | `Passive` → `FixStand` → `SuperMimicVelocity` → `Passive` |
| 按键 | `-` → `L2+↑` → `L2`(2 s) + `→` → `L2+B` |
| 增益 | `Passive` kp=0/kd=3；`FixStand` 取 `supermimic_velocity.yaml` 的 kp/kd；策略态取 `deploy.yaml` 的 kp/kd |
| FixStand 目标 | `qs[1]`（== `entry_pose`），起始点用"进态瞬间的实测姿态"，对应 C++ 里 `qs_[0]=q0` |
| 接管校验 | 逐关节比对 `entry_pose`，超过 `max_start_error`(0.6 rad) 就拒绝 → 退回阻尼（与 C++ 的 `stop()` 同义） |
| 动作映射 | `q_des = default + action_scale[j]·a[j]`，再关节限位 + 8 rad/s 速率限幅 |
| 观测 | `[z, g_b, v_b, w_b, qj, vj] + [vx,vy,wz]`，与 `supermimic::Core::observe` 一致 |
| 吊装 | 骨盆按指令高度**运动学固定**（绳+吊架），接管瞬间释放（等价于"下放时保持张力、接管前松带"） |

## 时间线（本次运行实测）

| 阶段 | 时间 | 状态/按键 | z | 倾角峰值 | CMD→ACT |
|---|---|---|---|---|---|
| ① 吊着 | 0–1.0 s | Passive，`-` | 0.86 | 0.0° | — |
| ② 下放+起身 | 1.0–4.2 s | FixStand，`L2+↑` | 0.86→0.76 | 0.0° | — |
| ③ 站稳保持 | 4.2–7.8 s | FixStand，`L2` 2 s | 0.76 | 0.0° | — |
| ④ 接管 | 7.8 s | `→`，校验通过（最大偏差 **0.000 rad**） | 0.75–0.78 | 5.6° | 0 |
| ⑤ 起步 | 9.8–11.8 s | 摇杆 vx 0→0.3 | 0.76–0.77 | 8.6° | 0.15 → 0.03 |
| ⑥ 走 | 11.8–14.8 s | vx 0.3 | 0.75–0.79 | 11.1° | 0.30 → **0.19** |
| ⑦ 减速 | 14.8–17.5 s | vx 0.3→0 | 0.76–0.81 | 22.3° | 0.15 → 0.10 |
| ⑧ 停住 | 17.5–18.5 s | cmd 0 | 0.79 | 4.6° | 0 |
| ⑨ 退出 | 18.5–20.5 s | `L2+B` | 0.79→0.17 | 92° | 阻尼、吊架外松塌 |

退出阶段倾角 92°、z 掉到 0.17 m 是**预期行为**：`damping()` 只卸力（kp=0/kd=3），没有吊带就会塌，
这正是手册里"阻尼不承重、首测必须吊装"的可视化。

## 这个仿真能证明什么、不能证明什么

**能证明**：FSM 顺序、按键、增益切换、FixStand 插值、接管校验、观测拼装、动作缩放/限位/速率限幅
这些链路串起来是通的，接管瞬间没有目标跳变（校验误差 0.000 rad，因为 FixStand 的终点和
`entry_pose` 是同一个姿态）。

**不能证明**：真机行走质量。本机手搭场景在低速时**明显欠速**（cmd 0.3 → 实测 0.19 m/s），
和 mjlab 训练环境（cmd 0.4 → 0.409 m/s）差在接触/驱动细节上；行走性能以云端回放和真机为准。

## 想看"没有吊装会怎样"

```bash
python tools/sim_startup_sequence.py --no-gantry --out replay_out/startup_no_gantry.mp4
```

第一秒 Passive 就会直接塌到地上，后面的 FixStand 也起不来——呼应手册第一条：**先吊装**。

## 常用参数

```bash
--profile gentle|full     # gentle: 0→0.3→0；full: 0→0.2→0.4→0（本机场景会在减速段摔）
--top-speed 0.3           # gentle 的峰值速度
--no-gantry               # 关掉吊架
--no-overlay              # 不画叠加文字
```

输出：`startup_sequence.mp4` + 同名 `_states.csv`（逐帧状态/按键/cmd/act/z/tilt）。