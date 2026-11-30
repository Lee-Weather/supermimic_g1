# SuperMimic 真机测试流程（G1 EDU U2 · 29 DoF）

一句话：**吊起来 → 拉 `czy_mimic` → 编译 `g1_ctrl` → 跑包检查 → `L2+R2` 进调试 → 起控制 →
`L2+↑` 站好 → `L2` 两秒再 `→` 进策略 → 左摇杆慢慢推 → 出事按 `L2+B`。**

第一次务必全程吊装、脚能踩地。**阻尼（`L2+B`）只是卸力，扶不住机器人。**

---

## 0. 现状速查

| 项目 | 值 |
|---|---|
| 代码仓库 | `git@github.com:weilai-robot/G1_deploy.git`，分支 **`czy_mimic`**，当前 head `908605e` |
| 部署包 | `deploy/robots/g1_29dof/config/policy/supermimic/v1/`（`exported/policy.onnx` + `params/`） |
| FSM 配置 | `deploy/robots/g1_29dof/config/supermimic_velocity.yaml` |
| 指令文件 | `deploy/robots/g1_29dof/config/velocity_cmd.yaml`（摇杆回中时才用） |
| ONNX 接口 | 单输入 `obs[1,71]` = `[vx,vy,wz]` + 68 维 `rep_state` → 单输出 `actions[1,29]` |
| 部署量程 | **`vx[-0.3, 0.8]`、`vy[±0.2]`、`wz[±1.2]`**（2026-11-30 二次收紧） |
| 动作映射 | `q_des = default_joint_pos + action_scale[j] * action[j]`，`action_scale = 0.25*effort/kp`（腕 pitch/yaw 只有 0.0745） |
| 编译状态 | 已在 x86_64 Ubuntu 20.04 / GCC 13 上编译+链接通过（含 `g1_ctrl`），并已上真机跑通 |
| 现场修复 | `main.cpp` 补 `#include "State_SuperMimic.h"`、`enter()` 里初始化看门狗时间戳、`policy_dir` 与 manifest 哈希（换行无关）——见 `8f631b3` |
| 严重修复 | 动作缩放必须是 per-joint `0.25*effort/kp`；原先写成全局 0.5，导致腕 pitch/yaw 放大 6.7×（手腕乱甩） |

---

## 1. 拉代码

```bash
cd ~/G1_deploy            # 没有就 git clone https://github.com/weilai-robot/G1_deploy.git
git remote set-url origin https://github.com/weilai-robot/G1_deploy.git
git fetch origin czy_mimic
git switch czy_mimic
git pull --ff-only origin czy_mimic
git log -1 --oneline      # 期望 908605e fix(supermimic): joystick reference must be non-const
```

确认文件都在：

```bash
ls deploy/include/supermimic/                                   # core.h package.h
ls deploy/robots/g1_29dof/src/State_SuperMimic.cpp
ls deploy/robots/g1_29dof/config/supermimic_velocity.yaml
ls deploy/robots/g1_29dof/config/policy/supermimic/v1/{exported,params}
```

## 2. 编译

```bash
cd ~/G1_deploy
bash tools/build_g1_deploy.sh              # SDK 在 /usr/local
# SDK 在 /opt 时：
UNITREE_SDK_PREFIX=/opt/unitree_robotics bash tools/build_g1_deploy.sh
```

⚠️ 仓库里 `deploy/tools/beyondmimic_offline.cpp` 在 GCC 13 下会报
`‘begin’/‘end’ was not declared`（缺 `<iterator>`，不是本次改动引入的），会让默认全量构建失败。
两种处理：

```bash
# a) 只构建控制器和离线对拍工具
cmake --build deploy/robots/g1_29dof/build --target g1_ctrl --target supermimic_offline -j4
# b) 或给那个文件补上 #include <iterator> 再全量构建
```

编译产物：

```text
deploy/robots/g1_29dof/build/g1_ctrl              # 主控制器
deploy/robots/g1_29dof/build/supermimic_offline   # 无硬件对拍工具
```

自检（不动机器人）：

```bash
./deploy/robots/g1_29dof/build/g1_ctrl --help
ldd ./deploy/robots/g1_29dof/build/g1_ctrl | grep 'not found' || echo "依赖 OK"
```

## 3. 部署包检查（不动机器人）

```bash
cd ~/G1_deploy
python3 tools/check_supermimic_package.py \
  deploy/robots/g1_29dof/config/policy/supermimic/v1
```

期望最后一行：

```text
[PASS] package OK for the C++ loader (onnx 23.0 MB, parity 3.5e-06)
```

它会校验 sha256（防半拷贝）、格式标签、71/3/68 维、`action_scale_mode=per_joint` 且 `action_scale == 0.25·effort/kp`、`entry_pose` 29 个值、
恒等 `sdk_indices`、三条运动学链，以及**部署量程是否仍在训练范围内**。
任何一条 FAIL 都别往下走——C++ 侧同样会拒绝加载。

## 4. 机器人准备

1. **吊装**：吊带吃力，脚能踏实地面但摔不倒。
2. 遥控器 `L2 + R2` 进开发/调试模式；确认机身内置运动控制**不再发包**。
3. 找内部网卡（`192.168.123.x`）：

```bash
ip -br -4 addr
G1_NET=<实际网卡名>          # 常见 eth0，但不一定
```

## 5. 启动控制器

```bash
cd ~/G1_deploy/deploy/robots/g1_29dof
./build/g1_ctrl --network "$G1_NET" --domain 0 \
  --config config/supermimic_velocity.yaml --log
```

正常日志（三行关键）：

```text
Connected to robot.
SuperMimic loaded: obs 71 (goal 3 + rep 68), 29 actions, clip vx[-0.30,0.80] vy[-0.20,0.20] wz[-1.20,1.20], command file .../config/velocity_cmd.yaml
FSM: Start Passive
```

到 `FSM: Start Passive` 就是**阻尼态**，策略没跑。此时机器人会软塌在吊带上。

## 6. 遥控器流程

| 按键 | 状态 | 说明 |
|---|---|---|
| `L2 + ↑` | `FixStand` | 3 s 从当前实测姿态线性插值到**入口站姿**（训练数据关节角均值），然后保持 |
| （等 2–3 s） | — | 双脚平踩、让腿式里程计拿到有效接触；悬空或半悬空会让 `v_b` 估计失真 |
| `L2` 按住 2 s，再按 `→` | `SuperMimicVelocity` | 策略接管，50 Hz。此时 `vx=0`，应当**原地站住** |
| `L2 + B` | `Passive` | 任何时刻退回阻尼 |

进策略时有一道**距离校验**：逐关节比对当前姿态与包里的 `entry_pose`，任一处偏差 > `0.6 rad`
就拒绝启动，并打印是哪个关节差多少。所以必须先用 `FixStand` 站稳。被拒绝时日志长这样：

```text
SuperMimic stopping: Joint 3 is 0.83 rad from the entry pose (limit 0.6); reach FixStand first
```

## 6.5 入口站姿：手臂为什么不再"张开"

`FixStand` 的目标姿态来自 `supermimic_velocity.yaml` 的 `qs[1]`（29 维；`qs[0]` 是占位，进态时
被实测姿态覆盖），现在是**策略的零动作姿态** `default_joint_pos`（mjlab 的 KNEES_BENT keyframe）：
肩 roll ±0.2、肘 0.6、髋 pitch −0.312、膝 0.669、踝 pitch −0.363。

理由：
1. 视觉上是自然站姿（肘 34°、手臂贴身）；
2. `q_des = default + scale·a`，进态瞬间 a≈0 时目标就等于当前姿态，**没有跳变**；
3. 仍在训练分布内（膝 0.669 ≈ +0.85σ）。

**早期版本是用训练数据均值，所以会"张开双臂"**：63 条行走/跑步片段里手臂本来就偏外——
左肩 roll 均值 +0.459（p95 +1.107）、右肩 −0.499、肘 +1.06 rad，即平均外展 26°、肘弯 61°。
那是"摆臂幅度的平均"，不是任何人站着的姿势。

`deploy.yaml` 的 `entry_pose` 与 `qs[1]` 由同一份 `default_joint_pos` 生成、逐关节相同
（最大差 0.0）。进态时会逐关节比对，任一处偏差 > 0.6 rad 就拒绝启动并指出是哪个关节。

要换姿态（别手改 yaml）：

```bash
python3 tools/export_supermimic.py --entry-pose default|mean
python3 tools/gen_fsm_config.py  --entry-pose default|mean|clip
```

## 7. 给速度（摇杆，和行走控制器同一套映射）

| 摇杆 | 轴 | 满杆输出 |
|---|---|---|
| 左摇杆 上下 `ly` | `vx` 前后 | +0.8 / −0.3 m/s |
| 左摇杆 左右 `lx` | `vy` 侧移 | ∓0.2 m/s |
| 右摇杆 左右 `rx` | `wz` 转向 | ∓1.2 rad/s |

`Axis` 自带 1% 死区、3% 平滑，所以轻碰不会抖。摇杆**回中**时（三轴和 < 0.02）才会读
`config/velocity_cmd.yaml`，台架测试没有手柄时用：

```bash
printf 'vx: 0.2\nvy: 0.0\nwz: 0.0\n' > config/velocity_cmd.yaml   # 10 Hz 内生效
```

### 分段推进（每档 10–15 s，稳了再下一档）

| 阶段 | 指令 | 仿真实测 | 现场要看的 |
|---|---|---|---|
| 1 | 0（进态后不动） | 0.01–0.05 m/s | 有没有缓慢前移（里程计漂移的直接症状） |
| 2 | `vx = +0.2` | 跟得很好 | 步态是否自然、脚是否打滑 |
| 3 | `vx = +0.4` | 跟得很好 | 膝/踝有无明显抖动（仿真无伺服延迟，真机会抖） |
| 4 | `vx = +0.6` | 基本能跟 | 开始出现小跑？ |
| 5 | `vx = +0.8` | 0.8 指令实测约 0.92（+15%，云端 0.6 时跟得最准） | 量程顶，随时准备收杆 |
| 6 | 回 0，再 `L2 + B` | — | 记录停下来的距离 |
| 7 | `wz = ±1.2`（单独一轮） | 1.0 rad/s 实测 0.71 rad/s、5 s 转 200°、漂 0.23 m | 转向顺不顺、收杆后能不能稳住 |
| 8 | `vy = ±0.2`（单独一轮，谨慎） | **+0.2 → +0.39、−0.2 → −0.28（过冲）** | 推一点就会超意图，别久用 |
| 9 | `vx = −0.3`（**最后，且只点一下**） | **发散**：3 s 倒退 1.49 m + 侧偏 0.77 m | 手放 `L2+B` 上，看到异常立刻退 |

负 `vx` 虽然在训练范围内，但闭环实测会发散，这就是最后才测、且只点一下的原因。

## 8. 每轮要记录的东西

- 终端日志里有没有 `SuperMimic stopping: ... (clipped N targets)`；`clipped` 涨说明目标在撞
  关节限位或 8 rad/s 速率限幅。
- **实际速度**：卷尺量 5 s 走的距离 / 5，和指令比（期望真机比仿真略低）。
- 站住时是否缓慢前移 → 里程计漂移。
- 摔倒/异常前的最后 2 s 现象（打滑？抖？侧倾？）。

## 9. 收尾

```bash
# 正常退出：Ctrl+C，程序会先发阻尼再退出
```

然后按固件手册把机器人退回零力矩/正常模式。

## 10. 常见问题对照

| 现象 | 原因 / 处理 |
|---|---|
| 加载时报 `Deploy velocity clip exceeds the trained command range` | `params/deploy.yaml` 的 clip 被改到训练范围外，改回去或重新导出 |
| `... is X rad from the entry pose` | 当前姿态不在入口站姿附近，先 `L2+↑` 站稳 2–3 s 再切 |
| 进态后手腕/小臂乱甩、扭曲 | 部署包 `action_scale` 不是 per-joint（尤其腕 pitch/yaw 应为 0.0745）。跑 `check_supermimic_package.py` 会报 FAIL |
| 进态瞬间机器人往前扑 | 入口姿态没到位（提前切了），或吊带太松导致脚没踩实 |
| 走起来越走越偏一侧 | 里程计漂（`v_b` 无外部修正），属已知限制，短时使用 |
| 一给负 `vx` 就加速后退/侧滑 | 已知发散区间，立即 `L2+B` |
| 转向时线速度明显增加 | 转向权重偏大，降 `wz` 到 ±0.8 试 |
| 编译报 `begin/end was not declared` | 见第 2 步，用 `--target g1_ctrl` 绕开 |

## 11. 还没验证过的事（上机前必须清楚）

1. **C++ 只在 x86_64 服务器上编译通过**，机载 ARM 上编译/运行还需现场确认（ONNX Runtime
   要用 aarch64 版本，构建脚本会自动下载）。
2. **`v_b` 来自腿式里程计**（IMU + 编码器，假设至少一只脚不打滑），训练时用的是**真值速度**
   —— 这是最大的 sim2real 未验证项。
3. **`supermimic_offline` 还没有和 Python 端对拍过**（缺一份 68 列快照 CSV）。
4. 入口姿态来自训练数据均值，真机上是否符合直觉需要现场看；不合适就改
   `tools/gen_fsm_config.py` 重新生成 `qs`。
5. 阻尼不承重：`L2+B` / 超时 / 倾角超限都只卸力，**吊装是唯一保护**。
