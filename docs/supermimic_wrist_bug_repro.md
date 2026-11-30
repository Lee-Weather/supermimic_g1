# 复现真机"手腕/小臂乱动"：把动作缩放故意写成全局 0.5

目的：验证"动作缩放写错"这个根因能不能**在 MuJoCo 里复现真机的现象**。做法是把部署包换回
错误的全 0.5 缩放，其它条件（同一个 ONNX、同一套观测公式、同一个 MJCF、同一个出生姿态、
同一条零速度指令）完全不变。

复现命令：

```bash
# A) 正确：per-joint 缩放（0.25*effort/kp）
python tools/replay_supermimic_mujoco.py --spawn entry --phases '500@0,0,0' --out replay_out/wrist_ok.mp4

# B) 错误：全 0.5（真机上的那个 bug）
python tools/replay_supermimic_mujoco.py --spawn entry --force-action-scale 0.5 \
  --phases '500@0,0,0' --out replay_out/wrist_bug05.mp4
```

`--spawn entry` 让机器人从 `deploy.yaml` 的 `entry_pose`（FixStand 的站姿目标）起步，
也就是模拟"FixStand 站稳 → 切进策略"的那一刻；指令保持 0。

## 结果：现象对得上

| 指标（10 s 站立） | 正确 per-joint | 错误 flat 0.5 | 倍数 |
|---|---|---|---|
| 腕目标离默认姿态最大偏差 | 0.15 rad | **3.46 rad** | 23× |
| 腕目标顶到关节限位的步数 | 6 | **1560** | 260× |
| 腕目标 vs 实际角度最大缺口 | 0.05 rad | **1.94 rad** | 39× |
| 左腕 pitch 行程 | 0.13 rad | **2.59 rad** | 19.5× |
| 左腕 yaw 行程 | 0.21 rad | **3.23 rad** | 14.7× |
| 右腕 yaw 行程 | 0.09 rad | **1.62 rad** | 18.6× |
| 腕 roll 行程 | 0.11 rad | 0.83–0.94 rad | 7–8× |
| 结局 | 站住（z 0.79 m，0.012 m/s） | **摔倒（z 0.08 m，位移 1.27 m）** | — |

错误模式下腕 pitch/yaw 的实测范围正好顶在 **±1.61 rad**，就是这两个关节的机械限位
（`joint_lower/upper`），说明指令一直在饱和打限位——和真机上"手腕乱甩、小臂被拧"的
观感一致。腕 roll 只放大 1.14×（`0.4386` vs `0.5`），所以视觉上最夸张的是 pitch/yaw。

正确模式下一切正常：腕几乎不动（0.1–0.2 rad 的自然摆动），机器人原地站 10 s，速度 0.012 m/s。

## 视频

| 文件 | 内容 |
|---|---|
| `replay_out/wrist_bug_release/wrist_compare.mp4` | 左右并排：左=正确，右=错误（全 0.5） |
| `replay_out/wrist_bug_release/wrist_compare_crop.mp4` | 上半身裁剪版，腕部更清楚 |
| `replay_out/wrist_bug_release/wrist_ok.mp4` / `wrist_bug05.mp4` | 单段原片 |
| `replay_out/wrist_bug_release/wrist_{ok,bug05}_wrist.csv` | 六个腕关节逐帧角度 |

## 结论

1. 真机的"手腕/小臂异常"在仿真里**能 1:1 复现**，唯一变量就是 `action_scale`。
2. 这同时解释了本机 harness 早先怎么调都摔：它一直在用 0.5（膝 1.43×）。
3. 云端 `--deploy-onnx` 回放当时没有这个问题，因为动作是交给环境的 action term 算的，
   用的是训练的真 scale —— 所以那批视频的结论仍然有效。

修复已进部署包（`action_scale_mode: per_joint`）与预检脚本，见
`docs/supermimic_deploy_status.md` 第 2.7 节。