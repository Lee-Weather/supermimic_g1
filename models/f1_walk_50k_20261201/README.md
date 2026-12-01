# f1_walk_50k_20261201

- **来源任务**：`TASK_20261201_194`（`exp_sm_f1_2.1`）
- **机器人 / 任务**：Weichai F1-29 / `SuperMimic-GenCoord-F1`（纯 motion，`slot_mix={motion:1.0, velocity:0.0}`）
- **训练提交**：`f1@ae324d3`（97 条纯净行走集 / 25.7 min + `ls_iterations=40`）
- **规模**：`1024 envs × 50,000 iters`（51,190,784 env-steps，74 min 44 s 训练）
- **终态指标**（`4999/5000`）：`Mean reward = 48.25`（末 84 轮均值 `48.18`）、`Mean episode length = 500.00`、`anchor_pos/ori = 0/0`、`error_anchor_pos = 0.0863 m`、`error_body_pos = 0.0264 m`、`error_joint_pos = 0.3665 rad`（末 84 轮均值 `0.3123 rad`）
- **包含文件**：`actor.pt`（39.38 MB）、`critic.pt`（0.93 MB）、`world_model.pt`（34.99 MB）
