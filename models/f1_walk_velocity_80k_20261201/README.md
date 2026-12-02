# f1_walk_velocity_80k_20261201

- **来源任务**：`TASK_20261201_233`（`exp_sm_f1_3`）
- **机器人 / 任务**：Weichai F1-29 / `SuperMimic-GenCoord-F1`（双槽位 `motion 0.5 / velocity 0.5`，`SM_VEL_RANGE=conservative`）
- **训练提交**：`f1@482d830`（97 条纯净行走集 / 25.7 min + `ls_iterations=40`）
- **规模**：`1024 envs × 80,000 iters`（81,910,784 env-steps，123 min 41 s 训练，总计 146 min 14 s / ~14.04 元）
- **终态指标**（`7999/8000`）：`Mean reward = 46.93`（末 84 轮均值 `46.99`）、`Mean episode length = 500.00`、`Policy/bc_loss = 0.0125`、`anchor_pos/ori = 0/0`、`error_anchor_pos = 0.1261 m`、`error_anchor_lin_vel = 0.0844 m/s`、`error_body_pos = 0.0237 m`、`error_joint_pos = 0.3508 rad`
- **velocity 槽位张量核验**：`actor.pt` 66 张量 / 9,839,797 参数；`encoders.velocity.1.weight ∈ [0.9657, 1.1034]`；`goal_normalizers.velocity._mean = [+0.3375, -0.0008, +0.0911]`、`_std = [0.3951, 0.1223, 0.8204]`
- **包含文件**：`actor.pt`（39.38 MB）、`critic.pt`（0.93 MB）、`world_model.pt`（34.99 MB）
