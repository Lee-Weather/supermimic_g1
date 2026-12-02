# G1 Walk-Only (90 clips) Motion + Velocity 0.5/0.5 — 30k steps (exp_sm_4)

- **来源任务**：`TASK_20261201_290`（项目 `PRO_20261201_033`，账号 `limxfadd1zo5m3hj@euploading.com`）
- **代码提交**：`7cb09be`（新版 `datasets/walk_only`：90 条 / 65,076 帧 / 21.69 min @50 Hz）
- **配置**：`4096 envs × 30,000 steps`，`save_interval=1000`，`slot_mix={motion: 0.5, velocity: 0.5}, vel_range=conservative`，从零训练
- **启动命令**：`gm-run supermimic_g1/cloud/launch.py --num-envs 4096 --iters 30000 --save-interval 1000 --velocity-mix 0.5 --vel-range conservative`
- **最终指标（2999/3000 block）**：Mean reward 47.25 | ep_len 498.34/500 | err_joint_pos 0.3789 rad | err_anchor_pos 0.1012 m | err_anchor_rot 0.0583 | err_body_pos 0.0257 m | bc_loss 0.0104 | fall 0/0
- **说明**：平台按 `save_interval=1000` 落盘，最终权重对应第 29,000 步保存。

## 文件校验（SHA256）

| 文件 | 大小 | SHA256 | 云端对象路径 |
|---|---:|---|---|
| `world_model.pt` | 33.37 MB | `6f33794cc07003187419f235c168fd86c6124ae7456f6a087e820b098c058ea6` | `upload/2026/12/1/world_model_20261201195753A588.pt` |
| `actor.pt` | 37.55 MB | `d1019f4e212883154a16ffff071ac4588003d4bf0170fcfaab0ff4490b454000` | `upload/2026/12/1/actor_20261201195754A537.pt` |
| `critic.pt` | 0.89 MB | `706ae78a4f17d5c1494fee02a37ab5dfd15832ae1e93bd22acc6583f4f410d44` | `upload/2026/12/1/critic_20261201195755A461.pt` |
