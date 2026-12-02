# G1 Walk-Only (90 clips) Pure Motion — 30k steps (exp_sm_3)

- **来源任务**：`TASK_20261201_289`（项目 `PRO_20261201_033`，账号 `limxfadd1zo5m3hj@euploading.com`）
- **代码提交**：`7cb09be`（新版 `datasets/walk_only`：90 条 / 65,076 帧 / 21.69 min @50 Hz）
- **配置**：`4096 envs × 30,000 steps`，`save_interval=1000`，`slot_mix={motion: 1.0, velocity: 0.0}`，从零训练
- **启动命令**：`gm-run supermimic_g1/cloud/launch.py --num-envs 4096 --iters 30000 --save-interval 1000 --velocity-mix 0.0`
- **最终指标（2999/3000 block）**：Mean reward 48.25 | ep_len 500.00/500 | err_joint_pos 0.3114 rad | err_anchor_pos 0.0869 m | err_anchor_rot 0.0331 | err_body_pos 0.0206 m | fall 0/0
- **说明**：平台按 `save_interval=1000` 落盘，最终权重对应第 29,000 步保存。

## 文件校验（SHA256）

| 文件 | 大小 | SHA256 | 云端对象路径 |
|---|---:|---|---|
| `world_model.pt` | 33.37 MB | `e7930ca42286ab0e06d0a184daf56df3eda5e04f54d2c25c2d87aa8465e980aa` | `upload/2026/12/1/world_model_20261201201440A682.pt` |
| `actor.pt` | 37.55 MB | `923e5dc85cb95a91ccd7724e39be7f6489aacdf1ffee7c1cbd737ac8348d152a` | `upload/2026/12/1/actor_20261201201441A587.pt` |
| `critic.pt` | 0.89 MB | `ca6dca40e49c455c772cc1011ba3281af6b72cc185b89c79f11df141e7f939f1` | `upload/2026/12/1/critic_20261201201442A561.pt` |
