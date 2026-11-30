from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.tracking.config.g1.rl_cfg import unitree_g1_tracking_ppo_runner_cfg
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner

from .env_cfgs import weichai_f1_29_flat_tracking_env_cfg

# The RL hyperparameters are the shared tracking baseline; only the robot and its
# motion contract change between tasks, so the G1 runner cfg is reused as is.
register_mjlab_task(
  task_id="Mjlab-Tracking-Flat-Weichai-F1",
  env_cfg=weichai_f1_29_flat_tracking_env_cfg(),
  play_env_cfg=weichai_f1_29_flat_tracking_env_cfg(play=True),
  rl_cfg=unitree_g1_tracking_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Tracking-Flat-Weichai-F1-No-State-Estimation",
  env_cfg=weichai_f1_29_flat_tracking_env_cfg(has_state_estimation=False),
  play_env_cfg=weichai_f1_29_flat_tracking_env_cfg(
    has_state_estimation=False, play=True
  ),
  rl_cfg=unitree_g1_tracking_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)