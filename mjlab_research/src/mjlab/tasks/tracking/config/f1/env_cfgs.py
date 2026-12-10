"""Weichai F1-29 flat terrain tracking environment configuration."""

from mjlab.asset_zoo.robots import (
  F1_ACTION_SCALE,
  get_f1_robot_cfg,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg


def weichai_f1_29_flat_tracking_env_cfg(
  has_state_estimation: bool = True,
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create Weichai F1-29 flat terrain tracking configuration."""
  cfg = make_tracking_env_cfg()
  # F1 使用 18 个凸包网格碰撞体，默认 ls_iterations=20 在多环境接触时偶发溢出告警，放宽至 40
  cfg.sim.mujoco.ls_iterations = 40

  cfg.scene.entities = {"robot": get_f1_robot_cfg()}

  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern="base_link", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="base_link", entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (self_collision_cfg,)

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = F1_ACTION_SCALE

  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionCommandCfg)
  motion_cmd.anchor_body_name = "base_link"
  motion_cmd.body_names = (
    "base_link",
    "left_hip_roll_link",
    "left_knee_pitch_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_pitch_link",
    "right_ankle_roll_link",
    "lumbar_pitch_link",
    "left_shoulder_roll_link",
    "left_elbow_pitch_link",
    "left_wrist_roll_link",
    "right_shoulder_roll_link",
    "right_elbow_pitch_link",
    "right_wrist_roll_link",
  )

  cfg.events["foot_friction"].params[
    "asset_cfg"
  ].geom_names = r"^(left|right)_ankle_(pitch|roll)_link_collision_0$"
  cfg.events["base_com"].params["asset_cfg"].body_names = ("lumbar_pitch_link",)
  # 按真机上身重心失配范围扩充躯干质心偏移：前后 ±4 cm、左右 ±3 cm、上下 ±5 cm
  cfg.events["base_com"].params["ranges"] = {
    0: (-0.04, 0.04),
    1: (-0.03, 0.03),
    2: (-0.05, 0.05),
  }

  # F1 4.3 真机鲁棒物理 DR（均为 startup 持久参数，同步接入 SimContext 101D 供 World Model 建模）
  # play=True 时保持事件注册以对齐 SimContext 维度，但范围收窄到标称单点
  # 4.3 回调脚踝 PD 与下肢摩擦/阻尼至硬地面真机实测区间，保留抗扰优势并释放正常步态净空
  leg_lumbar_pd_range = (1.0, 1.0) if play else (0.85, 1.15)
  ankle_pd_range = (1.0, 1.0) if play else (0.80, 1.20)
  leg_fric_damp_range = (1.0, 1.0) if play else (0.75, 1.25)
  # pseudo_inertia 的 alpha 对应 mass/inertia 乘以 exp(2*alpha)：[-0.05268, 0.04766] ≈ [0.90, 1.10]
  mass_alpha_range = (0.0, 0.0) if play else (-0.05268, 0.04766)

  cfg.events["pd_gains_leg_lumbar"] = EventTermCfg(
    mode="startup",
    func=dr.pd_gains,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot",
        joint_names=(
          r".*_hip_.*_joint$",
          r".*_knee_pitch_joint$",
          r"^lumbar_.*_joint$",
        ),
      ),
      "kp_range": leg_lumbar_pd_range,
      "kd_range": leg_lumbar_pd_range,
      "operation": "scale",
    },
  )
  cfg.events["pd_gains_ankle"] = EventTermCfg(
    mode="startup",
    func=dr.pd_gains,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot",
        joint_names=(r".*_ankle_(pitch|roll)_joint$",),
      ),
      "kp_range": ankle_pd_range,
      "kd_range": ankle_pd_range,
      "operation": "scale",
    },
  )
  cfg.events["leg_joint_friction"] = EventTermCfg(
    mode="startup",
    func=dr.joint_friction,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot",
        joint_names=(r".*_(hip|knee|ankle)_.*_joint$",),
      ),
      "ranges": leg_fric_damp_range,
      "operation": "scale",
    },
  )
  cfg.events["leg_joint_damping"] = EventTermCfg(
    mode="startup",
    func=dr.joint_damping,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot",
        joint_names=(r".*_(hip|knee|ankle)_.*_joint$",),
      ),
      "ranges": leg_fric_damp_range,
      "operation": "scale",
    },
  )
  cfg.events["body_mass_scale"] = EventTermCfg(
    mode="startup",
    func=dr.pseudo_inertia,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot",
        body_names=(
          "base_link",
          "lumbar_pitch_link",
          "left_hip_pitch_link",
          "left_hip_roll_link",
          "left_hip_yaw_link",
          "left_knee_pitch_link",
          "left_ankle_pitch_link",
          "left_ankle_roll_link",
          "right_hip_pitch_link",
          "right_hip_roll_link",
          "right_hip_yaw_link",
          "right_knee_pitch_link",
          "right_ankle_pitch_link",
          "right_ankle_roll_link",
        ),
      ),
      "alpha_range": mass_alpha_range,
    },
  )

  cfg.terminations["ee_body_pos"].params["body_names"] = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_wrist_roll_link",
    "right_wrist_roll_link",
  )

  cfg.viewer.body_name = "lumbar_pitch_link"

  # Modify observations if we don't have state estimation.
  if not has_state_estimation:
    new_actor_terms = {
      k: v
      for k, v in cfg.observations["actor"].terms.items()
      if k not in ["motion_anchor_pos_b", "base_lin_vel"]
    }
    cfg.observations["actor"] = ObservationGroupCfg(
      terms=new_actor_terms,
      concatenate_terms=True,
      enable_corruption=True,
    )

  # Apply play mode overrides.
  if play:
    # Effectively infinite episode length.
    cfg.episode_length_s = int(1e9)

    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)

    # Disable RSI randomization.
    motion_cmd.pose_range = {}
    motion_cmd.velocity_range = {}

    motion_cmd.sampling_mode = "start"

  return cfg