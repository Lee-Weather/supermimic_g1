"""Weichai F1-29 (29 DoF) humanoid constants.

Sources, in order of precedence:

* ``czy/data/exp_f1_7.6|7.7/launch.json`` -- the two most recent F1 ASE runs
  (2026-11-27, 2026-11-30) carry the adopted per-group ``pdGains`` and the
  measured per-group ``dofArmature``;
* ``czy/encos/F1 下肢 kp/kd 选取`` -- the derivation: ``A = J_rotor * N^2`` from
  the ENCOS datasheets, then ``kp`` from the X1 bandwidth and ``kd = 2 zeta sqrt(kp I)``
  targeting ``zeta`` in 0.5-0.9, with ``kd <= 20``;
* ``czy/encos/HW-SPEC-0003`` -- motor specs (EC-A8116-P1-18H: 130 N m peak,
  197 kg mm^2 rotor; EC-A4315-P2-36: 75 N m peak, 25 kg mm^2 rotor);
* ``czy/f1_wbt/robots/f1.py`` -- arm/lumbar gains, effort and velocity limits,
  and the body set. Note its leg gains are the *old* generation: the ASE runs
  have since moved to the measured armature and re-tuned kp/kd.

Only arms/lumbar keep the 0.01 reflected-inertia placeholder; every leg joint now
uses a datasheet-derived value.

Differences from the vendor MJCF (see ``tools/build_f1_mjlab_asset.py``):

* the XML has no actuators; every joint gets a ``<position>`` actuator built here;
* passive joint damping is stripped from the XML so it cannot stack on the PD
  ``damping`` given below (``frictionloss`` is kept);
* ankle velocity/effort in the URDF are not trustworthy -- see ``ankle effort``
  below.
"""

from pathlib import Path

import mujoco

from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

##
# MJCF and assets.
##

F1_XML: Path = (
  MJLAB_SRC_PATH / "asset_zoo" / "robots" / "weichai_f1_29" / "xmls" / "f1_29.xml"
)
assert F1_XML.exists()


def get_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(F1_XML))


##
# Actuator config.
##

# Joint-side (output-side) reflected inertia, J_rotor * N^2:
#   EC-A8116 (N=18): 197e-6 * 18^2 = 0.0638   -> hip yaw/roll/pitch, knee
#   ankle pitch (2x EC-A4315 in parallel, jacobian ratio 1.74): 0.1743
#   ankle roll  (2x EC-A4315, ratio 1.03):                      0.0648
# The ankle numbers move with ankle angle; these are the standing-pose values,
# which is also where the kp/kd derivation was done.
ARMATURE_8116 = 0.063828
ARMATURE_ANKLE_PITCH = 0.17428608
ARMATURE_ANKLE_ROLL = 0.0648
# Arms and lumbar still carry the ASE placeholder: no rotor inertia published
# for the R52 / R86-2 modules in the same form.
ARMATURE_UPPER_BODY = 0.01

# EC-A8116 peak torque (HW-SPEC-0003, matches the URDF measurement for the hips,
# knee and lumbar-pitch). Lumbar yaw/roll and arm/wrist use their own ratings.
EFFORT_8116 = 130.0
# The URDF's ankle numbers are joint-space rectangles that the real linkage
# cannot reach: each ankle is two EC-A4315 at +-70 N m, so the usable envelope is
# a diamond whose endpoints are pitch ~244 and roll ~144 N m (kp/kd doc, Fig. 08).
# Pitch stays at the URDF value; roll was 218.4 in the URDF and is capped at the
# real endpoint here.
EFFORT_ANKLE_PITCH = 241.875
EFFORT_ANKLE_ROLL = 144.0

# 下肢 12 关节同步真机参数辨识结果（czy/real/parameter_identification.json，stage1_100hz_identified）：
# - stiffness / damping：采用辨识后真机在板 PD（hip_pitch 70/9.5、hip_roll 70/9.0、
#   hip_yaw 90/4.2、knee 90/7.0、ankle_pitch 60/4.3、ankle_roll 45/2.3）；
# - frictionloss：直接采用辨识库伦干摩擦 Fc（覆盖 XML 中旧占位 0.5/0.2）；
# - viscous_damping：原辨识表中的 viscous 已扣除 005 URDF 自带阻尼 0.05，因 f1_29.xml
#   已将关节被动阻尼清零，此处统一加回 0.05 还原真机总粘滞阻尼 B。
URDF_BASE_VISCOUS = 0.05

F1_ACTUATOR_HIP_PITCH = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_hip_pitch_joint",),
  stiffness=70.0,
  damping=9.5,
  effort_limit=EFFORT_8116,
  armature=ARMATURE_8116,
  frictionloss=1.2195,
  viscous_damping=0.313 + URDF_BASE_VISCOUS,  # 总粘滞阻尼 B = 0.363
)
F1_ACTUATOR_HIP_ROLL = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_hip_roll_joint",),
  stiffness=70.0,
  damping=9.0,
  effort_limit=EFFORT_8116,
  armature=ARMATURE_8116,
  frictionloss=1.2195,
  viscous_damping=0.313 + URDF_BASE_VISCOUS,  # 总粘滞阻尼 B = 0.363
)
F1_ACTUATOR_HIP_YAW = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_hip_yaw_joint",),
  stiffness=90.0,
  damping=4.2,
  effort_limit=EFFORT_8116,
  armature=ARMATURE_8116,
  frictionloss=0.6205,
  viscous_damping=0.0325 + URDF_BASE_VISCOUS,  # 总粘滞阻尼 B = 0.0825
)
F1_ACTUATOR_KNEE = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_knee_pitch_joint",),
  stiffness=90.0,
  damping=7.0,
  effort_limit=EFFORT_8116,
  armature=ARMATURE_8116,
  frictionloss=0.60,
  viscous_damping=0.40 + URDF_BASE_VISCOUS,  # 总粘滞阻尼 B = 0.450
)
F1_ACTUATOR_ANKLE_PITCH = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_ankle_pitch_joint",),
  stiffness=60.0,
  damping=4.3,
  effort_limit=EFFORT_ANKLE_PITCH,
  armature=ARMATURE_ANKLE_PITCH,
  frictionloss=0.5427,
  viscous_damping=0.6868 + URDF_BASE_VISCOUS,  # 总粘滞阻尼 B = 0.7368
)
F1_ACTUATOR_ANKLE_ROLL = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_ankle_roll_joint",),
  stiffness=45.0,
  damping=2.3,
  effort_limit=EFFORT_ANKLE_ROLL,
  armature=ARMATURE_ANKLE_ROLL,
  frictionloss=0.3716,
  viscous_damping=0.4303 + URDF_BASE_VISCOUS,  # 总粘滞阻尼 B = 0.4803
)
# Lumbar yaw/roll share one motor rating; pitch is a stronger one (180 vs 150).
F1_ACTUATOR_LUMBAR = BuiltinPositionActuatorCfg(
  target_names_expr=("lumbar_yaw_joint", "lumbar_roll_joint"),
  stiffness=120.0,
  damping=8.0,
  effort_limit=150.0,
  armature=ARMATURE_UPPER_BODY,
)
F1_ACTUATOR_LUMBAR_PITCH = BuiltinPositionActuatorCfg(
  target_names_expr=("lumbar_pitch_joint",),
  stiffness=120.0,
  damping=8.0,
  effort_limit=180.0,
  armature=ARMATURE_UPPER_BODY,
)
F1_ACTUATOR_SHOULDER = BuiltinPositionActuatorCfg(
  target_names_expr=(
    ".*_shoulder_pitch_joint",
    ".*_shoulder_roll_joint",
    ".*_shoulder_yaw_joint",
  ),
  stiffness=35.0,
  damping=2.0,
  effort_limit=20.0,
  armature=ARMATURE_UPPER_BODY,
)
F1_ACTUATOR_ELBOW = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_elbow_pitch_joint", ".*_elbow_yaw_joint"),
  stiffness=35.0,
  damping=2.0,
  effort_limit=20.0,
  armature=ARMATURE_UPPER_BODY,
)
F1_ACTUATOR_WRIST = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_wrist_pitch_joint", ".*_wrist_roll_joint"),
  stiffness=20.0,
  damping=1.0,
  effort_limit=10.0,
  armature=ARMATURE_UPPER_BODY,
)

##
# Keyframe config.
##

# Standing pose = frame 0 of the B1 stand-to-walk reference, stand height 0.61 m
# (identical in humanoid_f1.yaml and exp_f1_7.7/launch.json). Knees are nearly
# straight (0.000 / 0.046), unlike the G1 keyframe: the F1 knee range is
# [0, 1.5708], so it cannot bend backwards at all.
STAND_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.61),
  joint_pos={
    "lumbar_yaw_joint": -0.041,
    "lumbar_roll_joint": -0.056,
    "lumbar_pitch_joint": 0.020,
    "left_shoulder_pitch_joint": 0.107,
    "left_shoulder_roll_joint": -0.273,
    "left_shoulder_yaw_joint": -0.350,
    "left_elbow_pitch_joint": 0.563,
    "left_elbow_yaw_joint": 0.223,
    "left_wrist_pitch_joint": 0.307,
    "left_wrist_roll_joint": -0.010,
    "right_shoulder_pitch_joint": 0.076,
    "right_shoulder_roll_joint": -0.270,
    "right_shoulder_yaw_joint": 0.339,
    "right_elbow_pitch_joint": 0.670,
    "right_elbow_yaw_joint": -0.089,
    "right_wrist_pitch_joint": -0.178,
    "right_wrist_roll_joint": 0.003,
    "left_hip_pitch_joint": 0.034,
    "left_hip_roll_joint": -0.063,
    "left_hip_yaw_joint": -0.101,
    "left_knee_pitch_joint": 0.000,
    "left_ankle_pitch_joint": -0.060,
    "left_ankle_roll_joint": 0.065,
    "right_hip_pitch_joint": 0.011,
    "right_hip_roll_joint": 0.095,
    "right_hip_yaw_joint": 0.000,
    "right_knee_pitch_joint": 0.046,
    "right_ankle_pitch_joint": -0.071,
    "right_ankle_roll_joint": 0.009,
  },
  joint_vel={".*": 0.0},
)

##
# Collision config.
##

# F1 ships 18 mesh collision proxies (convex hulls of whole links). Convex hulls
# of neighbouring links overlap around the joints, so self-collision is left off
# for the first baseline: the robot collides with the terrain only. Enabling it
# needs <contact><exclude> pairs for same-limb links in the MJCF first.
FULL_COLLISION_WITHOUT_SELF = CollisionCfg(
  geom_names_expr=(".*_collision.*",),
  contype=0,
  conaffinity=1,
  condim={r"^(left|right)_ankle_(pitch|roll)_link_collision_0$": 3, ".*": 1},
  priority={r"^(left|right)_ankle_(pitch|roll)_link_collision_0$": 1, ".*": 0},
  friction={r"^(left|right)_ankle_(pitch|roll)_link_collision_0$": (0.6,)},
)

# Same policy with self-collision enabled; only usable once the MJCF carries the
# exclude pairs described above.
FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision.*",),
  contype=1,
  conaffinity=1,
  condim={r"^(left|right)_ankle_(pitch|roll)_link_collision_0$": 3, ".*": 1},
  priority={r"^(left|right)_ankle_(pitch|roll)_link_collision_0$": 1, ".*": 0},
  friction={r"^(left|right)_ankle_(pitch|roll)_link_collision_0$": (0.6,)},
)

FEET_ONLY_COLLISION = CollisionCfg(
  geom_names_expr=(r"^(left|right)_ankle_(pitch|roll)_link_collision_0$",),
  contype=0,
  conaffinity=1,
  condim=3,
  priority=1,
  friction=(0.6,),
)

##
# Final config.
##

F1_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    F1_ACTUATOR_HIP_PITCH,
    F1_ACTUATOR_HIP_ROLL,
    F1_ACTUATOR_HIP_YAW,
    F1_ACTUATOR_KNEE,
    F1_ACTUATOR_ANKLE_PITCH,
    F1_ACTUATOR_ANKLE_ROLL,
    F1_ACTUATOR_LUMBAR,
    F1_ACTUATOR_LUMBAR_PITCH,
    F1_ACTUATOR_SHOULDER,
    F1_ACTUATOR_ELBOW,
    F1_ACTUATOR_WRIST,
  ),
  # 1.0, not the usual 0.9: the F1 retargeted references sit on the joint limits
  # (22 of 29 joints leave a 0.9-shrunk range somewhere, worst 0.18 rad), and the
  # knee's lower limit (0.0) *is* the standing pose. A 0.9 factor would make the
  # `joint_limit` penalty fire while the robot correctly tracks the reference, and
  # would clamp the reset pose 0.08 rad away from the reference frame.
  soft_joint_pos_limit_factor=1.0,
)


def get_f1_robot_cfg() -> EntityCfg:
  """Get a fresh F1 robot configuration instance.

  Returns a new EntityCfg instance each time to avoid mutation issues when the
  config is shared across multiple places.
  """
  return EntityCfg(
    init_state=STAND_KEYFRAME,
    collisions=(FULL_COLLISION_WITHOUT_SELF,),
    spec_fn=get_spec,
    articulation=F1_ARTICULATION,
  )


# mjlab convention: 0.25 * effort / stiffness, i.e. one action unit is a quarter
# of the torque the PD can deliver at full deflection. Applied per family.
#
# The ankles are the exception. Their formula value is 1.01 (pitch) and 0.73
# (roll), larger than the +-0.52 rad joint range, so commanding |a| ~ 1 would ask
# for a target outside the joint. The kp/kd doc recommends keeping the ankle
# command inside ~+-0.25 rad; 0.25 does that while leaving the other joints on the
# standard formula.
F1_ACTION_SCALE: dict[str, float] = {
  ".*_hip_pitch_joint": 0.25 * EFFORT_8116 / 70.0,
  ".*_hip_roll_joint": 0.25 * EFFORT_8116 / 70.0,
  ".*_hip_yaw_joint": 0.25 * EFFORT_8116 / 90.0,
  ".*_knee_pitch_joint": 0.25 * EFFORT_8116 / 90.0,
  ".*_ankle_pitch_joint": 0.25,
  ".*_ankle_roll_joint": 0.25,
  "lumbar_yaw_joint": 0.25 * 150.0 / 120.0,
  "lumbar_roll_joint": 0.25 * 150.0 / 120.0,
  "lumbar_pitch_joint": 0.25 * 180.0 / 120.0,
  ".*_shoulder_.*_joint": 0.25 * 20.0 / 35.0,
  ".*_elbow_.*_joint": 0.25 * 20.0 / 35.0,
  ".*_wrist_.*_joint": 0.25 * 10.0 / 20.0,
}


if __name__ == "__main__":
  import mujoco.viewer as viewer

  from mjlab.entity.entity import Entity

  robot = Entity(get_f1_robot_cfg())
  print(f"joints={robot.num_joints} actuators={robot.num_actuators}")
  assert robot.num_joints == robot.num_actuators == 29
  viewer.launch(robot.spec.compile())