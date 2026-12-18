"""6.3：从 0 训练兼具 10%–14% 真实物理腾空、低载护机与低漂移的原地小跑（469D 接口）。

基于 6.1 与 6.2 两个实测极端点的精确内插重构：
  - 6.1（FLIGHT=160/4000, L=0.80×, 无 bus_heat）：1 kHz 腾空 22%，但 combined 达 123.2 N·m、30 s 漂 3.4 m；
  - 6.2（FLIGHT=50/2000, L=0.65×, bus_heat=1.2）：combined 压至 82.5 N·m / busI2 0.142、漂移压至 0.58 m，
    但过度压载导致 1 kHz 腾空归零（标称仅 59.7 N·m，距 95 N·m 红线存在 35 N·m 巨大裕量）。

6.3 精准中位设计（目标：1 kHz 有效腾空 10%–14%、combined < 95 N·m / 0 ms > 100 N·m、30 s 漂移 ≤ 0.35 m）：
  1. 护机甜点腾空 + 防单脚擦地硬罚：AIR 目标锁定 clamp(14, 18 mm)，FLIGHT 回调至 115/4200，
     并引入 6.2b 已验证有效的参考 air 帧单脚 < 7 mm 防擦地硬罚（45·e + 2200·e²），打断单脚着地偷懒解；
  2. 电气安全甜点：维持站立 0.65×，活动期负载起罚 0.68×limit (88.4 N·m)、权 1.0、hip_roll 专项 1.45×，
     母线持续热惩罚由 1.2 回调至 0.55（释放蹬地瞬时推力，保住平均发热 ≤ 0.23），落地缓冲 0.06 / -0.38 m/s；
  3. 进一步压紧原地漂移：3.2·Δxy² + 3.0·Δyaw² + 4.0·v_xy²；
  4. 延续 OutputSpec62 对称双踝 ±0.055 / Stage ±0.05 rad 课程。
"""

from __future__ import annotations

from dataclasses import replace

from supermimic.f46 import allocate_fields
from supermimic.f61 import (
  CONTACT_CLEARANCE,
  CONTACT_CLEAR_STIFF,
  CONTACT_SLIP_STIFF,
  LR_SCHEDULE,
  SMOKE_WARMUP_STEPS,
  STAGE_STEPS,
  WARMUP_STEPS,
  actor_lr_for,
  freeze_velocity_normalizer,
  reset_table_61,
  start_left_lift_clips,
  yaw_from_quat,
  yaw_from_rot,
)
from supermimic.f62 import (
  Jog62,
  OutputSpec62,
  STAGE_CFG_62,
  build_leg_load_weights,
)
from supermimic.jog60_data import balance

GROUPS = ("J63",)

# 6.3 真实原地腾空（目标 1 kHz 10%–14%）专属超参
AIR_TARGET_MIN_63 = 0.014
AIR_TARGET_MAX_63 = 0.018
FLIGHT_LIN_63 = 115.0
FLIGHT_QUAD_63 = 4200.0
# 参考腾空帧防单脚擦地硬罚（打断 6.2“单脚抬 49 mm、另一脚贴地 0 mm”的伪腾空）
AIR_STICK_CLEARANCE_63 = 0.007
AIR_STICK_LIN_63 = 45.0
AIR_STICK_QUAD_63 = 2200.0
SWING_TARGET_MAX_63 = 0.048
SWING_LIN_63 = 28.0
SWING_QUAD_63 = 560.0
LANDING_STIFF_63 = 0.06
LANDING_VEL_THRESH_63 = 0.38

# 6.3 原地锁漂加严（目标 30 s 漂移 <= 0.35 m）
DRIFT_XY_WEIGHT_63 = 3.2
DRIFT_YAW_WEIGHT_63 = 3.0
DRIFT_VXY_WEIGHT_63 = 4.0

# 6.3 电气护机甜点超参（保住 combined < 95 N·m / 0 ms > 100 N·m / busI2 <= 0.25）
LOAD_STAND_THRESH_63 = 0.65
LOAD_ACTIVE_THRESH_63 = 0.68
LOAD_ACTIVE_WEIGHT_63 = 1.0
HIP_ROLL_LOAD_SCALE_63 = 1.45
BUS_HEAT_WEIGHT_63 = 0.55


def configure(args) -> None:
  """配置 6.3 从 0 训练参数：4 维原地小跑任务（run_mode=True，无命令噪声）。"""
  from mjlab.managers.event_manager import EventTermCfg

  cfg = args.runner
  if cfg.f63_group not in GROUPS:
    raise ValueError(f"F1 6.3 requires group {GROUPS}, got {cfg.f63_group!r}")
  earlier = [getattr(cfg, f"f{i}_group", "") for i in (45, 46, 50, 51, 52, 61, 62, 64, 65)]
  earlier += [getattr(cfg, "f61b_group", ""), getattr(cfg, "f62b_group", ""), getattr(cfg, "f63b_group", ""), getattr(cfg, "f64b_group", ""), getattr(cfg, "f65b_group", "")]
  earlier += [getattr(cfg, f"f{i}_parent", "") for i in (45, 46, 50, 51, 52, 60)]
  if any(earlier) or getattr(cfg, "wandb_run_path", None):
    raise ValueError("6.3 is trained from scratch and cannot combine with earlier runs")
  if (
    cfg.sampling_mode != "return"
    or cfg.history_length != 5
    or cfg.actor_obs != "proprio"
  ):
    raise ValueError("6.3 requires return sampling and 5-frame proprio")
  args.env.seed = cfg.f63_seed
  vel = replace(cfg.tasks.velocity, command_noise=(0.0, 0.0, 0.0), run_mode=True)
  cfg.tasks = replace(cfg.tasks, velocity=vel)
  args.env.events["f63"] = EventTermCfg(mode="startup", func=allocate_fields)


class Jog63(Jog62):
  """6.3 原地腾空小跑钩子：10%–14% 真实腾空 + 防单脚擦地 + 0.68× 电气红线 + 强锁漂。"""

  load_stand_thresh = LOAD_STAND_THRESH_63
  load_active_thresh = LOAD_ACTIVE_THRESH_63
  load_active_weight = LOAD_ACTIVE_WEIGHT_63
  hip_roll_load_scale = HIP_ROLL_LOAD_SCALE_63
  bus_heat_weight = BUS_HEAT_WEIGHT_63
  log_tag = "[6.3]"

  def gait_penalty(self, frames, body, reference, after, toe, heel):
    pos, rot, vel, _ = body
    foot_v = vel[:, self.feet]
    height = self.clearance(pos[:, self.feet, 2], rot[:, self.feet, 2], after)
    active = self.forward[frames]
    support = self.support[frames]
    air = ~support.any(-1)

    # 1. 支撑脚防抬离 + 防滑 + 单支撑摆动脚提膝离地
    contact = (
      support
      * (
        CONTACT_CLEAR_STIFF * (height - CONTACT_CLEARANCE).relu().square()
        + CONTACT_SLIP_STIFF * foot_v[..., :2].square().sum(-1)
      )
    ).sum(-1)
    single_stance = support.sum(-1) == 1
    swing_mask = (~support) & single_stance[:, None]
    ref_swing = (self.ref_height[frames] * swing_mask).sum(-1).clamp(0.0, SWING_TARGET_MAX_63)
    pred_swing = (height * swing_mask).sum(-1)
    swing_err = (ref_swing - pred_swing).relu()
    swing = single_stance * (SWING_LIN_63 * swing_err + SWING_QUAD_63 * swing_err.square())
    contact = contact + swing

    # 2. 护机甜点腾空（14–18 mm）+ 参考 air 帧内任意单脚 < 7 mm 防擦地硬罚
    target = self.ref_height[frames].amin(-1).clamp(AIR_TARGET_MIN_63, AIR_TARGET_MAX_63)
    min_h = height.amin(-1)
    air_err = (target - min_h).relu()
    stick_err = (AIR_STICK_CLEARANCE_63 - height).relu()
    stick_pen = (AIR_STICK_LIN_63 * stick_err + AIR_STICK_QUAD_63 * stick_err.square()).sum(-1)
    flight = air * (FLIGHT_LIN_63 * air_err + FLIGHT_QUAD_63 * air_err.square() + stick_pen)

    # 3. 落地垂直速度缓冲
    landing = (
      LANDING_STIFF_63
      * ((height < 0.025) * (-foot_v[..., 2] - LANDING_VEL_THRESH_63).relu().square()).sum(-1)
    )

    # 4. 加严原地位置/航向/水平速度锁漂
    drift_xy = DRIFT_XY_WEIGHT_63 * (pos[:, 0, :2] - reference[0][:, 0, :2]).square().sum(-1)
    drift_yaw = DRIFT_YAW_WEIGHT_63 * self._yaw_error(rot, reference).square()
    drift_vxy = DRIFT_VXY_WEIGHT_63 * vel[:, 0, :2].square().sum(-1)
    drift = drift_xy + drift_yaw + drift_vxy

    terms = tuple(active * value for value in (contact, flight, landing, drift))
    pred_air = (height > 0.0025).all(-1)
    details = tuple(v.mean() for v in terms) + (
      (active & air).float().mean(),
      (active & pred_air).float().mean(),
    )
    return sum(terms), details


__all__ = [
  "AIR_STICK_CLEARANCE_63",
  "AIR_STICK_LIN_63",
  "AIR_STICK_QUAD_63",
  "AIR_TARGET_MAX_63",
  "AIR_TARGET_MIN_63",
  "BUS_HEAT_WEIGHT_63",
  "DRIFT_VXY_WEIGHT_63",
  "DRIFT_XY_WEIGHT_63",
  "DRIFT_YAW_WEIGHT_63",
  "FLIGHT_LIN_63",
  "FLIGHT_QUAD_63",
  "GROUPS",
  "HIP_ROLL_LOAD_SCALE_63",
  "LANDING_STIFF_63",
  "LANDING_VEL_THRESH_63",
  "LOAD_ACTIVE_THRESH_63",
  "LOAD_ACTIVE_WEIGHT_63",
  "LOAD_STAND_THRESH_63",
  "LR_SCHEDULE",
  "OutputSpec62",
  "STAGE_CFG_62",
  "SWING_LIN_63",
  "SWING_QUAD_63",
  "SWING_TARGET_MAX_63",
  "Jog63",
  "actor_lr_for",
  "allocate_fields",
  "balance",
  "build_leg_load_weights",
  "configure",
  "freeze_velocity_normalizer",
  "reset_table_61",
  "start_left_lift_clips",
  "yaw_from_quat",
  "yaw_from_rot",
]
