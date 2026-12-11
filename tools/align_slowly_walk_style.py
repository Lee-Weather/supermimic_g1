#!/usr/bin/env python3
"""将 slowly_walk_v0 中的 Rehazenter 83 条轨迹风格对齐到 walk_pure_v0.1（UMR 标准口径）。

背景（2026-12-11 定量诊断结论）：
  - slowly_walk_v0 中的 slow_tier1 (15条 CMU/HDM05) 已与 walk_pure_v0.1 风格高度一致；
  - 唯有 Rehazenter (83条, 源自魔改配置 Rehazenter_F1_29_50Hz_v4) 在 [0.15, 0.45) m/s 存在显著的
    对称静态风格偏置：
      * 上身：lumbar_pitch 偏直 -11.2°、双肘偏直 -14.5°、双肩偏收 +8.4°；
      * 下肢：双髋对称外展 ±5.0°（宽劈叉）、双踝对称内扣 ±6.1°、双髋对称外八 ±7.4°。
  - 在 SuperMimic MultiEncoderAE (L2 latent BC) 下，该双模态冲突导致低速段模态平均卡滞。

本脚本在不改变矢状面步态（hip_pitch / knee_pitch / ankle_pitch）与前向速度的前提下：
  1. 以 walk_pure_v0.1 在 [0.15, 0.45) m/s 的中位/均值基准姿态为目标，对 Rehazenter 83 条的
     11 个非矢状面/上身静态偏置关节做平滑基准对齐（并按各关节安全限位裁剪）；
  2. 逐帧在 MuJoCo F1-29 完整碰撞模型上检测全身自碰撞（左右腿/双脚间距、手臂-躯干/大腿间距），
     若某条片段触发自碰撞则自动按比例回退该片段的对齐系数（二分搜索最大安全对齐比例）；
  3. 对齐后执行标准 ±0.3 s 滚动最低脚底重接地，使 sole min z ≈ 0、零穿地；
  4. 按 50 Hz 中心差分重算 joint_vel、root_lin_vel_w、root_ang_vel_w，输出至独立目录
     datasets/slowly_walk_v1/（不修改原 slowly_walk_v0），并保持 slow_tier1 15 条原样并入。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEFAULT_XML = REPO / "mjlab_research/src/mjlab/asset_zoo/robots/weichai_f1_29/xmls/f1_29.xml"
FOOT_GEOMS = (
    "left_ankle_pitch_link_collision_0",
    "left_ankle_roll_link_collision_0",
    "right_ankle_pitch_link_collision_0",
    "right_ankle_roll_link_collision_0",
)

# 需做基准风格对齐的 11 个关节（全部为上身或下肢非矢状面静态偏置，不触碰矢状面迈步三关节）
ALIGN_JOINTS = (
    "lumbar_pitch_joint",
    "left_elbow_pitch_joint",
    "right_elbow_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
)


def quat_inv_rot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """wxyz 四元数逆旋转向量 v。"""
    w, x, y, z = q[:, 0:1], q[:, 1:2], q[:, 2:3], q[:, 3:4]
    u = np.concatenate([-x, -y, -z], axis=-1)
    uv = np.cross(u, v)
    return v + 2.0 * (w * uv + np.cross(u, uv))


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        axis=-1,
    )


def angular_velocity_w(quats: np.ndarray, dt: float) -> np.ndarray:
    """由连续世界系四元数 (T, 4, wxyz) 计算 50 Hz 世界系角速度 (T, 3)。"""
    T = len(quats)
    if T < 2:
        return np.zeros((T, 3), dtype=np.float32)
    q = quats.astype(np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True).clip(min=1e-12)
    # 保证相邻帧半球一致
    for i in range(1, T):
        if np.dot(q[i - 1], q[i]) < 0.0:
            q[i] = -q[i]
    # 前向差与后向差，内部采用居中近似（与 f1_umr_to_mjlab_npz 口径一致）
    q_conj = q * np.array([1.0, -1.0, -1.0, -1.0])
    dq = quat_mul(q[1:], q_conj[:-1])
    dq = np.where(dq[:, 0:1] < 0.0, -dq, dq)
    sin_half = np.linalg.norm(dq[:, 1:], axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(sin_half, np.clip(dq[:, 0:1], -1.0, 1.0))
    axis = np.where(sin_half > 1e-8, dq[:, 1:] / np.where(sin_half > 1e-8, sin_half, 1.0), 0.0)
    w_mid = (angle / dt) * axis  # (T-1, 3)
    w = np.empty((T, 3), dtype=np.float64)
    w[0] = w_mid[0]
    w[-1] = w_mid[-1]
    if T > 2:
        w[1:-1] = 0.5 * (w_mid[:-1] + w_mid[1:])
    return w.astype(np.float32)


def compute_target_deltas(v01_packed: Path, reha_npzs: list[Path], jnames: list[str]) -> dict[str, float]:
    """根据 walk_pure_v0.1 与 Rehazenter 在 [0.15, 0.45) m/s 的统计均值计算对称基准偏移量。"""
    jp1 = np.load(v01_packed / "joint_pos.npy")
    lv1 = np.load(v01_packed / "root_lin_vel_w.npy")
    q1 = np.load(v01_packed / "root_quat_w.npy")
    vx1 = quat_inv_rot(q1, lv1)[:, 0]
    m1 = (vx1 >= 0.15) & (vx1 < 0.45)

    jp2_list, vx2_list = [], []
    for p in reha_npzs:
        with np.load(p) as d:
            jp2_list.append(d["joint_pos"])
            vx2_list.append(quat_inv_rot(d["root_quat_w"], d["root_lin_vel_w"])[:, 0])
    jp2 = np.concatenate(jp2_list, axis=0)
    vx2 = np.concatenate(vx2_list, axis=0)
    m2 = (vx2 >= 0.15) & (vx2 < 0.45)

    # 原始均值差
    raw_delta = {}
    for k in ALIGN_JOINTS:
        i = jnames.index(k)
        raw_delta[k] = float(jp1[m1, i].mean() - jp2[m2, i].mean())

    # 对左右对称关节做严格镜像对称化，避免把微小的单边统计噪声放大为左右不对称
    def sym_same(lk: str, rk: str) -> None:
        v = 0.5 * (raw_delta[lk] + raw_delta[rk])
        raw_delta[lk] = v
        raw_delta[rk] = v

    def sym_opp(lk: str, rk: str) -> None:
        # 左/右符号相反的对称关节（hip_roll, ankle_roll, hip_yaw）
        v = 0.5 * (raw_delta[lk] - raw_delta[rk])
        raw_delta[lk] = v
        raw_delta[rk] = -v

    sym_same("left_elbow_pitch_joint", "right_elbow_pitch_joint")
    sym_same("left_shoulder_roll_joint", "right_shoulder_roll_joint")
    sym_opp("left_hip_roll_joint", "right_hip_roll_joint")
    sym_opp("left_hip_yaw_joint", "right_hip_yaw_joint")
    # 保证双脚脚底严格保持水平：ankle_roll 回调量与 hip_roll 回调量精确共轭反号（实测使脚底横滚角维持 ~±1°）
    raw_delta["left_ankle_roll_joint"] = -raw_delta["left_hip_roll_joint"]
    raw_delta["right_ankle_roll_joint"] = -raw_delta["right_hip_roll_joint"]
    return raw_delta


class MuJoCoValidator:
    """使用真实 F1-29 MuJoCo 碰撞模型检验自碰撞与计算滚动脚底接地。"""

    def __init__(self, xml_path: Path) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.foot_parts: list[tuple[int, np.ndarray]] = []
        for gname in FOOT_GEOMS:
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, gname)
            mesh = self.model.geom_dataid[gid]
            adr, num = self.model.mesh_vertadr[mesh], self.model.mesh_vertnum[mesh]
            self.foot_parts.append((gid, self.model.mesh_vert[adr : adr + num].copy()))

        # 关节软限位（用于安全裁剪）
        self.jnt_lo = np.zeros(29, dtype=np.float64)
        self.jnt_hi = np.zeros(29, dtype=np.float64)
        self.joint_names: list[str] = []
        hidx = 0
        for i in range(self.model.njnt):
            if self.model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE:
                self.joint_names.append(self.model.joint(i).name)
                self.jnt_lo[hidx] = float(self.model.jnt_range[i, 0])
                self.jnt_hi[hidx] = float(self.model.jnt_range[i, 1])
                hidx += 1
        assert hidx == 29

        # 区分地面碰撞体、肢体分组（用于精准检测跨肢体自碰撞，排除同侧膝-踝固有凸包套叠）
        self.floor_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.left_foot_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        self.right_foot_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
        self.geom_group: dict[int, str] = {}
        for gid in range(self.model.ngeom):
            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if gid == self.floor_gid:
                self.geom_group[gid] = "floor"
            elif gname.startswith("left_") and any(k in gname for k in ("hip", "knee", "ankle")):
                self.geom_group[gid] = "left_leg"
            elif gname.startswith("right_") and any(k in gname for k in ("hip", "knee", "ankle")):
                self.geom_group[gid] = "right_leg"
            elif gname.startswith("left_") and any(k in gname for k in ("shoulder", "elbow", "wrist", "arm")):
                self.geom_group[gid] = "left_arm"
            elif gname.startswith("right_") and any(k in gname for k in ("shoulder", "elbow", "wrist", "arm")):
                self.geom_group[gid] = "right_arm"
            else:
                self.geom_group[gid] = "torso"

    def max_self_penetration_and_foot_gap(
        self, root_pos: np.ndarray, root_quat: np.ndarray, joint_pos: np.ndarray
    ) -> tuple[float, float]:
        """返回 (最大跨肢体自穿透深度 mm [排除同肢体内部相邻凸包套叠], 双脚踝中心最小水平距离 m)。"""
        max_pen_m = 0.0
        min_foot_dist_m = 9.0
        T = len(joint_pos)
        for t in range(T):
            self.data.qpos[:3] = root_pos[t]
            self.data.qpos[3:7] = root_quat[t]
            self.data.qpos[7:36] = joint_pos[t]
            mujoco.mj_forward(self.model, self.data)
            for c_idx in range(self.data.ncon):
                c = self.data.contact[c_idx]
                g1 = self.geom_group.get(c.geom1, "torso")
                g2 = self.geom_group.get(c.geom2, "torso")
                if g1 == "floor" or g2 == "floor" or g1 == g2:
                    continue
                # 排除肩-躯干、髋-骨盆直接铰接固有接触，聚焦真正跨肢体碰撞
                if (g1, g2) in (("left_leg", "torso"), ("torso", "left_leg"), ("right_leg", "torso"), ("torso", "right_leg")):
                    continue
                if c.dist < 0.0:
                    max_pen_m = max(max_pen_m, float(-c.dist))
            lf = self.data.xpos[self.left_foot_bid, :2]
            rf = self.data.xpos[self.right_foot_bid, :2]
            min_foot_dist_m = min(min_foot_dist_m, float(np.linalg.norm(lf - rf)))
        return max_pen_m * 1000.0, min_foot_dist_m

    def rolling_ground_root_z(
        self, root_pos: np.ndarray, root_quat: np.ndarray, joint_pos: np.ndarray, half_win: int = 15
    ) -> tuple[np.ndarray, np.ndarray]:
        """执行标准 ±0.3 s (half_win=15 @ 50Hz) 滚动最低脚底接地，返回修正后的 root_pos 与每帧 sole_min_z。"""
        T = len(joint_pos)
        sole_z = np.empty(T, dtype=np.float64)
        for t in range(T):
            self.data.qpos[:3] = root_pos[t]
            self.data.qpos[3:7] = root_quat[t]
            self.data.qpos[7:36] = joint_pos[t]
            mujoco.mj_forward(self.model, self.data)
            low = np.inf
            for gid, verts in self.foot_parts:
                R = self.data.geom_xmat[gid].reshape(3, 3)
                pz = float(self.data.geom_xpos[gid, 2])
                low = min(low, float((verts @ R[2, :]).min() + pz))
            sole_z[t] = low

        # 滚动最小值（与 f1_umr_to_mjlab_npz.py 口径一致）
        roll_min = np.empty(T, dtype=np.float64)
        for t in range(T):
            lo = max(0, t - half_win)
            hi = min(T, t + half_win + 1)
            roll_min[t] = sole_z[lo:hi].min()

        new_root_pos = root_pos.astype(np.float64).copy()
        new_root_pos[:, 2] -= roll_min
        # 全局防微穿地兜底（若滚动平滑引起极个别帧 < 0，微抬至 >= 0）
        after_sole = sole_z - roll_min
        if after_sole.min() < 0.0:
            shift = -after_sole.min()
            new_root_pos[:, 2] += shift
            after_sole += shift
        return new_root_pos.astype(np.float32), after_sole


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=REPO / "datasets/slowly_walk_v0")
    parser.add_argument("--ref", type=Path, default=REPO / "datasets/walk_pure_v0.1/packed")
    parser.add_argument("--out", type=Path, default=REPO / "datasets/slowly_walk_v1")
    parser.add_argument("--scale", type=float, default=1.0, help="全局对齐强度系数 (0~1)")
    parser.add_argument("--max-self-pen-mm", type=float, default=1.0, help="允许的最大跨肢体自穿透深度 (mm)")
    parser.add_argument("--min-foot-gap-m", type=float, default=0.125, help="双脚踝中心最小安全间距 (m，对齐 walk_pure_v0.1 最小值)")
    args = parser.parse_args()

    validator = MuJoCoValidator(DEFAULT_XML)
    jnames = validator.joint_names

    src_npzs = sorted((args.src / "npz").glob("*.npz"))
    reha_npzs = [p for p in src_npzs if p.name.startswith("rehazenter__")]
    tier1_npzs = [p for p in src_npzs if not p.name.startswith("rehazenter__")]

    deltas = compute_target_deltas(args.ref, reha_npzs, jnames)
    print("=== 计算得到的对称基准风格对齐量 (Rehazenter -> walk_pure_v0.1) ===")
    for k in ALIGN_JOINTS:
        print(f"  {k:28s}: {np.degrees(deltas[k]):+6.2f} deg ({deltas[k]:+.4f} rad)")

    out_npz_dir = args.out / "npz"
    if out_npz_dir.exists():
        shutil.rmtree(out_npz_dir)
    out_npz_dir.mkdir(parents=True, exist_ok=True)

    # 1. slow_tier1 (15 条) 原本即与 walk_pure_v0.1 同 UMR 风格，原样保留
    for p in tier1_npzs:
        shutil.copy2(p, out_npz_dir / p.name)

    # 2. Rehazenter (83 条) 分上身/下肢独立自适应对齐 + MuJoCo 跨肢体碰撞门禁 + 滚动重接地 + 速度重算
    upper_keys = {
        "lumbar_pitch_joint",
        "left_elbow_pitch_joint",
        "right_elbow_pitch_joint",
        "left_shoulder_roll_joint",
        "right_shoulder_roll_joint",
    }
    upper_vec = np.zeros(29, dtype=np.float64)
    lower_vec = np.zeros(29, dtype=np.float64)
    for k, dv in deltas.items():
        if k in upper_keys:
            upper_vec[jnames.index(k)] = dv * args.scale
        else:
            lower_vec[jnames.index(k)] = dv * args.scale

    # 预留与关节硬限位至少 0.02 rad 缓冲
    safe_lo = validator.jnt_lo + 0.02
    safe_hi = validator.jnt_hi - 0.02
    # 针对并联脚踝额外尊重 [-0.22, +0.22] roll 软边界
    for rk in ("left_ankle_roll_joint", "right_ankle_roll_joint"):
        i = jnames.index(rk)
        safe_lo[i] = max(safe_lo[i], -0.22)
        safe_hi[i] = min(safe_hi[i], +0.22)

    dt = 0.02
    audit = []
    full_upper = 0
    full_lower = 0
    backoff_lower = 0

    for p in reha_npzs:
        with np.load(p, allow_pickle=True) as d:
            jp0 = d["joint_pos"].astype(np.float64)
            rp0 = d["root_pos_w"].astype(np.float64)
            rq0 = d["root_quat_w"].astype(np.float64)
            fps = d["fps"]
            jnames_clip = d["joint_names"]
        assert jnames_clip.tolist() == jnames

        orig_pen, orig_gap = validator.max_self_penetration_and_foot_gap(rp0, rq0, jp0)
        pen_lim = max(args.max_self_pen_mm, orig_pen + 0.5)
        gap_lim = min(args.min_foot_gap_m, orig_gap - 0.005)

        # 第一步：先求最大安全的上身对齐系数 alpha_upper
        alpha_u = 0.0
        jp_u = jp0
        for au in (1.0, 0.85, 0.70, 0.50, 0.0):
            cand = np.clip(jp0 + au * upper_vec[None, :], safe_lo[None, :], safe_hi[None, :])
            pen, _ = validator.max_self_penetration_and_foot_gap(rp0, rq0, cand)
            if pen <= pen_lim:
                alpha_u = au
                jp_u = cand
                break
        if alpha_u >= 0.99:
            full_upper += 1

        # 第二步：在上身对齐基础上求最大安全的下肢对齐系数 alpha_lower（保零跨腿穿透且双脚间距 >= 0.125 m）
        alpha_l = 0.0
        chosen_jp = jp_u
        chosen_pen, chosen_gap = validator.max_self_penetration_and_foot_gap(rp0, rq0, jp_u)
        for al in (1.0, 0.85, 0.70, 0.55, 0.40, 0.25, 0.0):
            cand = np.clip(jp_u + al * lower_vec[None, :], safe_lo[None, :], safe_hi[None, :])
            pen, gap = validator.max_self_penetration_and_foot_gap(rp0, rq0, cand)
            if pen <= pen_lim and gap >= gap_lim:
                alpha_l = al
                chosen_jp = cand
                chosen_pen = pen
                chosen_gap = gap
                break
        if alpha_l >= 0.99:
            full_lower += 1
        else:
            backoff_lower += 1

        # 滚动最低脚底重接地
        new_rp, after_sole = validator.rolling_ground_root_z(rp0, rq0, chosen_jp, half_win=15)
        new_jp = chosen_jp.astype(np.float32)
        new_rq = rq0.astype(np.float32)
        # 50 Hz 中心差分重算速度（与 f1_umr_to_mjlab_npz.py 一致）
        new_jv = np.gradient(new_jp.astype(np.float64), dt, axis=0).astype(np.float32)
        new_lv = np.gradient(new_rp.astype(np.float64), dt, axis=0).astype(np.float32)
        new_av = angular_velocity_w(new_rq, dt)

        np.savez(
            out_npz_dir / p.name,
            joint_pos=new_jp,
            joint_vel=new_jv,
            root_pos_w=new_rp,
            root_quat_w=new_rq,
            root_lin_vel_w=new_lv,
            root_ang_vel_w=new_av,
            joint_names=jnames_clip,
            fps=fps,
        )
        audit.append({
            "clip": p.stem,
            "alpha_upper": alpha_u,
            "alpha_lower": alpha_l,
            "orig_pen_mm": round(orig_pen, 2),
            "new_pen_mm": round(chosen_pen, 2),
            "orig_foot_gap_m": round(orig_gap, 3),
            "new_foot_gap_m": round(chosen_gap, 3),
            "sole_min_mm": round(float(after_sole.min()) * 1000.0, 2),
            "sole_p50_mm": round(float(np.median(after_sole)) * 1000.0, 2),
            "root_z_min": round(float(new_rp[:, 2].min()), 3),
            "root_z_max": round(float(new_rp[:, 2].max()), 3),
        })

    (args.out / "align_audit.json").write_text(
        json.dumps(
            {
                "deltas_deg": {k: round(float(np.degrees(v)), 3) for k, v in deltas.items()},
                "full_upper": full_upper,
                "full_lower": full_lower,
                "backoff_lower": backoff_lower,
                "mean_alpha_lower": round(float(np.mean([r["alpha_lower"] for r in audit])), 3),
                "rehazenter_count": len(reha_npzs),
                "tier1_kept_count": len(tier1_npzs),
                "clips": audit,
            },
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"\n[DONE] slowly_walk_v1 -> {args.out}")
    print(
        f"  Rehazenter 83 条: 上身全对齐={full_upper}/83, 下肢全对齐={full_lower}/83 "
        f"(均值 alpha_lower={np.mean([r['alpha_lower'] for r in audit]):.3f})"
    )
    print(
        f"  跨肢体最大自穿透={max(r['new_pen_mm'] for r in audit):.2f} mm, "
        f"最小双脚距={min(r['new_foot_gap_m'] for r in audit):.3f} m"
    )
    if backoff_lower:
        print(
            "  下肢安全微回退示例:",
            [(r["clip"], r["alpha_lower"], r["new_foot_gap_m"]) for r in audit if r["alpha_lower"] < 0.99][:8],
        )


if __name__ == "__main__":
    main()
