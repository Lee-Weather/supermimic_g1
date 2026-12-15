#!/usr/bin/env python3
"""构建实验 5.2（exp_sm_f1_5.2）左右严格对称走跑数据集 datasets/walk_run_v0.2/。

在 datasets/walk_run_v0.1/（168 条 / 87,480 帧）基础上，对其全部 61 条适速跑步段
（run5_*）应用经 MuJoCo 29-DoF 正运动学（FK）验证（最大位置+旋转误差 1.76e-4 m）的
严格物理左右镜像，追加 61 条 run5m_* 镜像跑步段：
  - 总计 229 条 / 101,926 帧（33.98 min）；
  - 跑步段由 61 条 / 288.9 s 翻倍至 122 条 / 577.8 s；
  - 跑中左转与右转时长由 82.0 s vs 64.0 s 严格拉平至 146.0 s vs 146.0 s（50/50）；
  - 从数据根源彻底消除直线跑固有偏航与左右腿发力不对称。
"""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[1]
XML = REPO / "mjlab_research/src/mjlab/asset_zoo/robots/weichai_f1_29/xmls/f1_29.xml"
SRC_DIR = REPO / "datasets/walk_run_v0.1"
SRC_PACKED = SRC_DIR / "packed"
OUT_DIR = REPO / "datasets/walk_run_v0.2"
OUT_PACKED = OUT_DIR / "packed"

FIELDS = (
    "root_pos_w",
    "root_quat_w",
    "root_lin_vel_w",
    "root_ang_vel_w",
    "joint_pos",
    "joint_vel",
)

# 经 F1-29 MJCF 29-DoF 全关节 FK 镜像验证（随机姿态最大误差 1.76e-4 m）的精确符号表
MIRROR_SIGN_BY_JOINT = {
    "lumbar_yaw_joint": -1.0,
    "lumbar_roll_joint": -1.0,
    "lumbar_pitch_joint": 1.0,
    "left_shoulder_pitch_joint": 1.0,
    "left_shoulder_roll_joint": 1.0,
    "left_shoulder_yaw_joint": -1.0,
    "left_elbow_pitch_joint": 1.0,
    "left_elbow_yaw_joint": -1.0,
    "left_wrist_pitch_joint": -1.0,
    "left_wrist_roll_joint": -1.0,
    "right_shoulder_pitch_joint": 1.0,
    "right_shoulder_roll_joint": 1.0,
    "right_shoulder_yaw_joint": -1.0,
    "right_elbow_pitch_joint": 1.0,
    "right_elbow_yaw_joint": -1.0,
    "right_wrist_pitch_joint": -1.0,
    "right_wrist_roll_joint": -1.0,
    "left_hip_pitch_joint": 1.0,
    "left_hip_roll_joint": -1.0,
    "left_hip_yaw_joint": -1.0,
    "left_knee_pitch_joint": 1.0,
    "left_ankle_pitch_joint": 1.0,
    "left_ankle_roll_joint": -1.0,
    "right_hip_pitch_joint": 1.0,
    "right_hip_roll_joint": -1.0,
    "right_hip_yaw_joint": -1.0,
    "right_knee_pitch_joint": 1.0,
    "right_ankle_pitch_joint": 1.0,
    "right_ankle_roll_joint": -1.0,
}


def build_perm_sign(jnames: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """根据 joint_names 构造左右互换索引 perm 与精确符号向量 sign。"""
    name2idx = {n: i for i, n in enumerate(jnames)}
    perm = np.arange(len(jnames), dtype=np.int64)
    sign = np.empty(len(jnames), dtype=np.float32)
    for i, n in enumerate(jnames):
        sign[i] = np.float32(MIRROR_SIGN_BY_JOINT[n])
        if n.startswith("left_"):
            perm[i] = name2idx["right_" + n[5:]]
        elif n.startswith("right_"):
            perm[i] = name2idx["left_" + n[6:]]
    return perm, sign


def mirror_segment(seg: dict[str, np.ndarray], perm: np.ndarray, sign: np.ndarray) -> dict[str, np.ndarray]:
    """对单条片段做关于世界系 XZ 平面（y -> -y）的严格物理左右镜像。"""
    pos = seg["root_pos_w"].copy()
    pos[:, 1] = -pos[:, 1]

    # 四元数 wxyz 关于 XZ 平面反射：(w, x, y, z) -> (w, -x, y, -z)
    quat = seg["root_quat_w"].copy()
    quat[:, 1] = -quat[:, 1]
    quat[:, 3] = -quat[:, 3]

    lin = seg["root_lin_vel_w"].copy()
    lin[:, 1] = -lin[:, 1]

    ang = seg["root_ang_vel_w"].copy()
    ang[:, 0] = -ang[:, 0]
    ang[:, 2] = -ang[:, 2]

    jp = seg["joint_pos"][:, perm] * sign[None, :]
    jv = seg["joint_vel"][:, perm] * sign[None, :]
    return {
        "root_pos_w": pos.astype(np.float32),
        "root_quat_w": quat.astype(np.float32),
        "root_lin_vel_w": lin.astype(np.float32),
        "root_ang_vel_w": ang.astype(np.float32),
        "joint_pos": jp.astype(np.float32),
        "joint_vel": jv.astype(np.float32),
    }


def verify_mirror_fk_sample(orig: dict[str, np.ndarray], mir: dict[str, np.ndarray]) -> float:
    """抽检原始与镜像跑步帧的双脚踝世界位置对称误差（应 < 1 mm）。"""
    m = mujoco.MjModel.from_xml_path(str(XML))
    d1, d2 = mujoco.MjData(m), mujoco.MjData(m)
    la = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    ra = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
    step = max(1, len(orig["joint_pos"]) // 200)
    worst = 0.0
    for t in range(0, len(orig["joint_pos"]), step):
        d1.qpos[:3], d1.qpos[3:7], d1.qpos[7:] = orig["root_pos_w"][t], orig["root_quat_w"][t], orig["joint_pos"][t]
        d2.qpos[:3], d2.qpos[3:7], d2.qpos[7:] = mir["root_pos_w"][t], mir["root_quat_w"][t], mir["joint_pos"][t]
        mujoco.mj_kinematics(m, d1)
        mujoco.mj_kinematics(m, d2)
        p_l1, p_r1 = d1.xpos[la], d1.xpos[ra]
        p_l2, p_r2 = d2.xpos[la], d2.xpos[ra]
        e1 = float(np.linalg.norm(p_r2 - np.array([p_l1[0], -p_l1[1], p_l1[2]])))
        e2 = float(np.linalg.norm(p_l2 - np.array([p_r1[0], -p_r1[1], p_r1[2]])))
        worst = max(worst, e1, e2)
    return worst


def quat_inv_rot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w = q[:, 0:1]
    u = -q[:, 1:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def main() -> None:
    if not (SRC_PACKED / "motion_ends.npy").exists():
        raise FileNotFoundError(f"未找到源数据集: {SRC_PACKED}")
    src = {k: np.load(SRC_PACKED / f"{k}.npy") for k in FIELDS}
    ends = np.load(SRC_PACKED / "motion_ends.npy").astype(np.int64)
    names: list[str] = json.loads((SRC_PACKED / "motion_names.json").read_text(encoding="utf-8"))
    jnames: list[str] = json.loads((SRC_PACKED / "joint_names.json").read_text(encoding="utf-8"))
    src_manifest = json.loads((SRC_DIR / "manifest.json").read_text(encoding="utf-8"))

    perm, sign = build_perm_sign(jnames)
    starts = np.concatenate([[0], ends[:-1]])

    # 收集所有原 168 条 + 61 条镜像跑步段
    out_arrays: dict[str, list[np.ndarray]] = {k: [src[k]] for k in FIELDS}
    out_lengths: list[int] = [int(e - s) for s, e in zip(starts, ends)]
    out_names: list[str] = list(names)

    orig_run_slices: dict[str, list[np.ndarray]] = {k: [] for k in FIELDS}
    mir_run_slices: dict[str, list[np.ndarray]] = {k: [] for k in FIELDS}

    kept_by_name = {item["name"]: item for item in src_manifest["run_clips_kept"]}
    mirrored_manifest_items: list[dict] = []

    run_count = 0
    for s, e, name in zip(starts, ends, names):
        if not name.startswith("run5_"):
            continue
        run_count += 1
        seg = {k: src[k][s:e] for k in FIELDS}
        mseg = mirror_segment(seg, perm, sign)
        for k in FIELDS:
            out_arrays[k].append(mseg[k])
            orig_run_slices[k].append(seg[k])
            mir_run_slices[k].append(mseg[k])
        out_lengths.append(int(e - s))
        mname = "run5m_" + name[len("run5_") :]
        out_names.append(mname)

        meta = dict(kept_by_name[name])
        meta["name"] = mname
        meta["mirrored_from"] = name
        mirrored_manifest_items.append(meta)

    assert run_count == 61, f"期望 61 条跑步段，实际 {run_count}"

    # FK 逐帧抽检双脚对称误差
    fk_err = verify_mirror_fk_sample(
        {k: np.concatenate(orig_run_slices[k], axis=0) for k in FIELDS},
        {k: np.concatenate(mir_run_slices[k], axis=0) for k in FIELDS},
    )
    print(f"[v0.2] 61 条镜像跑步段 FK 双脚对称最大误差: {fk_err:.3e} m")
    assert fk_err < 1e-3, f"镜像 FK 对称误差异常: {fk_err}"

    # 写出 packed 目录
    OUT_PACKED.mkdir(parents=True, exist_ok=True)
    merged = {k: np.concatenate(out_arrays[k], axis=0).astype(np.float32) for k in FIELDS}
    out_ends = np.cumsum(out_lengths, dtype=np.int64)
    for k, arr in merged.items():
        np.save(OUT_PACKED / f"{k}.npy", arr)
    np.save(OUT_PACKED / "motion_ends.npy", out_ends)
    (OUT_PACKED / "motion_names.json").write_text(json.dumps(out_names, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_PACKED / "joint_names.json").write_text(json.dumps(jnames, indent=2, ensure_ascii=False), encoding="utf-8")

    # 统计镜像后跑步段的左右转严格对称性
    all_run_q = np.concatenate(orig_run_slices["root_quat_w"] + mir_run_slices["root_quat_w"], axis=0)
    all_run_lv = np.concatenate(orig_run_slices["root_lin_vel_w"] + mir_run_slices["root_lin_vel_w"], axis=0)
    all_run_av = np.concatenate(orig_run_slices["root_ang_vel_w"] + mir_run_slices["root_ang_vel_w"], axis=0)
    vb = quat_inv_rot(all_run_q, all_run_lv)
    wb = quat_inv_rot(all_run_q, all_run_av)
    run_mask = vb[:, 0] >= 1.25
    left_s = float((run_mask & (wb[:, 2] > 0.12)).sum()) / 50.0
    right_s = float((run_mask & (wb[:, 2] < -0.12)).sum()) / 50.0
    straight_s = float((run_mask & (np.abs(wb[:, 2]) <= 0.12)).sum()) / 50.0
    mean_wz = float(wb[run_mask, 2].mean())

    summary = dict(src_manifest["summary"])
    summary.update(
        total_clips=len(out_ends),
        run_clips=122,
        run_clips_orig=61,
        run_clips_mirrored=61,
        total_frames=int(out_ends[-1]),
        total_duration_s=round(float(out_ends[-1]) / 50.0, 2),
        run_frames=int(len(all_run_q)),
        run_duration_s=round(len(all_run_q) / 50.0, 2),
        run_turn_left_gt0p12_s=round(left_s, 2),
        run_turn_right_lt_neg0p12_s=round(right_s, 2),
        run_straight_abs_wz_le0p12_s=round(straight_s, 2),
        run_mean_wz_rad_s=round(mean_wz, 6),
        mirror_fk_max_err_m=round(fk_err, 6),
    )

    manifest = {
        "dataset": "walk_run_v0.2",
        "description": "实验 5.2（exp_sm_f1_5.2）左右严格对称走跑数据集：walk_run_v0.1 (168) + 61 条 FK 认证物理左右镜像跑步段 = 229 条",
        "source_dataset": "walk_run_v0.1",
        "summary": summary,
        "run_clips_kept": src_manifest["run_clips_kept"] + mirrored_manifest_items,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[OK] 构建完成 {OUT_PACKED}: clips={len(out_ends)}, frames={int(out_ends[-1])} "
        f"({int(out_ends[-1])/50.0/60.0:.2f} min)"
    )
    print(
        f"     跑速段(vx>=1.25): straight(|wz|<=0.12)={straight_s:.1f}s | "
        f"left={left_s:.1f}s | right={right_s:.1f}s | mean_wz={mean_wz:+.6f} rad/s"
    )


if __name__ == "__main__":
    main()
