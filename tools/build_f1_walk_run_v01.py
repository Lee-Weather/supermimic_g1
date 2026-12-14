#!/usr/bin/env python3
"""构建实验五（exp_sm_f1_5）走跑一体数据集 datasets/walk_run_v0.1/。

组成（严格对齐 F1-29 29 关节 MJCF 顺序与 4.6 零速直立标准）：
  1. walk_pure_v0.1 全部 103 条（71,834 帧）：守住 SL46-40k 的行走、起停与全向底座；
  2. 4 条 4.6 纯直立双支撑静止保持片段（各 6.0 s / 300 帧，共 1,200 帧）：守住零速站立笔直度；
  3. 从 run_plus_v0.2 经严格物理硬门禁筛选 + 局部超速连续干净子段切片的适速跑步与过渡片段
     （目标最高巡航 2.3 m/s，滑窗 vx_cmd <= 2.40 m/s、瞬时 vx <= 2.65 m/s、单关节角速度 <= 14.66 rad/s、
      z in [0.48, 0.70] m、倾角 <= 30 deg、腰部 0 越界、并联脚踝越界 <= 10%、0 穿地）。

运行示例：
  python tools/build_f1_walk_run_v01.py
"""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[1]
XML = REPO / "mjlab_research/src/mjlab/asset_zoo/robots/weichai_f1_29/xmls/f1_29.xml"
WALK_SRC = REPO / "datasets/walk_pure_v0.1/packed"
RUN_SRC = REPO / "datasets/run_plus_v0.2/packed"
OUT_DIR = REPO / "datasets/walk_run_v0.1"
OUT_PACKED = OUT_DIR / "packed"

FIELDS = (
    "root_pos_w",
    "root_quat_w",
    "root_lin_vel_w",
    "root_ang_vel_w",
    "joint_pos",
    "joint_vel",
)
# 4.6 验证有效的 4 条纯直立双支撑静止帧（来自 walk_pure_v0.1）
UPRIGHT_STAND_FRAMES = (18125, 3462, 66123, 4113)
HOLD_LEN = 300  # 6.0 s @ 50 Hz

# 明确排除非正向跑步类别（推倒恢复、急停侧移、高速倒跑）
EXCLUDE_KEYWORDS = ("recovery_push", "quick_side", "back_run", "run_backwards")

FOOT_GEOMS = (
    ("left_ankle_pitch_link_collision_0", "left_ankle_roll_link_collision_0"),
    ("right_ankle_pitch_link_collision_0", "right_ankle_roll_link_collision_0"),
)

# 跑步子段清洗硬门禁（围绕目标速度 2.3 m/s 与 F1 硬件包络设定）
VX_CMD_MAX = 2.40       # 15 帧滑窗前向速度上限 [m/s]（留 0.10 余量覆盖 2.30 防 clamp）
VX_RAW_MAX = 2.65       # 瞬时前向速度上限 [m/s]
VX_CMD_MIN = -0.50      # 允许起停微负速，排除倒跑
Z_MIN = 0.48            # 骨盆最低高度 [m]
Z_MAX = 0.70            # 骨盆最高高度 [m]
TILT_MAX_DEG = 30.0     # 骨盆最大倾角 [deg]
DQ_MAX_RAD_S = 14.66    # 对齐 F1 下肢电机角速度门禁 [rad/s]
ANKLE_OOB_MAX = 0.10    # 子段并联脚踝软墙外围占比上限
MIN_CLIP_FRAMES = 100   # 切片后最短保留长度 2.0 s（50 Hz）


def load_packed(path: Path) -> dict:
    """加载 packed 目录全部数组与元信息。"""
    out = {k: np.load(path / f"{k}.npy") for k in FIELDS}
    out["ends"] = np.load(path / "motion_ends.npy")
    out["names"] = json.loads((path / "motion_names.json").read_text(encoding="utf-8"))
    out["jnames"] = json.loads((path / "joint_names.json").read_text(encoding="utf-8"))
    return out


def quat_inv_rot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """用 wxyz 四元数的逆将世界系向量旋至机体系。"""
    w = q[:, 0:1]
    u = -q[:, 1:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def quat_tilt_deg(q: np.ndarray) -> np.ndarray:
    """计算骨盆 Z 轴相对竖直方向的倾角 [deg]。"""
    z = np.clip(1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2), -1.0, 1.0)
    return np.degrees(np.arccos(z))


def smooth_clip(arr: np.ndarray, win: int = 15) -> np.ndarray:
    """与 task_spec.py 对齐的片段内中心滑窗均值（不跨片段串扰）。"""
    n = len(arr)
    half = win // 2
    csum = np.concatenate([[0.0], np.cumsum(arr, dtype=np.float64)])
    idx = np.arange(n)
    lo = np.maximum(0, idx - half)
    hi = np.minimum(n, idx + half + 1)
    return ((csum[hi] - csum[lo]) / (hi - lo)).astype(np.float32)


def compute_sole_z(d: dict) -> np.ndarray:
    """基于 F1 MJCF 精确计算每帧左右脚底碰撞网格最低点高度 [m]。"""
    model = mujoco.MjModel.from_xml_path(str(XML))
    data = mujoco.MjData(model)
    foot_parts = []
    for side in FOOT_GEOMS:
        sp = []
        for gn in side:
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gn)
            mesh = model.geom_dataid[gid]
            adr, num = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            sp.append((gid, model.mesh_vert[adr : adr + num].copy()))
        foot_parts.append(sp)

    n = len(d["joint_pos"])
    sole_lr = np.empty((n, 2), dtype=np.float32)
    for t in range(n):
        data.qpos[:3] = d["root_pos_w"][t]
        data.qpos[3:7] = d["root_quat_w"][t]
        data.qpos[7:] = d["joint_pos"][t]
        mujoco.mj_kinematics(model, data)
        for si, sp in enumerate(foot_parts):
            low = 1e9
            for gid, verts in sp:
                wz = verts @ data.geom_xmat[gid].reshape(3, 3)[2] + data.geom_xpos[gid][2]
                m = float(wz.min())
                if m < low:
                    low = m
            sole_lr[t, si] = low
    return sole_lr


def ankle_oob_mask(jp: np.ndarray, idx: dict[str, int]) -> np.ndarray:
    """检测是否超出部署侧并联脚踝安全包络外围。"""
    oob = np.zeros(len(jp), dtype=bool)
    for side in ("left", "right"):
        ap = jp[:, idx[f"{side}_ankle_pitch_joint"]]
        ar = jp[:, idx[f"{side}_ankle_roll_joint"]]
        abs_r = np.abs(ar)
        lo = np.maximum(-0.45, -0.50 + 0.60 * abs_r)
        hi = np.minimum(0.50, 0.56 - 0.70 * abs_r)
        oob |= (abs_r > 0.35) | (ap < lo - 0.05) | (ap > hi + 0.05)
    return oob


def lumbar_oob_mask(jp: np.ndarray, idx: dict[str, int]) -> np.ndarray:
    """检测是否越过真机腰部急停保护边界。"""
    lp = jp[:, idx["lumbar_pitch_joint"]]
    lr = jp[:, idx["lumbar_roll_joint"]]
    return (lr < -0.31) | (lr > 0.295) | (lp < -0.22) | (lp > 0.75)


def longest_true_run(mask: np.ndarray) -> tuple[int, int]:
    """返回布尔数组中连续为 True 的最长半开区间 [a, b)。"""
    best_a, best_b = 0, 0
    cur_a = -1
    for i, ok in enumerate(mask):
        if ok and cur_a < 0:
            cur_a = i
        elif not ok and cur_a >= 0:
            if i - cur_a > best_b - best_a:
                best_a, best_b = cur_a, i
            cur_a = -1
    if cur_a >= 0 and len(mask) - cur_a > best_b - best_a:
        best_a, best_b = cur_a, len(mask)
    return best_a, best_b


def main() -> None:
    walk = load_packed(WALK_SRC)
    run = load_packed(RUN_SRC)
    assert walk["jnames"] == run["jnames"], "walk 与 run 关节顺序不一致！"
    assert len(walk["ends"]) == 103 and walk["ends"][-1] == 71834
    jnames = walk["jnames"]
    idx = {n: i for i, n in enumerate(jnames)}

    # 1. 对 run_plus_v0.2 逐帧计算物理量与门禁掩码
    vb_run = quat_inv_rot(run["root_quat_w"], run["root_lin_vel_w"])
    wb_run = quat_inv_rot(run["root_quat_w"], run["root_ang_vel_w"])
    tilt_run = quat_tilt_deg(run["root_quat_w"])
    dq_run = np.abs(run["joint_vel"]).max(axis=1)
    ank_oob = ankle_oob_mask(run["joint_pos"], idx)
    lmb_oob = lumbar_oob_mask(run["joint_pos"], idx)
    sole_run = compute_sole_z(run)

    run_starts = np.concatenate([[0], run["ends"][:-1]])
    kept_slices: list[dict] = []
    rejected: list[dict] = []

    for ci, (s, e, name) in enumerate(zip(run_starts, run["ends"], run["names"])):
        low = name.lower()
        if any(k in low for k in EXCLUDE_KEYWORDS):
            rejected.append({"name": name, "reason": "excluded_category"})
            continue

        vxc = smooth_clip(vb_run[s:e, 0], 15)
        wzc = smooth_clip(wb_run[s:e, 2], 15)
        raw_vx = vb_run[s:e, 0]
        z = run["root_pos_w"][s:e, 2]
        tlt = tilt_run[s:e]
        dq = dq_run[s:e]
        smin = sole_run[s:e].min(axis=1)
        loob = lmb_oob[s:e]

        frame_ok = (
            (vxc <= VX_CMD_MAX)
            & (raw_vx <= VX_RAW_MAX)
            & (vxc >= VX_CMD_MIN)
            & (z >= Z_MIN)
            & (z <= Z_MAX)
            & (tlt <= TILT_MAX_DEG)
            & (dq <= DQ_MAX_RAD_S)
            & (~loob)
            & (smin >= -0.015)
        )
        a, b = longest_true_run(frame_ok)
        seg_len = b - a
        if seg_len < MIN_CLIP_FRAMES:
            rejected.append(
                {
                    "name": name,
                    "reason": f"clean_span_too_short({seg_len}<{MIN_CLIP_FRAMES})",
                    "orig_len": int(e - s),
                    "vxc_range": [round(float(vxc.min()), 2), round(float(vxc.max()), 2)],
                    "dq_max": round(float(dq.max()), 2),
                }
            )
            continue

        # 切片后按切片自身重新算一次 15 帧滑窗，确保无任何边界跳变
        gs, ge = int(s + a), int(s + b)
        sub_vxc = smooth_clip(vb_run[gs:ge, 0], 15)
        sub_wzc = smooth_clip(wb_run[gs:ge, 2], 15)
        sub_aoob = float(ank_oob[gs:ge].mean())
        sub_flight = float(((sole_run[gs:ge, 0] > 0.015) & (sole_run[gs:ge, 1] > 0.015)).mean())

        if sub_aoob > ANKLE_OOB_MAX:
            rejected.append(
                {
                    "name": name,
                    "reason": f"ankle_oob({sub_aoob:.3f}>{ANKLE_OOB_MAX})",
                    "slice": [a, b],
                }
            )
            continue
        if float(sub_vxc.max()) < 1.15:
            rejected.append(
                {
                    "name": name,
                    "reason": f"no_run_speed(vxc_max={sub_vxc.max():.2f}<1.15)",
                    "slice": [a, b],
                }
            )
            continue

        sliced = bool((a > 0) or (b < (e - s)))
        out_name = f"run5_{name}__s{a}_{b}" if sliced else f"run5_{name}"
        kept_slices.append(
            {
                "name": out_name,
                "source_clip": name,
                "global_start": gs,
                "global_end": ge,
                "local_slice": [int(a), int(b)],
                "orig_frames": int(e - s),
                "frames": int(seg_len),
                "dur_s": round(seg_len / 50.0, 2),
                "sliced": sliced,
                "vx_cmd_min": round(float(sub_vxc.min()), 3),
                "vx_cmd_mean": round(float(sub_vxc.mean()), 3),
                "vx_cmd_max": round(float(sub_vxc.max()), 3),
                "vx_raw_max": round(float(vb_run[gs:ge, 0].max()), 3),
                "wz_cmd_abs_max": round(float(np.abs(sub_wzc).max()), 3),
                "flight_ratio": round(sub_flight, 3),
                "ankle_oob_ratio": round(sub_aoob, 4),
                "dq_max": round(float(dq_run[gs:ge].max()), 2),
                "z_min": round(float(run["root_pos_w"][gs:ge, 2].min()), 3),
                "tilt_max_deg": round(float(tilt_run[gs:ge].max()), 2),
            }
        )

    # 2. 组装 walk_pure_v0.1 (103) + hold46 (4) + kept_slices (M)
    chunks: dict[str, list[np.ndarray]] = {k: [walk[k]] for k in FIELDS}
    lengths: list[int] = np.diff(np.concatenate([[0], walk["ends"]])).tolist()
    out_names: list[str] = list(walk["names"])

    # 追加 4 条纯直立静止片段
    for fidx in UPRIGHT_STAND_FRAMES:
        for k in FIELDS:
            arr = np.repeat(walk[k][fidx : fidx + 1], HOLD_LEN, axis=0)
            if "vel" in k:
                arr = np.zeros_like(arr)
            chunks[k].append(arr)
        lengths.append(HOLD_LEN)
        out_names.append(f"hold46_{fidx}")

    # 追加精选跑步与过渡片段
    for item in kept_slices:
        gs, ge = item["global_start"], item["global_end"]
        for k in FIELDS:
            chunks[k].append(run[k][gs:ge].copy())
        lengths.append(item["frames"])
        out_names.append(item["name"])

    OUT_PACKED.mkdir(parents=True, exist_ok=True)
    merged = {k: np.concatenate(chunks[k], axis=0).astype(np.float32) for k in FIELDS}
    ends = np.cumsum(lengths, dtype=np.int64)
    for k, arr in merged.items():
        np.save(OUT_PACKED / f"{k}.npy", arr)
    np.save(OUT_PACKED / "motion_ends.npy", ends)
    (OUT_PACKED / "motion_names.json").write_text(
        json.dumps(out_names, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (OUT_PACKED / "joint_names.json").write_text(
        json.dumps(jnames, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 3. 统计全集合包的滑窗速度分布与五档语义分布
    starts_all = np.concatenate([[0], ends[:-1]])
    vb_all = quat_inv_rot(merged["root_quat_w"], merged["root_lin_vel_w"])
    wb_all = quat_inv_rot(merged["root_quat_w"], merged["root_ang_vel_w"])
    vxc_all = np.empty(len(vb_all), dtype=np.float32)
    vyc_all = np.empty(len(vb_all), dtype=np.float32)
    wzc_all = np.empty(len(vb_all), dtype=np.float32)
    for s, e in zip(starts_all, ends):
        vxc_all[s:e] = smooth_clip(vb_all[s:e, 0], 15)
        vyc_all[s:e] = smooth_clip(vb_all[s:e, 1], 15)
        wzc_all[s:e] = smooth_clip(wb_all[s:e, 2], 15)

    # 速度分桶统计（秒）
    speed_bins = {}
    for lo, hi, label in [
        (-1.0, -0.15, "back_lt_-0.15"),
        (-0.15, 0.15, "still_-0.15_0.15"),
        (0.15, 0.50, "slow_0.15_0.50"),
        (0.50, 1.00, "walk_0.50_1.00"),
        (1.00, 1.40, "bridge_1.00_1.40"),
        (1.40, 1.80, "jog_1.40_1.80"),
        (1.80, 2.10, "run_1.80_2.10"),
        (2.10, 2.45, "fast_2.10_2.45"),
        (2.45, 9.00, "over_2.45"),
    ]:
        cnt = int(((vxc_all >= lo) & (vxc_all < hi)).sum())
        speed_bins[label] = {"frames": cnt, "sec": round(cnt / 50.0, 2)}

    run_only_frames = sum(x["frames"] for x in kept_slices)
    run_mask = np.zeros(len(vb_all), dtype=bool)
    run_mask[71834 + 4 * HOLD_LEN :] = True
    manifest = {
        "dataset": "walk_run_v0.1",
        "description": "实验五（exp_sm_f1_5）F1-29 走跑一体数据集：walk_pure_v0.1 (103) + 4.6纯直立静止 (4) + run_plus_v0.2 物理门禁清洗切片适速跑 (目标 <= 2.3 m/s)",
        "gates": {
            "vx_cmd_max": VX_CMD_MAX,
            "vx_raw_max": VX_RAW_MAX,
            "vx_cmd_min": VX_CMD_MIN,
            "z_range": [Z_MIN, Z_MAX],
            "tilt_max_deg": TILT_MAX_DEG,
            "dq_max_rad_s": DQ_MAX_RAD_S,
            "ankle_oob_max": ANKLE_OOB_MAX,
            "min_clip_frames": MIN_CLIP_FRAMES,
            "exclude_keywords": list(EXCLUDE_KEYWORDS),
        },
        "summary": {
            "total_clips": len(out_names),
            "walk_clips": 103,
            "stand_hold_clips": len(UPRIGHT_STAND_FRAMES),
            "run_clips": len(kept_slices),
            "run_clips_full": sum(1 for x in kept_slices if not x["sliced"]),
            "run_clips_sliced": sum(1 for x in kept_slices if x["sliced"]),
            "run_rejected_clips": len(rejected),
            "total_frames": int(ends[-1]),
            "total_duration_s": round(int(ends[-1]) / 50.0, 2),
            "walk_frames": 71834,
            "stand_hold_frames": len(UPRIGHT_STAND_FRAMES) * HOLD_LEN,
            "run_frames": int(run_only_frames),
            "run_duration_s": round(run_only_frames / 50.0, 2),
            "run_turn_left_s": round(float(((vxc_all >= 1.1) & (wzc_all > 0.35) & run_mask).sum()) / 50.0, 2),
            "run_turn_right_s": round(float(((vxc_all >= 1.1) & (wzc_all < -0.35) & run_mask).sum()) / 50.0, 2),
            "run_straight_s": round(float(((vxc_all >= 1.2) & (np.abs(wzc_all) <= 0.35) & run_mask).sum()) / 50.0, 2),
            "run_transitions_count": sum(1 for x in kept_slices if x["vx_cmd_min"] < 0.6 and x["vx_cmd_max"] >= 1.4),
        },
        "speed_bins_all": speed_bins,
        "run_clips_kept": kept_slices,
        "run_clips_rejected": rejected,
    }
    (OUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(json.dumps(manifest["summary"], indent=2, ensure_ascii=False))
    print("\n=== 全集合包 15 帧滑窗 vx_cmd 分布 ===")
    for k, v in speed_bins.items():
        print(f"  {k:20s}: {v['frames']:6d} frames ({v['sec']:6.1f} s)")
    print(f"\n=== 切片救回片段 ({manifest['summary']['run_clips_sliced']} 条) ===")
    for x in kept_slices:
        if x["sliced"]:
            print(
                f"  {x['source_clip'][:44]:44s} slice={x['local_slice']} {x['dur_s']:4.2f}s "
                f"vxc=[{x['vx_cmd_min']:+.2f},{x['vx_cmd_max']:.2f}] flt={x['flight_ratio']:.2f} dq={x['dq_max']:.1f} ank={x['ankle_oob_ratio']:.3f}"
            )


if __name__ == "__main__":
    main()
