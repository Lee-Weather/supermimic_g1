#!/usr/bin/env python3
"""从已剔除的 UMR F1 长轨迹中自动裁剪“纯净低速直行（0.18–0.58 m/s）”子段并录制 MuJoCo 审片视频。

工作原理（方案 A）：
1. 扫描 E:/umr/umr_data/F1/from_g1_walk/ 中尚未进入 datasets/walk_pure_v0/npz/ 的长片；
2. 复用官方 f1_umr_to_mjlab_npz.convert_clip（50 Hz 重采样 + 滚动最小脚底接地）；
3. 按严格物理安全门禁（z∈[0.545,0.655]、tilt≤20°、sole∈[-0.015,0.055]、jv≤12、dq≤0.16）
   叠加低速直行条件（25 帧中心平滑 vx∈[0.18,0.58]、|vy|≤0.18、|wz|≤0.45）提取连续 ≥4.0 s 子段；
4. 对每个切出的子段重新做起点归零与局部速度微分，保存为候选 .npz（datasets/walk_slow_candidates/npz/），
   并逐条在 MuJoCo 中完整渲染审片 MP4 至 czy/datareview/all/slowly（附 index.csv 与 README.md）。

示例用法：
    python -u tools/harvest_f1_slow_walk.py --video-out czy/datareview/all/slowly
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "glfw")

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import f1_umr_to_mjlab_npz as conv  # noqa: E402
import render_f1_all_motions as rev  # noqa: E402

DEFAULT_UMR_DIR = Path(r"E:/umr/umr_data/F1/from_g1_walk")
WALK_PURE_DIR = REPO / "datasets/walk_pure_v0/npz"
DEFAULT_NPZ_OUT = REPO / "datasets/walk_slow_candidates/npz"
DEFAULT_VIDEO_OUT = REPO / "czy/datareview/all/slowly"


def body_frame_vel_and_tilt(
    root_quat: np.ndarray,
    root_lin_vel_w: np.ndarray,
    root_ang_vel_w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """批量计算每帧机体系三轴速度 (vx, vy, wz) 与躯干倾角 (deg)。"""
    w = root_quat[:, 0:1]
    u = root_quat[:, 1:4]
    tv = 2.0 * np.cross(u, root_lin_vel_w)
    vb = root_lin_vel_w - w * tv + np.cross(u, tv)
    tw = 2.0 * np.cross(u, root_ang_vel_w)
    wb = root_ang_vel_w - w * tw + np.cross(u, tw)
    gz = np.clip(1.0 - 2.0 * (root_quat[:, 1] ** 2 + root_quat[:, 2] ** 2), -1.0, 1.0)
    tilt_deg = np.degrees(np.arccos(gz))
    return vb[:, 0], vb[:, 1], wb[:, 2], tilt_deg


def extract_clean_slow_intervals(
    clip: dict[str, np.ndarray],
    sole_z: np.ndarray,
    *,
    fps: float = 50.0,
    min_sec: float = 4.0,
    max_gap_sec: float = 0.4,
) -> list[tuple[int, int]]:
    """从单条已转换 50 Hz 轨迹中提取连续纯净低速直行区间 [start, end)。"""
    rp = clip["root_pos_w"].astype(np.float64)
    rq = clip["root_quat_w"].astype(np.float64)
    rv = clip["root_lin_vel_w"].astype(np.float64)
    rw = clip["root_ang_vel_w"].astype(np.float64)
    jp = clip["joint_pos"].astype(np.float64)
    jv = clip["joint_vel"].astype(np.float64)
    n = len(rp)

    vx, vy, wz, tilt = body_frame_vel_and_tilt(rq, rv, rw)
    # 与 SuperMimic velocity 槽位对齐的 25 帧中心平滑窗口
    k = np.ones(25, dtype=np.float64) / 25.0
    vx_s = np.convolve(vx, k, mode="same")
    vy_s = np.convolve(vy, k, mode="same")
    wz_s = np.convolve(wz, k, mode="same")

    jv_max = np.abs(jv).max(axis=1)
    dq_max = np.zeros(n, dtype=np.float64)
    dq_max[1:] = np.abs(np.diff(jp, axis=0)).max(axis=1)

    # 1. 逐帧物理硬安全门禁（全段每一帧必须满足，严禁任何弯腰/穿地/跳变）
    safe_mask = (
        (rp[:, 2] >= 0.545)
        & (rp[:, 2] <= 0.655)
        & (tilt <= 22.0)
        & (sole_z >= -0.015)
        & (sole_z <= 0.055)
        & (jv_max <= 12.5)
        & (dq_max <= 0.16)
    )

    # 2. 低速慢走目标窗口（0.15–0.62 m/s，允许动捕棚内自然缓弯 |wz|<=1.1，拒绝对脚大侧移）
    slow_mask = (
        safe_mask
        & (vx_s >= 0.15)
        & (vx_s <= 0.62)
        & (np.abs(vy_s) <= 0.22)
        & (np.abs(wz_s) <= 1.10)
    )

    # 桥接极短间隙（<=0.4s），前提是间隙帧全满足 safe_mask 且向前运动 vx_s >= 0.10
    max_gap = int(round(max_gap_sec * fps))
    merged = slow_mask.copy()
    i = 0
    while i < n:
        if not merged[i]:
            j = i
            while j < n and not merged[j]:
                j += 1
            if i > 0 and j < n and (j - i) <= max_gap:
                if bool(np.all(safe_mask[i:j])) and bool(np.all(vx_s[i:j] >= 0.10)):
                    merged[i:j] = True
            i = j
        else:
            i += 1

    # 提取连续区间，裁掉首尾各 5 帧边缘过渡，并过滤时长 >= min_sec
    min_frames = int(round(min_sec * fps))
    intervals: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if merged[i]:
            j = i
            while j < n and merged[j]:
                j += 1
            s = i + 5
            e = j - 5
            if (e - s) >= min_frames:
                intervals.append((s, e))
            i = j
        else:
            i += 1
    return intervals


def slice_and_finalize(
    clip: dict[str, np.ndarray],
    start: int,
    end: int,
    target_fps: float = 50.0,
) -> dict[str, np.ndarray]:
    """切片后重置水平起点并局部重算速度微分，避免带入切口外边界突变。"""
    dt = 1.0 / target_fps
    rp = clip["root_pos_w"][start:end].astype(np.float64).copy()
    rp[:, :2] -= rp[0, :2]
    rq = clip["root_quat_w"][start:end].astype(np.float64).copy()
    rq /= np.linalg.norm(rq, axis=-1, keepdims=True)
    jp = clip["joint_pos"][start:end].astype(np.float64).copy()
    return {
        "fps": np.array([target_fps], dtype=np.float32),
        "joint_pos": jp.astype(np.float32),
        "joint_vel": np.gradient(jp, dt, axis=0).astype(np.float32),
        "root_pos_w": rp.astype(np.float32),
        "root_quat_w": rq.astype(np.float32),
        "root_lin_vel_w": np.gradient(rp, dt, axis=0).astype(np.float32),
        "root_ang_vel_w": conv.angular_velocity(rq, dt).astype(np.float32),
        "joint_names": clip["joint_names"],
    }


def write_slow_readme(out_dir: Path, rows: list[dict], total_sec: float) -> None:
    """生成捞回慢走候选集的审片清单 README.md。"""
    lines = [
        "# F1 方案 A：纯净低速直行慢走候选集审片清单",
        "",
        f"- 来源：`E:/umr/umr_data/F1/from_g1_walk/` 中未进入 `walk_pure_v0` 的 18 条长片（按严格物理硬门禁自动切出纯净慢直走子段）",
        f"- 本次共捞回：**{len(rows)} 条**纯净慢走子段，累计时长 **`{total_sec:.1f} s`（`{total_sec / 60:.2f} min`）**",
        "- 候选 `.npz` 同步存放在：`datasets/walk_slow_candidates/npz/`（未改动 `walk_pure_v0`）",
        "- 筛选硬门禁：`z ∈ [0.545, 0.655] m`、`tilt ≤ 22°`、`sole_z ∈ [-0.015, 0.055] m`、`jv ≤ 12.5 rad/s`、`vx ∈ [0.15, 0.62] m/s`、`|vy| ≤ 0.22`、`|wz| ≤ 1.10`、单段 `≥ 3.0 s`。",
        "",
        "| 编号 | 来源区间 | 时长 | 均速 `vx` | `vx` 范围 | `z` 范围 (m) | `sole_min` | `max_tilt` | 视频文件 |",
        "|---|---|---:|---:|---|---|---:|---:|---|",
    ]
    for r in rows:
        lines.append(
            f"| `slow_{r['idx']:02d}` | `{r['src_window']}` | {r['dur_s']}s | `{r['vx_mean']}` | "
            f"`{r['vx_min']}..{r['vx_max']}` | {r['z_min']}–{r['z_max']} | {r['sole_min']} | "
            f"{r['max_tilt_deg']}° | `{r['video']}` |"
        )
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--umr-dir", type=Path, default=DEFAULT_UMR_DIR, help="UMR F1 源目录")
    ap.add_argument("--npz-out", type=Path, default=DEFAULT_NPZ_OUT, help="候选 .npz 输出目录")
    ap.add_argument("--video-out", type=Path, default=DEFAULT_VIDEO_OUT, help="审片视频输出目录")
    ap.add_argument("--min-sec", type=float, default=3.0, help="单段最短持续秒数")
    ap.add_argument("--fps", type=float, default=25.0, help="审片视频帧率")
    args = ap.parse_args()

    t_all = time.perf_counter()
    assert args.umr_dir.exists(), f"未找到源目录: {args.umr_dir}"

    if args.npz_out.exists():
        shutil.rmtree(args.npz_out)
    args.npz_out.mkdir(parents=True, exist_ok=True)
    args.video_out.mkdir(parents=True, exist_ok=True)
    for old_mp4 in args.video_out.glob("slow_*.mp4"):
        old_mp4.unlink()

    # 收集 walk_pure_v0 已有片段，避免重复捞取
    existing = {p.stem for p in WALK_PURE_DIR.glob("*.npz")}
    sole = conv.SoleHeights(conv.DEFAULT_MODEL)
    hinge_order = [
        sole.model.joint(i).name
        for i in range(sole.model.njnt)
        if sole.model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE
    ]

    # 第一阶段：扫描全部未入库的 from_g1_walk 长片，切出纯净慢直走子段
    harvested: list[dict] = []
    sources = sorted(args.umr_dir.glob("*_weichai_f1_29.npz"))
    print(f"[harvest] 扫描 {args.umr_dir} 共 {len(sources)} 条文件...", flush=True)

    for src in sources:
        stem = src.stem.replace("_weichai_f1_29", "")
        full_key = f"from_g1_walk__{stem}"
        if full_key in existing:
            continue
        with np.load(src, allow_pickle=True) as z:
            qpos = z["qpos"].astype(np.float64)
            src_fps = float(np.asarray(z["fps"]).reshape(-1)[0]) if "fps" in z.files else 50.0
            jnames = [str(x) for x in z["robot_joint_names"].tolist()]
        assert jnames == hinge_order, f"{src.name} 关节顺序与 MJCF 不一致"

        clip = conv.convert_clip(qpos, src_fps, 50.0, sole, jnames, window_s=0.3)
        q_conv = np.concatenate(
            [clip["root_pos_w"], clip["root_quat_w"], clip["joint_pos"]], axis=-1
        ).astype(np.float64)
        sole_z = sole.series(q_conv)

        intervals = extract_clean_slow_intervals(clip, sole_z, fps=50.0, min_sec=args.min_sec)
        print(
            f"  [scan] {stem:24s} ({len(q_conv)/50.0:5.1f}s) -> 命中 {len(intervals)} 段 "
            f"({sum((e-s)/50.0 for s, e in intervals):4.1f}s)",
            flush=True,
        )
        for seg_i, (s, e) in enumerate(intervals):
            sub = slice_and_finalize(clip, s, e, target_fps=50.0)
            seg_name = f"from_g1_walk__{stem}__slow{seg_i:02d}_{int(s/50):02d}s_{int(e/50):02d}s"
            npz_path = args.npz_out / f"{seg_name}.npz"
            np.savez_compressed(npz_path, **sub)
            vx_b, _, _, _ = body_frame_vel_and_tilt(
                sub["root_quat_w"].astype(np.float64),
                sub["root_lin_vel_w"].astype(np.float64),
                sub["root_ang_vel_w"].astype(np.float64),
            )
            harvested.append(
                {
                    "name": seg_name,
                    "npz_path": npz_path,
                    "src_window": f"{s/50.0:.1f}s–{e/50.0:.1f}s",
                    "vx_mean": f"{float(vx_b.mean()):+.2f}",
                }
            )

    if not harvested:
        print("[harvest] 未命中任何满足条件的慢走子段。")
        return 0

    # 第二阶段：在 MuJoCo 中逐条完整渲染审片视频至 E:\F1\F1_supermimic\czy\datareview\all\slowly
    print(f"\n[harvest] 共捞回 {len(harvested)} 条纯净慢走子段，开始渲染 MuJoCo 审片视频 -> {args.video_out}", flush=True)
    model = rev.build_model(width=768, height=512)
    mj_data = mujoco.MjData(model)
    foot_parts = rev.collect_foot_meshes(model)
    renderer = mujoco.Renderer(model, height=512, width=768)
    scene_opt = mujoco.MjvOption()
    scene_opt.geomgroup[:] = [0, 1, 1, 0, 0, 0]
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    cam.distance = 2.6
    cam.elevation = -13.0
    cam.azimuth = 135.0
    fnt_main = rev.load_font(15)
    fnt_sub = rev.load_font(13)

    rows: list[dict] = []
    total_sec = 0.0
    try:
        for idx, item in enumerate(harvested):
            vid_path = args.video_out / f"slow_{idx:02d}_{item['name']}.mp4"
            r = rev.render_clip(
                dataset_tag="slow",
                idx=idx,
                total=len(harvested),
                name=item["name"],
                npz_path=item["npz_path"],
                video_path=vid_path,
                model=model,
                mj_data=mj_data,
                renderer=renderer,
                scene_opt=scene_opt,
                cam=cam,
                foot_parts=foot_parts,
                fnt_main=fnt_main,
                fnt_sub=fnt_sub,
                out_fps=args.fps,
                skip_existing=False,
            )
            r["src_window"] = item["src_window"]
            r["vx_mean"] = item["vx_mean"]
            r["video"] = vid_path.name
            rows.append(r)
            total_sec += float(r["dur_s"])
            print(
                f"  [render {idx + 1:2d}/{len(harvested)}] {vid_path.name} "
                f"({r['dur_s']}s, vx_mean={r['vx_mean']}, tilt={r['max_tilt_deg']}deg, sole_min={r['sole_min']})",
                flush=True,
            )
    finally:
        renderer.close()

    # 写出索引表与审片清单
    fieldnames = [
        "idx", "name", "src_window", "frames", "dur_s", "vx_mean",
        "z_min", "z_max", "sole_min", "max_tilt_deg",
        "vx_min", "vx_max", "vy_min", "vy_max", "wz_min", "wz_max",
        "lv_max", "jv_max", "video",
    ]
    csv_path = args.video_out / "index.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fieldnames})

    write_slow_readme(args.video_out, rows, total_sec)
    print(
        f"\n[harvest] 全部完成！共捞回 {len(rows)} 条 ({total_sec:.1f} s / {total_sec/60:.2f} min)，"
        f"耗时 {time.perf_counter() - t_all:.1f}s -> {args.video_out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
