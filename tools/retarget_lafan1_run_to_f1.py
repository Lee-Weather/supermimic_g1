#!/usr/bin/env python3
"""从本机 LAFAN1 长跑步 BVH 自动筛选长连续跑步/直线冲刺片段，经 GMR 重定向至 Weichai F1-29 并录制审片视频。

流水线共 4 步：
1. 扫描 E:/F1/F1_ase_h/czy/npz/lafan1/run*.bvh（4 条 4 分钟长跑步 BVH），
   双通道自动切片：
   - long 通道：长连续跑步（>= 5.0 s，1.5 s 滑动平均 F1 速度 >= 1.15 m/s，倾角 <= 32°）；
   - straight 通道：未与 long 重叠的纯直线高速跑（>= 3.2 s，均速 >= 1.55 m/s，直线度 disp/path >= 0.78，倾角 <= 26°）。
2. 多进程调用本地 GMR（使用 tools/configs/bvh_lafan1_to_F1.json），每段带 0.5 s（15 帧）IK 预热并在输出前裁掉，
   消除起始帧 IK 收敛尖峰。
3. 复用 tools/f1_umr_to_mjlab_npz.py 的 convert_clip 重采样至 50 Hz、滚动脚底接地（window=0.40 s 覆盖跑步腾空期）
   并计算速度微分，保存至 datasets/lafan1_run_long/npz/。
4. 复用 tools/render_f1_all_motions.py 的 MuJoCo 渲染器录制 768x512 25fps 带实时 HUD 的审片视频至
   E:/F1/F1_supermimic/czy/datareview/all/s2_l，并生成 index.csv 与 README.md。

示例用法：
    python -u tools/retarget_lafan1_run_to_f1.py
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import sys
import time
import types
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "glfw")

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import f1_umr_to_mjlab_npz as conv  # noqa: E402
import render_f1_all_motions as rev  # noqa: E402

GMR_ROOT = Path(r"E:/Retargeting/GMR")
BVH_DIR = Path(r"E:/F1/F1_ase_h/czy/npz/lafan1")
IK_CONFIG_PATH = REPO / "tools/configs/bvh_lafan1_to_F1.json"
NPZ_OUT_DIR = REPO / "datasets/lafan1_run_long/npz"
MANIFEST_PATH = REPO / "datasets/lafan1_run_long/manifest.json"
VIDEO_OUT_DIR = REPO / "czy/datareview/all/s2_l"

SRC_FPS = 30.0
TARGET_FPS = 50.0
GROUND_WINDOW_S = 0.25  # ±0.125 s：既保留跑步真实腾空期，又让支撑脚紧贴地面
WARMUP_FRAMES = 15      # 0.5 s IK 预热帧，彻底避免首帧角速度毛刺
F1_SCALE = 0.71 * (1.75 / 1.80)
Q_HIPS_TO_BASE = R.from_quat([0.5, 0.5, 0.5, 0.5], scalar_first=True)


def _import_gmr():
    """无 torch 导入 GMR 核心模块，并将本地 bvh_lafan1 -> F1 配置动态注册进 IK_CONFIG_DICT。"""
    if "general_motion_retargeting" not in sys.modules:
        pkg = types.ModuleType("general_motion_retargeting")
        pkg.__path__ = [str(GMR_ROOT / "general_motion_retargeting")]
        sys.modules["general_motion_retargeting"] = pkg
    if str(GMR_ROOT) not in sys.path:
        sys.path.insert(0, str(GMR_ROOT))

    from general_motion_retargeting import params
    from general_motion_retargeting.motion_retarget import GeneralMotionRetargeting
    from general_motion_retargeting.utils.lafan1 import load_bvh_file

    params.IK_CONFIG_DICT.setdefault("bvh_lafan1", {})["F1"] = IK_CONFIG_PATH
    return GeneralMotionRetargeting, load_bvh_file


def _overlaps(a: tuple[int, int], b: tuple[int, int], margin: int = 15) -> bool:
    return not (a[1] + margin <= b[0] or b[1] + margin <= a[0])


def scan_bvh_segments(bvh_path: Path, max_straight_per_bvh: int = 2) -> list[dict]:
    """扫描单条 LAFAN1 跑步 BVH，提取长连续跑步段与额外的高纯度直线快跑段。"""
    _, load_bvh_file = _import_gmr()
    frames, human_height = load_bvh_file(str(bvh_path), format="lafan1")
    total_t = len(frames)

    pos = np.array([f["Hips"][0] for f in frames], dtype=np.float64) * F1_SCALE
    quats = np.array([f["Hips"][1] for f in frames], dtype=np.float64)
    mats = (R.from_quat(quats, scalar_first=True) * Q_HIPS_TO_BASE).as_matrix()
    fwd, up = mats[:, :, 0], mats[:, :, 2]
    tilt_deg = np.degrees(np.arccos(np.clip(up[:, 2], -1.0, 1.0)))

    vel_w = np.gradient(pos, 1.0 / SRC_FPS, axis=0)
    vx = np.sum(vel_w * fwd, axis=1)
    yaw = np.arctan2(fwd[:, 1], fwd[:, 0])
    wz = np.gradient(np.unwrap(yaw), 1.0 / SRC_FPS)
    hips_z = pos[:, 2]

    # 通道 1：长连续跑步（1.5 s 滑动平均 vx >= 1.15 m/s，0.3 s 平滑 hips_z >= 0.46 m 避开低身钻障碍，倾角 <= 32° 且时长 >= 5.0 s）
    k_long = 45
    vx_smooth = np.convolve(vx, np.ones(k_long) / k_long, mode="same")
    z_smooth = np.convolve(hips_z, np.ones(9) / 9, mode="same")
    good_long = (vx_smooth >= 1.15) & (z_smooth >= 0.46) & (tilt_deg <= 32.0)

    selected: list[dict] = []
    used_ranges: list[tuple[int, int]] = []

    i = 0
    while i < total_t:
        if good_long[i]:
            j = i
            while j < total_t and good_long[j]:
                j += 1
            # 掐头去尾各 6 帧（0.2 s）避开起停边缘
            s, e = i + 6, j - 6
            if e - s >= 150:  # >= 5.0 s
                vxs = vx[s:e]
                wzs = wz[s:e]
                ts = tilt_deg[s:e]
                path_len = float(np.sum(np.linalg.norm(np.diff(pos[s:e, :2], axis=0), axis=1)))
                disp = float(np.linalg.norm(pos[e - 1, :2] - pos[s, :2]))
                selected.append(
                    {
                        "bvh_path": str(bvh_path),
                        "bvh_stem": bvh_path.stem,
                        "kind": "long",
                        "start": int(s),
                        "end": int(e),
                        "dur_s": round((e - s) / SRC_FPS, 2),
                        "vx_mean": round(float(vxs.mean()), 2),
                        "vx_max": round(float(vxs.max()), 2),
                        "wz_mean": round(float(wzs.mean()), 2),
                        "tilt_max": round(float(ts.max()), 1),
                        "straightness": round(disp / max(path_len, 1e-6), 2),
                        "human_height": float(human_height),
                    }
                )
                used_ranges.append((s, e))
            i = j
        else:
            i += 1

    # 通道 2：未与 long 重叠的高纯度直线快跑（>= 3.0 s，均速 >= 1.55 m/s，0.5 s 平滑 |wz| <= 1.0，直线度 >= 0.78，无深蹲）
    k_str = 15
    vx_fast = np.convolve(vx, np.ones(k_str) / k_str, mode="same")
    wz_smooth = np.convolve(wz, np.ones(k_str) / k_str, mode="same")
    good_str = (
        (vx_fast >= 1.35)
        & (vx >= 1.05)
        & (hips_z >= 0.49)
        & (tilt_deg <= 26.0)
        & (np.abs(wz_smooth) <= 1.0)
    )
    str_cands: list[dict] = []
    i = 0
    while i < total_t:
        if good_str[i]:
            j = i
            while j < total_t and good_str[j]:
                j += 1
            s, e = i + 3, j - 3
            if e - s >= 90 and not any(_overlaps((s, e), ur) for ur in used_ranges):
                vxs = vx[s:e]
                wzs = wz[s:e]
                ts = tilt_deg[s:e]
                path_len = float(np.sum(np.linalg.norm(np.diff(pos[s:e, :2], axis=0), axis=1)))
                disp = float(np.linalg.norm(pos[e - 1, :2] - pos[s, :2]))
                straightness = disp / max(path_len, 1e-6)
                if float(vxs.mean()) >= 1.55 and straightness >= 0.78:
                    str_cands.append(
                        {
                            "bvh_path": str(bvh_path),
                            "bvh_stem": bvh_path.stem,
                            "kind": "straight",
                            "start": int(s),
                            "end": int(e),
                            "dur_s": round((e - s) / SRC_FPS, 2),
                            "vx_mean": round(float(vxs.mean()), 2),
                            "vx_max": round(float(vxs.max()), 2),
                            "wz_mean": round(float(wzs.mean()), 2),
                            "tilt_max": round(float(ts.max()), 1),
                            "straightness": round(straightness, 2),
                            "human_height": float(human_height),
                        }
                    )
            i = j
        else:
            i += 1

    # 按时长 * 均速择优补充纯直线冲刺，最多 max_straight_per_bvh 条
    str_cands.sort(key=lambda c: c["dur_s"] * c["vx_mean"], reverse=True)
    for cand in str_cands[:max_straight_per_bvh]:
        selected.append(cand)
        used_ranges.append((cand["start"], cand["end"]))

    selected.sort(key=lambda c: c["start"])
    return selected


def _worker_retarget_bvh(args_tuple: tuple[str, list[dict], str]) -> list[dict]:
    """单个子进程负责一条 BVH 的全部切片重定向与 50 Hz 接地导出，避免重复解析大 BVH。"""
    bvh_path_str, items, npz_out_str = args_tuple
    npz_out = Path(npz_out_str)
    GeneralMotionRetargeting, load_bvh_file = _import_gmr()

    frames, human_height = load_bvh_file(bvh_path_str, format="lafan1")
    sole = conv.SoleHeights(conv.DEFAULT_MODEL)
    joint_names = [
        sole.model.joint(i).name
        for i in range(sole.model.njnt)
        if sole.model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE
    ]

    results: list[dict] = []
    for item in items:
        t0 = time.perf_counter()
        s, e = item["start"], item["end"]
        warm_s = max(0, s - WARMUP_FRAMES)
        trim = s - warm_s

        gmr = GeneralMotionRetargeting(
            src_human="bvh_lafan1",
            tgt_robot="F1",
            actual_human_height=human_height,
            verbose=False,
        )
        # 核验 GMR 导出关节顺序与 mjlab F1 完全一致
        gmr_jnts = [
            mujoco.mj_id2name(gmr.model, mujoco.mjtObj.mjOBJ_JOINT, i)
            for i in range(gmr.model.njnt)
            if gmr.model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE
        ]
        if gmr_jnts != joint_names:
            raise RuntimeError("GMR F1 关节顺序与 mjlab F1 不一致，请显式重排！")

        # 将机器人初始根位姿直接对齐到首帧缩放后骨盆位置与朝向，避免 IK 从世界原点爬向目标导致前几帧翻车
        init_pos = np.asarray(frames[warm_s]["Hips"][0], dtype=np.float64) * gmr.human_scale_table["Hips"]
        init_quat = (
            R.from_quat(frames[warm_s]["Hips"][1], scalar_first=True) * Q_HIPS_TO_BASE
        ).as_quat(scalar_first=True)
        q0 = gmr.configuration.data.qpos.copy()
        q0[:3] = init_pos
        q0[3:7] = init_quat
        gmr.configuration.update(q0)

        qpos_full = np.stack(
            [gmr.retarget(frames[t], offset_to_ground=False) for t in range(warm_s, e)]
        )
        qpos = qpos_full[trim:]

        clip = conv.convert_clip(
            qpos=qpos,
            source_fps=SRC_FPS,
            target_fps=TARGET_FPS,
            sole=sole,
            joint_names=joint_names,
            window_s=GROUND_WINDOW_S,
        )
        out_path = npz_out / f"{item['clip_name']}.npz"
        np.savez_compressed(out_path, **clip)

        rec = dict(item)
        rec["npz_path"] = str(out_path)
        rec["frames_50hz"] = int(clip["joint_pos"].shape[0])
        rec["elapsed_s"] = round(time.perf_counter() - t0, 1)
        results.append(rec)
        print(
            f"[retarget] {item['clip_name']} ({item['dur_s']:.1f}s -> {rec['frames_50hz']}f, "
            f"vx_mean={item['vx_mean']:.2f}, elapsed={rec['elapsed_s']}s)",
            flush=True,
        )
    return results


def render_review_videos(records: list[dict], out_dir: Path, out_fps: float = 25.0) -> list[dict]:
    """在 MuJoCo 中逐条录制 768x512 带实时 HUD 的审片视频，并写出 index.csv 与 README.md。"""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 针对跑步集适当调高 HUD 告警线，避免正常 2.0+ m/s 奔跑整段触发红底
    rev.LV_MAX_TH = 3.2
    rev.JV_MAX_TH = 20.0
    rev.TILT_MAX_TH = 35.0
    rev.Z_MIN_TH = 0.45

    model = rev.build_model(width=768, height=512)
    mj_data = mujoco.MjData(model)
    foot_parts = rev.collect_foot_meshes(model)
    renderer = mujoco.Renderer(model, height=512, width=768)

    scene_opt = mujoco.MjvOption()
    scene_opt.geomgroup[:] = [0, 1, 1, 0, 0, 0]

    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    cam.distance = 2.7
    cam.elevation = -13.0
    cam.azimuth = 135.0

    fnt_main = rev.load_font(15)
    fnt_sub = rev.load_font(13)

    rows: list[dict] = []
    total = len(records)
    try:
        for idx, rec in enumerate(records):
            t0 = time.perf_counter()
            name = rec["clip_name"]
            npz_path = Path(rec["npz_path"])
            vid_path = out_dir / f"{name}.mp4"
            row = rev.render_clip(
                dataset_tag="s2_l",
                idx=idx,
                total=total,
                name=name,
                npz_path=npz_path,
                video_path=vid_path,
                model=model,
                mj_data=mj_data,
                renderer=renderer,
                scene_opt=scene_opt,
                cam=cam,
                foot_parts=foot_parts,
                fnt_main=fnt_main,
                fnt_sub=fnt_sub,
                out_fps=out_fps,
                skip_existing=False,
            )
            row["kind"] = rec["kind"]
            row["src_bvh"] = rec["bvh_stem"]
            row["src_frames"] = f"{rec['start']}..{rec['end']}"
            row["vx_mean"] = f"{rec['vx_mean']:.2f}"
            row["wz_mean"] = f"{rec['wz_mean']:+.2f}"
            row["straightness"] = f"{rec['straightness']:.2f}"
            row["video"] = vid_path.name
            rows.append(row)
            print(
                f"[render] [{idx + 1:2d}/{total}] {vid_path.name} ({row['dur_s']}s, "
                f"z={row['z_min']}..{row['z_max']}, sole_min={row['sole_min']}, "
                f"tilt={row['max_tilt_deg']}°, vx={row['vx_min']}..{row['vx_max']}, "
                f"jv={row['jv_max']}, {time.perf_counter() - t0:.1f}s)",
                flush=True,
            )
    finally:
        renderer.close()

    fieldnames = [
        "idx", "name", "kind", "src_bvh", "src_frames", "frames", "dur_s",
        "z_min", "z_max", "sole_min", "max_tilt_deg",
        "vx_mean", "vx_min", "vx_max", "vy_min", "vy_max",
        "wz_mean", "wz_min", "wz_max", "straightness", "lv_max", "jv_max", "video",
    ]
    csv_path = out_dir / "index.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fieldnames})

    # 生成中文审片 README.md
    total_dur = sum(float(r["dur_s"]) for r in rows)
    lines = [
        "# LAFAN1 长连续跑步（s2_l）人工审片清单",
        "",
        f"- 来源：本机 `E:/F1/F1_ase_h/czy/npz/lafan1/run*.bvh`（4 条 4 分钟真实跑步动捕）",
        f"- 重定向：GMR（`tools/configs/bvh_lafan1_to_F1.json`）+ 首帧根位姿对齐 + 0.5 s IK 预热 + 50 Hz 重采样 + ±{GROUND_WINDOW_S / 2:.3f} s 滚动脚底接地",
        f"- 候选取样：**{len(rows)} 条**，累计有效奔跑时长 **{total_dur:.1f} s（{total_dur / 60:.2f} min）**",
        f"- 对应 `.npz` 目录：`datasets/lafan1_run_long/npz/`",
        "",
        "| 编号 | 类型 | 时长 | `z` 范围 (m) | `sole_min` | `max_tilt` | `vx` 均值 / 范围 | `wz` 均值 / 范围 | `jv_max` | 视频文件 |",
        "|---|---|---:|---|---:|---:|---|---|---:|---|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['idx']:02d}` | `{r['kind']}` | {r['dur_s']}s | {r['z_min']}–{r['z_max']} | "
            f"{r['sole_min']} | {r['max_tilt_deg']}° | `{r['vx_mean']}` (`{r['vx_min']}..{r['vx_max']}`) | "
            f"`{r['wz_mean']}` (`{r['wz_min']}..{r['wz_max']}`) | {r['jv_max']} | `{r['video']}` |"
        )
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bvh-dir", type=Path, default=BVH_DIR)
    ap.add_argument("--npz-out", type=Path, default=NPZ_OUT_DIR)
    ap.add_argument("--video-out", type=Path, default=VIDEO_OUT_DIR)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-straight-per-bvh", type=int, default=2)
    args = ap.parse_args()

    t_all = time.perf_counter()
    bvh_files = sorted(args.bvh_dir.glob("run*.bvh"))
    if not bvh_files:
        raise SystemExit(f"未在 {args.bvh_dir} 找到 run*.bvh")

    print(f"[scan] 开始扫描 {len(bvh_files)} 条 LAFAN1 长跑步 BVH ...", flush=True)
    all_items: list[dict] = []
    for bvh in bvh_files:
        segs = scan_bvh_segments(bvh, max_straight_per_bvh=args.max_straight_per_bvh)
        print(f"  {bvh.name}: 选中 {len(segs)} 段 (总 {sum(x['dur_s'] for x in segs):.1f}s)", flush=True)
        all_items.extend(segs)

    # 统一编号：先按 kind (long 在前，straight 在后)，再按 (bvh_stem, start) 排序
    all_items.sort(key=lambda x: (0 if x["kind"] == "long" else 1, x["bvh_stem"], x["start"]))
    for idx, item in enumerate(all_items):
        tag = "L" if item["kind"] == "long" else "S"
        item["idx"] = idx
        item["clip_name"] = f"s2l_{idx:02d}_{tag}_{item['bvh_stem']}_{item['start']}_{item['end']}"

    total_src_dur = sum(x["dur_s"] for x in all_items)
    print(
        f"[scan] 共选定 {len(all_items)} 条切片，总时长 {total_src_dur:.1f}s ({total_src_dur / 60:.2f} min)",
        flush=True,
    )

    # 清理旧产物，避免残留
    args.npz_out.mkdir(parents=True, exist_ok=True)
    for old in args.npz_out.glob("*.npz"):
        old.unlink()
    args.video_out.mkdir(parents=True, exist_ok=True)
    for old in args.video_out.glob("*.mp4"):
        old.unlink()

    # 按 BVH 分组并行重定向（每个进程只解析一次 BVH）
    by_bvh: dict[str, list[dict]] = {}
    for item in all_items:
        by_bvh.setdefault(item["bvh_path"], []).append(item)

    tasks = [(bp, grp, str(args.npz_out)) for bp, grp in by_bvh.items()]
    records: list[dict] = []
    n_workers = max(1, min(args.workers, len(tasks)))
    print(f"[retarget] 启动 {n_workers} 进程并行 GMR 重定向 ...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
        for grp_res in pool.map(_worker_retarget_bvh, tasks):
            records.extend(grp_res)

    records.sort(key=lambda x: x["idx"])
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[render] 开始在 MuJoCo 中录制 {len(records)} 条审片视频 -> {args.video_out} ...", flush=True)
    render_review_videos(records, args.video_out, out_fps=25.0)

    print(
        f"[done] 全部完成！共 {len(records)} 条，总耗时 {time.perf_counter() - t_all:.1f}s\n"
        f"  NPZ 目录 : {args.npz_out}\n"
        f"  审片视频 : {args.video_out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
