#!/usr/bin/env python3
"""使用本机 E:\\UMR（Surface Vector + 硬接地 + LQR 滤波）批量重定向 LAFAN1 长连续跑步切片至 Weichai F1-29。

全自动 4 阶段流水线：
1. 读取 datasets/lafan1_run_long/manifest.json（或重新扫描 4 条 LAFAN1 跑步 BVH），
   调用 D:/conda/envs/umr/python.exe + tools/bvh_lafan1_to_smplx.py 在 GPU 上将全部切片转换为标准 SMPL-X .npz
   至 E:/umr/sample_data/s2_l_src/；
2. 4 进程并行调用官方 E:/umr/scripts/retarget_smpl_to_humanoid_surface_vector.py（配置 weichai_f1_29_base.json），
   输出至 E:/umr/umr_data/F1/s2_l/；
3. 复用官方 tools/f1_umr_to_mjlab_npz.py 转为 50 Hz + ±0.15 s 滚动脚底接地，保存至 datasets/lafan1_run_long/npz/；
4. 复用 tools/render_f1_all_motions.py 录制 768x512 25fps 带 HUD 的审片视频覆盖输出至
   E:/F1/F1_supermimic/czy/datareview/all/s2_l，并写出 index.csv 与 README.md。

示例用法：
    python -u tools/retarget_lafan1_run_umr.py
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import subprocess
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

UMR_ROOT = Path(r"E:/umr")
UMR_PYTHON = Path(r"D:/conda/envs/umr/python.exe")
UMR_SCRIPT = UMR_ROOT / "scripts/retarget_smpl_to_humanoid_surface_vector.py"
UMR_CONFIG = UMR_ROOT / "configs/weichai_f1_29_base.json"

SMPLX_SRC_DIR = UMR_ROOT / "sample_data/s2_l_src"
UMR_OUT_DIR = UMR_ROOT / "umr_data/F1/s2_l"
MANIFEST_PATH = REPO / "datasets/lafan1_run_long/manifest.json"
NPZ_OUT_DIR = REPO / "datasets/lafan1_run_long/npz"
VIDEO_OUT_DIR = REPO / "czy/datareview/all/s2_l"


def step1_batch_bvh_to_smplx(records: list[dict], force: bool = False) -> None:
    """在 UMR conda GPU 环境中单进程批量转换全部切片为 SMPL-X .npz（避免重复加载 BVH 与 CUDA 上下文）。"""
    SMPLX_SRC_DIR.mkdir(parents=True, exist_ok=True)
    jobs = []
    for rec in records:
        out_npz = SMPLX_SRC_DIR / f"{rec['clip_name']}.npz"
        if force or not out_npz.exists():
            jobs.append({
                "clip_name": rec["clip_name"],
                "bvh_path": rec["bvh_path"],
                "start": rec["start"],
                "end": rec["end"],
                "out_npz": str(out_npz),
            })

    if not jobs:
        print(f"[step1] 全部 {len(records)} 条 SMPL-X 源文件已存在，跳过转换。", flush=True)
        return

    jobs_file = SMPLX_SRC_DIR / "_batch_jobs.json"
    jobs_file.write_text(json.dumps(jobs, indent=2, ensure_ascii=False), encoding="utf-8")

    # 在 umr conda 环境下执行单进程批量转换（复用同一 BVH 缓存 + GPU）
    driver = r"""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, r"e:\F1\F1_supermimic\tools")
import bvh_lafan1_to_smplx as b2s

jobs = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
bvh_cache = {}
for idx, j in enumerate(jobs, start=1):
    bp = Path(j["bvh_path"])
    if str(bp) not in bvh_cache:
        bvh_cache[str(bp)] = b2s.load_lafan1_frames(bp)
    frames = bvh_cache[str(bp)]
    sl = frames[j["start"]:j["end"]]
    npz_dict, metrics = b2s.fit_smplx_sequence(sl, iters_stage1=45, iters_stage2=150)
    out_p = Path(j["out_npz"])
    np.savez_compressed(out_p, **npz_dict)
    print(f"[bvh2smplx] [{idx:2d}/{len(jobs)}] {j['clip_name']} ({len(sl)}f) -> {metrics}", flush=True)
"""
    print(f"[step1] GPU 批量转换 {len(jobs)} 条 LAFAN1 切片 -> SMPL-X .npz ...", flush=True)
    proc = subprocess.run(
        [str(UMR_PYTHON), "-u", "-c", driver, str(jobs_file)],
        check=False,
    )
    if proc.returncode != 0:
        raise SystemExit(f"[step1] bvh2smplx 失败，退出码 {proc.returncode}")


def _run_one_umr(rec: dict, force: bool) -> tuple[str, bool, float, str]:
    """调用官方 UMR 对单条 SMPL-X 切片执行 F1-29 表面重定向（stderr 重定向至 DEVNULL 防 tqdm 死锁）。"""
    name = rec["clip_name"]
    src_npz = SMPLX_SRC_DIR / f"{name}.npz"
    out_npz = UMR_OUT_DIR / f"{name}_weichai_f1_29.npz"
    t0 = time.perf_counter()
    if not force and out_npz.exists() and out_npz.stat().st_size > 10000:
        return name, True, 0.0, "cached"

    cmd = [
        str(UMR_PYTHON),
        str(UMR_SCRIPT),
        "--config", str(UMR_CONFIG),
        "--data", str(src_npz),
        "--seq-key", name,
        "--out", str(out_npz),
    ]
    res = subprocess.run(
        cmd,
        cwd=str(UMR_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    dt = time.perf_counter() - t0
    if res.returncode != 0 or not out_npz.exists():
        tail = (res.stdout or "")[-400:]
        if out_npz.exists():
            out_npz.unlink()
        return name, False, dt, tail
    # 从输出末尾提取 cost 信息
    cost_line = ""
    for line in reversed((res.stdout or "").splitlines()):
        if "saved" in line and "cost" in line:
            cost_line = line.strip()
            break
    return name, True, dt, cost_line


def step2_parallel_umr(records: list[dict], workers: int = 4, force: bool = False) -> None:
    """多进程并行运行官方 UMR 重定向。"""
    UMR_OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[step2] 启动 {workers} 进程并行官方 UMR 重定向（共 {len(records)} 条）...", flush=True)
    failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_run_one_umr, r, force) for r in records]
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            done += 1
            name, ok, dt, info = fut.result()
            if ok:
                print(f"[umr] [{done:2d}/{len(records)}] OK   {name} ({dt:.1f}s) {info}", flush=True)
            else:
                print(f"[umr] [{done:2d}/{len(records)}] FAIL {name} ({dt:.1f}s) {info}", flush=True)
                failed.append(name)
    if failed:
        raise SystemExit(f"[step2] UMR 失败 {len(failed)} 条: {failed}")


def step3_convert_50hz(records: list[dict], window_s: float = 0.30) -> list[dict]:
    """用官方 f1_umr_to_mjlab_npz 将 UMR 结果转为 50 Hz + 滚动脚底接地 mjlab .npz。"""
    NPZ_OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in NPZ_OUT_DIR.glob("*.npz"):
        old.unlink()

    sole = conv.SoleHeights(conv.DEFAULT_MODEL)
    expected_joints = [
        sole.model.joint(i).name
        for i in range(sole.model.njnt)
        if sole.model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE
    ]

    updated: list[dict] = []
    for rec in records:
        name = rec["clip_name"]
        umr_npz = UMR_OUT_DIR / f"{name}_weichai_f1_29.npz"
        with np.load(umr_npz, allow_pickle=True) as z:
            qpos = z["qpos"].astype(np.float64)
            src_fps = float(np.asarray(z["fps"]).reshape(-1)[0])
            jnames = z["robot_joint_names"].tolist()
        if jnames != expected_joints:
            raise RuntimeError(f"{name}: UMR 关节顺序与 mjlab F1 不一致！")

        clip = conv.convert_clip(
            qpos=qpos,
            source_fps=src_fps,
            target_fps=50.0,
            sole=sole,
            joint_names=jnames,
            window_s=window_s,
        )
        out_path = NPZ_OUT_DIR / f"{name}.npz"
        np.savez_compressed(out_path, **clip)

        new_rec = dict(rec)
        new_rec["retargeter"] = "UMR"
        new_rec["umr_npz"] = str(umr_npz)
        new_rec["npz_path"] = str(out_path)
        new_rec["frames_50hz"] = int(clip["joint_pos"].shape[0])
        updated.append(new_rec)
    print(f"[step3] 已导出 {len(updated)} 条 50 Hz UMR mjlab .npz -> {NPZ_OUT_DIR}", flush=True)
    return updated


def step4_render_videos(records: list[dict], out_dir: Path, out_fps: float = 25.0) -> None:
    """在 MuJoCo 中重新录制全部 s2_l 审片视频并更新 index.csv 与 README.md。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.mp4"):
        old.unlink()

    # 针对跑步集适当设置 HUD 告警线
    rev.LV_MAX_TH = 3.2
    rev.JV_MAX_TH = 18.0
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
                dataset_tag="s2_l_UMR",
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
            # 顺便计算实际机体系平均 vx 与 wz
            with np.load(npz_path) as d:
                rq = d["root_quat_w"].astype(np.float64)
                rv = d["root_lin_vel_w"].astype(np.float64)
                rw = d["root_ang_vel_w"].astype(np.float64)
            vxs = [float((rev.quat_mat(rq[t]).T @ rv[t])[0]) for t in range(len(rq))]
            wzs = [float((rev.quat_mat(rq[t]).T @ rw[t])[2]) for t in range(len(rq))]

            row["kind"] = rec["kind"]
            row["src_bvh"] = rec["bvh_stem"]
            row["src_frames"] = f"{rec['start']}..{rec['end']}"
            row["vx_mean"] = f"{float(np.mean(vxs)):.2f}"
            row["wz_mean"] = f"{float(np.mean(wzs)):+.2f}"
            row["video"] = vid_path.name
            rows.append(row)
            print(
                f"[render] [{idx + 1:2d}/{total}] {vid_path.name} ({row['dur_s']}s, "
                f"z={row['z_min']}..{row['z_max']}, sole_min={row['sole_min']}, "
                f"tilt={row['max_tilt_deg']}°, vx_mean={row['vx_mean']} [{row['vx_min']}..{row['vx_max']}], "
                f"jv={row['jv_max']}, {time.perf_counter() - t0:.1f}s)",
                flush=True,
            )
    finally:
        renderer.close()

    fieldnames = [
        "idx", "name", "kind", "src_bvh", "src_frames", "frames", "dur_s",
        "z_min", "z_max", "sole_min", "max_tilt_deg",
        "vx_mean", "vx_min", "vx_max", "vy_min", "vy_max",
        "wz_mean", "wz_min", "wz_max", "lv_max", "jv_max", "video",
    ]
    csv_path = out_dir / "index.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fieldnames})

    total_dur = sum(float(r["dur_s"]) for r in rows)
    lines = [
        "# LAFAN1 长连续跑步（s2_l · UMR 重定向版）人工审片清单",
        "",
        "- 来源：本机 `E:/F1/F1_ase_h/czy/npz/lafan1/run*.bvh`（4 条 4 分钟真实跑步动捕）",
        "- 管线：`LAFAN1 BVH → GPU SMPL-X 22 关节拟合（tools/bvh_lafan1_to_smplx.py）→ 官方 UMR Surface Vector 重定向（E:/UMR/configs/weichai_f1_29_base.json，含硬接地约束与 LQR 轨迹滤波）→ 50 Hz ±0.15 s 滚动接地`",
        f"- 候选取样：**{len(rows)} 条**，累计有效奔跑时长 **{total_dur:.1f} s（{total_dur / 60:.2f} min）**",
        "- 对应 `.npz` 目录：`datasets/lafan1_run_long/npz/`",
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4, help="UMR 并行进程数")
    ap.add_argument("--force-smplx", action="store_true", help="强制重新拟合 SMPL-X")
    ap.add_argument("--force-umr", action="store_true", help="强制重跑 UMR 重定向")
    args = ap.parse_args()

    t_all = time.perf_counter()
    if not MANIFEST_PATH.exists():
        raise SystemExit(f"缺少切片清单 {MANIFEST_PATH}，请先运行扫描或检查路径。")
    records = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    records.sort(key=lambda x: x["idx"])
    print(f"[start] 读取 {len(records)} 条 LAFAN1 长跑切片，使用官方 E:\\UMR 重新定向 ...", flush=True)

    step1_batch_bvh_to_smplx(records, force=args.force_smplx)
    step2_parallel_umr(records, workers=args.workers, force=args.force_umr)
    updated = step3_convert_50hz(records, window_s=0.30)
    MANIFEST_PATH.write_text(json.dumps(updated, indent=2, ensure_ascii=False), encoding="utf-8")
    step4_render_videos(updated, VIDEO_OUT_DIR, out_fps=25.0)

    print(
        f"[done] 全部 UMR 流程完成！共 {len(updated)} 条，总耗时 {time.perf_counter() - t_all:.1f}s\n"
        f"  NPZ 目录 : {NPZ_OUT_DIR}\n"
        f"  审片视频 : {VIDEO_OUT_DIR}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
