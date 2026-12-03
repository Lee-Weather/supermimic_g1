#!/usr/bin/env python3
"""从本地离线 CMU.tar.bz2 精准淘选 Top 25 真实慢直走片段，完成 UMR 重定向、mjlab 转换与 MuJoCo 审片录制。

全自动 4 阶段流水线：
1. 流式扫描 E:/F1/F1_ase_h/czy/npz/CMU.tar.bz2（跳过已导入 F1 的片段），按 F1 腿长换算速度、
   直线度、骨盆高度稳定度与根倾角严选 25 条纯净慢直走（按 0.18-0.30 / 0.30-0.42 / 0.42-0.54 m/s 分层）；
2. 提取这 25 条 SMPL-X .npz 并调用本地 UMR 4 进程并行重定向为 Weichai F1-29 qpos；
3. 复用官方 f1_umr_to_mjlab_npz 转为 50 Hz + 滚动脚底接地，保存至 datasets/cmu_slow_top25/npz/；
4. 逐条在 MuJoCo 中渲染 768x512 25fps 审片视频至 E:/F1/F1_supermimic/czy/datareview/all/top25。

示例用法：
    python -u tools/mine_cmu_slow_walk_top25.py --scan-only
    python -u tools/mine_cmu_slow_walk_top25.py
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import io
import json
import os
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "glfw")

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import f1_umr_to_mjlab_npz as conv  # noqa: E402
import render_f1_all_motions as rev  # noqa: E402

CMU_ARCHIVE = Path(r"E:/F1/F1_ase_h/czy/npz/CMU.tar.bz2")
UMR_ROOT = Path(r"E:/umr")
UMR_PYTHON = Path(r"D:/conda/envs/umr/python.exe")
UMR_SCRIPT = UMR_ROOT / "scripts/retarget_smpl_to_humanoid_surface_vector.py"
UMR_CONFIG = UMR_ROOT / "configs/weichai_f1_29_base.json"
UMR_F1_ROOT = UMR_ROOT / "umr_data/F1"

EXTRACT_DIR = UMR_ROOT / "sample_data/cmu_slow_top25"
UMR_OUT_DIR = UMR_F1_ROOT / "cmu_slow_top25"
NPZ_OUT_DIR = REPO / "datasets/cmu_slow_top25/npz"
VIDEO_OUT_DIR = REPO / "czy/datareview/all/top25"
MANIFEST_PATH = REPO / "datasets/cmu_slow_top25/selected_top25.json"

# 人类正常站高骨盆 ~0.92 m -> F1 站高 0.61 m 的近似腿长速度缩放系数
F1_VEL_SCALE = 0.66


def existing_f1_stems() -> set[str]:
    """收集已存在于 E:/umr/umr_data/F1（排除本次输出目录）的所有源 stem，防止重复导入。"""
    stems: set[str] = set()
    for p in UMR_F1_ROOT.rglob("*.npz"):
        if UMR_OUT_DIR in p.parents:
            continue
        stems.add(p.stem.replace("_weichai_f1_29", "").lower())
        try:
            with np.load(p, allow_pickle=True) as z:
                if "source_data" in z.files:
                    stems.add(Path(str(z["source_data"])).stem.lower())
        except Exception:
            pass
    return stems


def smpl_root_tilt_deg(root_aa: np.ndarray) -> np.ndarray:
    """根据 SMPL-X 根轴角估计每帧相对竖直向上的躯干倾角（支持 Z-up AMASS 坐标）。"""
    # 在 AMASS stageii 中，SMPL-X 默认 Y 轴为人体头顶方向，绕 X 旋转 +pi/2 对齐世界 Z-up；
    # 无论初始参考姿态如何，利用中位旋转作为参考直立轴计算相对偏斜倾角最稳健。
    angles = np.linalg.norm(root_aa, axis=1, keepdims=True)
    axes = np.divide(root_aa, np.where(angles > 1e-8, angles, 1.0))
    # 用罗德里格斯公式构造每帧局部上轴（世界系下 Z 轴近似对应人体立姿时第 2 列或第 3 列，取离 [0,0,1] 最近的基轴）
    c = np.cos(angles[:, 0])
    s = np.sin(angles[:, 0])
    kx, ky, kz = axes[:, 0], axes[:, 1], axes[:, 2]
    # 构造旋转矩阵 3x3
    R = np.empty((len(root_aa), 3, 3), dtype=np.float64)
    omc = 1.0 - c
    R[:, 0, 0] = c + kx * kx * omc
    R[:, 0, 1] = kx * ky * omc - kz * s
    R[:, 0, 2] = kx * kz * omc + ky * s
    R[:, 1, 0] = ky * kx * omc + kz * s
    R[:, 1, 1] = c + ky * ky * omc
    R[:, 1, 2] = ky * kz * omc - kx * s
    R[:, 2, 0] = kz * kx * omc - ky * s
    R[:, 2, 1] = kz * ky * omc + kx * s
    R[:, 2, 2] = c + kz * kz * omc
    # 找出各局部轴中在第一帧最接近世界 +Z 的那一列作为躯干上轴
    col_dots = np.abs(R[:, 2, :].mean(axis=0))
    up_col = int(np.argmax(col_dots))
    sign = 1.0 if R[:, 2, up_col].mean() >= 0 else -1.0
    cos_t = np.clip(sign * R[:, 2, up_col], -1.0, 1.0)
    return np.degrees(np.arccos(cos_t))


def scan_and_select_top25(
    archive: Path,
    top_k: int = 25,
    max_per_subject: int = 3,
) -> list[dict]:
    """流式扫描 CMU.tar.bz2，按 3 个慢速桶分层精选 Top 25 真实慢直走序列。"""
    t0 = time.perf_counter()
    covered = existing_f1_stems()
    print(f"[scan] 开始流式扫描 {archive}（已排除 {len(covered)} 个已有 F1 源）...", flush=True)

    pool: list[dict] = []
    scanned = 0
    with tarfile.open(archive, "r:bz2") as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith("_stageii.npz"):
                continue
            scanned += 1
            stem = Path(member.name).stem
            short = stem.replace("_stageii", "")
            if stem.lower() in covered or short.lower() in covered:
                continue

            fh = tar.extractfile(member)
            if fh is None:
                continue
            try:
                raw = fh.read()
                with np.load(io.BytesIO(raw), allow_pickle=True) as z:
                    if "trans" not in z.files or "poses" not in z.files:
                        continue
                    trans = np.asarray(z["trans"], dtype=np.float64)
                    poses = np.asarray(z["poses"], dtype=np.float64)
                    fps_key = "mocap_frame_rate" if "mocap_frame_rate" in z.files else "mocap_framerate"
                    if fps_key not in z.files:
                        continue
                    fps = float(np.asarray(z[fps_key]).reshape(-1)[0])
            except Exception:
                continue

            n = len(trans)
            if fps < 20 or n < int(4.0 * fps):
                continue
            dur = n / fps
            if dur < 4.0 or dur > 22.0:
                continue

            # 骨盆高度端正无坐/蹲/翻滚
            z_min = float(trans[:, 2].min())
            z_max = float(trans[:, 2].max())
            z_span = z_max - z_min
            if z_min < 0.72 or z_span > 0.15:
                continue

            # 躯干倾角端正（提前过滤弯腰/鞠躬/前倾怪姿）
            tilt = smpl_root_tilt_deg(poses[:, :3])
            max_tilt = float(np.percentile(tilt, 99))
            if max_tilt > 22.0:
                continue

            # 水平速度换算到 F1 尺度并做 0.5 s 平滑
            xy_step = np.linalg.norm(np.diff(trans[:, :2], axis=0), axis=1)
            spd_h = xy_step * fps
            spd_f1 = spd_h * F1_VEL_SCALE
            win = max(3, int(round(0.5 * fps)))
            spd_s = np.convolve(spd_f1, np.ones(win) / win, mode="same")

            v50 = float(np.median(spd_s))
            v95 = float(np.percentile(spd_s, 95))
            vmax = float(spd_s.max())
            if not (0.18 <= v50 <= 0.55) or v95 > 0.80 or vmax > 1.05:
                continue

            slow_ratio = float(np.mean((spd_s >= 0.14) & (spd_s <= 0.58)))
            path_len = float(xy_step.sum())
            net_disp = float(np.linalg.norm(trans[-1, :2] - trans[0, :2]))
            straightness = net_disp / max(path_len, 1e-6)
            if slow_ratio < 0.65 or straightness < 0.68 or net_disp < 1.2:
                continue

            subject = member.name.split("/")[1] if "/" in member.name else "unknown"
            # 综合质量分：兼顾直线度、慢走占比、直立度与适中时长（优选 6–15 s）
            dur_bonus = min(dur, 14.0) / 14.0
            score = straightness * 0.40 + slow_ratio * 0.30 + (1.0 - max_tilt / 25.0) * 0.15 + dur_bonus * 0.15

            pool.append(
                {
                    "member": member.name,
                    "stem": stem,
                    "short": short,
                    "subject": subject,
                    "fps": round(fps, 1),
                    "dur_s": round(dur, 2),
                    "v50_f1": round(v50, 3),
                    "v95_f1": round(v95, 3),
                    "slow_ratio": round(slow_ratio, 3),
                    "straightness": round(straightness, 3),
                    "net_disp_m": round(net_disp, 2),
                    "z_span_m": round(z_span, 3),
                    "tilt_p99_deg": round(max_tilt, 1),
                    "score": round(score, 4),
                }
            )

    print(
        f"[scan] 扫描完成 ({time.perf_counter() - t0:.1f}s)：共扫 {scanned} 条，"
        f"满足严选硬门禁候选 {len(pool)} 条",
        flush=True,
    )

    # 分层精选 Top 25：3 个黄金慢速桶均衡分配 + 单受试者限额保证多样性
    buckets = [
        ("B1_0.18_0.30", 0.18, 0.30, 8),
        ("B2_0.30_0.42", 0.30, 0.42, 9),
        ("B3_0.42_0.55", 0.42, 0.56, 8),
    ]
    selected: list[dict] = []
    used_members: set[str] = set()
    subj_count: dict[str, int] = {}

    for bname, lo, hi, quota in buckets:
        cands = [c for c in pool if lo <= c["v50_f1"] < hi and c["member"] not in used_members]
        cands.sort(key=lambda x: -x["score"])
        picked = 0
        for c in cands:
            if picked >= quota:
                break
            if subj_count.get(c["subject"], 0) >= max_per_subject:
                continue
            item = {**c, "bucket": bname}
            selected.append(item)
            used_members.add(c["member"])
            subj_count[c["subject"]] = subj_count.get(c["subject"], 0) + 1
            picked += 1

    # 若某个桶不足额，从剩余全池按质量分补齐至 top_k
    if len(selected) < top_k:
        rest = [c for c in pool if c["member"] not in used_members]
        rest.sort(key=lambda x: -x["score"])
        for c in rest:
            if len(selected) >= top_k:
                break
            if subj_count.get(c["subject"], 0) >= max_per_subject + 1:
                continue
            item = {**c, "bucket": "FILL"}
            selected.append(item)
            used_members.add(c["member"])
            subj_count[c["subject"]] = subj_count.get(c["subject"], 0) + 1

    selected.sort(key=lambda x: (x["v50_f1"], x["short"]))
    return selected


def extract_selected(archive: Path, selected: list[dict], out_dir: Path) -> None:
    """只解压选中的 25 条 SMPL-X .npz 到本地目录。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    need = {item["member"]: out_dir / f"{item['stem']}.npz" for item in selected}
    missing = {m: dst for m, dst in need.items() if not dst.exists()}
    if not missing:
        print(f"[extract] 全部 {len(need)} 条源文件已就位，跳过解压", flush=True)
        return
    print(f"[extract] 从 {archive} 提取 {len(missing)} 条 SMPL-X 源文件...", flush=True)
    with tarfile.open(archive, "r:bz2") as tar:
        for member in tar:
            if member.name in missing:
                fh = tar.extractfile(member)
                assert fh is not None
                missing[member.name].write_bytes(fh.read())
                if all(p.exists() for p in need.values()):
                    break
    for m, dst in need.items():
        assert dst.exists(), f"提取失败: {m}"
    print(f"[extract] 完成 -> {out_dir}", flush=True)


def run_umr_batch(selected: list[dict], src_dir: Path, umr_out: Path, workers: int, threads: int) -> None:
    """并行调用本地 UMR 将 25 条 SMPL-X 重定向为 Weichai F1-29 qpos。"""
    umr_out.mkdir(parents=True, exist_ok=True)
    child_env = {
        **os.environ,
        "OMP_NUM_THREADS": str(threads),
        "MKL_NUM_THREADS": str(threads),
        "OPENBLAS_NUM_THREADS": str(threads),
    }
    t0 = time.perf_counter()
    lock = threading.Lock()
    done = [0]
    failed: list[str] = []

    def work(item: dict) -> None:
        src = src_dir / f"{item['stem']}.npz"
        out = umr_out / f"{item['short']}_weichai_f1_29.npz"
        if out.exists() and out.stat().st_size > 1000:
            with lock:
                done[0] += 1
                print(f"[umr {done[0]:02d}/{len(selected)}] SKIP {item['short']}", flush=True)
            return
        st = time.perf_counter()
        rc = subprocess.call(
            [
                str(UMR_PYTHON),
                str(UMR_SCRIPT),
                "--config", str(UMR_CONFIG),
                "--data", str(src),
                "--seq-key", item["stem"],
                "--out", str(out),
            ],
            cwd=str(UMR_ROOT),
            env=child_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        dt = time.perf_counter() - st
        with lock:
            done[0] += 1
            if rc == 0 and out.exists():
                print(
                    f"[umr {done[0]:02d}/{len(selected)}] OK   {item['short']:16s} "
                    f"({item['dur_s']:5.1f}s -> 耗时 {dt:4.1f}s)",
                    flush=True,
                )
            else:
                failed.append(item["short"])
                print(f"[umr {done[0]:02d}/{len(selected)}] FAIL {item['short']} (rc={rc})", flush=True)

    print(f"[umr] 启动 {workers} workers × {threads} threads 并行重定向 {len(selected)} 条...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(work, selected))
    print(
        f"[umr] 重定向结束：成功 {len(selected) - len(failed)}/{len(selected)}，"
        f"耗时 {(time.perf_counter() - t0) / 60:.1f} min",
        flush=True,
    )
    if failed:
        print(f"[umr] 失败列表: {failed}", flush=True)


def convert_and_render(
    selected: list[dict],
    umr_out: Path,
    npz_out: Path,
    video_out: Path,
    fps: float = 25.0,
) -> None:
    """将重定向后的 F1 序列转为 50 Hz mjlab 格式并全部录制 MuJoCo 审片视频。"""
    npz_out.mkdir(parents=True, exist_ok=True)
    video_out.mkdir(parents=True, exist_ok=True)
    for old in video_out.glob("top25_*.mp4"):
        old.unlink()

    sole = conv.SoleHeights(conv.DEFAULT_MODEL)
    hinge_order = [
        sole.model.joint(i).name
        for i in range(sole.model.njnt)
        if sole.model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE
    ]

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
        for idx, item in enumerate(selected):
            umr_file = umr_out / f"{item['short']}_weichai_f1_29.npz"
            if not umr_file.exists():
                continue
            with np.load(umr_file, allow_pickle=True) as z:
                qpos = z["qpos"].astype(np.float64)
                src_fps = float(np.asarray(z["fps"]).reshape(-1)[0]) if "fps" in z.files else 50.0
                jnames = [str(x) for x in z["robot_joint_names"].tolist()]
            assert jnames == hinge_order, f"{umr_file.name} 关节序不匹配"

            clip = conv.convert_clip(qpos, src_fps, 50.0, sole, jnames, window_s=0.3)
            clip_name = f"cmu_slow_top25__CMU_{item['short']}"
            npz_path = npz_out / f"{clip_name}.npz"
            np.savez_compressed(npz_path, **clip)

            # 计算实际重定向后 F1 机体系均速
            rq = clip["root_quat_w"].astype(np.float64)
            rv = clip["root_lin_vel_w"].astype(np.float64)
            w, u = rq[:, 0:1], rq[:, 1:4]
            tv = 2.0 * np.cross(u, rv)
            vb = rv - w * tv + np.cross(u, tv)
            vx_mean = float(vb[:, 0].mean())

            vid_path = video_out / f"top25_{idx:02d}_CMU_{item['short']}.mp4"
            r = rev.render_clip(
                dataset_tag="top25",
                idx=idx,
                total=len(selected),
                name=f"CMU_{item['short']}",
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
                out_fps=fps,
                skip_existing=False,
            )
            r["bucket"] = item["bucket"]
            r["subject"] = item["subject"]
            r["straightness"] = f"{item['straightness']:.2f}"
            r["vx_mean"] = f"{vx_mean:+.2f}"
            r["video"] = vid_path.name
            rows.append(r)
            total_sec += float(r["dur_s"])
            print(
                f"[render {idx + 1:02d}/{len(selected)}] {vid_path.name:30s} "
                f"({r['dur_s']}s, vx_mean={r['vx_mean']}, tilt={r['max_tilt_deg']}deg, sole_min={r['sole_min']})",
                flush=True,
            )
    finally:
        renderer.close()

    fieldnames = [
        "idx", "bucket", "subject", "name", "frames", "dur_s", "vx_mean", "straightness",
        "z_min", "z_max", "sole_min", "max_tilt_deg",
        "vx_min", "vx_max", "vy_min", "vy_max", "wz_min", "wz_max",
        "lv_max", "jv_max", "video",
    ]
    with (video_out / "index.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fieldnames})

    md = [
        "# CMU 离线库真实慢直走 Top 25 审片清单",
        "",
        f"- 来源：`E:/F1/F1_ase_h/czy/npz/CMU.tar.bz2`（未导入 F1 的真实 SMPL-X 动捕，经本地 UMR 真实重定向）",
        f"- 共计：**{len(rows)} 条**，累计时长 **`{total_sec:.1f} s`（`{total_sec / 60:.2f} min`）**",
        f"- 候选 `.npz` 位于：`datasets/cmu_slow_top25/npz/`",
        "",
        "| 编号 | 速度桶 | 受试者 | 时长 | 实测均速 `vx` | 直线度 | `z` 范围 (m) | `sole_min` | `max_tilt` | 视频文件 |",
        "|---|---|---|---:|---:|---:|---|---:|---:|---|",
    ]
    for r in rows:
        md.append(
            f"| `top25_{r['idx']:02d}` | `{r['bucket']}` | `{r['subject']}` | {r['dur_s']}s | "
            f"`{r['vx_mean']}` | {r['straightness']} | {r['z_min']}–{r['z_max']} | "
            f"{r['sole_min']} | {r['max_tilt_deg']}° | `{r['video']}` |"
        )
    (video_out / "README.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[render] 全部 {len(rows)} 条视频渲染完毕 ({total_sec:.1f}s) -> {video_out}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--top-k", type=int, default=25)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--scan-only", action="store_true", help="仅流式扫描并打印 Top 25 清单，不运行 UMR")
    ap.add_argument("--reuse-manifest", action="store_true", help="直接复用已保存的 selected_top25.json")
    args = ap.parse_args()

    if args.reuse_manifest and MANIFEST_PATH.exists():
        selected = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        print(f"[manifest] 复用 {len(selected)} 条 -> {MANIFEST_PATH}", flush=True)
    else:
        selected = scan_and_select_top25(CMU_ARCHIVE, top_k=args.top_k)
        MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST_PATH.write_text(json.dumps(selected, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    tot_s = sum(x["dur_s"] for x in selected)
    print(f"\n=== 精选 Top {len(selected)} 真实慢直走（总时长 {tot_s:.1f} s / {tot_s/60:.2f} min） ===")
    for i, x in enumerate(selected):
        print(
            f"  #{i:02d} [{x['bucket']:12s}] CMU_{x['short']:8s} (sub={x['subject']:3s}) "
            f"dur={x['dur_s']:5.1f}s v50_f1={x['v50_f1']:.2f} v95={x['v95_f1']:.2f} "
            f"str={x['straightness']:.2f} slow={x['slow_ratio']:.2f} tilt={x['tilt_p99_deg']:4.1f}deg"
        )
    if args.scan_only:
        return 0

    extract_selected(CMU_ARCHIVE, selected, EXTRACT_DIR)
    run_umr_batch(selected, EXTRACT_DIR, UMR_OUT_DIR, workers=args.workers, threads=args.threads)
    convert_and_render(selected, UMR_OUT_DIR, NPZ_OUT_DIR, VIDEO_OUT_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
