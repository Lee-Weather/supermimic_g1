#!/usr/bin/env python3
"""从本机未重定向的 ACCAD / HDM05 / CMU 真实 SMPL-X 动捕库中淘选二阶段跑步/慢跑补充数据。

全自动 4 阶段流水线：
1. 联合扫描 E:/umr/sample_data/ACCAD、E:/F1/F1_ase_h/czy/npz/HDM05.tar.bz2 与 CMU.tar.bz2
   （排除已导入 E:/umr/umr_data/F1 的源，并做轨迹指纹去重防止 CMU 跨受试者重复拷贝），
   按 F1 腿长换算速度（1.30–2.75 m/s）、无翻滚/大跳跃、倾角<=30° 分层精选 Top 25 真实跑步/走跑过渡；
2. 提取 SMPL-X 源文件并调用本地 UMR 4 进程并行重定向为 Weichai F1-29 qpos；
3. 复用官方 f1_umr_to_mjlab_npz 转为 50 Hz + 滚动脚底接地，保存至 datasets/stage2_in/npz/；
4. 逐条在 MuJoCo 中录制 768x512 25fps 审片视频至 E:/F1/F1_supermimic/czy/datareview/all/stage2_in。

示例用法：
    python -u tools/mine_stage2_running.py
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import io
import json
import os
import shutil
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
import mine_cmu_slow_walk_top25 as slow_miner  # noqa: E402
import render_f1_all_motions as rev  # noqa: E402

ACCAD_ROOT = Path(r"E:/umr/sample_data/ACCAD")
HDM05_ARCHIVE = Path(r"E:/F1/F1_ase_h/czy/npz/HDM05.tar.bz2")
CMU_ARCHIVE = Path(r"E:/F1/F1_ase_h/czy/npz/CMU.tar.bz2")

UMR_ROOT = Path(r"E:/umr")
UMR_PYTHON = Path(r"D:/conda/envs/umr/python.exe")
UMR_SCRIPT = UMR_ROOT / "scripts/retarget_smpl_to_humanoid_surface_vector.py"
UMR_CONFIG = UMR_ROOT / "configs/weichai_f1_29_base.json"
UMR_F1_ROOT = UMR_ROOT / "umr_data/F1"

EXTRACT_DIR = UMR_ROOT / "sample_data/stage2_in_src"
UMR_OUT_DIR = UMR_F1_ROOT / "stage2_in"
NPZ_OUT_DIR = REPO / "datasets/stage2_in/npz"
VIDEO_OUT_DIR = REPO / "czy/datareview/all/stage2_in"
MANIFEST_PATH = REPO / "datasets/stage2_in/selected_stage2_in.json"

F1_VEL_SCALE = 0.66
BAD_KEYWORDS = (
    "jump", "hop", "leap", "flip", "cartwheel", "kick", "punch", "fight",
    "ball", "football", "basketball", "soccer", "dance", "climb", "crawl",
    "fall", "hurdle", "vault", "box", "pick", "sit", "lie", "floor", "martial",
    "skip", "skipp", "skate", "sword", "racket", "throw", "catch", "dive",
)


def existing_f1_stems_excl_self() -> set[str]:
    """收集已存在于 E:/umr/umr_data/F1（排除本次 stage2_in）的全部源 stem。"""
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


def eval_smplx_running(
    *,
    source_kind: str,
    locator: str,
    short: str,
    stem: str,
    subject: str,
    trans: np.ndarray,
    poses: np.ndarray,
    fps: float,
) -> dict | None:
    """按 F1 二阶段跑步可迁移门禁评估单条 SMPL-X 序列。"""
    n = len(trans)
    if fps < 20.0 or n < int(2.2 * fps):
        return None
    dur = n / fps
    if dur < 2.2 or dur > 18.0:
        return None

    # 排除坐/躺/大跳跃/翻滚
    z_min = float(trans[:, 2].min())
    z_max = float(trans[:, 2].max())
    z_span = z_max - z_min
    if z_min < 0.68 or z_span > 0.28:
        return None

    # 躯干倾角门禁（跑步允许前倾，但不接受大弯腰/翻滚）
    tilt = slow_miner.smpl_root_tilt_deg(poses[:, :3])
    tilt_p99 = float(np.percentile(tilt, 99))
    if tilt_p99 > 30.0:
        return None

    # 换算 F1 等效水平速度（0.3s 平滑）
    xy_step = np.linalg.norm(np.diff(trans[:, :2], axis=0), axis=1)
    spd_f1 = (xy_step * fps) * F1_VEL_SCALE
    win = max(3, int(round(0.3 * fps)))
    spd_s = np.convolve(spd_f1, np.ones(win) / win, mode="same")

    v50 = float(np.median(spd_s))
    v75 = float(np.percentile(spd_s, 75))
    v95 = float(np.percentile(spd_s, 95))
    vmax = float(spd_s.max())

    # 目标 F1 二阶段速度窗口：慢跑/中速跑/快跑（排除慢走与超硬件极限百米冲刺）
    run_mask = (spd_s >= 1.30) & (spd_s <= 2.75)
    run_sec = float(run_mask.sum() / fps)
    run_ratio = float(run_mask.mean())
    if run_sec < 1.5 or v75 < 1.30 or v95 > 2.95 or vmax > 3.35:
        return None

    path_len = float(xy_step.sum())
    net_disp = float(np.linalg.norm(trans[-1, :2] - trans[0, :2]))
    straightness = net_disp / max(path_len, 1e-6)
    if path_len < 3.5 or net_disp < 1.8:
        return None

    # 轨迹指纹用于跨受试者去重（同帧数 + 同路径长 + 同中位速几乎必为同一原始动捕拷贝）
    fingerprint = f"{n}_{round(path_len, 1)}_{round(v50, 2)}_{round(v95, 2)}"

    # 综合评分：鼓励跑步持续时长、跑步占比高、姿态端正、速度落在 1.5–2.4 m/s 黄金区间
    dur_score = min(run_sec, 8.0) / 8.0
    tilt_score = max(0.0, 1.0 - tilt_p99 / 35.0)
    z_score = max(0.0, 1.0 - z_span / 0.32)
    score = run_ratio * 0.35 + dur_score * 0.30 + tilt_score * 0.20 + z_score * 0.15

    return {
        "source_kind": source_kind,
        "locator": locator,
        "stem": stem,
        "short": short,
        "subject": f"{source_kind}_{subject}",
        "fps": round(fps, 1),
        "dur_s": round(dur, 2),
        "run_s": round(run_sec, 2),
        "run_ratio": round(run_ratio, 3),
        "v50_f1": round(v50, 3),
        "v75_f1": round(v75, 3),
        "v95_f1": round(v95, 3),
        "straightness": round(straightness, 2),
        "path_len_m": round(path_len, 2),
        "z_span_m": round(z_span, 3),
        "tilt_p99_deg": round(tilt_p99, 1),
        "fingerprint": fingerprint,
        "score": round(score, 4),
    }


def scan_all_sources(top_k: int = 25, max_per_subject: int = 3) -> list[dict]:
    """联合扫描 ACCAD + HDM05.tar.bz2 + CMU.tar.bz2，去重并分层精选 Top 25 二阶段跑步候选。"""
    t0 = time.perf_counter()
    covered = existing_f1_stems_excl_self()
    pool: list[dict] = []
    seen_fp: set[str] = set()

    def try_add(rec: dict | None) -> None:
        if rec is None:
            return
        if rec["fingerprint"] in seen_fp:
            return
        seen_fp.add(rec["fingerprint"])
        pool.append(rec)

    # 1. 扫描本地 ACCAD（仅未导入文件）
    accad_hits = 0
    if ACCAD_ROOT.exists():
        for f in sorted(ACCAD_ROOT.rglob("*_stageii.npz")):
            sl = f.stem.lower()
            short = f.stem.replace("_stageii", "")
            if sl in covered or short.lower() in covered:
                continue
            if any(k in sl for k in BAD_KEYWORDS):
                continue
            try:
                with np.load(f, allow_pickle=True) as z:
                    if "trans" not in z.files or "poses" not in z.files:
                        continue
                    fk = "mocap_frame_rate" if "mocap_frame_rate" in z.files else "mocap_framerate"
                    if fk not in z.files:
                        continue
                    rec = eval_smplx_running(
                        source_kind="ACCAD",
                        locator=str(f),
                        short=f"ACCAD_{f.parent.name[:7]}_{short[:28]}".replace(" ", "_"),
                        stem=f.stem,
                        subject=f.parent.name,
                        trans=np.asarray(z["trans"], dtype=np.float64),
                        poses=np.asarray(z["poses"], dtype=np.float64),
                        fps=float(np.asarray(z[fk]).reshape(-1)[0]),
                    )
                    if rec:
                        before = len(pool)
                        try_add(rec)
                        if len(pool) > before:
                            accad_hits += 1
            except Exception:
                continue
    print(f"[scan] ACCAD 扫描完: 命中 {accad_hits} 条", flush=True)

    # 2. 流式扫描 HDM05.tar.bz2 与 CMU.tar.bz2
    for kind, archive in [("HDM05", HDM05_ARCHIVE), ("CMU", CMU_ARCHIVE)]:
        if not archive.exists():
            continue
        t_arc = time.perf_counter()
        hits = 0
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
                if any(k in stem.lower() for k in BAD_KEYWORDS):
                    continue
                fh = tar.extractfile(member)
                if fh is None:
                    continue
                try:
                    with np.load(io.BytesIO(fh.read()), allow_pickle=True) as z:
                        if "trans" not in z.files or "poses" not in z.files:
                            continue
                        fk = "mocap_frame_rate" if "mocap_frame_rate" in z.files else "mocap_framerate"
                        if fk not in z.files:
                            continue
                        sub = member.name.split("/")[1] if "/" in member.name else "u"
                        rec = eval_smplx_running(
                            source_kind=kind,
                            locator=member.name,
                            short=f"{kind}_{short}",
                            stem=stem,
                            subject=sub,
                            trans=np.asarray(z["trans"], dtype=np.float64),
                            poses=np.asarray(z["poses"], dtype=np.float64),
                            fps=float(np.asarray(z[fk]).reshape(-1)[0]),
                        )
                        if rec:
                            before = len(pool)
                            try_add(rec)
                            if len(pool) > before:
                                hits += 1
                except Exception:
                    continue
        print(
            f"[scan] {kind} 扫描完 ({time.perf_counter() - t_arc:.1f}s): "
            f"共扫 {scanned} 条，去重命中 {hits} 条",
            flush=True,
        )

    print(f"[scan] 三库联合扫描完成 ({time.perf_counter() - t0:.1f}s)，去重候选总计 {len(pool)} 条", flush=True)

    # 分层精选 Top 25（按 v75_f1 覆盖慢跑 / 黄金中速跑 / 快速跑）
    buckets = [
        ("R1_jog_1.3_1.75", 1.30, 1.75, 8),
        ("R2_run_1.75_2.25", 1.75, 2.25, 10),
        ("R3_fast_2.25_2.80", 2.25, 2.95, 7),
    ]
    selected: list[dict] = []
    used: set[str] = set()
    subj_cnt: dict[str, int] = {}

    for bname, lo, hi, quota in buckets:
        cands = [c for c in pool if lo <= c["v75_f1"] < hi and c["short"] not in used]
        cands.sort(key=lambda x: -x["score"])
        picked = 0
        for c in cands:
            if picked >= quota:
                break
            if subj_cnt.get(c["subject"], 0) >= max_per_subject:
                continue
            selected.append({**c, "bucket": bname})
            used.add(c["short"])
            subj_cnt[c["subject"]] = subj_cnt.get(c["subject"], 0) + 1
            picked += 1

    if len(selected) < top_k:
        rest = [c for c in pool if c["short"] not in used]
        rest.sort(key=lambda x: -x["score"])
        for c in rest:
            if len(selected) >= top_k:
                break
            if subj_cnt.get(c["subject"], 0) >= max_per_subject + 2:
                continue
            selected.append({**c, "bucket": "R_FILL"})
            used.add(c["short"])
            subj_cnt[c["subject"]] = subj_cnt.get(c["subject"], 0) + 1

    selected.sort(key=lambda x: (x["v75_f1"], x["short"]))
    return selected


def extract_all(selected: list[dict], out_dir: Path) -> None:
    """按来源分别复制（ACCAD）或流式解压（HDM05 / CMU）所需 SMPL-X 文件。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    by_archive: dict[str, dict[str, Path]] = {"HDM05": {}, "CMU": {}}
    for item in selected:
        dst = out_dir / f"{item['short']}.npz"
        if dst.exists():
            continue
        if item["source_kind"] == "ACCAD":
            shutil.copy2(item["locator"], dst)
        else:
            by_archive[item["source_kind"]][item["locator"]] = dst

    for kind, archive in [("HDM05", HDM05_ARCHIVE), ("CMU", CMU_ARCHIVE)]:
        need = by_archive[kind]
        if not need:
            continue
        print(f"[extract] 从 {kind} 提取 {len(need)} 条 SMPL-X 源文件...", flush=True)
        with tarfile.open(archive, "r:bz2") as tar:
            for member in tar:
                if member.name in need:
                    fh = tar.extractfile(member)
                    assert fh is not None
                    need[member.name].write_bytes(fh.read())
                    if all(p.exists() for p in need.values()):
                        break
    for item in selected:
        dst = out_dir / f"{item['short']}.npz"
        assert dst.exists(), f"提取失败: {item['short']}"
    print(f"[extract] 全部 {len(selected)} 条源文件就位 -> {out_dir}", flush=True)


def run_umr_batch(selected: list[dict], src_dir: Path, umr_out: Path, workers: int, threads: int) -> None:
    """并行调用本地 UMR 将选中的 SMPL-X 重定向为 Weichai F1-29 qpos（全重定向至 DEVNULL 防死锁）。"""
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
        src = src_dir / f"{item['short']}.npz"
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
                "--seq-key", item["short"],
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
                    f"[umr {done[0]:02d}/{len(selected)}] OK   {item['short']:28s} "
                    f"({item['dur_s']:4.1f}s -> 耗时 {dt:4.1f}s)",
                    flush=True,
                )
            else:
                failed.append(item["short"])
                print(f"[umr {done[0]:02d}/{len(selected)}] FAIL {item['short']} (rc={rc})", flush=True)

    print(f"[umr] 启动 {workers} workers × {threads} threads 并行重定向 {len(selected)} 条...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(work, selected))
    print(
        f"[umr] 完成：成功 {len(selected) - len(failed)}/{len(selected)}，耗时 {(time.perf_counter() - t0) / 60:.1f} min",
        flush=True,
    )


def convert_and_render(
    selected: list[dict],
    umr_out: Path,
    npz_out: Path,
    video_out: Path,
    fps: float = 25.0,
) -> None:
    """50 Hz 脚底接地转换并录制 MuJoCo 审片视频至 E:/F1/F1_supermimic/czy/datareview/all/stage2_in。"""
    npz_out.mkdir(parents=True, exist_ok=True)
    video_out.mkdir(parents=True, exist_ok=True)
    for old in video_out.glob("s2in_*.mp4"):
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
    cam.distance = 2.7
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
            clip_name = f"stage2_in__{item['short']}"
            npz_path = npz_out / f"{clip_name}.npz"
            np.savez_compressed(npz_path, **clip)

            rq = clip["root_quat_w"].astype(np.float64)
            rv = clip["root_lin_vel_w"].astype(np.float64)
            w, u = rq[:, 0:1], rq[:, 1:4]
            tv = 2.0 * np.cross(u, rv)
            vb = rv - w * tv + np.cross(u, tv)
            vx_mean = float(vb[:, 0].mean())
            vx_p90 = float(np.percentile(vb[:, 0], 90))

            vid_path = video_out / f"s2in_{idx:02d}_{item['short']}.mp4"
            r = rev.render_clip(
                dataset_tag="s2in",
                idx=idx,
                total=len(selected),
                name=item["short"],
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
            r["source_kind"] = item["source_kind"]
            r["vx_mean"] = f"{vx_mean:+.2f}"
            r["vx_p90"] = f"{vx_p90:+.2f}"
            r["video"] = vid_path.name
            rows.append(r)
            total_sec += float(r["dur_s"])
            print(
                f"[render {idx + 1:02d}/{len(selected)}] {vid_path.name:40s} "
                f"({r['dur_s']}s, vx_mean={r['vx_mean']}, p90={r['vx_p90']}, "
                f"tilt={r['max_tilt_deg']}deg, jv={r['jv_max']})",
                flush=True,
            )
    finally:
        renderer.close()

    fieldnames = [
        "idx", "bucket", "source_kind", "name", "frames", "dur_s",
        "vx_mean", "vx_p90", "z_min", "z_max", "sole_min", "max_tilt_deg",
        "vx_min", "vx_max", "vy_min", "vy_max", "wz_min", "wz_max",
        "lv_max", "jv_max", "video",
    ]
    with (video_out / "index.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fieldnames})

    md = [
        "# F1 二阶段跑步补充候选集（`stage2_in`）审片清单",
        "",
        "- 来源：本机未重定向的 `ACCAD` / `HDM05.tar.bz2` / `CMU.tar.bz2` 真实 SMPL-X 动捕（已去重，经本地 UMR 真实重定向）",
        f"- 共计：**{len(rows)} 条**，累计时长 **`{total_sec:.1f} s`（`{total_sec / 60:.2f} min`）**",
        f"- 候选 `.npz` 目录：`datasets/stage2_in/npz/`",
        "",
        "| 编号 | 速度桶 | 来源 | 时长 | `vx` 均值 / p90 | `z` 范围 (m) | `sole_min` | `max_tilt` | `jv_max` | 视频文件 |",
        "|---|---|---|---:|---|---|---:|---:|---:|---|",
    ]
    for r in rows:
        md.append(
            f"| `s2in_{r['idx']:02d}` | `{r['bucket']}` | `{r['source_kind']}` | {r['dur_s']}s | "
            f"`{r['vx_mean']}` / `{r['vx_p90']}` | {r['z_min']}–{r['z_max']} | "
            f"{r['sole_min']} | {r['max_tilt_deg']}° | {r['jv_max']} | `{r['video']}` |"
        )
    (video_out / "README.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[render] 全部 {len(rows)} 条二阶段候选视频渲染完毕 ({total_sec:.1f}s) -> {video_out}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--top-k", type=int, default=25)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--reuse-manifest", action="store_true")
    args = ap.parse_args()

    if args.reuse_manifest and MANIFEST_PATH.exists():
        selected = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        print(f"[manifest] 复用 {len(selected)} 条 -> {MANIFEST_PATH}", flush=True)
    else:
        selected = scan_all_sources(top_k=args.top_k)
        MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST_PATH.write_text(json.dumps(selected, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    tot_s = sum(x["dur_s"] for x in selected)
    print(f"\n=== 精选二阶段跑步 Top {len(selected)}（总时长 {tot_s:.1f} s / {tot_s/60:.2f} min） ===")
    for i, x in enumerate(selected):
        print(
            f"  #{i:02d} [{x['bucket']:17s}] {x['short']:28s} "
            f"dur={x['dur_s']:4.1f}s run={x['run_s']:4.1f}s "
            f"v50={x['v50_f1']:.2f} v75={x['v75_f1']:.2f} v95={x['v95_f1']:.2f} "
            f"str={x['straightness']:.2f} tilt={x['tilt_p99_deg']:4.1f}deg"
        )

    extract_all(selected, EXTRACT_DIR)
    run_umr_batch(selected, EXTRACT_DIR, UMR_OUT_DIR, workers=args.workers, threads=args.threads)
    convert_and_render(selected, UMR_OUT_DIR, NPZ_OUT_DIR, VIDEO_OUT_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
