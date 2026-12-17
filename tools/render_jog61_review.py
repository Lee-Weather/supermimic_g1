"""Render the 6.1 modified reference trajectories (jog_inplace_v0.2) for review.

The 20 original (non-mirrored) clips get one MP4 each with a side panel that
shows phase, current per-foot clearance, reference support label and a full
clip clearance curve with the 18-22 mm flight band. No physics simulation is
run: MuJoCo is used only for kinematic playback of the stored 50 Hz qpos.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "glfw")

import imageio_ffmpeg as ff
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from check_f1_motion_dataset import DEFAULT_MODEL, Sole
from render_f1_datareview import build_model

REPO = Path(__file__).resolve().parents[1]
DATA_DIR = REPO / "datasets/jog_inplace_v0.2"
OUT_DIR = REPO / "czy/datareview/slowly_run0"

W, H = 1152, 640
RW, RH = 800, 640
PANEL_X = 818
PHASES = ("STAND", "START", "JOG", "STOP")
PHASE_ZH = ("站稳", "起跑", "原地跑", "停跑")
PHASE_COLOR = ("#9fb4cc", "#ffcd8c", "#70dace", "#ffb1a8")


def load_fonts():
    font_dir = Path("C:/Windows/Fonts")
    regular = font_dir / "msyh.ttc"
    bold = font_dir / "msyhbd.ttc"
    regular = regular if regular.exists() else Path("segoeui.ttf")
    bold = bold if bold.exists() else regular
    return {
        "small": ImageFont.truetype(str(regular), 14),
        "body": ImageFont.truetype(str(regular), 17),
        "label": ImageFont.truetype(str(regular), 19),
        "big": ImageFont.truetype(str(bold), 31),
        "phase": ImageFont.truetype(str(bold), 34),
        "metric": ImageFont.truetype(str(bold), 26),
    }


def feet_heights(sole, qpos):
    d = sole.data
    d.qpos[:] = qpos
    mj.mj_fwdPosition(sole.model, d)
    z = [
        np.min(v @ d.geom_xmat[g].reshape(3, 3)[2]) + d.geom_xpos[g, 2]
        for g, v in sole.parts
    ]
    return np.minimum.reduce(np.reshape(z, (2, 2)), axis=1)


def compute_clip_stats(phase, support, clear):
    steady = phase == 2
    air = ~support.any(1)
    steady_air = steady & air
    longest = 0
    run = 0
    for value in air[steady]:
        run = run + 1 if value else 0
        longest = max(longest, run)
    air_h = clear[steady_air] * 1000.0
    return dict(
        steady=float(steady.mean()),
        air_ratio=float(air[steady].mean()) if steady.any() else 0.0,
        air_median_mm=float(np.median(air_h)) if len(air_h) else 0.0,
        air_p10_mm=float(np.percentile(air_h, 10)) if len(air_h) else 0.0,
        air_p90_mm=float(np.percentile(air_h, 90)) if len(air_h) else 0.0,
        air_peak_mm=float(clear[steady].max() * 1000.0),
        air_longest_ms=float(longest * 20.0),
    )


def draw_static_panel(clip, meta, fonts, clear, phase, support):
    static = Image.new("RGB", (W, H), "#101d2d")
    draw = ImageDraw.Draw(static)
    accent = "#70dace"
    label = "#abc2d7"
    text = "#f4f7ff"
    x0 = PANEL_X

    def txt(x, y, msg, font="body", color=text):
        draw.text((x, y), msg, font=fonts[font], fill=color)

    txt(x0, 22, "F1  /  6.1   jog_inplace_v0.2", "label", accent)
    txt(x0, 52, clip, "big", text)
    txt(x0, 94, f"来源 idx={meta['source']}  ·  原始参考（不含镜像）", "small", label)
    txt(x0, 116, "腾空弧 0.050 s · 4 帧 80 ms · 单峰 COM 抛物线", "small", label)

    # Clearance curve over the complete clip.
    plot_x0, plot_x1 = x0, W - 22
    plot_y0, plot_y1 = 410, 528
    txt(x0, 366, "双脚最低净空 (mm)  ·  全片曲线", "small", label)
    # 18-22 mm target band
    def y_of(mm):
        return plot_y1 - (mm / 26.0) * (plot_y1 - plot_y0)

    draw.rectangle(
        (plot_x0, y_of(22.0), plot_x1, y_of(18.0)), fill="#193c40"
    )
    for mm, color in ((5.0, "#5e7892"), (10.0, "#ffcd8c"), (18.0, "#4f988f"), (22.0, "#4f988f")):
        y = int(round(y_of(mm)))
        for xx in range(plot_x0, plot_x1, 8):
            draw.line((xx, y, xx + 4, y), fill=color, width=1)
    draw.line((plot_x0, plot_y1, plot_x1, plot_y1), fill="#31465c", width=1)
    draw.line((plot_x0, plot_y0, plot_x0, plot_y1), fill="#31465c", width=1)
    txt(plot_x0 + 4, plot_y0 - 18, "26", "small", label)
    txt(plot_x0 + 4, plot_y1 - 16, "0", "small", label)
    # Phase boundaries.
    bounds = np.flatnonzero(np.diff(phase) != 0) + 1
    n = len(phase)
    for b in bounds:
        x = int(round(plot_x0 + (plot_x1 - plot_x0) * b / max(1, n - 1)))
        draw.line((x, plot_y0, x, plot_y1), fill="#3a536b", width=1)
    # Curve.
    mm = clear * 1000.0
    xs = plot_x0 + (plot_x1 - plot_x0) * np.arange(n) / max(1, n - 1)
    ys = np.clip(plot_y1 - (mm / 26.0) * (plot_y1 - plot_y0), plot_y0, plot_y1)
    pts = list(zip(xs.tolist(), ys.tolist()))
    if len(pts) > 1:
        draw.line(pts, fill="#70dace", width=2)
    txt(x0, 542, "灰虚线 5 / 10 mm 滞回  ·  绿带 18–22 mm", "small", label)
    txt(x0, 564, f"参考 air 占比 {meta['air_ratio'] * 100:4.1f}%  ·  有效段 {meta['air_longest_ms']:.0f} ms", "small", label)
    txt(x0, 586, "参考动作原速回放 50 Hz  ·  非闭环仿真", "small", "#6f8aa5")
    return static, (plot_x0, plot_x1, plot_y0, plot_y1, y_of)


def render_clip(
    clip,
    meta,
    data,
    model,
    renderer,
    sole,
    fonts,
    out_dir,
    fps,
    still=None,
):
    start, end = meta["start"], meta["end"]
    pos = data["root_pos_w"][start:end].astype(np.float64)
    quat = data["root_quat_w"][start:end].astype(np.float64)
    jp = data["joint_pos"][start:end].astype(np.float64)
    jv = data["joint_vel"][start:end].astype(np.float64)
    phase = meta["phase"]
    support = meta["support"]
    gate = meta["gate"]
    n = len(pos)

    # Precompute per-foot clearance for every stored 50 Hz frame.
    heights = np.array(
        [feet_heights(sole, np.r_[pos[t], quat[t], jp[t]]) for t in range(n)]
    )
    clear = heights.min(1)
    stats = compute_clip_stats(phase, support, clear)
    meta.update(stats)
    meta["max_dq"] = float(np.abs(jv).max())
    meta["duration_s"] = n / 50.0

    static, plot = draw_static_panel(clip, meta, fonts, clear, phase, support)
    px0, px1, py0, py1, y_of = plot

    stride = max(1, int(round(50.0 / fps)))
    out_path = out_dir / f"{clip}.mp4"
    writer = ff.write_frames(
        str(out_path),
        (W, H),
        fps=fps,
        codec="libx264",
        pix_fmt_out="yuv420p",
        output_params=["-movflags", "+faststart"],
        quality=7,
    )
    writer.send(None)
    cam = mj.MjvCamera()
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.distance = 2.15
    cam.elevation = -4.0
    cam.azimuth = 105.0
    mj_data = mj.MjData(model)
    x0 = PANEL_X
    label = "#abc2d7"
    text = "#f4f7ff"
    accent = "#70dace"

    for t in range(0, n, stride):
        mj_data.qpos[:] = np.r_[pos[t], quat[t], jp[t]]
        mj.mj_forward(model, mj_data)
        cam.lookat[:] = [pos[t, 0], pos[t, 1], 0.55]
        renderer.update_scene(mj_data, camera=cam)
        raw = renderer.render()
        canvas = static.copy()
        canvas.paste(Image.fromarray(raw), (0, 0))
        draw = ImageDraw.Draw(canvas)

        def txt(x, y, msg, font="body", color=text):
            draw.text((x, y), msg, font=fonts[font], fill=color)

        p = int(phase[t])
        air_now = bool(~support[t].any())
        phase_color = PHASE_COLOR[p]
        txt(x0, 150, f"{PHASE_ZH[p]}  {PHASES[p]}", "phase", phase_color)
        txt(x0, 204, f"时间  {t / 50.0:5.2f} / {n / 50.0:5.2f} s", "body", text)
        txt(x0, 236, f"骨盆高度  {pos[t, 2]:.3f} m", "body", text)
        hl = max(0.0, heights[t, 0] * 1000.0)
        hr = max(0.0, heights[t, 1] * 1000.0)
        min_h = min(hl, hr)
        txt(x0, 268, f"左脚净空 {hl:5.1f} mm     右脚净空 {hr:5.1f} mm", "body", text)
        support_tag = (
            "左脚 离地  右脚 离地  (AIR)"
            if air_now
            else f"左脚 {'离地' if not support[t, 0] else '支撑'}    "
            f"右脚 {'离地' if not support[t, 1] else '支撑'}"
        )
        txt(
            x0,
            298,
            support_tag,
            "body",
            "#70dace" if air_now else "#ffcd8c",
        )
        txt(
            x0,
            326,
            f"当前最小净空  {min_h:5.1f} mm",
            "label",
            accent if air_now else text,
        )
        # Clearance cursor on full-clip curve.
        cx = int(round(px0 + (px1 - px0) * t / max(1, n - 1)))
        cy = int(round(y_of(min(max(min_h, 0.0), 26.0))))
        draw.line((cx, py0, cx, py1), fill="#ffcd8c", width=1)
        draw.ellipse((cx - 3, cy - 3, cx + 3, cy + 3), fill="#ffcd8c")

        # Progress bar under the 3D view.
        draw.rectangle((0, 632, RW - 1, 639), fill="#1b2c40")
        draw.rectangle((0, 632, int(RW * (t + 1) / n), 639), fill=accent)

        if still is not None and t == still[0]:
            canvas.save(still[1])
        writer.send(np.asarray(canvas).tobytes())
    writer.close()
    return n // stride


_G = {}


def _init_worker(out_dir, fps):
    packed = DATA_DIR / "packed"
    names = json.loads((packed / "motion_names.json").read_text())
    ends = np.load(packed / "motion_ends.npy").astype(np.int64)
    labels = np.load(packed / "jog_labels.npz")
    model = build_model(RW, RH)
    _G.update(
        out_dir=Path(out_dir),
        fps=fps,
        names=names,
        starts=np.concatenate([[0], ends[:-1]]),
        ends=ends,
        phase=labels["phase"].astype(np.int64),
        support=labels["support"].astype(bool),
        gate=labels["gate"].astype(np.float32),
        source=labels["source"].astype(np.int64),
        sole=Sole(DEFAULT_MODEL),
        model=model,
        fonts=load_fonts(),
        renderer=mj.Renderer(model, height=RH, width=RW),
    )


def _render_task(task):
    order, clip, total, still = task
    g = _G
    i = g["names"].index(clip)
    s, e = int(g["starts"][i]), int(g["ends"][i])
    with np.load(DATA_DIR / "npz" / f"{clip}.npz") as a:
        data = {k: a[k] for k in a.files if k not in ("fps", "joint_names")}
    n_local = len(data["root_pos_w"])
    assert n_local == e - s
    meta = dict(
        start=0,
        end=n_local,
        phase=g["phase"][s:e],
        support=g["support"][s:e],
        gate=g["gate"][s:e],
        source=int(g["source"][s]),
    )
    rendered = render_clip(
        clip,
        meta,
        data,
        g["model"],
        g["renderer"],
        g["sole"],
        g["fonts"],
        g["out_dir"],
        g["fps"],
        still,
    )
    row = dict(
        order=order,
        clip=clip,
        frames=e - s,
        duration_s=round(float(meta["duration_s"]), 2),
        air_ratio=round(meta["air_ratio"], 4),
        air_median_mm=round(meta["air_median_mm"], 2),
        air_p10_mm=round(meta["air_p10_mm"], 2),
        air_p90_mm=round(meta["air_p90_mm"], 2),
        air_longest_ms=round(meta["air_longest_ms"], 1),
        max_dq=round(meta["max_dq"], 2),
        video=f"{clip}.mp4",
    )
    print(
        f"[{order:2d}/{total}] {clip:<10} {e - s:4d}f "
        f"air={meta['air_ratio'] * 100:4.1f}% med={meta['air_median_mm']:5.2f}mm "
        f"longest={meta['air_longest_ms']:.0f}ms out={rendered}f",
        flush=True,
    )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--fps", type=float, default=50.0)
    parser.add_argument("--clips", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--still", nargs=2, default=None, help="t path: save first clip frame t to PNG")
    args = parser.parse_args()

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    packed = DATA_DIR / "packed"
    names = json.loads((packed / "motion_names.json").read_text())

    originals = [n for n in names if not n.endswith("m")]
    if args.clips:
        originals = [n for n in originals if n in args.clips]
    if args.limit is not None:
        originals = originals[: args.limit]
    if len(originals) != 20 and not args.clips and args.limit is None:
        raise ValueError(f"Expected 20 original clips, found {len(originals)}")

    still = None
    if args.still is not None:
        still = (int(args.still[0]), Path(args.still[1]))
    tasks = [
        (order, clip, len(originals), still if order == 1 else None)
        for order, clip in enumerate(originals, 1)
    ]
    if args.workers <= 1 or len(tasks) == 1:
        _init_worker(out_dir, args.fps)
        rows = [_render_task(task) for task in tasks]
    else:
        with ProcessPoolExecutor(
            max_workers=min(args.workers, len(tasks)),
            initializer=_init_worker,
            initargs=(str(out_dir), args.fps),
        ) as pool:
            rows = list(pool.map(_render_task, tasks))
    rows.sort(key=lambda r: r["order"])

    if args.clips is None and args.limit is None:
        md = [
            "# F1 6.1 修改参考轨迹审核 · jog_inplace_v0.2（原始 20 条）",
            "",
            "对应 [datasets/jog_inplace_v0.2](../../../datasets/jog_inplace_v0.2/manifest.json) 的 20 条原始序列"
            "（未含左右镜像；镜像文件名带 `m` 后缀）。每条视频为 50 Hz 原始参考动作的 MuJoCo 运动学回放，"
            "非闭环仿真，未修改关节/根姿态。",
            "",
            "画面右侧显示当前相位、左右脚碰撞网格最低点净空、参考 support 标签与全片双脚最低净空曲线；"
            "绿色横带为 18–22 mm 目标腾空区间，灰/橙虚线为 5 / 10 mm 支撑滞回阈值，竖线为相位分界。"
            "每步稳态腾空固定 4 帧（50 Hz 采样 80 ms，对应 100 ms 单峰 COM 抛物线，a=-9.81 m/s²）。",
            "",
            "| 序号 | 片段 | 帧数 | 时长 | 稳态 air 占比 | air 净空中位 | P10–P90 | 最长连续离地 | max|dq| | 视频 |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for r in rows:
            md.append(
                f"| {r['order']:02d} | `{r['clip']}` | {r['frames']} | {r['duration_s']:.2f}s | "
                f"{r['air_ratio'] * 100:.1f}% | {r['air_median_mm']:.2f} mm | "
                f"{r['air_p10_mm']:.2f}–{r['air_p90_mm']:.2f} mm | {r['air_longest_ms']:.0f} ms | "
                f"{r['max_dq']:.2f} rad/s | `{r['video']}` |"
            )
        (out_dir / "README.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
