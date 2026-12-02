#!/usr/bin/env python3
"""将 F1 数据集的全部参考轨迹在 MuJoCo 中完整回放并录制人工审片视频。

默认渲染两套 F1 数据集：
1. 主力训练集 datasets/f1_umr/npz（97 条，严格按 datasets/f1_umr/packed/motion_names.json
   顺序编号为 000..096）-> 输出至 --out 根目录；
2. 二阶段高动态集 datasets/f1_umr_stage2/npz（23 条，编号 s2_00..s2_22）
   -> 输出至 --out/stage2 子目录。

每条视频完整回放全片段（不截断），叠加顶部状态栏（编号、片段名、时间进度、骨盆高度 z、
脚底最低点 sole_z、躯干倾角 tilt、机体系三轴速度 vx/vy/wz、最大关节角速度 jv），
同时在输出目录生成 index.csv 与 README.md 便于逐条人工审片与记录删留。

示例用法：
    python -u tools/render_f1_all_motions.py --out czy/datareview/all
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "glfw")

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[1]
F1_XML = REPO / "mjlab_research/src/mjlab/asset_zoo/robots/weichai_f1_29/xmls/f1_29.xml"
MAIN_NPZ_DIR = REPO / "datasets/f1_umr/npz"
MAIN_PACKED_DIR = REPO / "datasets/f1_umr/packed"
STAGE2_NPZ_DIR = REPO / "datasets/f1_umr_stage2/npz"

FOOT_GEOMS = (
    "left_ankle_pitch_link_collision_0",
    "left_ankle_roll_link_collision_0",
    "right_ankle_pitch_link_collision_0",
    "right_ankle_roll_link_collision_0",
)

# 审片视觉高亮告警阈值（仅用于 HUD 标红提示，不截断视频）
Z_MIN_TH = 0.48
Z_MAX_TH = 0.72
TILT_MAX_TH = 30.0
LV_MAX_TH = 2.0
JV_MAX_TH = 14.66
SOLE_PEN_TH = -0.025


def quat_mat(q: np.ndarray) -> np.ndarray:
    """wxyz 四元数转 3x3 旋转矩阵（body -> world）。"""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def build_model(width: int = 768, height: int = 512, xml: Path = F1_XML) -> mujoco.MjModel:
    """加载 F1 MJCF，配置棋盘格地面（group=2）与顶光，便于看清接地、倾角与滑脚。"""
    spec = mujoco.MjSpec.from_file(str(xml))

    tex = spec.add_texture()
    tex.name = "review_checker_tex"
    tex.type = mujoco.mjtTexture.mjTEXTURE_2D
    tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    tex.width = 512
    tex.height = 512
    tex.rgb1 = [0.22, 0.28, 0.36]
    tex.rgb2 = [0.34, 0.41, 0.50]
    tex.mark = mujoco.mjtMark.mjMARK_EDGE
    tex.markrgb = [0.55, 0.62, 0.72]

    mat = spec.add_material()
    mat.name = "review_floor_mat"
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB.value] = "review_checker_tex"
    mat.texrepeat = [2.0, 2.0]
    mat.texuniform = True
    mat.reflectance = 0.12

    floor = spec.worldbody.add_geom()
    floor.name = "review_floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [0.0, 0.0, 0.05]
    floor.material = "review_floor_mat"
    floor.group = 2  # 放进 group=2，渲染时可安全隐藏 group=0 碰撞凸包

    light = spec.worldbody.add_light()
    light.name = "review_key_light"
    light.pos = [2.0, -2.0, 4.5]
    light.dir = [-0.35, 0.35, -1.0]
    light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    light.castshadow = True
    light.diffuse = [0.75, 0.75, 0.75]
    light.specular = [0.22, 0.22, 0.22]

    spec.visual.global_.offwidth = int(width)
    spec.visual.global_.offheight = int(height)
    return spec.compile()


def collect_foot_meshes(model: mujoco.MjModel) -> list[tuple[int, np.ndarray]]:
    """提取 4 个脚底网格局部顶点用于每帧计算最低离地高度。"""
    parts: list[tuple[int, np.ndarray]] = []
    for name in FOOT_GEOMS:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        mesh_id = model.geom_dataid[gid]
        adr, num = model.mesh_vertadr[mesh_id], model.mesh_vertnum[mesh_id]
        parts.append((gid, model.mesh_vert[adr : adr + num].copy()))
    return parts


def compute_sole_min_z(mj_data: mujoco.MjData, foot_parts: list[tuple[int, np.ndarray]]) -> float:
    """计算当前姿态下双脚网格最低点的世界 Z 坐标（负值表示穿地）。"""
    low = np.inf
    for gid, verts in foot_parts:
        world = verts @ mj_data.geom_xmat[gid].reshape(3, 3).T + mj_data.geom_xpos[gid]
        low = min(low, float(world[:, 2].min()))
    return low


def load_font(size: int) -> ImageFont.ImageFont:
    """加载系统无衬线字体，缺失时回退默认字体。"""
    for candidate in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_hud(
    frame: np.ndarray,
    line1: str,
    line2: str,
    alert_text: str,
    fnt_main,
    fnt_sub,
) -> np.ndarray:
    """在画面顶部叠加双行信息栏，告警帧底色变暗红以便快速定位异常区间。"""
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    bar_h = 52
    bg = (96, 18, 22) if alert_text else (14, 18, 24)
    draw.rectangle([0, 0, img.width, bar_h], fill=bg)
    draw.text((10, 5), line1, font=fnt_main, fill=(245, 248, 252))
    sub_color = (255, 212, 115) if alert_text else (155, 212, 255)
    full_line2 = f"{line2}  {alert_text}" if alert_text else line2
    draw.text((10, 28), full_line2, font=fnt_sub, fill=sub_color)
    return np.asarray(img)


def list_clips(npz_dir: Path, packed_dir: Path | None) -> list[tuple[int, str, Path]]:
    """按 packed/motion_names.json（若存在）或文件名字典序返回全部参考轨迹列表。"""
    if packed_dir is not None and (packed_dir / "motion_names.json").exists():
        names = json.loads((packed_dir / "motion_names.json").read_text(encoding="utf-8"))
        out = []
        for idx, name in enumerate(names):
            p = npz_dir / f"{name}.npz"
            if p.exists():
                out.append((idx, name, p))
        # 若 npz 目录存在未进 packed 的额外文件，一并附在末尾
        known = {name for _, name, _ in out}
        for p in sorted(npz_dir.glob("*.npz")):
            if p.stem not in known:
                out.append((len(out), p.stem, p))
        return out
    return [(idx, p.stem, p) for idx, p in enumerate(sorted(npz_dir.glob("*.npz")))]


def render_clip(
    *,
    dataset_tag: str,
    idx: int,
    total: int,
    name: str,
    npz_path: Path,
    video_path: Path,
    model: mujoco.MjModel,
    mj_data: mujoco.MjData,
    renderer: mujoco.Renderer,
    scene_opt: mujoco.MjvOption,
    cam: mujoco.MjvCamera,
    foot_parts: list[tuple[int, np.ndarray]],
    fnt_main,
    fnt_sub,
    out_fps: float,
    skip_existing: bool,
) -> dict:
    """渲染单条参考轨迹为完整 MP4，并统计全片段运动学与速度分布指标。"""
    with np.load(npz_path) as data:
        joint_pos = data["joint_pos"].astype(np.float64)
        joint_vel = data["joint_vel"].astype(np.float64)
        root_pos = data["root_pos_w"].astype(np.float64)
        root_quat = data["root_quat_w"].astype(np.float64)
        root_vel_w = data["root_lin_vel_w"].astype(np.float64)
        root_ang_w = data["root_ang_vel_w"].astype(np.float64)
        src_fps = float(np.asarray(data["fps"]).reshape(-1)[0]) if "fps" in data.files else 50.0

    n_frames = len(root_pos)
    dur_s = n_frames / src_fps
    stride = max(1, int(round(src_fps / out_fps)))
    real_fps = src_fps / stride

    # 预先计算全帧机体系三轴速度、躯干倾角与关节角速度峰值
    vx_b = np.empty(n_frames, dtype=np.float64)
    vy_b = np.empty(n_frames, dtype=np.float64)
    wz_b = np.empty(n_frames, dtype=np.float64)
    tilt_deg = np.empty(n_frames, dtype=np.float64)
    for t in range(n_frames):
        q = root_quat[t]
        rot = quat_mat(q)
        vb = rot.T @ root_vel_w[t]
        wb = rot.T @ root_ang_w[t]
        vx_b[t], vy_b[t], wz_b[t] = vb[0], vb[1], wb[2]
        gz = max(-1.0, min(1.0, 1.0 - 2.0 * float(q[1] * q[1] + q[2] * q[2])))
        tilt_deg[t] = float(np.degrees(np.arccos(gz)))

    lv_norm = np.linalg.norm(root_vel_w, axis=1)
    jv_max_frame = np.abs(joint_vel).max(axis=1)

    need_render = not (skip_existing and video_path.exists() and video_path.stat().st_size > 10000)
    sole_min_all = np.inf
    sole_max_all = -np.inf

    if need_render:
        video_path.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(
            str(video_path),
            fps=real_fps,
            codec="libx264",
            quality=7,
            macro_block_size=16,
        )
        try:
            short_name = name if len(name) <= 56 else name[:53] + "..."
            for t in range(0, n_frames, stride):
                mj_data.qpos[:3] = root_pos[t]
                mj_data.qpos[3:7] = root_quat[t]
                mj_data.qpos[7:] = joint_pos[t]
                mujoco.mj_forward(model, mj_data)

                sole_z = compute_sole_min_z(mj_data, foot_parts)
                sole_min_all = min(sole_min_all, sole_z)
                sole_max_all = max(sole_max_all, sole_z)

                # 相机水平跟随骨盆，高度锁定 0.60 m 以便直观观察高度变化与穿地
                cam.lookat[:] = [root_pos[t, 0], root_pos[t, 1], 0.60]
                renderer.update_scene(mj_data, camera=cam, scene_option=scene_opt)
                raw = renderer.render()

                alerts = []
                if root_pos[t, 2] < Z_MIN_TH:
                    alerts.append("LOW_Z")
                elif root_pos[t, 2] > Z_MAX_TH:
                    alerts.append("HIGH_Z")
                if sole_z < SOLE_PEN_TH:
                    alerts.append("PEN")
                if tilt_deg[t] > TILT_MAX_TH:
                    alerts.append("TILT")
                if lv_norm[t] > LV_MAX_TH:
                    alerts.append("FAST_LV")
                if jv_max_frame[t] > JV_MAX_TH:
                    alerts.append("FAST_JV")
                alert_text = f"[{'/'.join(alerts)}]" if alerts else ""

                line1 = (
                    f"[{dataset_tag} #{idx:03d}/{total}] {short_name}   "
                    f"t={t / src_fps:5.2f}s/{dur_s:5.2f}s"
                )
                line2 = (
                    f"z={root_pos[t, 2]:.2f}m sole={sole_z:+.3f}m tilt={tilt_deg[t]:4.1f}deg  "
                    f"vx={vx_b[t]:+.2f} vy={vy_b[t]:+.2f} wz={wz_b[t]:+.2f}  jv={jv_max_frame[t]:4.1f}"
                )
                writer.append_data(draw_hud(raw, line1, line2, alert_text, fnt_main, fnt_sub))
        finally:
            writer.close()
    else:
        # 即使跳过写视频，也抽样计算脚底高度统计，保证 index.csv 完整
        for t in range(0, n_frames, stride):
            mj_data.qpos[:3] = root_pos[t]
            mj_data.qpos[3:7] = root_quat[t]
            mj_data.qpos[7:] = joint_pos[t]
            mujoco.mj_forward(model, mj_data)
            sole_z = compute_sole_min_z(mj_data, foot_parts)
            sole_min_all = min(sole_min_all, sole_z)
            sole_max_all = max(sole_max_all, sole_z)

    return {
        "dataset": dataset_tag,
        "idx": idx,
        "name": name,
        "frames": n_frames,
        "dur_s": f"{dur_s:.2f}",
        "z_min": f"{float(root_pos[:, 2].min()):.3f}",
        "z_max": f"{float(root_pos[:, 2].max()):.3f}",
        "sole_min": f"{sole_min_all:+.3f}",
        "max_tilt_deg": f"{float(tilt_deg.max()):.1f}",
        "vx_min": f"{float(vx_b.min()):+.2f}",
        "vx_max": f"{float(vx_b.max()):+.2f}",
        "vy_min": f"{float(vy_b.min()):+.2f}",
        "vy_max": f"{float(vy_b.max()):+.2f}",
        "wz_min": f"{float(wz_b.min()):+.2f}",
        "wz_max": f"{float(wz_b.max()):+.2f}",
        "lv_max": f"{float(lv_norm.max()):.2f}",
        "jv_max": f"{float(jv_max_frame.max()):.1f}",
        "video": str(video_path.relative_to(video_path.parents[1] if dataset_tag == "stage2" else video_path.parent)).replace("\\", "/"),
        "rendered": need_render,
    }


def write_readme(out_dir: Path, rows: list[dict]) -> None:
    """生成按编号排列的人工审片索引 README.md。"""
    main_rows = [r for r in rows if r["dataset"] == "main"]
    s2_rows = [r for r in rows if r["dataset"] == "stage2"]
    lines = [
        "# F1 参考轨迹全量人工审片清单",
        "",
        f"- 主力训练数据集 `datasets/f1_umr/npz`：**{len(main_rows)} 条**（编号 `000`–`{len(main_rows) - 1:03d}`，位于本目录根目录）",
        f"- 二阶段高动态集 `datasets/f1_umr_stage2/npz`：**{len(s2_rows)} 条**（编号 `s2_00`–`s2_{len(s2_rows) - 1:02d}`，位于 `stage2/` 子目录）",
        "- 顶部状态栏含义：`z` 骨盆高度、`sole` 脚底最低点（负值表示穿地）、`tilt` 躯干倾角、`vx/vy/wz` 机体系三轴速度、`jv` 最大单关节角速度。",
        "- 详细数值表同步保存在同目录 `index.csv`。",
        "",
        "## 一、主力训练集（97 条，`datasets/f1_umr/npz`）",
        "",
        "| 编号 | 时长 | `z` 范围 (m) | `sole_min` | `max_tilt` | `vx` 范围 | `vy` 范围 | `wz` 范围 | 视频文件 |",
        "|---|---:|---|---:|---:|---|---|---|---|",
    ]
    for r in main_rows:
        lines.append(
            f"| `#{r['idx']:03d}` | {r['dur_s']}s | {r['z_min']}–{r['z_max']} | {r['sole_min']} | "
            f"{r['max_tilt_deg']}° | `{r['vx_min']}..{r['vx_max']}` | `{r['vy_min']}..{r['vy_max']}` | "
            f"`{r['wz_min']}..{r['wz_max']}` | `{r['video']}` |"
        )
    if s2_rows:
        lines += [
            "",
            f"## 二、二阶段高动态集（{len(s2_rows)} 条，`datasets/f1_umr_stage2/npz`）",
            "",
            "| 编号 | 时长 | `z` 范围 (m) | `sole_min` | `max_tilt` | `vx` 范围 | `vy` 范围 | `wz` 范围 | 视频文件 |",
            "|---|---:|---|---:|---:|---|---|---|---|",
        ]
        for r in s2_rows:
            lines.append(
                f"| `s2_{r['idx']:02d}` | {r['dur_s']}s | {r['z_min']}–{r['z_max']} | {r['sole_min']} | "
                f"{r['max_tilt_deg']}° | `{r['vx_min']}..{r['vx_max']}` | `{r['vy_min']}..{r['vy_max']}` | "
                f"`{r['wz_min']}..{r['wz_max']}` | `{r['video']}` |"
            )
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=REPO / "czy/datareview/all", help="视频输出目录")
    ap.add_argument("--fps", type=float, default=25.0, help="输出视频帧率（原数据 50 fps，25 fps 丝滑且体积适中）")
    ap.add_argument("--width", type=int, default=768, help="渲染宽度")
    ap.add_argument("--height", type=int, default=512, help="渲染高度")
    ap.add_argument("--distance", type=float, default=2.6, help="相机距离")
    ap.add_argument("--no-stage2", action="store_true", help="仅渲染主力 97 条，不渲染 stage2")
    ap.add_argument("--skip-existing", action="store_true", help="跳过已存在的视频以支持断点续跑")
    args = ap.parse_args()

    t_all = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)

    model = build_model(width=args.width, height=args.height)
    mj_data = mujoco.MjData(model)
    foot_parts = collect_foot_meshes(model)
    renderer = mujoco.Renderer(model, height=args.height, width=args.width)

    # 隐藏 group 0 碰撞凸包，保留 group 1 视觉模型与 group 2 棋盘格地面
    scene_opt = mujoco.MjvOption()
    scene_opt.geomgroup[:] = [0, 1, 1, 0, 0, 0]

    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    cam.distance = args.distance
    cam.elevation = -13.0
    cam.azimuth = 135.0

    fnt_main = load_font(15)
    fnt_sub = load_font(13)

    jobs: list[tuple[str, int, int, str, Path, Path]] = []
    main_clips = list_clips(MAIN_NPZ_DIR, MAIN_PACKED_DIR)
    for idx, name, path in main_clips:
        jobs.append(("main", idx, len(main_clips), name, path, args.out / f"{idx:03d}_{name}.mp4"))

    if not args.no_stage2 and STAGE2_NPZ_DIR.exists():
        s2_clips = list_clips(STAGE2_NPZ_DIR, None)
        s2_out = args.out / "stage2"
        for idx, name, path in s2_clips:
            jobs.append(("stage2", idx, len(s2_clips), name, path, s2_out / f"s2_{idx:02d}_{name}.mp4"))

    print(
        f"[all-review] 共计 {len(jobs)} 条参考轨迹待渲染 "
        f"(main={len(main_clips)}, stage2={len(jobs) - len(main_clips)}) -> {args.out}",
        flush=True,
    )

    rows: list[dict] = []
    try:
        for seq, (tag, idx, total, name, npz_path, vid_path) in enumerate(jobs, start=1):
            t0 = time.perf_counter()
            row = render_clip(
                dataset_tag=tag,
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
                out_fps=args.fps,
                skip_existing=args.skip_existing,
            )
            dt = time.perf_counter() - t0
            rows.append(row)
            status = "NEW " if row["rendered"] else "SKIP"
            if seq == 1 or seq % 10 == 0 or seq == len(jobs):
                elapsed = time.perf_counter() - t_all
                print(
                    f"[all-review] [{seq:3d}/{len(jobs)}] {status} {vid_path.name} "
                    f"({row['dur_s']}s, 本条 {dt:.1f}s, 累计 {elapsed:.1f}s)",
                    flush=True,
                )
    finally:
        renderer.close()

    # 写出汇总 CSV 与 Markdown 索引
    fieldnames = [
        "dataset", "idx", "name", "frames", "dur_s",
        "z_min", "z_max", "sole_min", "max_tilt_deg",
        "vx_min", "vx_max", "vy_min", "vy_max", "wz_min", "wz_max",
        "lv_max", "jv_max", "video",
    ]
    csv_path = args.out / "index.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fieldnames})

    write_readme(args.out, rows)
    print(
        f"[all-review] 全部完成！共 {len(rows)} 条，总耗时 {time.perf_counter() - t_all:.1f}s，"
        f"索引 -> {csv_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
