"""在 MuJoCo 中离屏回放 F1 异常参考轨迹，输出带实时状态 HUD 的审核视频。

默认读取 datasets/f1_umr/npz 下的参考动作，筛选出存在高度异常（穿地/塌陷/跳跃）、
超关节角速度或高根线速度的片段，在铺有棋盘格地面的 MuJoCo 场景中渲染 MP4，
并在异常帧顶部标红告警，便于人工逐条审核。

用法示例::

    python tools/render_f1_datareview.py --out czy/datareview
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# 强制使用 GLFW 离屏上下文渲染
os.environ.setdefault("MUJOCO_GL", "glfw")

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[1]
F1_XML = REPO / "mjlab_research/src/mjlab/asset_zoo/robots/weichai_f1_29/xmls/f1_29.xml"
PACKED_DIR = REPO / "datasets/f1_umr/packed"
NPZ_DIR = REPO / "datasets/f1_umr/npz"

# 异常判定阈值（对齐 F1 站姿 0.61 m、电机额定角速度 14.66 rad/s）
Z_MIN_TH = 0.48
Z_MAX_TH = 0.72
LV_MAX_TH = 2.0
JV_MAX_TH = 14.66


def build_model(width: int = 768, height: int = 512, xml: Path = F1_XML) -> mujoco.MjModel:
  """加载 F1 MJCF，添加棋盘格参考地面并配置离屏帧缓冲尺寸。"""
  spec = mujoco.MjSpec.from_file(str(xml))

  # 添加棋盘格纹理与材质，便于直观判断脚底接地、穿地与腾空高度
  tex = spec.add_texture()
  tex.name = "review_checker_tex"
  tex.type = mujoco.mjtTexture.mjTEXTURE_2D
  tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
  tex.width = 512
  tex.height = 512
  tex.rgb1 = [0.28, 0.31, 0.36]
  tex.rgb2 = [0.42, 0.46, 0.52]

  mat = spec.add_material()
  mat.name = "review_floor_mat"
  mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB.value] = "review_checker_tex"
  mat.texrepeat = [2.0, 2.0]
  mat.texuniform = True
  mat.reflectance = 0.08

  floor = spec.worldbody.add_geom()
  floor.name = "review_floor"
  floor.type = mujoco.mjtGeom.mjGEOM_PLANE
  floor.size = [0.0, 0.0, 0.05]
  floor.material = "review_floor_mat"

  # 补充均匀顶光，提升暗色连杆轮廓清晰度
  light = spec.worldbody.add_light()
  light.name = "review_key_light"
  light.pos = [0.0, 0.0, 4.0]
  light.dir = [0.0, 0.0, -1.0]
  light.diffuse = [0.7, 0.7, 0.7]
  light.specular = [0.2, 0.2, 0.2]

  spec.visual.global_.offwidth = int(width)
  spec.visual.global_.offheight = int(height)
  return spec.compile()


def make_camera(model: mujoco.MjModel, distance: float) -> mujoco.MjvCamera:
  """创建斜侧方跟随相机，高度固定以凸显机器人起伏/穿地。"""
  cam = mujoco.MjvCamera()
  mujoco.mjv_defaultFreeCamera(model, cam)
  cam.distance = distance
  cam.elevation = -12.0
  cam.azimuth = 135.0
  return cam


def load_font(size: int) -> ImageFont.ImageFont:
  """优先加载系统无衬线字体，缺失时回退默认字体。"""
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
  """在画面顶部叠加状态栏，异常帧背景变暗红并提示告警项。"""
  img = Image.fromarray(frame)
  draw = ImageDraw.Draw(img)
  bar_h = 52
  bg = (95, 18, 22) if alert_text else (14, 17, 22)
  draw.rectangle([0, 0, img.width, bar_h], fill=bg)
  draw.text((10, 6), line1, font=fnt_main, fill=(245, 247, 250))
  sub_color = (255, 210, 120) if alert_text else (150, 205, 255)
  full_line2 = f"{line2}   {alert_text}" if alert_text else line2
  draw.text((10, 28), full_line2, font=fnt_sub, fill=sub_color)
  return np.asarray(img)


def classify_clips(packed_dir: Path) -> list[dict]:
  """扫描打包数据集，按严重级别筛选所有存在问题的参考轨迹。"""
  names = json.loads((packed_dir / "motion_names.json").read_text(encoding="utf-8"))
  ends = np.load(packed_dir / "motion_ends.npy")
  starts = np.concatenate([[0], ends[:-1]])
  pos = np.load(packed_dir / "root_pos_w.npy")
  lv = np.load(packed_dir / "root_lin_vel_w.npy")
  jv = np.load(packed_dir / "joint_vel.npy")

  flagged: list[dict] = []
  for idx, name in enumerate(names):
    s, e = int(starts[idx]), int(ends[idx])
    z = pos[s:e, 2]
    lvn = np.linalg.norm(lv[s:e], axis=1)
    jvn = np.abs(jv[s:e]).max(axis=1)

    z_min, z_max = float(z.min()), float(z.max())
    lv_max, jv_max = float(lvn.max()), float(jvn.max())
    dur = (e - s) / 50.0

    reasons = []
    if z_min < Z_MIN_TH:
      reasons.append(f"z_min={z_min:.3f}")
    if z_max > Z_MAX_TH:
      reasons.append(f"z_max={z_max:.3f}")
    if lv_max > LV_MAX_TH:
      reasons.append(f"lv={lv_max:.2f}")
    if jv_max > JV_MAX_TH:
      reasons.append(f"jv={jv_max:.1f}")
    if not reasons:
      continue

    # 分组优先级：A 高度异常（最严重） > B 超关节角速度 > C 高速/跑/恢复
    if z_min < Z_MIN_TH or z_max > Z_MAX_TH:
      group = "A_z_bad"
      peak_frame = int(np.argmin(z)) if (Z_MIN_TH - z_min) >= (z_max - Z_MAX_TH) else int(np.argmax(z))
    elif jv_max > JV_MAX_TH and lv_max <= LV_MAX_TH:
      group = "B_jv_over"
      peak_frame = int(np.argmax(jvn))
    else:
      group = "C_fast_run"
      peak_frame = int(np.argmax(lvn))

    flagged.append({
      "idx": idx,
      "group": group,
      "name": name,
      "dur": dur,
      "z_min": z_min,
      "z_max": z_max,
      "lv_max": lv_max,
      "jv_max": jv_max,
      "reasons": ", ".join(reasons),
      "peak_frame": peak_frame,
    })

  # 按组别、编号排序，高危排最前
  flagged.sort(key=lambda item: (item["group"], item["z_min"] if item["group"] == "A_z_bad" else -item["lv_max"], item["idx"]))
  return flagged


def select_window(total_frames: int, src_fps: float, item: dict, max_seconds_non_a: float) -> tuple[int, int]:
  """高度异常片段完整回放；其余超长片段围绕最严重异常峰帧截取窗口。"""
  if item["group"] == "A_z_bad":
    return 0, total_frames
  max_frames = int(round(max_seconds_non_a * src_fps))
  if total_frames <= max_frames:
    return 0, total_frames
  half = max_frames // 2
  center = item["peak_frame"]
  start = max(0, min(center - half, total_frames - max_frames))
  return start, start + max_frames


def render_one(
  item: dict,
  npz_dir: Path,
  out_dir: Path,
  model: mujoco.MjModel,
  renderer: mujoco.Renderer,
  *,
  fps: float,
  max_seconds_non_a: float,
  camera_distance: float,
) -> dict:
  """渲染单条异常参考轨迹为 MP4 视频。"""
  clip_path = npz_dir / f"{item['name']}.npz"
  with np.load(clip_path) as data:
    joint_pos = data["joint_pos"].astype(np.float64)
    joint_vel = data["joint_vel"].astype(np.float64)
    root_pos = data["root_pos_w"].astype(np.float64)
    root_quat = data["root_quat_w"].astype(np.float64)
    root_vel = data["root_lin_vel_w"].astype(np.float64)
    src_fps = float(np.asarray(data["fps"]).reshape(-1)[0]) if "fps" in data.files else 50.0

  n_frames = len(root_pos)
  start, end = select_window(n_frames, src_fps, item, max_seconds_non_a)
  stride = max(1, int(round(src_fps / fps)))

  lvn = np.linalg.norm(root_vel, axis=1)
  jvn = np.abs(joint_vel).max(axis=1)

  mj_data = mujoco.MjData(model)
  cam = make_camera(model, camera_distance)
  fnt_main = load_font(15)
  fnt_sub = load_font(13)

  frames = []
  for t in range(start, end, stride):
    mj_data.qpos[:3] = root_pos[t]
    mj_data.qpos[3:7] = root_quat[t]
    mj_data.qpos[7:] = joint_pos[t]
    mujoco.mj_forward(model, mj_data)

    # 相机跟踪水平位置，高度固定在 F1 站姿 0.60 m，方便肉眼识别穿地/腾空
    cam.lookat[:] = [root_pos[t, 0], root_pos[t, 1], 0.60]
    renderer.update_scene(mj_data, camera=cam)
    raw = renderer.render()

    alerts = []
    if root_pos[t, 2] < Z_MIN_TH:
      alerts.append("LOW_Z")
    elif root_pos[t, 2] > Z_MAX_TH:
      alerts.append("HIGH_Z")
    if lvn[t] > LV_MAX_TH:
      alerts.append("FAST_LV")
    if jvn[t] > JV_MAX_TH:
      alerts.append("FAST_JV")
    alert_text = f"[ALERT: {'/'.join(alerts)}]" if alerts else ""

    line1 = f"[{item['group']}] #{item['idx']:03d}  {item['name']}"
    line2 = (
      f"t={t / src_fps:5.2f}s/{n_frames / src_fps:5.1f}s  "
      f"z={root_pos[t, 2]:+.3f}m  |v|={lvn[t]:4.2f}m/s  max|dq|={jvn[t]:4.1f}rad/s"
    )
    frames.append(draw_hud(raw, line1, line2, alert_text, fnt_main, fnt_sub))

  out_dir.mkdir(parents=True, exist_ok=True)
  video_name = f"{item['group']}__#{item['idx']:03d}__{item['name']}.mp4"
  out_path = out_dir / video_name
  imageio.mimsave(
    out_path,
    frames,
    fps=fps,
    codec="libx264",
    quality=7,
    macro_block_size=1,
  )

  return {
    **item,
    "video": video_name,
    "win_start": round(start / src_fps, 2),
    "win_end": round(end / src_fps, 2),
    "rendered_frames": len(frames),
    "size_mb": round(out_path.stat().st_size / 1e6, 2),
  }


def write_review_readme(out_dir: Path, records: list[dict]) -> None:
  """生成人工审核索引表 README.md，便于逐条对照视频做留/删决策。"""
  lines = [
    "# F1 异常参考轨迹 MuJoCo 审核清单",
    "",
    f"共筛选并渲染 **{len(records)}** 条轨迹（来源：`datasets/f1_umr`，总计 147 条）。",
    "",
    "筛选阈值：`root_z < 0.48 m` 或 `root_z > 0.72 m`（站姿 0.61 m）、`root_lin_vel > 2.0 m/s`、`max|joint_vel| > 14.66 rad/s`。",
    "画面顶部在异常帧会变为**暗红色**并显示 `[ALERT: LOW_Z / HIGH_Z / FAST_LV / FAST_JV]`。",
    "",
    "分组说明：",
    "- **`A_z_bad`**（完整全片回放）：骨盆高度异常（穿地、塌陷或大幅腾空），对 `anchor_pos (z ±0.25m)` 终止影响最直接；",
    "- **`B_jv_over`**：整体速度正常但单关节角速度超过电机额定 `14.66 rad/s`（长片段围绕峰值前后截取 20 s）；",
    "- **`C_fast_run`**：跑/冲刺/急停/推恢复等根线速度超过 `2.0 m/s` 的高动态片段。",
    "",
    "| 分组 | # | 片段名 | 原时长 | 回放窗口 | `root_z` 范围 (m) | `max|v|` (m/s) | `max|dq|` (rad/s) | 视频文件 |",
    "|---|---:|---|---:|---|---|---:|---:|---|",
  ]
  for r in records:
    lines.append(
      f"| `{r['group']}` | {r['idx']} | `{r['name']}` | {r['dur']:.1f}s | "
      f"{r['win_start']:.1f}–{r['win_end']:.1f}s | `[{r['z_min']:.3f}, {r['z_max']:.3f}]` | "
      f"{r['lv_max']:.2f} | {r['jv_max']:.1f} | `{r['video']}` |"
    )
  (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--out", default=str(REPO / "czy/datareview"), help="视频输出目录")
  ap.add_argument("--fps", type=float, default=25.0, help="输出视频帧率")
  ap.add_argument("--max-seconds", type=float, default=20.0, help="非高度异常长片段的最大截取时长(s)")
  ap.add_argument("--width", type=int, default=768, help="视频宽度")
  ap.add_argument("--height", type=int, default=512, help="视频高度")
  ap.add_argument("--camera-distance", type=float, default=2.4, help="相机距离(m)")
  args = ap.parse_args()

  out_dir = Path(args.out).expanduser().resolve()
  flagged = classify_clips(PACKED_DIR)
  print(f"[info] 筛出 {len(flagged)} 条异常轨迹 -> 输出到 {out_dir}", flush=True)

  model = build_model(args.width, args.height)
  renderer = mujoco.Renderer(model, height=args.height, width=args.width)

  records = []
  for i, item in enumerate(flagged, 1):
    rec = render_one(
      item,
      NPZ_DIR,
      out_dir,
      model,
      renderer,
      fps=args.fps,
      max_seconds_non_a=args.max_seconds,
      camera_distance=args.camera_distance,
    )
    records.append(rec)
    print(
      f"[{i:2d}/{len(flagged)}] {rec['video']:<78} "
      f"{rec['win_start']:5.1f}-{rec['win_end']:5.1f}s  {rec['rendered_frames']:4d}f  {rec['size_mb']:5.2f} MB",
      flush=True,
    )

  write_review_readme(out_dir, records)
  total_mb = sum(r["size_mb"] for r in records)
  print(f"\n[done] 共生成 {len(records)} 个视频 ({total_mb:.1f} MB) + README.md -> {out_dir}")
  return 0


if __name__ == "__main__":
  sys.exit(main())
