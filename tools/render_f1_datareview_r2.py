"""在 MuJoCo 中离屏回放第二轮待审核 F1 参考轨迹（bad-1-14 与 bad-2-12）。

针对第二轮筛出的 14 条高疑轨迹（大倾角/歪斜、漏网跑步与极速侧移、武术滑脚、首尾跳变）
以及 12 条次级可选审核轨迹（快走腾空、中度前倾、触地打滑），生成带棋盘格地面与
实时 HUD（高度、倾角、线速度、脚离地高度、触地滑脚速度、单帧跳变）的审核 MP4，
并在两个输出目录中各自生成按视频文件名字典序排列的 README.md。
"""

from __future__ import annotations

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

OUT_BAD1 = REPO / "czy/datareview/bad-1-14"
OUT_BAD2 = REPO / "czy/datareview/bad-2-12"

# (clip_id, 分组前缀, 人工指定或自动窗口(start_s, end_s) None表示全片, 问题摘要, 建议)
BAD1_SPECS = [
  (121, "1_tilt_all", None, "整条 100% 帧（108/108）大倾角 48°–58°，歪斜俯身怪姿", "建议必删"),
  (101, "2_tilt_local", (30.0, 47.0), "长走中夹杂 2 次大弯腰至 65.0°（33.7–34.9s, 42.4–43.3s）；另 t=1.8s 有 dq=0.27", "看视频决定剪/留/删"),
  (102, "2_tilt_local", (27.0, 44.0), "长走中夹杂 2 次大弯腰至 66.1°（30.5–31.6s, 39.1–40.1s）；另 t=2.3s 有 dq=0.27", "看视频决定剪/留/删"),
  (108, "2_tilt_local", (8.0, 20.0), "前段夹杂 1 次大弯腰至 50.0°（11.9–15.3s，138 帧），其余 54 s 较稳", "看视频决定剪/留/删"),
  (112, "2_tilt_local", (36.0, 56.0), "后段夹杂 2 次大弯腰至 63.7°（39.7–41.2s, 50.7–52.3s，154 帧）", "看视频决定剪/留/删"),
  (113, "2_tilt_local", (17.0, 30.0), "中段夹杂 2 次大弯腰至 56.9°（20.7–21.2s, 25.7–26.5s）；另 lv=1.52, t=5.4s dq=0.30", "看视频决定剪/留/删"),
  (114, "2_tilt_local", None, "前后各夹杂 1 次约 3 s 大弯腰至 51.9°（11.6–14.7s, 58.3–61.2s，240 帧）", "看视频决定剪/留/删"),
  (134, "3_fast_run", None, "漏网中速跑：lv=1.94 m/s 擦着 2.0 线下，且 20% 帧双脚腾空（air_max=0.09 m）", "建议移至二阶段"),
  (11, "3_fast_run", None, "极速左侧移（同已弃 Female1_C24）：tilt=32.6°, lv=1.86, jv=14.0, 腾空 0.10 m, dq=0.28", "建议移至二阶段"),
  (12, "3_fast_run", None, "极速右侧移（同已弃 Female1_C25）：tilt=33.3°, lv=1.79, jv=12.8, 腾空 0.10 m, dq=0.27", "建议移至二阶段"),
  (20, "3_fast_run", None, "武术疾进：lv=1.84 m/s，触地明显滑脚（skate95=0.99 m/s）", "建议移至二阶段"),
  (22, "3_fast_run", None, "武术疾退：lv=1.93 m/s，触地严重滑脚（skate95=1.42 m/s），dq=0.22", "建议移至二阶段"),
  (39, "4_jump", None, "开头 t=0.1s 出现 root_ang_vel=7.3 rad/s 旋转尖峰，主体为正常走停", "看开头是否毛刺，可裁去首 0.3s 或留"),
  (60, "4_jump", None, "结尾 t=6.4s 单帧关节瞬跳 dq=0.40 rad/帧（等效 20 rad/s）+ av=5.7 rad/s", "看结尾是否毛刺，可裁去末 0.3s 或删"),
]

BAD2_SPECS = [
  (107, "1_hdm_fast", None, "HDM 快走/慢跑风格：lv=1.86 m/s, av=4.6, 3% 帧双脚离地（air_max=0.08 m）, dq=0.24", "看步态决定留或二阶段"),
  (110, "1_hdm_fast", None, "HDM 快走/慢跑风格：lv=1.78 m/s, 3% 帧双脚离地（air_max=0.09 m）", "看步态决定留或二阶段"),
  (111, "1_hdm_fast", None, "HDM 快走/慢跑风格：lv=1.66 m/s, tilt=23.0°, 3% 帧双脚离地（air_max=0.08 m）", "看步态决定留或二阶段"),
  (103, "2_tilt_mid", (6.0, 20.0), "前段 12.1–13.8s 短暂前倾至 38.9°（71 帧 > 30°），其余 ~60 s 平稳行走", "看弯腰幅度决定留/剪"),
  (104, "2_tilt_mid", (5.0, 18.0), "前段 9.2–9.8s 短暂前倾至 33.4°（27 帧 > 30°），其余 ~62 s 平稳行走", "看弯腰幅度决定留/剪"),
  (105, "2_tilt_mid", (6.0, 18.0), "前段 11.1–11.6s 短暂前倾至 34.7°（24 帧 > 30°），其余 ~62 s 平稳行走", "看弯腰幅度决定留/剪"),
  (4, "3_skate", None, "快速侧移滑步：lv=1.56 m/s, z_min=0.50 m, 触地滑脚 skate95=0.94 m/s, dq=0.22", "看滑脚观感决定留/删"),
  (16, "3_skate", None, "快速左侧移：lv=1.53 m/s, 触地严重滑脚 skate95=1.61 m/s, dq=0.24（2.0 s 短片段）", "滑脚较重，建议审慎保留或删"),
  (19, "3_skate", None, "武术前进步：lv=1.03 m/s 较慢，但触地滑脚偏高 skate95=1.41 m/s", "看步态与滑脚决定留/删"),
  (21, "3_skate", None, "武术后退步：速度与姿态平稳，触地滑脚 skate95=0.61 m/s", "相对轻微，大概率可留"),
  (66, "3_skate", None, "左转 90°：转向支撑脚滑脚 skate95=1.03 m/s，其余指标正常", "看转向脚底滑动决定留/删"),
  (135, "3_skate", None, "LAFAN 慢速左弧线走：速度仅 0.56 m/s，但触地滑脚 skate95=1.05 m/s", "看脚底拖行情况决定留/删"),
]


def build_model(width: int = 768, height: int = 512, xml: Path = F1_XML) -> mujoco.MjModel:
  """加载 F1 MJCF，添加棋盘格地面与顶光，便于观察倾斜、离地与滑脚。"""
  spec = mujoco.MjSpec.from_file(str(xml))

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

  light = spec.worldbody.add_light()
  light.name = "review_key_light"
  light.pos = [0.0, 0.0, 4.0]
  light.dir = [0.0, 0.0, -1.0]
  light.diffuse = [0.7, 0.7, 0.7]
  light.specular = [0.2, 0.2, 0.2]

  spec.visual.global_.offwidth = int(width)
  spec.visual.global_.offheight = int(height)
  return spec.compile()


def make_camera(model: mujoco.MjModel, distance: float = 2.4) -> mujoco.MjvCamera:
  """固定高度斜侧方跟随相机。"""
  cam = mujoco.MjvCamera()
  mujoco.mjv_defaultFreeCamera(model, cam)
  cam.distance = distance
  cam.elevation = -12.0
  cam.azimuth = 135.0
  return cam


def load_font(size: int) -> ImageFont.ImageFont:
  for candidate in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
    try:
      return ImageFont.truetype(candidate, size)
    except OSError:
      continue
  return ImageFont.load_default()


def quat_tilt_deg(q: np.ndarray) -> np.ndarray:
  """由 wxyz 四元数计算躯干 Z 轴相对世界竖直方向的倾角（度）。"""
  x, y = q[:, 1], q[:, 2]
  gz = np.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0)
  return np.degrees(np.arccos(gz))


def draw_hud(frame: np.ndarray, line1: str, line2: str, alert: str, f1, f2) -> np.ndarray:
  img = Image.fromarray(frame)
  draw = ImageDraw.Draw(img)
  bg = (95, 18, 22) if alert else (14, 17, 22)
  draw.rectangle([0, 0, img.width, 52], fill=bg)
  draw.text((10, 6), line1, font=f1, fill=(245, 247, 250))
  sub_color = (255, 210, 120) if alert else (150, 205, 255)
  text2 = f"{line2}  {alert}" if alert else line2
  draw.text((10, 28), text2, font=f2, fill=sub_color)
  return np.asarray(img)


def render_batch(
  specs: list[tuple],
  names: list[str],
  out_dir: Path,
  title: str,
  model: mujoco.MjModel,
  renderer: mujoco.Renderer,
  fps: float = 25.0,
) -> None:
  """按指定清单批量渲染视频，并生成按视频文件名字典序排列的 README.md。"""
  out_dir.mkdir(parents=True, exist_ok=True)
  lf_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
  rf_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_foot")
  mj_data = mujoco.MjData(model)
  cam = make_camera(model, 2.4)
  f1 = load_font(15)
  f2 = load_font(13)

  # 按目标视频文件名字典序排序，确保渲染与 README 顺序完全一致
  ordered = []
  for clip_id, grp, win, desc, advice in specs:
    name = names[clip_id]
    video = f"{grp}__#{clip_id:03d}__{name}.mp4"
    ordered.append((video.lower(), clip_id, grp, name, video, win, desc, advice))
  ordered.sort(key=lambda x: x[0])

  records = []
  for idx_pos, (_, clip_id, grp, name, video, win, desc, advice) in enumerate(ordered, 1):
    clip_path = NPZ_DIR / f"{name}.npz"
    with np.load(clip_path) as data:
      jp = data["joint_pos"].astype(np.float64)
      jv = data["joint_vel"].astype(np.float64)
      pos = data["root_pos_w"].astype(np.float64)
      quat = data["root_quat_w"].astype(np.float64)
      lv = data["root_lin_vel_w"].astype(np.float64)
      av = data["root_ang_vel_w"].astype(np.float64)
      src_fps = float(np.asarray(data["fps"]).reshape(-1)[0]) if "fps" in data.files else 50.0

    n_frames = len(pos)
    dur = n_frames / src_fps
    if win is None:
      start, end = 0, n_frames
    else:
      start = max(0, int(round(win[0] * src_fps)))
      end = min(n_frames, int(round(win[1] * src_fps)))

    stride = max(1, int(round(src_fps / fps)))
    tilts = quat_tilt_deg(quat)
    lvn = np.linalg.norm(lv, axis=1)
    avn = np.linalg.norm(av, axis=1)
    dq_step = np.zeros(n_frames)
    if n_frames > 1:
      dq_step[1:] = np.abs(np.diff(jp, axis=0)).max(axis=1)

    # 先通过 FK 预计算回放窗口内的脚底位置，以便实时算出离地高度与滑脚速度
    sample_ts = list(range(start, end, stride))
    lf_pos = np.zeros((len(sample_ts), 3))
    rf_pos = np.zeros((len(sample_ts), 3))
    for k, t in enumerate(sample_ts):
      mj_data.qpos[:3] = pos[t]
      mj_data.qpos[3:7] = quat[t]
      mj_data.qpos[7:] = jp[t]
      mujoco.mj_kinematics(model, mj_data)
      lf_pos[k] = mj_data.site_xpos[lf_site]
      rf_pos[k] = mj_data.site_xpos[rf_site]

    dt_vis = stride / src_fps
    lf_vxy = np.zeros(len(sample_ts))
    rf_vxy = np.zeros(len(sample_ts))
    if len(sample_ts) > 1:
      lf_vxy[1:] = np.linalg.norm(np.diff(lf_pos[:, :2], axis=0), axis=1) / dt_vis
      rf_vxy[1:] = np.linalg.norm(np.diff(rf_pos[:, :2], axis=0), axis=1) / dt_vis

    frames = []
    for k, t in enumerate(sample_ts):
      mj_data.qpos[:3] = pos[t]
      mj_data.qpos[3:7] = quat[t]
      mj_data.qpos[7:] = jp[t]
      mujoco.mj_forward(model, mj_data)
      cam.lookat[:] = [pos[t, 0], pos[t, 1], 0.60]
      renderer.update_scene(mj_data, camera=cam)
      raw = renderer.render()

      air_h = min(lf_pos[k, 2], rf_pos[k, 2])
      # 当前帧触地脚的水平滑动速度
      contact_skates = []
      if lf_pos[k, 2] < 0.025:
        contact_skates.append(lf_vxy[k])
      if rf_pos[k, 2] < 0.025:
        contact_skates.append(rf_vxy[k])
      skate_v = max(contact_skates) if contact_skates else 0.0

      # 帧级异常告警（在窗口步长内也检查邻帧跳变）
      t_prev = max(0, t - stride + 1)
      dq_loc = dq_step[t_prev : t + 1].max()
      av_loc = avn[t_prev : t + 1].max()

      alerts = []
      if tilts[t] > 30.0:
        alerts.append("TILT")
      if air_h > 0.06:
        alerts.append("AIR")
      if skate_v > 0.85:
        alerts.append("SKATE")
      if dq_loc > 0.25 or av_loc > 4.5:
        alerts.append("JUMP")
      if lvn[t] > 1.75:
        alerts.append("FAST")
      alert_str = f"[ALERT: {'/'.join(alerts)}]" if alerts else ""

      line1 = f"[{grp}] #{clip_id:03d}  {name}"
      line2 = (
        f"t={t / src_fps:5.2f}s/{dur:4.1f}s  "
        f"tilt={tilts[t]:4.1f}deg  |v|={lvn[t]:4.2f}  air={air_h:.2f}m  skate={skate_v:4.2f}"
      )
      frames.append(draw_hud(raw, line1, line2, alert_str, f1, f2))

    out_path = out_dir / video
    imageio.mimsave(
      out_path, frames, fps=fps, codec="libx264", quality=7, macro_block_size=1
    )
    size_mb = round(out_path.stat().st_size / 1e6, 2)
    print(
      f"  [{idx_pos:2d}/{len(ordered)}] {video:<76} "
      f"{start / src_fps:4.1f}-{end / src_fps:4.1f}s  {len(frames):4d}f  {size_mb:5.2f} MB",
      flush=True,
    )

    records.append({
      "pos": idx_pos,
      "id": clip_id,
      "grp": grp,
      "name": name,
      "video": video,
      "dur": dur,
      "win": f"{start / src_fps:.1f}–{end / src_fps:.1f}s",
      "tilt_max": float(tilts.max()),
      "lv_max": float(lvn.max()),
      "av_max": float(avn.max()),
      "dq_max": float(dq_step.max()),
      "desc": desc,
      "advice": advice,
      "size_mb": size_mb,
    })

  # 写入按视频文件名字典序排列的 README.md
  md = [
    f"# {title}",
    "",
    f"共 **{len(records)}** 条轨迹，均按文件夹内视频文件名字典序排列。",
    "",
    "顶部状态栏在异常帧自动变**暗红色**并显示 `[ALERT: TILT / AIR / SKATE / JUMP / FAST]`：",
    "- `TILT`：根倾角 > 30°；`AIR`：双脚同时离地 > 6 cm；`SKATE`：触地脚滑移 > 0.85 m/s；`JUMP`：单帧关节跳变 > 0.25 rad 或根角速度 > 4.5 rad/s；`FAST`：根线速度 > 1.75 m/s。",
    "",
    "## 一、总览表（按视频名称排序）",
    "",
    "| 序号 | # | 片段名 | 原时长 | 回放窗口 | `max倾角` | `max\|v\|` | `max_av` | 建议 | 视频文件 |",
    "|---:|---:|---|---:|---|---:|---:|---:|---|---|",
  ]
  for r in records:
    md.append(
      f"| {r['pos']:02d} | {r['id']} | `{r['name']}` | {r['dur']:.1f}s | {r['win']} | "
      f"{r['tilt_max']:.1f}° | {r['lv_max']:.2f} | {r['av_max']:.1f} | {r['advice']} | `{r['video']}` |"
    )

  md += ["", "## 二、逐条详细问题清单（按视频名称排序）", ""]
  for r in records:
    md += [
      f"#### {r['pos']:02d}. `#{r['id']:03d}` `{r['name']}`",
      f"- **视频**：`{r['video']}`（原 {r['dur']:.1f} s，回放窗口 `{r['win']}`）",
      f"- **存在问题**：{r['desc']}",
      f"- **建议**：{r['advice']}",
      "- **人工审核**：`[ ] 保留  [ ] 剔除  [ ] 裁剪`",
      "",
    ]

  (out_dir / "README.md").write_text("\n".join(md), encoding="utf-8")
  tot_mb = sum(r["size_mb"] for r in records)
  print(f"[done] {out_dir.name}: {len(records)} videos ({tot_mb:.1f} MB) + README.md\n", flush=True)


def main() -> int:
  names = json.loads((PACKED_DIR / "motion_names.json").read_text(encoding="utf-8"))
  model = build_model(768, 512)
  renderer = mujoco.Renderer(model, height=512, width=768)

  print("=== Rendering bad-1-14 (14 clips) ===", flush=True)
  render_batch(
    BAD1_SPECS,
    names,
    OUT_BAD1,
    "F1 第二轮审核 · bad-1-14（强烈建议进一步审核，14 条）",
    model,
    renderer,
  )

  print("=== Rendering bad-2-12 (12 clips) ===", flush=True)
  render_batch(
    BAD2_SPECS,
    names,
    OUT_BAD2,
    "F1 第二轮审核 · bad-2-12（次级可选审核，12 条）",
    model,
    renderer,
  )
  return 0


if __name__ == "__main__":
  sys.exit(main())
