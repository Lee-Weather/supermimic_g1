"""Render representative forward-running references at real time."""

from pathlib import Path
import json
import argparse
import imageio_ffmpeg as ff
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from render_f1_datareview import build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "datasets/jog_forward_v0.3",
    )
    root = parser.parse_args().root
    clips = json.loads((root / "manifest.json").read_text())["clips"]
    m = build_model(640, 480)
    d = mj.MjData(m)
    cam = mj.MjvCamera()
    cam.distance = 2.25
    cam.elevation = -6
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 18)
    writer = ff.write_frames(
        str(root / "jog_forward_review.mp4"),
        (640, 480),
        fps=25,
        codec="libx264",
        quality=7,
    )
    writer.send(None)
    with mj.Renderer(m, height=480, width=640) as rend:
        for n, profile in enumerate(
            ["mix", "v60", "v70", "v80", "v90", "up", "down", "fine"]
        ):
            key = next(r["key"] for r in clips if r["profile"] == profile)
            idx = int(key.split("_")[1])
            group = next(r["group"] for r in clips if r["key"] == key)
            with np.load(root / "npz" / (key + ".npz")) as a:
                q = np.c_[a["root_pos_w"], a["root_quat_w"], a["joint_pos"]]
                vel = a["root_lin_vel_w"]
            cam.azimuth = 100 if n % 2 == 0 else 135
            for i in (
                range(0, len(q), 2)
                if n == 0
                else (range(210, 360, 2) if n < 5 else range(200, len(q) - 200, 2))
            ):
                d.qpos[:] = q[i]
                mj.mj_forward(m, d)
                cam.lookat[:] = [q[i, 0], 0, 0.56]
                rend.update_scene(d, camera=cam)
                im = Image.fromarray(rend.render())
                dr = ImageDraw.Draw(im)
                dr.rectangle((0, 0, 640, 34), fill="#152235")
                dr.text(
                    (12, 6),
                    f"F1    /    {group}{idx:02d}    /    {profile.upper()}   REF   {vel[i, 0]:.2f} m/s     {i / 50:.2f} s",
                    fill="white",
                    font=font,
                )
                writer.send(im.tobytes())
    writer.close()
    print(ff.count_frames_and_secs(str(root / "jog_forward_review.mp4")))


if __name__ == "__main__":
    main()
