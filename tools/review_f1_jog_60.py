"""Review selected 6.0-A reference windows, never a closed-loop replay."""
import csv
from pathlib import Path
import imageio_ffmpeg as ff
import numpy as np
import mujoco as mj
from PIL import Image, ImageDraw, ImageFont
from mine_f1_jog_60 import OUT, XML
from replay_f1_velocity_local import build_f1_model

examples = [
    ("11ba07",63.2,"CMU 38_04","匀速走路对照"),
    ("70ffd9",.4,"CMU 106_03","从静止加速到跑步"),
    ("9935d8",.8,"ACCAD C2","从跑步减速到静止"),
    ("9fa863",6.,"ACCAD B11","几何离地明显，检查支撑脚滑移"),
    ("b06f03",15.,"CMU 15_03","步频稳定，检查是否为走路"),
]

def main():
    rows = list(csv.DictReader((OUT/'windows.csv').open(encoding="utf-8-sig")))
    cache = np.load(OUT/'review_cache.npz')
    model, *_ = build_f1_model(XML)
    model.vis.global_.offwidth, model.vis.global_.offheight = 800, 640
    data = mj.MjData(model)
    opt = mj.MjvOption()
    opt.geomgroup[:] = [0,1,1,0,0,0]
    cam = mj.MjvCamera()
    cam.distance, cam.elevation = 2.9,-7
    font = Path('C:/Windows/Fonts/msyh.ttc')
    fonts = {n:ImageFont.truetype(str(font) if font.exists() else 'DejaVuSans.ttf',n) for n in (17,19,22,28,34)}
    out = ff.write_frames(str(OUT/'review.mp4'), (1152,640),fps=50,codec='libx264',
                          pix_fmt_out='yuv420p',output_params=['-movflags','+faststart'],macro_block_size=1)
    out.send(None)
    with mj.Renderer(model,height=640,width=800) as renderer:
        for idx,(key,t,label,title) in enumerate(examples,1):
            row=next(r for r in rows if r['clip'].startswith(key) and float(r['start_s'])==t)
            q=cache[row['clip']][round(t*50):round(t*50)+126]
            delta=q[-1,:2]-q[0,:2]
            cam.azimuth=90+np.rad2deg(np.arctan2(delta[1],delta[0]))
            v=np.linalg.norm(np.diff(q[::25,:2],axis=0),axis=1)*2
            canvas=Image.new("RGB",(1152,640),"#101d2d")
            draw=ImageDraw.Draw(canvas)
            def txt(x,y,msg,n=19,color='#f4f7ff'):
                draw.text((x,y),msg,font=fonts[n],fill=color)
            txt(828,29,f"F1   /   6.0-A      {idx:02d}   /   05",19,'#70dace')
            txt(828,82,label,34)
            txt(828,140,title,17,'#ffcd8c')
            txt(828,208,'窗口平均前向速度',17,'#abc2d7')
            txt(828,240,f"{float(row['vx']):.3f} m/s",28)
            txt(828,312,'每 0.5 秒水平位移折算速度',17,'#abc2d7')
            for j,y in enumerate(v):
                x=828+j*60
                top=480-round(52*y)
                draw.rectangle((x,top,x+44,480),fill='#56bfb7')
                txt(x,top-29,f'{y:.2f}',17)
            draw.line((824,438,1120,438),fill='#ffcd8c',width=2)
            txt(828,493,'橙线为 0.80 m/s',17,'#ffcd8c')
            txt(828,558,'参考动作回放  /  原速',19)
            txt(828,593,'不代表闭环表现或真实接触',17,'#abc2d7')
            for j,p in enumerate(q[:-1]):
                data.qpos[:]=p
                mj.mj_forward(model,data)
                cam.lookat[:]=[p[0],p[1],.56]
                renderer.update_scene(data,camera=cam,scene_option=opt)
                canvas.paste(Image.fromarray(renderer.render()),(0,0))
                draw.rectangle((0,632,round(800*(j+1)/125),639),fill='#70dace')
                out.send(np.asarray(canvas).tobytes())
    out.close()

if __name__=='__main__':
    main()
