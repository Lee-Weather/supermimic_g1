"""Synchronized 1x views from 25 Hz simulated generalized coordinates."""
import sys
from pathlib import Path
import cv2
import mujoco as mj
import imageio.v2 as io
import numpy as np
from replay_f1_rt_deploy_sim import build_f1_torque_model, DEFAULT_XML

root = Path(sys.argv[1])
runs = [np.load(root/f'pose_{k}_101.npz') for k in (30,60)]
m,_ = build_f1_torque_model(DEFAULT_XML)
d = mj.MjData(m)
m.vis.global_.offwidth=640
m.vis.global_.offheight=576
opt=mj.MjvOption()
opt.geomgroup[:]=0
opt.geomgroup[1:3]=1
cam=mj.MjvCamera()
cam.type=mj.mjtCamera.mjCAMERA_FREE
cam.elevation=-9
cam.distance=2.02
cam.azimuth=122
cv2.setNumThreads(1)
def label(x,y,s,size=.55,color=(238,242,250)):
    cv2.putText(frame,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
with mj.Renderer(m,width=636,height=576) as renderer,io.get_writer(root/'Jog60_30k_vs_60k.mp4',fps=25,codec='libx264',quality=8,macro_block_size=1) as writer:
    for i in range(len(runs[0]['q'])):
        frame=np.full((720,1280,3),(16,23,32),dtype=np.uint8)
        sec=i/25
        label(24,34,'F1    /    6.0-I      +      IN-PLACE JOG',.65)
        label(620,34,'STAND' if sec<5 else 'RUN MODE' if sec<39 else 'STOP',.65,(83,232,192))
        label(965,34,f'SEED 101     1x      {sec:05.2f} s')
        for j,run in enumerate(runs):
            off=644*j
            d.qpos[:]=run['q'][i]
            mj.mj_forward(m,d)
            cam.lookat[:]=[*d.qpos[:2],.565]
            renderer.update_scene(d,camera=cam,scene_option=opt)
            frame[56:632,off:off+636]=renderer.render()
            label(off+22,672,('30k','60k')[j],.85)
            label(off+22,700,'DOUBLE SUPPORT   '+('27.2%','91.5%')[j]+'    /    30 s MEAN',.46)
            for k in range(2):
                on=run['mask'][i] & (1<<k)
                color=(93,224,192) if on else (64,79,98)
                x=off+390+k*112
                frame[651:691,x:x+98]=color
                label(x+14,677,('L','R')[k]+('  ON' if on else '  OFF'),.56,(15,25,33) if on else (231,239,250))
        if i==200:io.imwrite(root/'pair.jpg',frame)
        writer.append_data(frame)
