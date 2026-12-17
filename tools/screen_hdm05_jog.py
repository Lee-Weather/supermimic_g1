"""Screen original HDM05 SMPL-X clips from the repository root. No retargeting.
Use --refresh to rebuild a local reduced kinematics cache from the source tar.
Flight is only an ankle/toe height proxy using the neutral body.
"""
import sys
from pathlib import Path
if '--refresh' in sys.argv or not Path('czy/sm_exp/artifacts/exp_sm_f1_6/6.0D/manifest.csv').exists():
    import tarfile,numpy as np,io,pathlib,csv
    out=pathlib.Path('czy/sm_exp/artifacts/exp_sm_f1_6/6.0D');out.mkdir(exist_ok=True,parents=True)
    cache=out/'kinematics';cache.mkdir(exist_ok=True)
    with tarfile.open('E:/F1/resources/npz_data/HDM05.tar.bz2','r|bz2',bufsize=1024*1024) as t, (out/'manifest.csv').open('w',newline='') as f:
     w=csv.writer(f);w.writerow(['path','fps','frames','seconds','pose_dim','model'])
     for m in t:
      if not m.name.endswith('stageii.npz'):continue
      a=np.load(io.BytesIO(t.extractfile(m).read()))
      p=a['poses'];x=a['trans'];r=float(a['mocap_frame_rate'].item())
      assert len(p)==len(x) and np.isfinite(x).all() and np.isfinite(p).all()
      w.writerow([m.name,r,len(p),len(p)/r,p.shape[1],a['surface_model_type'].item()]);f.flush()
      np.savez(cache/pathlib.Path(m.name).name,p=p[:,:36].astype('f'),x=x.astype('f'),r=r)

import numpy as np, csv,pathlib
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
out=pathlib.Path('czy/sm_exp/artifacts/exp_sm_f1_6/6.0D')
from scipy.spatial.transform import Rotation
J=np.load('E:/Retargeting/GMR/assets/body_models/smplx/SMPLX_NEUTRAL.npz')['J'][:12]
def feet(p,x):
 R={};X={}
 for j,parent in [(0,-1),(1,0),(2,0),(4,1),(5,2),(7,4),(8,5),(10,7),(11,8)]:
  local=Rotation.from_rotvec(p[:,3*j:3*j+3]).as_matrix()
  R[j]=local if j==0 else R[parent]@local
  X[j]=x if j==0 else X[parent]+R[parent]@(J[j]-J[parent])
 return np.stack([X[j][:,2] for j in (7,8,10,11)],axis=1)
with (out/'windows.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['file','start_s','end_s','type','human_mps','proxy_f1','steps_s','knee_peak_deg','speed_cv','straightness','bounce_cm','step_cv','air_proxy','air_events','path_mps','speed_max_dev'])
 for row in csv.DictReader((out/'manifest.csv').open()):
  file=out/'kinematics'/pathlib.Path(row['path']).name
  a=np.load(file);r=int(a['r']);x=a['x'];p=a['p']
  assert r==120
  peaks=[]
  for side in (0,1):
   k=np.linalg.norm(p[:,12+3*side:15+3*side],axis=1)
   peaks.extend((i,side,k[i]) for i in find_peaks(k,distance=55,prominence=.35)[0])
  peaks.sort()
  if len(peaks)<6:continue
  foot=None
  z=gaussian_filter1d(x[:,2],3)
  for i in range(0,len(x)-360,24):
   u=[e for e in peaks if i<=e[0]<i+360]
   if len(u)<6 or any(l[1]==h[1] for l,h in zip(u,u[1:])):continue
   dt=np.diff([e[0] for e in u])/r
   hz=1/dt.mean();cv=dt.std()*hz
   if cv>.16 or not 2<=hz<=3.6:continue
   y=x[i:i+361:60,:2];v=np.linalg.norm(np.diff(y,axis=0),axis=1)*2
   speed=np.linalg.norm(y[-1]-y[0])/3;straight=speed/max(v.mean(),1e-6)
   kind='place' if np.ptp(y,axis=0).max()<.35 else 'straight' if straight>=.96 and v.std()/v.mean()<=.14 and np.max(abs(v-speed))<=.25*speed else 'other'
   if foot is None:foot=feet(p,x)
   h=foot[i:i+360]
   air=(h-np.percentile(h,5,axis=0)>.025).all(axis=1)
   runs=np.diff(np.flatnonzero(np.diff(np.r_[0,air,0])) .reshape(-1,2),axis=1)
   zz=z[i:i+360]
   w.writerow([file.stem,i/r,i/r+3,kind,*np.round([speed,speed*.66,hz,np.rad2deg(np.median([e[2] for e in u])),v.std()/max(v.mean(),1e-6),straight,100*np.ptp(zz),cv,air.mean(),(runs>=4).sum(),v.mean(),np.max(abs(v-v.mean()))/max(v.mean(),1e-6)],4)])

import pandas as pd
m=pd.read_csv(out/'manifest.csv')
print(len(m),m.seconds.sum()/60,m.path.str.split('/').str[1].value_counts().to_dict(),m.groupby(['fps','pose_dim','model']).size())
df=pd.read_csv(out/'windows.csv')
a=df[(df.air_events>=5)&(df.knee_peak_deg>=65)&df.steps_s.between(2.2,2.8)]
for d in (df[df.type=='straight'],df[(df.type=='straight')&df.proxy_f1.between(.65,1)],a[a.type=='straight'],a[a.type=='place'],a[(a.type=='other')&(a.speed_cv<=.14)&(a.speed_max_dev<=.25)&(a.straightness<.96)]):
 print(len(d),d.file.nunique())
 print(d.sort_values('step_cv').drop_duplicates('file').head(4).to_string(index=False,header=False) if len(d) else '-')
a[a.type!='other'].sort_values('step_cv').drop_duplicates(['file','type']).to_csv(out/'review.csv',index=False)
