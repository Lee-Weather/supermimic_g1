"""Aggregate 1 kHz traces and run repeated transitions and stress cases on finalists."""
import argparse
import ast
import csv
import json
import re
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from eval_jog60 import metrics
from replay_f1_rt_deploy_sim import ScenarioConfig, run_rt_scenario
from stress_f1_rt_overload import Profile

profiles = dict(nominal=Profile(),legs=Profile(.58),waist=Profile(1,.75),
                plus=Profile(1,1,.05),minus=Profile(1,1,-.05),
                combined=Profile(.58,.75,.05),repeat=Profile())

def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def edges(mask):
    return np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)

def analyze(ms,phase,mask,x,y,tilt,peak,stats):
    run=edges(phase=='FORWARD')
    stop=edges(phase=='SETTLING')
    active=[]
    for a,b in run:
        on=edges(np.isin(mask[a:b],[1,2]))
        # Require sustained single support with alternating sides, not just contact chatter.
        starts=[i for i,j in on if j-i>=30]
        first=next((i for i,j in zip(starts,starts[1:]) if mask[a+i]!=mask[a+j] and j-i<=650),None)
        active.append(first if first is not None else -1)
    stops=[]
    for a,b in stop:
        speed=np.hypot(x[a+100:b]-x[a:b-100],y[a+100:b]-y[a:b-100])*10 if b-a>100 else []
        good=(mask[a:b-100]==3)&(np.asarray(speed)<.05) if len(speed) else []
        last=np.flatnonzero(~np.asarray(good,dtype=bool))
        stops.append(int(last[-1]+1) if len(last) else 0)
    sel=(phase=='FORWARD')&(ms>=8000)&(ms<38000)
    m=mask[sel]
    air=edges(m==0)
    return dict(stable=int(not stats['fell'] and not stats['fault']),fault=stats['fault'] or '',
            starts_ok=int(sum(0<=i<=1500 for i in active)),stops_ok=int(sum(i<=2000 for i in stops)),
            start_ms=int(active[0]) if active else -1,stop_ms=stops[0] if stops else -1,
            peak_Nm=peak.max(),p99_Nm=np.percentile(peak,99),over100_ms=int((peak>100).sum()),
            tilt_deg=tilt.max(),raw_air_pct=100*(m==0).mean() if len(m) else 0,
            longest_ms=int(max((j-i for i,j in air),default=0)))

def probe(args):
    root,k,case,seed=args
    bundle=root/f'actor_{k*1000:07d}'
    rep=case=='repeat'
    cfg=ScenarioConfig('jog60','Jog60',True,True,True,0.,False,seed=seed,wait_s=5.,
                       forward_s=5. if rep else 34.,settle_s=4. if rep else 6.,post_hold_s=0.)
    trace=[];motion=[] if case=='nominal' else None
    stats,_=run_rt_scenario(cfg,render=False,jog_bundle=bundle,jog_trace=trace,jog_motion=motion,
                            jog_cycles=10 if rep else 1,configure_model=profiles[case].apply if case not in ('nominal','repeat') else None)
    ms,phase,mask,x,y,tilt,peak=map(np.asarray,zip(*trace))
    if motion is not None:
        np.savez_compressed(root/f'pose_{k}_{seed}.npz',q=np.array(motion,dtype='f'),mask=mask[::40].astype('u1'))
    row=dict(k=k,case=case,seed=seed,**analyze(ms,phase,mask,x,y,tilt,peak,stats))
    row['fault_from_rt_s']=None if stats['fault_time_s'] is None else stats['fault_time_s']-cfg.pre_stand_s
    if not rep and row['stable']:
        row.update(metrics(trace))
    (root/f'probe_{k}_{case}_{seed}.json').write_text(json.dumps(row))
    print(k,case,seed,row['stable'],row['starts_ok'],row['stops_ok'],flush=True)

def aggregate(root):
    rows=[]
    for f in sorted(root.glob('actor_*/sim/summary_*.json')):
        stats=json.loads(f.read_text())
        k=int(f.parents[1].name[6:])//1000
        seed=stats['jog']['seed']
        arr=np.loadtxt(f.with_name(f'contact_{seed}.csv'),delimiter=',',skiprows=1,usecols=(0,2,3,4,5,6))
        phase=np.loadtxt(f.with_name(f'contact_{seed}.csv'),delimiter=',',skiprows=1,usecols=(1,),dtype=str)
        row=analyze(arr[:,0],phase,arr[:,1],*arr[:,2:].T,stats)
        rows.append(dict(k=k,seed=seed,**{a:b for a,b in stats['jog'].items() if a not in ('seed','stable')},**row))
    write(root/'results.csv',rows)
    progress=[]
    for line in (root.parent/'full.log').open(errors='ignore'):
        match=re.search(r'progress (\d+) [\d.]+ (\{.*\}) resets',line)
        if match: progress.append(dict(step=int(match[1]),**ast.literal_eval(match[2])))
    if progress:write(root/'training.csv',progress)
    print(len(rows),len(progress))

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--root',type=Path,default=Path('acceptance'))
    a.add_argument('--aggregate',action='store_true')
    a.add_argument('--models',nargs='+',type=int,default=[30,60])
    a.add_argument('--cases',nargs='+',default=list(profiles))
    a.add_argument('--seeds',nargs='+',type=int,default=[101])
    opt=a.parse_args()
    if opt.aggregate: aggregate(opt.root)
    else:
        jobs=[(opt.root,k,c,seed) for seed in opt.seeds for c in opt.cases for k in opt.models]
        with ProcessPoolExecutor(max_workers=min(12,len(jobs))) as pool:list(pool.map(probe,jobs))
