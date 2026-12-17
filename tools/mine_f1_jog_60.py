"""F1 6.0-A: kinematic screening of existing retargets. Does not change source motions."""
import argparse
import csv
import hashlib
import json
import pickletools
import zipfile
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.ndimage import minimum_filter1d
from scipy.signal import find_peaks, savgol_filter

from f1_umr_to_mjlab_npz import resample, FOOT_GEOMS

ROOT = Path(__file__).resolve().parents[1]
XML = ROOT / "mjlab_research/src/mjlab/asset_zoo/robots/weichai_f1_29/xmls/f1_29.xml"
OUT = ROOT / "czy/sm_exp/artifacts/exp_sm_f1_6/6.0A"
FPS, LENGTH, STRIDE = 50, 125, 10
MODEL = mj.MjModel.from_xml_path(str(XML))
NAMES = [MODEL.joint(i).name for i in range(1, MODEL.njnt)]
DATA = mj.MjData(MODEL)


def joint_names(p, f, key):
    try:
        return f[key].astype(str).tolist()
    except ValueError:
        # Read string literals only, without executing pickled object arrays.
        with zipfile.ZipFile(p) as z:
            raw = z.read(key + ".npy")
        return [v for _, v, _ in pickletools.genops(raw.split(b"\n", 1)[1])
                if isinstance(v, str) and v in NAMES]


def sources(umr):
    for folder in [umr / "F1", umr / "F1_high", ROOT / "datasets"]:
        for path in sorted(folder.rglob("*.npz")):
            if folder.name == "datasets" and path.relative_to(folder).parts[0] in (
                    "g1_ase_45", "walk_gapfill", "walk_only", "lafan1_g1"):
                continue
            with np.load(path) as f:
                key = "robot_joint_names" if "qpos" in f else "joint_names"
                if key not in f or joint_names(path, f, key) != NAMES:
                    yield str(path), None, None
                    continue
                q = f["qpos"] if "qpos" in f else np.c_[f["root_pos_w"], f["root_quat_w"], f["joint_pos"]]
                yield str(path), float(f["fps"].item()), q
    for pack in sorted((ROOT / "datasets").glob("*/packed")):
        if not (pack / "joint_names.json").exists() or json.loads((pack / "joint_names.json").read_text()) != NAMES:
            continue
        q = np.hstack([np.load(pack / (k + ".npy")) for k in ("root_pos_w","root_quat_w","joint_pos")])
        ends = np.load(pack / "motion_ends.npy")
        for i, (a, b) in enumerate(zip(np.r_[0, ends[:-1]], ends)):
            yield f"{pack}#{i}", 50., q[a:b]


def spans(mask):
    return np.flatnonzero(np.diff(np.r_[0, mask, 0])).reshape(-1, 2)


def features(q):
    # Track the same local vertex at t-1,t+1 for tangential speed, even during foot roll.
    parts = []
    for name in FOOT_GEOMS:
        g = MODEL.geom(name).id
        mesh = MODEL.geom_dataid[g]
        a = MODEL.mesh_vertadr[mesh]
        parts.append((g, MODEL.mesh_vert[a:a+MODEL.mesh_vertnum[mesh]].astype(float)))
    poses = np.empty((len(q), 4, 3, 4))
    com = np.zeros(len(q))
    for i, frame in enumerate(q):
        DATA.qpos[:] = frame
        mj.mj_forward(MODEL, DATA)
        com[i] = DATA.subtree_com[1, 2]
        for j, (g, _) in enumerate(parts):
            poses[i,j,:,:3] = DATA.geom_xmat[g].reshape(3,3)
            poses[i,j,:,3] = DATA.geom_xpos[g]
    heights, speeds = [], []
    for j, (_, verts) in enumerate(parts):
        p = poses[:,j]
        h = np.einsum("ni,vi->nv", p[:,2,:3], verts) + p[:,2,3,None]
        heights.append(h.min(1))
        vel = FPS * np.gradient(p[:,:2], axis=0)
        v = np.einsum("nij,nj->ni", vel[:,:,:3], verts[h.argmin(1)]) + vel[:,:,3]
        speeds.append(np.linalg.norm(v, axis=1))
    z = np.stack(heights, 1).reshape(-1,2,2)
    vs = np.stack(speeds, 1).reshape(-1,2,2)
    slip = np.take_along_axis(vs, z.argmin(2)[:,:,None], 2)[:,:,0]
    z = z.min(2)
    shift = minimum_filter1d(z.min(1), 31, mode="nearest")
    return z - shift[:,None], slip, shift, savgol_filter(com-shift, 7, 3, deriv=2, delta=1/FPS)


def score(q, z, speed, acc, yaw, i):
    n = len(q)
    # Peak spacing on opposing knee flexion estimates footfall rhythm independently of height.
    peaks = []
    for side, s in enumerate(("left", "right")):
        a = q[:, 7 + NAMES.index(s+"_knee_pitch_joint")]
        peaks += [(int(t),side) for t in find_peaks(a,prominence=.15,distance=18)[0]]
    peaks.sort()
    times = np.array([t for t,_ in peaks])
    legs = np.array([s for _,s in peaks])
    hz = (len(times)-1)*FPS/(times[-1]-times[0]) if len(times)>1 and times[-1]>times[0] else 0
    alt = float((np.diff(legs)!=0).mean()) if len(times)>1 else 0
    cv = float(np.std(np.diff(times))/np.mean(np.diff(times))) if hz else 9
    # Height proxy only. An event must be flanked by opposite low feet.
    low = z.min(1)
    events = []
    for l,r in spans(low>.010):
        if l==0 or r>=n or r-l<2 or r-l>8:
            continue
        s = z[l-1].argmin()
        if s != z[r].argmin():
            events.append((l,r,s))
    alternating = sum(x[2]!=y[2] for x,y in zip(events,events[1:]))
    air = sum(r-l for l,r,_ in events)/n
    down = sum(acc[l:r].min() < -4. for l,r,_ in events)
    stance = speed[z<=.010]
    slip = np.median(stance) if len(stance) else 9.
    p90 = np.quantile(stance,.90) if len(stance) else 9.
    a = yaw.mean()
    c,s = np.cos(a),np.sin(a)
    x = q[:,0]*c + q[:,1]*s
    v = np.diff(x[::25])*2
    vx = (x[-1]-x[0])*FPS/(n-1)
    steady = (v.min()>=.45 and v.max()<=1.20)
    rhythm = 2.1<=hz<=2.8 and alt>=.9 and cv<=.22 and len(peaks)>=5
    flight = alternating>=2 and air>=.05 and down>=2
    support = slip<=.20 and p90<=.50
    rank = abs(vx-.8)*3 + abs(hz-2.4)*.65 + min(1,cv)+1-alt+slip*2+p90*.4 + .3*(not steady) + .1*(not rhythm) - .12*min(alternating,4) - .08*min(down,4)
    return dict(start_s=i/FPS,vx=vx,step_hz=hz,alt=alt,interval_cv=cv,
                geom_air_pct=100*air,events=len(events),switches=alternating,down=down,
                slip_med=slip,slip_p90=p90,steady=int(steady),rhythm=int(rhythm),
                flight=int(flight),support=int(support),passed=int(steady and rhythm and flight and support),score=rank)


def save(name, rows):
    if not rows:
        return
    with (OUT / name).open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        for row in rows:
            w.writerow({k:round(float(v),5) if isinstance(v,(float,np.floating)) else v for k,v in row.items()})


def scan(umr):
    OUT.mkdir(exist_ok=True,parents=True)
    inventory, rows, seen, clips = [], [], {}, {}
    for path,fps,q in sources(umr):
        info = dict(path=path,source_fps=fps,status="joint_order",clip="",windows=0)
        inventory.append(info)
        if q is None:
            continue
        q = q.astype(float)
        if fps != FPS:
            q = resample(q,fps,FPS)
        q[:,:2] -= q[0,:2].copy()
        # Ignore ground correction, global XY and quaternion sign for deduplication.
        key = hashlib.sha256(np.rint(q[:,7:]*1e4).astype("<i4").tobytes()).hexdigest()[:16]
        info.update(clip=key,status="duplicate")
        if key in seen:
            continue
        seen[key] = path
        info["status"]="scanned"
        w,x,y,z = q[:,3:7].T
        yaw = np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
        starts=[]
        for i in range(0,len(q)-LENGTH,STRIDE):
            yy = yaw[i:i+LENGTH+1]
            if np.ptp(yy)>.45:
                continue
            a = yy.mean()
            dx,dy = (q[i+LENGTH,:2]-q[i,:2])*(FPS/LENGTH)
            vx,vy = dx*np.cos(a)+dy*np.sin(a),dy*np.cos(a)-dx*np.sin(a)
            if .65<=vx<=1.00 and abs(vy)<=.15:
                starts.append(i)
        if not starts:
            continue
        info["windows"]=len(starts)
        h,slip,shift,acc=features(q)
        q[:,2]-=shift
        clips[key]=q
        for i in starts:
            ix=slice(i,i+LENGTH+1)
            rows.append(dict(clip=key,source=path,**score(q[ix],h[ix],slip[ix],acc[ix],yaw[ix],i)))
    save("inventory.csv",inventory)
    rows.sort(key=lambda r:(-r["passed"],r["score"]))
    save("windows.csv",rows)
    best={}
    for r in rows:
        best.setdefault(r["clip"],r)
    save("best.csv",list(best.values()))
    np.savez_compressed(OUT/"review_cache.npz",**clips)
    print("sources",len(inventory),"unique",len(seen),"bad",sum(r["status"]=="joint_order" for r in inventory),"windows",len(rows),"clips",len(best))
    for k in ("steady","rhythm","flight","support","passed"):
        print(k,sum(r[k] for r in rows))
    for r in list(best.values())[:10]:
        print(Path(r["source"]).name,r["start_s"],*[round(r[k],3) for k in ("vx","step_hz","geom_air_pct","down","slip_med","slip_p90","score")])

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--umr",type=Path,default=Path("E:/UMR/umr_data"))
    scan(parser.parse_args().umr)
