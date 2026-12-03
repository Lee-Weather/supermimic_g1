#!/usr/bin/env python3
"""将 LAFAN1 BVH 切片高精度转换为标准 SMPL-X `.npz`（供 UMR Surface Vector 重定向直接消费）。

原理（两阶段高精度转换，GPU 加速约 2 秒/条）：
1. 解析初值：利用 LAFAN1 22 骨骼在标准 Z-up T-pose（面向 -Y、左 +X、上 +Z）下的 5 组精确正交坐标系，
   直接解析映射为 SMPL-X 22 关节的 `root_orient` 与 `pose_body` 初值；
2. GPU 端到端关节位置精修（PyTorch + SMPL-X）：
   - 阶段 2a：拟合全局体型 `betas (10)` 与 `trans`，使 SMPL-X 骨骼长度精确匹配 LAFAN1 演员；
   - 阶段 2b：联合微调 `betas + trans + root_orient + pose_body`，对齐 22 个 3D 关节位置（脚踝/脚尖高权重防滑步），
     辅以解析旋转先验（防骨头绕纵轴自转）与二阶时间平滑。

必须在 UMR conda 环境（含 torch/cuda/smplx）中运行：
    D:/conda/envs/umr/python.exe tools/bvh_lafan1_to_smplx.py \
        --bvh E:/F1/F1_ase_h/czy/npz/lafan1/run2_subject4.bvh \
        --start 6947 --end 7297 --out E:/umr/sample_data/s2_l_src/test.npz
"""

from __future__ import annotations

import argparse
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

UMR_ROOT = Path(r"E:/umr")
GMR_ROOT = Path(r"E:/Retargeting/GMR")

# SMPL-X 前 22 个身体关节 -> LAFAN1 对应骨骼名（严格一一对应）
LAFAN22 = [
    "Hips",           # 0  pelvis
    "LeftUpLeg",      # 1  left_hip
    "RightUpLeg",     # 2  right_hip
    "Spine",          # 3  spine1
    "LeftLeg",        # 4  left_knee
    "RightLeg",       # 5  right_knee
    "Spine1",         # 6  spine2
    "LeftFoot",       # 7  left_ankle
    "RightFoot",      # 8  right_ankle
    "Spine2",         # 9  spine3
    "LeftToe",        # 10 left_foot
    "RightToe",       # 11 right_foot
    "Neck",           # 12 neck
    "LeftShoulder",   # 13 left_collar
    "RightShoulder",  # 14 right_collar
    "Head",           # 15 head
    "LeftArm",        # 16 left_shoulder
    "RightArm",       # 17 right_shoulder
    "LeftForeArm",    # 18 left_elbow
    "RightForeArm",   # 19 right_elbow
    "LeftHand",       # 20 left_wrist
    "RightHand",      # 21 right_wrist
]

# SMPL-X 前 22 关节的父节点索引
SMPLX_PARENTS = [
    -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19
]

# LAFAN1 22 骨骼在标准 Z-up T-pose（面向 -Y、左 +X、上 +Z）下的精确局部坐标轴矩阵（列为局部 x,y,z 在世界系方向）
_M_TORSO = np.array([[0, 0, 1], [0, -1, 0], [1, 0, 0]], dtype=np.float64)
_M_LEG   = np.array([[0, 0, -1], [0, -1, 0], [-1, 0, 0]], dtype=np.float64)
_M_FOOT  = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], dtype=np.float64)
_M_LARM  = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
_M_RARM  = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]], dtype=np.float64)

LAFAN_T_MAT = {
    "Hips": _M_TORSO, "Spine": _M_TORSO, "Spine1": _M_TORSO, "Spine2": _M_TORSO,
    "Neck": _M_TORSO, "Head": _M_TORSO,
    "LeftUpLeg": _M_LEG, "RightUpLeg": _M_LEG, "LeftLeg": _M_LEG, "RightLeg": _M_LEG,
    "LeftFoot": _M_FOOT, "RightFoot": _M_FOOT, "LeftToe": _M_FOOT, "RightToe": _M_FOOT,
    "LeftShoulder": _M_LARM, "LeftArm": _M_LARM, "LeftForeArm": _M_LARM, "LeftHand": _M_LARM,
    "RightShoulder": _M_RARM, "RightArm": _M_RARM, "RightForeArm": _M_RARM, "RightHand": _M_RARM,
}

# SMPL-X 自身标准 T-pose 为 Y-up（+X左,+Y上,+Z前），绕 X 轴旋转 +90° 即对齐到 Z-up（+X左,-Y前,+Z上）
R_SMPLX_ZUP = R.from_euler("x", 90.0, degrees=True)


def load_lafan1_frames(bvh_path: Path):
    """无依赖读取 LAFAN1 BVH 并在 Z-up 世界系（米）下返回每帧 22 骨骼位姿。"""
    if "general_motion_retargeting" not in sys.modules:
        pkg = types.ModuleType("general_motion_retargeting")
        pkg.__path__ = [str(GMR_ROOT / "general_motion_retargeting")]
        sys.modules["general_motion_retargeting"] = pkg
    if str(GMR_ROOT) not in sys.path:
        sys.path.insert(0, str(GMR_ROOT))
    from general_motion_retargeting.utils.lafan1 import load_bvh_file

    frames, _ = load_bvh_file(str(bvh_path), format="lafan1")
    return frames


def analytical_init_smplx(frames_slice: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """解析计算每一帧 22 个关节的 3D 目标位置、SMPL-X root_orient (T,3) 与 pose_body (T,63)。"""
    T = len(frames_slice)
    target_joints = np.zeros((T, 22, 3), dtype=np.float64)
    world_rots = [[None] * 22 for _ in range(T)]

    # 预计算每个骨骼的修正矩阵 R_fix = R_lafan_T^{-1} * R_smplx_zup
    r_fix = [R.from_matrix(LAFAN_T_MAT[b]).inv() * R_SMPLX_ZUP for b in LAFAN22]

    for t, fr in enumerate(frames_slice):
        for i, b in enumerate(LAFAN22):
            pos, quat = fr[b]
            target_joints[t, i] = pos
            world_rots[t][i] = R.from_quat(quat, scalar_first=True) * r_fix[i]

    root_orient = np.zeros((T, 3), dtype=np.float64)
    pose_body = np.zeros((T, 21, 3), dtype=np.float64)
    for t in range(T):
        root_orient[t] = world_rots[t][0].as_rotvec()
        for i in range(1, 22):
            p = SMPLX_PARENTS[i]
            rel = world_rots[t][p].inv() * world_rots[t][i]
            pose_body[t, i - 1] = rel.as_rotvec()

    # 旋转向量时间连续性展开，避免跨 ±pi 翻转导致平滑项惩罚跳变
    def unwrap_rotvec(rv: np.ndarray) -> np.ndarray:
        out = rv.copy()
        for t in range(1, len(out)):
            ang = np.linalg.norm(out[t])
            if ang > 1e-6:
                alt = out[t] * (1.0 - 2.0 * np.pi / ang)
                if np.linalg.norm(alt - out[t - 1]) < np.linalg.norm(out[t] - out[t - 1]):
                    out[t] = alt
        return out

    root_orient = unwrap_rotvec(root_orient)
    for j in range(21):
        pose_body[:, j, :] = unwrap_rotvec(pose_body[:, j, :])

    return target_joints, root_orient, pose_body.reshape(T, 63)


def fit_smplx_sequence(
    frames_slice: list[dict],
    smplx_model_dir: Path = UMR_ROOT / "smpl",
    fps: float = 30.0,
    iters_stage1: int = 60,
    iters_stage2: int = 200,
    device_str: str | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """将 LAFAN1 帧切片拟合为标准 SMPL-X 字典，返回 (npz_dict, metrics)。"""
    t0 = time.perf_counter()
    if str(UMR_ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(UMR_ROOT / "scripts"))
    from smplx_model_loader import build_smplx_model

    target_j_np, ro_init_np, pb_init_np = analytical_init_smplx(frames_slice)
    T = len(frames_slice)

    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = build_smplx_model(smplx_model_dir, "neutral", batch_size=T).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    target_j = torch.tensor(target_j_np, dtype=torch.float32, device=device)
    ro_init = torch.tensor(ro_init_np, dtype=torch.float32, device=device)
    pb_init = torch.tensor(pb_init_np, dtype=torch.float32, device=device)

    # 先求零位下骨盆初始偏移，把 trans 初始化在精准位置上
    with torch.no_grad():
        out0 = model(
            betas=torch.zeros(T, 10, device=device),
            global_orient=ro_init,
            body_pose=pb_init,
            transl=torch.zeros(T, 3, device=device),
        )
        pelvis_offset = out0.joints[:, 0, :]
        trans_init = target_j[:, 0, :] - pelvis_offset

    betas = torch.zeros(1, 10, device=device, requires_grad=True)
    trans = trans_init.clone().detach().requires_grad_(True)
    root_orient = ro_init.clone().detach().requires_grad_(True)
    pose_body = pb_init.clone().detach().requires_grad_(True)

    # 关节权重：脚踝/脚尖高权重保接地防滑步，髋/膝/腕次之
    j_weights = torch.ones(22, device=device)
    for idx in (0, 7, 8, 10, 11):  # pelvis, ankles, toes
        j_weights[idx] = 4.0
    for idx in (1, 2, 4, 5, 16, 17, 18, 19, 20, 21):  # hips, knees, arms
        j_weights[idx] = 2.0
    j_weights = j_weights.view(1, 22, 1)

    # 阶段 1：固定旋转初值，先对齐体型 betas 与全局平移 trans
    opt1 = torch.optim.Adam([betas, trans], lr=0.05)
    for _ in range(iters_stage1):
        opt1.zero_grad()
        out = model(
            betas=betas.expand(T, 10),
            global_orient=root_orient,
            body_pose=pose_body,
            transl=trans,
        )
        j_err = ((out.joints[:, :22, :] - target_j) ** 2 * j_weights).mean()
        loss = j_err + 0.002 * (betas ** 2).mean()
        loss.backward()
        opt1.step()

    # 阶段 2：联合精修 betas + trans + root_orient + pose_body
    opt2 = torch.optim.Adam([
        {"params": [betas], "lr": 0.01},
        {"params": [trans, root_orient, pose_body], "lr": 0.025},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=iters_stage2, eta_min=0.002)
    for _ in range(iters_stage2):
        opt2.zero_grad()
        out = model(
            betas=betas.expand(T, 10),
            global_orient=root_orient,
            body_pose=pose_body,
            transl=trans,
        )
        pred_j = out.joints[:, :22, :]
        loss_j = ((pred_j - target_j) ** 2 * j_weights).mean()
        # 温和的解析旋转先验：防止肘/膝/腕绕骨头纵轴乱扭，同时允许脚踝(7,8)/脚尖(10,11)自由纠偏
        pb_diff = (pose_body - pb_init).view(T, 21, 3)
        rot_prior_w = torch.ones(21, device=device)
        for free_j in (6, 7, 9, 10):  # pose_body 索引对应 joints 7,8,10,11 (ankle & toe)
            rot_prior_w[free_j] = 0.05
        loss_prior = (pb_diff ** 2 * rot_prior_w.view(1, 21, 1)).mean() * 0.015 + ((root_orient - ro_init) ** 2).mean() * 0.02

        # 时间二阶加速度平滑，保持跑步动作丝滑无抖动
        if T >= 3:
            acc_pb = pose_body[2:] - 2.0 * pose_body[1:-1] + pose_body[:-2]
            acc_ro = root_orient[2:] - 2.0 * root_orient[1:-1] + root_orient[:-2]
            acc_tr = trans[2:] - 2.0 * trans[1:-1] + trans[:-2]
            loss_smooth = 0.04 * (acc_pb ** 2).mean() + 0.04 * (acc_ro ** 2).mean() + 0.05 * (acc_tr ** 2).mean()
        else:
            loss_smooth = 0.0

        loss_beta = 0.003 * (betas ** 2).mean()
        loss = loss_j + loss_prior + loss_smooth + loss_beta
        loss.backward()
        opt2.step()
        sched.step()

    with torch.no_grad():
        out = model(
            betas=betas.expand(T, 10),
            global_orient=root_orient,
            body_pose=pose_body,
            transl=trans,
        )
        err_mm = torch.norm(out.joints[:, :22, :] - target_j, dim=-1) * 1000.0
        mean_err_mm = float(err_mm.mean().item())
        foot_err_mm = float(err_mm[:, [7, 8, 10, 11]].mean().item())

    ro_np = root_orient.detach().cpu().numpy().astype(np.float32)
    pb_np = pose_body.detach().cpu().numpy().astype(np.float32)
    tr_np = trans.detach().cpu().numpy().astype(np.float32)
    bt_np = betas.detach().cpu().numpy().reshape(10).astype(np.float32)

    # 拼出完整 165 维 poses（手/下巴/眼保持 0，与 UMR zero_source_finger_pose=true 一致）
    poses_165 = np.zeros((T, 165), dtype=np.float32)
    poses_165[:, :3] = ro_np
    poses_165[:, 3:66] = pb_np

    npz_dict = {
        "poses": poses_165,
        "root_orient": ro_np,
        "pose_body": pb_np,
        "trans": tr_np,
        "betas": bt_np,
        "gender": np.array("neutral"),
        "mocap_frame_rate": np.array(float(fps), dtype=np.float64),
        "output_up": np.array("z"),
        "surface_model_type": np.array("smplx"),
    }
    metrics = {
        "mean_joint_err_mm": round(mean_err_mm, 2),
        "foot_joint_err_mm": round(foot_err_mm, 2),
        "betas_norm": round(float(np.linalg.norm(bt_np)), 3),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    return npz_dict, metrics


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bvh", type=Path, required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=-1)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    frames = load_lafan1_frames(args.bvh)
    e = len(frames) if args.end < 0 else min(len(frames), args.end)
    sl = frames[args.start:e]
    npz_dict, metrics = fit_smplx_sequence(sl)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **npz_dict)
    print(f"[bvh2smplx] {args.bvh.name}[{args.start}:{e}] ({len(sl)}f) -> {args.out.name} | {metrics}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
