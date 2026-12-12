"""Offline estimate of the net hip pitch moment, independent of unknown ground contacts.

The two hip pitch axes pass through the pelvis origin along local Y. A virtual
+1 pelvis pitch rate and -1 at each hip leaves both legs stationary. Projecting
inverse dynamics onto this motion removes external foot wrenches. This assumes
no unknown support at the torso. It identifies neither individual motors nor Kt.
"""
import csv

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d

import replay_f1_rt_deploy_sim as sim

DATA = sim.REPO / "czy/real/real_data1211"
OUT = sim.REPO / "czy/sm_exp/artifacts/rt_overload_20261212"
LAST_VALID_S = {"155346": 9.56, "160145": 9.72, "161033": 4.44, "161907": 10.34, "162150": 14.86}


def fit_run(model, joints, label, end):
    with (DATA / f"walk_diag_super29_20261211_{label}.csv").open(encoding="utf-8-sig") as fp:
        reader = csv.reader(fp)
        names = next(reader)
        rows = np.array(list(reader), dtype=float)
    rows = rows[rows[:, names.index("elapsed_s")] <= end + .001]

    def cols(keys):
        return rows[:, [names.index(k) for k in keys]]

    t = cols(["elapsed_s"]).ravel()
    q = cols(["q_" + k for k in joints])
    dq = cols(["dq_" + k for k in joints])
    omega = cols(["angular_velocity_b_" + axis for axis in "xyz"])
    accel = cols(["imu_accel_" + axis for axis in "xyz"])
    da = np.gradient(np.column_stack((omega, dq)), t, axis=0)
    hips = ["left_hip_pitch_joint", "right_hip_pitch_joint"]
    indices = np.array([6 + joints.index(k) for k in hips])
    waist = 6 + joints.index("lumbar_pitch_joint")
    site = model.site("chest_imu").id
    d = mj.MjData(model)
    jac = np.zeros((3, model.nv))
    dot = np.zeros_like(jac)
    tau = np.empty(model.nv)
    estimate = []
    for qi, dqi, wi, ai, dai in zip(q, dq, omega, accel, da):
        # Instantaneous world axes coincide with the pelvis. Use proper acceleration
        # and zero model gravity to avoid adding gravity twice.
        d.qpos[7:] = qi
        d.qvel[3:] = np.r_[wi, dqi]
        mj.mj_forward(model, d)
        d.qacc[3:] = dai
        mj.mj_jacSite(model, d, jac, None, site)
        mj.mj_jacDot(model, d, dot, None, d.site_xpos[site], model.site_bodyid[site])
        d.qacc[:3] = d.site_xmat[site].reshape(3, 3) @ ai - dot @ d.qvel - jac[:, 3:] @ dai
        mj.mj_rne(model, d, 1, tau)
        # Smooth Coulomb friction approximation. MuJoCo treats frictionloss as a constraint.
        friction = model.dof_frictionloss[indices] @ np.tanh(12 * d.qvel[indices])
        hip_sum = (tau[indices] - d.qfrc_passive[indices]).sum() - tau[4] + friction
        estimate.append((hip_sum, tau[waist] - d.qfrc_passive[waist]))
    observed = np.column_stack((cols(["effort_" + k for k in hips]).sum(axis=1),
                                cols(["effort_lumbar_pitch_joint"])))
    for j, group in enumerate(("hip_pitch_sum", "lumbar_pitch")):
        for tail in (4, 15):
            # Smooth both signals over 40 ms. Drop the first 300 ms and the end
            # of each log to test sensitivity to shutdown and differentiation.
            x = gaussian_filter1d(observed[:, j], 2)[15:-tail]
            y = gaussian_filter1d(np.array(estimate)[:, j], 2)[15:-tail]
            slope, offset = np.polyfit(x, y, 1)
            yield dict(run=label, group=group, tail_frames=tail, n=len(x), slope=slope,
                       offset_nm=offset, correlation=np.corrcoef(x, y)[0, 1],
                       residual_rms_nm=np.sqrt(np.mean((y - slope * x - offset)**2)))


if __name__ == "__main__":
    model, names = sim.build_f1_torque_model(sim.DEFAULT_XML)
    model.opt.gravity[:] = 0
    rows = [r for label, end in LAST_VALID_S.items() for r in fit_run(model, names, label, end)]
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "inverse_dynamics.csv").open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
