#!/usr/bin/env python3
"""
SVIn2 (OKVIS csv) against the ground truth of a simulator run, with the same measure as MMCN:
the horizontal error after the start is put on the truth (rms, end, max), plus the depth error.

SVIn2's world frame is gravity aligned (z up) with an arbitrary heading, while MMCN gets its
heading from the AHRS. To give SVIn2 the same information, its trajectory is rotated about the
vertical so that its first heading equals the true heading, and shifted so that it starts at the
true position. Also reported: the error after the best 4-DoF (yaw + translation) fit over the whole
run, the usual VIO measure, which favours SVIn2.

The estimate is of the IMU frame S (body FRD at the vehicle origin). It is moved to the pressure
sensor (-0.21, 0, 0) where the ground truth is logged.

    python eval_svin.py <okvis csv> <ground_truth_at_pressure.csv> <out prefix> [--label SVIn2]
"""

from __future__ import annotations

import argparse
import json

import numpy as np

LEVER_GT = np.array([-0.21, 0.0, 0.0])        # pressure sensor in body FRD (scene)
FLIP = np.diag([1.0, -1.0, -1.0])              # OKVIS W (z up) -> z down


def quat_to_R(q):  # x, y, z, w
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def yaw(R):
    return np.arctan2(R[1, 0], R[0, 0])


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def load_okvis(f):
    a = np.genfromtxt(f, delimiter=",", skip_header=1)
    a = a[np.isfinite(a[:, 1])]
    t = a[:, 0] * 1e-9
    P, R = [], []
    for r in a:
        Rws = FLIP @ quat_to_R(r[4:8])
        R.append(Rws)
        P.append(FLIP @ r[1:4] + Rws @ LEVER_GT)
    return t, np.array(P), np.array(R)


def load_gt(f):
    g = np.genfromtxt(f, delimiter=",", names=True)
    R = np.stack([np.array([[r["basis_xx"], r["basis_yx"], r["basis_zx"]],
                            [r["basis_xy"], r["basis_yy"], r["basis_zy"]],
                            [r["basis_xz"], r["basis_yz"], r["basis_zz"]]]) for r in g])
    return g["t_s"], np.column_stack([g["pos_x"], g["pos_y"], g["pos_z"]]), R


def interp(t, tg, P):
    return np.column_stack([np.interp(t, tg, P[:, i]) for i in range(P.shape[1])])


def fit4(x, y):
    """yaw + translation minimising |R x + t - y| (horizontal yaw, all three translations)."""
    mx, my = x.mean(0), y.mean(0)
    a, b = x[:, :2] - mx[:2], y[:, :2] - my[:2]
    H = a.T @ b
    th = np.arctan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
    R = rz(th)
    return R, my - R @ mx


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("okvis")
    ap.add_argument("gt")
    ap.add_argument("out")
    ap.add_argument("--label", default="SVIn2")
    a = ap.parse_args()
    t, P, R = load_okvis(a.okvis)
    tg, Pg, Rg = load_gt(a.gt)
    m = (t >= tg[0]) & (t <= tg[-1])
    t, P, R = t[m], P[m], R[m]
    G = interp(t, tg, Pg)
    i0 = int(np.argmin(np.abs(tg - t[0])))
    Ra = rz(yaw(Rg[i0]) - yaw(R[0]))
    X = (Ra @ (P - P[0]).T).T + G[0]
    e = np.linalg.norm(X[:, :2] - G[:, :2], axis=1)
    ez = X[:, 2] - G[:, 2]
    R4, t4 = fit4(P, G)
    X4 = (R4 @ P.T).T + t4
    e4 = np.linalg.norm(X4[:, :2] - G[:, :2], axis=1)
    path = float(np.sum(np.linalg.norm(np.diff(G[:, :2], axis=0), axis=1)))
    path_est = float(np.sum(np.linalg.norm(np.diff(X[:, :2], axis=0), axis=1)))
    res = dict(label=a.label, t0=float(t[0]), t1=float(t[-1]), n=int(len(t)), rms=float(np.sqrt(np.mean(e ** 2))),
               end=float(e[-1]), max=float(e.max()), depth_rms=float(np.sqrt(np.mean(ez ** 2))),
               ate4_rms=float(np.sqrt(np.mean(e4 ** 2))), path_true=path, path_est=path_est,
               heading_end_deg=float(np.degrees((yaw(Ra @ R[-1]) - yaw(Rg[np.argmin(np.abs(tg - t[-1]))]) + np.pi) % (2 * np.pi) - np.pi)))
    np.savez_compressed(a.out + ".npz", t=t, x=X, truth=G, e=e, ez=ez, x4=X4)
    open(a.out + ".json", "w").write(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
