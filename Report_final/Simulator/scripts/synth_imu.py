#!/usr/bin/env python3
"""
A synthetic IMU for the cave run (the Godot IMU sensor needs a RigidBody, the scene moves the
vehicle kinematically along a spline). The pose spline of the scene is reproduced exactly
(godot_spline.py; checked against the logged ground truth: 0.01 mm), so the IMU is the true
motion plus a noise model:

    accel  f_b = R_wb^T (a_w - g_w) + b_a + w_a       g_w = (0, 0, 9.81), z down
    gyro   w_b + b_g + w_g
    biases random walks; white noise from the noise densities. Defaults: a VN-100-class MEMS IMU,
    the IMU on the aerial robot in MIMOSA's Scenario 2 (VectorNav VN-100T).

The vehicle pose of the scene is applied one physics tick (1/300 s) late, as in Godot.

    python3 synth_imu.py <run folder> [--rate 200]       -> <run folder>/imu.csv  (t_s, accel_x..z, gyro_x..z; FRD)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import godot_spline as G

TICK = 1.0 / 300.0
G_W = np.array([0.0, 0.0, 9.807])


def so3_log(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    a = np.arccos(c)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return w * (0.5 if a < 1e-9 else a / (2 * np.sin(a)))


def true_imu(spline, t, lever=(0.0, 0.0, 0.0), h=1e-3):
    """Specific force and angular rate (body FRD) at the IMU, without noise."""
    F, W = np.zeros((len(t), 3)), np.zeros((len(t), 3))
    for i, ti in enumerate(t):
        ts = ti - TICK
        p0, R0 = spline.world(ts - h, lever)
        p1, R1 = spline.world(ts, lever)
        p2, R2 = spline.world(ts + h, lever)
        a_w = (p2 - 2 * p1 + p0) / h ** 2
        F[i] = R1.T @ (a_w - G_W)
        W[i] = so3_log(R0.T @ R2) / (2 * h)
    return F, W


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="SimulationOutput folder of the cave run")
    ap.add_argument("--keypoints", default=None, help="default: the scene's (scenes.py: Cave Tunnel or Cave Network)")
    ap.add_argument("--rate", type=float, default=200.0)
    ap.add_argument("--gyro-nd", type=float, default=6.1e-5, help="rad/s/sqrt(Hz) (0.0035 deg/s/sqrt(Hz))")
    ap.add_argument("--accel-nd", type=float, default=1.4e-3, help="m/s^2/sqrt(Hz) (0.14 mg/sqrt(Hz))")
    ap.add_argument("--gyro-rw", type=float, default=2e-6, help="rad/s^2/sqrt(Hz), bias random walk")
    ap.add_argument("--accel-rw", type=float, default=3e-5, help="m/s^3/sqrt(Hz), bias random walk")
    ap.add_argument("--gyro-b0", type=float, default=np.radians(0.05), help="rad/s, initial bias sigma")
    ap.add_argument("--accel-b0", type=float, default=0.01, help="m/s^2, initial bias sigma")
    ap.add_argument("--lever", type=float, nargs=3, default=[0.0, 0.0, 0.0], help="IMU position in body FRD")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="default <run>/imu.csv (and imu_true.csv beside it)")
    a = ap.parse_args()
    here = Path(__file__).resolve().parent
    import scenes
    kp = a.keypoints or str(scenes.keypoints(a.run))
    S = G.GodotSpline(kp)
    t = np.arange(0.0, S.t[-1] + 1e-9, 1.0 / a.rate)
    F, W = true_imu(S, t, a.lever)
    rng = np.random.default_rng(a.seed)
    dt = 1.0 / a.rate
    bg = rng.normal(0, a.gyro_b0, 3) + np.cumsum(rng.normal(0, a.gyro_rw * np.sqrt(dt), (len(t), 3)), 0)
    ba = rng.normal(0, a.accel_b0, 3) + np.cumsum(rng.normal(0, a.accel_rw * np.sqrt(dt), (len(t), 3)), 0)
    Wn = W + bg + rng.normal(0, a.gyro_nd * np.sqrt(a.rate), W.shape)
    Fn = F + ba + rng.normal(0, a.accel_nd * np.sqrt(a.rate), F.shape)
    out = Path(a.out) if a.out else Path(a.run) / "imu.csv"
    np.savetxt(out, np.column_stack([t, Fn, Wn]), delimiter=",", fmt="%.6f",
               header="t_s,accel_x,accel_y,accel_z,gyro_x,gyro_y,gyro_z", comments="")
    np.savetxt(out.with_name(out.stem + "_true.csv"), np.column_stack([t, F, W, bg, ba]), delimiter=",", fmt="%.7f",
               header="t_s,f_x,f_y,f_z,w_x,w_y,w_z,bg_x,bg_y,bg_z,ba_x,ba_y,ba_z", comments="")
    print(f"wrote {out}: {len(t)} samples at {a.rate:g} Hz; |f| at rest {np.linalg.norm(F[0]):.3f} m/s^2, "
          f"max rate {np.degrees(np.abs(W).max()):.1f} deg/s, max |a| {np.abs(np.linalg.norm(F, axis=1) - 9.807).max():.2f} m/s^2")


if __name__ == "__main__":
    main()
