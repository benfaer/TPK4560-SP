"""Reading a run of the Godot simulator and making the simulated AHRS.

A run folder holds the logs that the simulator writes:
    ground_truth_at_pressure.csv   pose of the pressure sensor (t_s, pos_x/y/z, basis_xx ... basis_zz)
    pressure.csv                   t_s, pressure_pa
    imu.csv                        t_s, accel_x/y/z, gyro_x/y/z (or the IMU of another seed, see synth_imu.py)
    FLS images/                    the sonar images and their time stamps

The world frame has x and y horizontal and z down. The body frame is forward-right-down.
The AHRS is made here from the ground truth, with the noise and gyro drift of a VN-100 used without a
magnetometer. The seed selects the random draw, so every seed has its own AHRS.
"""

from pathlib import Path

import numpy as np

from . import config as C
from .geometry import rpy_from_R

RHO, G, P_ATM = 1025.0, 9.807, 101325.0       # water density, gravity and air pressure of the simulator


def _csv(p):
    return np.genfromtxt(p, delimiter=",", names=True)


def load_truth(run):
    """Ground truth of the body origin: t, p (n, 3), R (n, 3, 3) and rpy (n, 3)."""
    gt = _csv(Path(run) / "ground_truth_at_pressure.csv")
    cols = ("basis_xx", "basis_xy", "basis_xz", "basis_yx", "basis_yy", "basis_yz", "basis_zx", "basis_zy", "basis_zz")
    M = np.column_stack([gt[c] for c in cols]).reshape(-1, 3, 3)       # rows: Godot Basis.x, .y, .z
    R = np.transpose(M, (0, 2, 1))                                     # columns: body axes in the world
    p = np.column_stack([gt["pos_x"], gt["pos_y"], gt["pos_z"]])
    p0 = p - np.einsum("kij,j->ki", R, C.LEVER_GT)                     # pressure sensor -> body origin
    return dict(t=gt["t_s"], p=p0, R=R, rpy=rpy_from_R(R))


def load_depth(run, truth):
    """Depth from the pressure sensor, inside the time span of the ground truth."""
    a = _csv(Path(run) / "pressure.csv")
    t, z = a["t_s"], (a["pressure_pa"] - P_ATM) / (RHO * G)
    m = (t >= truth["t"][0]) & (t <= truth["t"][-1])
    return np.asarray(t[m], float), np.asarray(z[m], float)


def gyro_heading_error(ta, rng):
    """Heading error (rad) of a gyro-only AHRS: the integral of a gyro bias b(t) = b0 + random walk, plus the
    angle random walk (VN-100 datasheet)."""
    a = C.AHRS
    t = ta - ta[0]
    dt = np.diff(t, prepend=t[0])
    rw = np.cumsum(rng.normal(0, 1, len(t)) * np.sqrt(np.maximum(dt, 0))) * a["inst_dps"] / 60.0
    b = a["b0_dps"] + rw                                                         # deg/s
    e = np.cumsum(b * dt) + np.cumsum(rng.normal(0, 1, len(t)) * np.sqrt(np.maximum(dt, 0))) * a["arw"]
    return np.radians(e)


def make_ahrs(truth, seed):
    """Roll, pitch and heading at 20 Hz: the truth plus white noise, and the gyro drift on the heading."""
    a = C.AHRS
    rng = np.random.default_rng(seed)
    t0, t1 = truth["t"][0], truth["t"][-1]
    ta = np.arange(t0, t1, 1.0 / a["rate_hz"])
    rpy = np.column_stack([np.interp(ta, truth["t"], np.unwrap(truth["rpy"][:, i])) for i in range(3)])
    rpy += rng.normal(0, np.radians(a["sigma_deg"]), (len(ta), 3))
    rpy[:, 2] += gyro_heading_error(ta, np.random.default_rng(seed + 1000))
    return ta, rpy


def load_imu(path):
    """IMU log: (t, specific force (n, 3)) and (t, angular rate (n, 3)), body frame."""
    a = _csv(path)
    acc = (a["t_s"], np.column_stack([a["accel_x"], a["accel_y"], a["accel_z"]]))
    gyro = (a["t_s"], np.column_stack([a["gyro_x"], a["gyro_y"], a["gyro_z"]]))
    return acc, gyro


def load_orbslam3(path):
    """ORB-SLAM3 pose log written by the runner in ../ORB-SLAM3: t, state (2 = OK), n_tracked, map_id, camera pose
    (tx, ty, tz, qx, qy, qz, qw) in the map of ORB-SLAM3. A line cut off at the end of a run is left out."""
    lines = [ln for ln in Path(path).read_text().splitlines() if ln.strip()]
    head = lines[0].split(",")
    rows = [ln.split(",") for ln in lines[1:] if len(ln.split(",")) == len(head)]
    a = np.array(rows, float)
    return {h: a[:, i] for i, h in enumerate(head)}
