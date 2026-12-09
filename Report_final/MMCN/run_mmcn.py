#!/usr/bin/env python3
"""Run MMCN and its variants on one seed of a simulator run.

    python3 run_mmcn.py <run folder> --seed 3 --imu <run>/seeds/imu_s3.csv --orbslam3 <orbslam3 log of seed 3> \
        --out results/seed3

Variants (--variants, comma separated, default all four):
    mmcn            the full method: backbone, camera manager and FLS manager, all checks
    mmcn_no_checks  both managers without health checks
    sonar_only      backbone and FLS manager
    imu_orbslam3    backbone and camera manager

Writes <out>.npz with, for each variant v:
    v/t            state times (s)
    v/x_online     real-time estimate, the newest state right after its update (x, y, z in m)
    v/x_smoothed   smoothed estimate, the value of each state when it left the 20 s window
    v/psi          estimated heading offset (rad)
    v/yaw_ahrs     AHRS heading at each state (rad); the heading in the world is yaw_ahrs + psi
    v/cam_t, v/cam_ok, v/cam_why   camera keyframes, whether they were used, and why not
                   (0 used, 1 bad by the data of ORB-SLAM3, 2 bad by the gyro check, 3 recovering)
    v/fls_rec      FLS registrations: (t_a, t_b, accepted 1 / rejected 0, degenerate 1 / 0)
and <out>.json with the RMS, end and maximum error of the real-time estimate and the factor counts.
The FLS points are computed once from the images and saved in <out folder>/fls_points.npz (--fls-points).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from mmcn import data
from mmcn.backbone import Attitude
from mmcn.camera_manager import CameraManager
from mmcn.estimator import MMCN
from mmcn.fls_detector import load_points
from mmcn.fls_manager import FlsManager

VARIANTS = dict(                     # (camera, FLS, checks)
    mmcn=(True, True, True),
    mmcn_no_checks=(True, True, False),
    sonar_only=(False, True, True),
    imu_orbslam3=(True, False, True),
)


def errors(t, x, truth):
    """Horizontal error of an estimate, with the truth shifted to the same start."""
    p = np.column_stack([np.interp(t, truth["t"], truth["p"][:, i]) for i in range(2)])
    p = p - p[0] + x[0, :2]
    return np.linalg.norm(x[:, :2] - p, axis=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="simulator run folder")
    ap.add_argument("--seed", type=int, default=0, help="seed of the simulated AHRS")
    ap.add_argument("--imu", default=None, help="IMU log of the seed (default <run>/imu.csv)")
    ap.add_argument("--orbslam3", default=None, help="ORB-SLAM3 pose log of the seed (needed by the camera manager)")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--fls-range", type=float, default=9.0, help="m, range of the FLS images")
    ap.add_argument("--fls-points", default=None, help="cache of the FLS points (default <out folder>/fls_points.npz)")
    ap.add_argument("--out", required=True, help="output path without extension")
    a = ap.parse_args()

    run, out = Path(a.run), Path(a.out)
    truth = data.load_truth(run)
    att = Attitude(*data.make_ahrs(truth, a.seed))
    depth = data.load_depth(run, truth)
    imu, gyro = data.load_imu(Path(a.imu) if a.imu else run / "imu.csv")
    t0 = max(truth["t"][0], att.t[0], imu[0][0])
    x0 = np.array([np.interp(t0, truth["t"], truth["p"][:, j]) for j in range(3)])
    orb = data.load_orbslam3(a.orbslam3) if a.orbslam3 else None
    fls = None

    res, summary = {}, {}
    for v in a.variants.split(","):
        use_cam, use_fls, checks = VARIANTS[v]
        if use_cam and orb is None:
            sys.exit(f"{v} needs --orbslam3")
        if use_fls and fls is None:
            c0 = time.time()
            fls = load_points(run, a.fls_range, a.fls_points or out.parent / "fls_points.npz")
            print(f"FLS points: {len(fls[0])} frames, {time.time() - c0:.0f} s")
        est = MMCN(att, depth, imu)
        cam = CameraManager(orb, att, gyro if checks else None, checks=checks) if use_cam else None
        flm = FlsManager(fls, est.nav, checks=checks) if use_fls else None
        est.managers = [m for m in (cam, flm) if m is not None]
        c0 = time.time()
        r = est.run(x0, t0)
        e = errors(r["t"], r["x_online"], truth)
        summary[v] = dict(rms=float(np.sqrt(np.mean(e ** 2))), end=float(e[-1]), max=float(e.max()),
                          factors=r["factors"], seconds=round(time.time() - c0, 1),
                          cam_keyframes=cam.n_kf_all if cam else None, cam_used=cam.n_kf if cam else None,
                          cam_factors=cam.n_fac if cam else None, fls_factors=flm.n_odo if flm else None,
                          fls_rejected=sum(q["kind"] == "odo-rejected" for q in flm.records) if flm else None)
        print(v.ljust(15), json.dumps(summary[v]))
        res[f"{v}/t"], res[f"{v}/x_online"], res[f"{v}/x_smoothed"] = r["t"], r["x_online"], r["x_smoothed"]
        res[f"{v}/psi"] = r["psi"]
        res[f"{v}/yaw_ahrs"] = np.array([att.yaw(tt) for tt in r["t"]])
        if cam:
            res[f"{v}/cam_t"] = np.array([q["t"] for q in cam.records])
            res[f"{v}/cam_ok"] = np.array([q["ok"] for q in cam.records])
            res[f"{v}/cam_why"] = cam.why_codes()
        if flm:
            kinds = {"odo": 1, "odo-rejected": 0}
            res[f"{v}/fls_rec"] = np.array([(q["ta"], q["tb"], kinds[q["kind"]], float(q.get("degenerate", False)))
                                            for q in flm.records], float).reshape(-1, 4)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out) + ".npz", **res)
    Path(str(out) + ".json").write_text(json.dumps(summary, indent=1))
    Path(str(out) + "_args.json").write_text(json.dumps(dict(vars(a), argv=sys.argv), indent=1))
    print("wrote", str(out) + ".npz")


if __name__ == "__main__":
    main()
