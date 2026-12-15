"""fig:res-mean. Horizontal error over time as the mean over the ten seeds, for every estimator.

    python fig_mean_error.py

Each seed has its own noise on the IMU and the AHRS and its own run of ORB-SLAM3. The errors of each seed
are put on a common time grid of 0.5 s before the mean is taken. ORB-SLAM3 alone is averaged over its ten
runs as well. SVIn2 is the mean of its two runs, one visual-inertial and one with the profiling sonar.
The axis is logarithmic.
"""
import warnings

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import common as C
import style as S


def mean_errors(gt):
    grid = np.arange(0.0, float(gt["t"][-1]), 0.5)
    rows = {name: [] for name in ("mmcn", "sonar_only", "mmcn_no_checks", "imu_orbslam3", "orbslam3_alone")}
    for seed in C.SEEDS:
        run = C.load_seed(seed)
        for name in C.ESTIMATORS:
            t, e = C.online_error(run, name, gt)
            rows[name].append(np.interp(grid, t, e, left=np.nan, right=np.nan))
        t, xy, _ = C.orbslam3_alone(seed, gt)
        e = np.linalg.norm(xy - C.truth_xy(gt, t), axis=1)
        rows["orbslam3_alone"].append(np.interp(grid, t, e, left=np.nan, right=np.nan))
    with warnings.catch_warnings():                 # the first grid points come before any estimate
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = {name: np.nanmean(np.array(r), axis=0) for name, r in rows.items()}
    runs = []
    for version in ("vi", "vi_sonar"):
        t, _, e = C.svin2(version)
        runs.append(np.interp(grid, t, e, left=np.nan, right=np.nan))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean["svin2"] = np.nanmean(runs, axis=0)      # the mean of the two SVIn2 runs
    return grid, mean


def main():
    gt, rt = C.ground_truth(), C.route()
    grid, mean = mean_errors(gt)
    lines = [("mmcn", "MMCN", "mmcn"), ("sonar_only", "Sonar only", "sonar_only"),
             ("mmcn_no_checks", "MMCN, no health checks", "mmcn_no_checks"),
             ("imu_orbslam3", "IMU + ORB-SLAM3", "imu_orbslam3"), ("orbslam3_alone", "ORB-SLAM3 alone", "orbslam3_alone"),
             ("svin2", "SVIn2, mean of two runs", "svin2")]

    fig, ax = plt.subplots(figsize=(S.WIDTH, 0.52 * S.WIDTH))
    S.time_axes(ax, rt, C.load_seed(C.FIGURE_SEED)["mmcn/t"][-1])
    ax.set_yscale("log")
    ax.set_ylim(0.05, 600)
    ticks = [0.1, 0.3, 1, 3, 10, 30, 100, 300]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{v:g}" for v in ticks])
    handles = []
    for key, label, color in lines:
        dash = "-"
        ax.plot(grid, np.maximum(mean[key], 0.05), color=S.COLOR[color], lw=0.8, ls=dash,
                zorder=4 if key == "mmcn" else 3)
        handles.append(Line2D([], [], color=S.COLOR[color], lw=1.0, ls=dash, label=label))
    handles += [Patch(color=S.ZONE, label="turbid zones 1–4"),
                Patch(color=S.SMOOTH, alpha=0.3, lw=0, label="smooth, self-similar stretch")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0), handlelength=2.0)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("horizontal error [m] (log)")
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.3, top=0.9)
    S.save(fig, "fig_res_mean")


if __name__ == "__main__":
    main()
