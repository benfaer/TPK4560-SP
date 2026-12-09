"""fig:res-mean-lin. Horizontal error over time as the mean over the ten seeds for MMCN, sonar only and
IMU + ORB-SLAM3, on a linear axis.

    python fig_mean_error_linear.py

The means are the same as in fig_mean_error.py.
"""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import common as C
import style as S
from fig_mean_error import mean_errors


def main():
    gt, rt = C.ground_truth(), C.route()
    grid, mean = mean_errors(gt)
    rows = [("mmcn", "MMCN"), ("sonar_only", "Sonar only"), ("imu_orbslam3", "IMU + ORB-SLAM3")]

    fig, ax = plt.subplots(figsize=(S.WIDTH, 0.45 * S.WIDTH))
    S.time_axes(ax, rt, C.load_seed(C.FIGURE_SEED)["mmcn/t"][-1])
    for name, _ in rows:
        ax.plot(grid, mean[name], color=S.COLOR[name], lw=0.9, zorder=3)
    ax.set_ylim(0, None)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("horizontal error [m]")
    handles = [Line2D([], [], color=S.COLOR[name], lw=1.0, label=label) for name, label in rows]
    handles += [Patch(color=S.ZONE, label="turbid zones 1–4"),
                Patch(color=S.SMOOTH, alpha=0.3, lw=0, label="smooth, self-similar stretch")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0), handlelength=2.0)
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.27, top=0.9)
    S.save(fig, "fig_res_mean_lin")


if __name__ == "__main__":
    main()
