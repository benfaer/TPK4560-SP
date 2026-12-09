"""fig:res-tracks. Trajectories of both laps in seed 5 for MMCN, sonar only and IMU + ORB-SLAM3, one panel each.

    python fig_tracks_both_laps.py

The estimates are real-time estimates, shifted so that they start at the true start position. The track of MMCN is
dark where the camera manager adds factors and light where only the FLS and the IMU carry the estimate.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

import common as C
import style as S

CAMERA_USED, CAMERA_NOT_USED = "#0072B2", "#8cc3e6"


def main():
    gt, rt = C.ground_truth(), C.route()
    run = C.load_seed(C.FIGURE_SEED)
    camera, _ = C.health(run, "mmcn")
    panels = [("mmcn", "MMCN"), ("sonar_only", "Sonar only (IMU + FLS)"), ("imu_orbslam3", "IMU + ORB-SLAM3")]

    fig, axs = plt.subplots(1, 3, figsize=(S.WIDTH, 0.33 * S.WIDTH))
    for ax, (name, title) in zip(axs, panels):
        for path in S.zone_paths(gt, rt):
            ax.plot(path[:, 0], path[:, 1], color=S.ZONE, lw=7, solid_capstyle="butt", zorder=0)
        ax.plot(gt["p"][:, 0], gt["p"][:, 1], color=S.TRUTH, lw=0.7, zorder=1)
        ax.plot(*gt["p"][0, :2], "o", color=S.INK, ms=2.5, zorder=5)
        t, xy = C.online_track(run, name)
        xy = C.aligned_to_start(t, xy, gt)
        if name == "mmcn":
            segments = np.stack([xy[:-1], xy[1:]], axis=1)
            colors = [CAMERA_USED if c == 0 else CAMERA_NOT_USED for c in camera[1:]]
            ax.add_collection(LineCollection(segments, colors=colors, linewidths=1.1, zorder=3, capstyle="round"))
        else:
            ax.plot(xy[:, 0], xy[:, 1], color=S.COLOR[name], lw=0.9, zorder=3)
        S.top_view(ax, xlim=(-6, 52), ylim=(-21, 24))
        ax.set_title(title, loc="left", fontweight="bold", pad=2)
    S.scalebar(axs[2])
    handles = [Line2D([], [], color=S.TRUTH, lw=1, label="ground truth"),
               Line2D([], [], color=S.ZONE, lw=5, label="turbid water"),
               Line2D([], [], color=CAMERA_USED, lw=1.4, label="MMCN: camera + FLS"),
               Line2D([], [], color=CAMERA_NOT_USED, lw=1.4, label="MMCN: FLS only")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01), handlelength=1.6)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.1, top=0.92, wspace=0.04)
    S.save(fig, "fig_res_tracks")


if __name__ == "__main__":
    main()
