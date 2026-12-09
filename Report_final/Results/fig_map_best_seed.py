"""fig:res-map. FLS map and smoothed trajectory of MMCN in the first lap of the best seed.

    python fig_map_best_seed.py

The best seed is the one where MMCN has the lowest RMS error over the whole run (seed 3). Every second FLS
frame is placed with the smoothed estimate of MMCN, the position shifted to start at the true start and the
heading given by the AHRS heading plus the estimated heading offset. The grey points are the same scans
placed at the true pose. Half of the red points and 30 % of the grey points are drawn.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import common as C
import style as S

MAP_RED = "#d62728"


def best_seed(gt, rt):
    """The seed with the lowest RMS error of MMCN over the whole run."""
    rms = {s: C.rms_in_window(*C.online_error(C.load_seed(s), "mmcn", gt), rt["laps"]["all"]) for s in C.SEEDS}
    return min(rms, key=rms.get)


def smoothed_pose(run, gt):
    """Times, smoothed horizontal positions shifted to the true start, and estimated headings of MMCN."""
    t = run["mmcn/t"]
    xy = C.aligned_to_start(t, run["mmcn/x_smoothed"][:, :2], gt)
    yaw = run["mmcn/yaw_ahrs"] + run["mmcn/psi"]
    return t, xy, yaw


def main():
    gt, rt = C.ground_truth(), C.route()
    seed = best_seed(gt, rt)
    t, xy, yaw = smoothed_pose(C.load_seed(seed), gt)
    scan_t, scans = C.fls_scans()
    estimated, point_t = C.place_scans(scan_t, scans, t, xy, yaw)
    lap1 = rt["lap1_end"]

    fig, ax = plt.subplots(figsize=(S.WIDTH, 0.78 * S.WIDTH))
    S.cave_walls(ax, color="#b3b3b3", size=0.05, share=0.3)
    rng = np.random.default_rng(0)
    q = estimated[point_t <= lap1]
    q = q[rng.random(len(q)) < 0.5]
    ax.scatter(q[:, 0], q[:, 1], s=0.012, c=MAP_RED, lw=0, rasterized=True, zorder=1)
    g = gt["t"] <= lap1
    ax.plot(gt["p"][g, 0], gt["p"][g, 1], color="black", lw=0.5, zorder=3)
    m = t <= lap1
    ax.plot(xy[m, 0], xy[m, 1], color=S.COLOR["mmcn"], lw=0.7, zorder=4)
    S.top_view(ax)
    S.scalebar(ax)
    handles = [Line2D([], [], color=MAP_RED, marker="o", ls="", ms=2.5, label="FLS map from MMCN's estimate"),
               Line2D([], [], color="#b3b3b3", marker="o", ls="", ms=2.5, label="same scans at the true pose"),
               Line2D([], [], color=S.COLOR["mmcn"], lw=1.0, label="MMCN, smoothed"),
               Line2D([], [], color="black", lw=1.0, label="ground truth")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.07, top=0.99)
    S.save(fig, "fig_res_map", pdf_dpi=600)
    print("best seed", seed)


if __name__ == "__main__":
    main()
