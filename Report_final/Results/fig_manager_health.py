"""fig:res-health. Health of the camera manager and the FLS manager along the true route in seed 5, lap 1 and lap 2.

    python fig_manager_health.py

Each sample of the true route takes the health of the MMCN state it falls in. Thick lines mark states
where the manager judged its sensor unhealthy or the FLS registration degenerate.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

import common as C
import style as S

GOOD, BAD = "#009E73", "#B2182B"
CAMERA_COLOR = {0: GOOD, 1: BAD, 2: "#D55E00"}          # used, lost, rejected by the gyro check
FLS_COLOR = {1: GOOD, 2: "#E69F00", 0: BAD}             # used, degenerate, rejected or missing
ZONE_STRONG = "#dcc28a"                                  # darker than S.ZONE so it shows beside the thick lines


def main():
    gt, rt = C.ground_truth(), C.route()
    run = C.load_seed(C.FIGURE_SEED)
    t = run["mmcn/t"]
    camera, fls = C.health(run, "mmcn")
    state = np.clip(np.searchsorted(t, gt["t"], side="right") - 1, 0, len(t) - 1)
    laps = [(gt["t"] <= rt["lap1_end"], "lap 1"), (gt["t"] >= rt["lap2_start"], "lap 2")]
    managers = [(camera, CAMERA_COLOR, 0, "Camera manager"), (fls, FLS_COLOR, 1, "FLS manager")]

    fig, axs = plt.subplots(2, 2, figsize=(S.WIDTH, 0.86 * S.WIDTH))
    for r, (in_lap, lap_label) in enumerate(laps):
        for c, (code, colors, healthy, title) in enumerate(managers):
            ax = axs[r, c]
            S.cave_walls(ax, color="#d9d9d9")
            for path in S.zone_paths(gt, rt):
                ax.plot(path[:, 0], path[:, 1], color=ZONE_STRONG, lw=10, solid_capstyle="butt", zorder=1)
            xy, k = gt["p"][in_lap, :2], code[state[in_lap]]
            segments = np.stack([xy[:-1], xy[1:]], axis=1)
            ax.add_collection(LineCollection(segments, colors=[colors[v] for v in k[1:]],
                                             linewidths=np.where(k[1:] == healthy, 1.0, 1.9), zorder=3,
                                             capstyle="round"))
            ax.plot(*gt["p"][0, :2], "o", color=S.INK, ms=2.5, zorder=5)
            S.top_view(ax)
            ax.text(0.01, 0.99, lap_label, transform=ax.transAxes, ha="left", va="top", color=S.INK)
            if r == 0:
                ax.set_title(title, loc="center", fontweight="bold", pad=4)
    S.scalebar(axs[1, 0])

    camera_legend = [Line2D([], [], color=CAMERA_COLOR[0], lw=1.2, label="camera used"),
                     Line2D([], [], color=CAMERA_COLOR[1], lw=2, label="camera lost (no tracking)"),
                     Line2D([], [], color=CAMERA_COLOR[2], lw=2, label="camera rejected (gyro check)")]
    fls_legend = [Line2D([], [], color=FLS_COLOR[1], lw=1.2, label="FLS factor used"),
                  Line2D([], [], color=FLS_COLOR[0], lw=2, label="FLS factor rejected or missing"),
                  Line2D([], [], color=FLS_COLOR[2], lw=2, label="FLS degenerate (weak direction left out)")]
    zone_legend = [Line2D([], [], color=ZONE_STRONG, lw=5, label="turbid water")]
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.14, top=0.96, wspace=0.03, hspace=0.08)
    left, right = [(a.get_position().x0 + a.get_position().x1) / 2 for a in axs[1]]
    fig.legend(handles=camera_legend, loc="upper center", frameon=False, bbox_to_anchor=(left, 0.125))
    fig.legend(handles=fls_legend, loc="upper center", frameon=False, bbox_to_anchor=(right, 0.125))
    fig.legend(handles=zone_legend, loc="upper center", frameon=False, bbox_to_anchor=((left + right) / 2, 0.04))
    S.save(fig, "fig_res_health")


if __name__ == "__main__":
    main()
