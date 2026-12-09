"""Seed 7, MMCN with and without health checks: the trajectory from above and the horizontal error over time.

    python fig_seed7_no_health_checks.py

Both estimates are real-time estimates, shifted so that they start at the true start position. From 340 s to
470 s ORB-SLAM3 tracks in a map with the wrong scale. Without health checks these keyframes are added, and
that part of the track is drawn in red. The grey points are the cave walls at the depth of the vehicle.
"""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import common as C
import style as S

SEED = 7
WRONG_SCALE = (340.0, 470.0)          # s, ORB-SLAM3 tracks in a map with the wrong scale
RED, RED_ZONE = "#CC3333", "#f8e1e1"


def main():
    gt, rt = C.ground_truth(), C.route()
    run = C.load_seed(SEED)
    a, b = WRONG_SCALE

    fig, (ax, ae) = plt.subplots(1, 2, figsize=(S.WIDTH, 0.54 * S.WIDTH), gridspec_kw=dict(width_ratios=[1.25, 1]))

    # trajectory from above
    S.cave_walls(ax)
    ax.plot(gt["p"][:, 0], gt["p"][:, 1], color="black", lw=0.7, zorder=4)
    for name in ("mmcn_no_checks", "mmcn"):
        t, xy = C.online_track(run, name)
        xy = C.aligned_to_start(t, xy, gt)
        ax.plot(xy[:, 0], xy[:, 1], color=S.COLOR[name], lw=0.7, zorder=3)
        if name == "mmcn_no_checks":
            w = (t >= a) & (t <= b)
            ax.plot(xy[w, 0], xy[w, 1], color=RED, lw=1.1, zorder=5)
    ax.set_aspect("equal")
    ax.axis("off")
    x0, x1 = ax.get_xlim()
    y0, _ = ax.get_ylim()
    S.scalebar(ax, x=x0 + 0.4 * (x1 - x0), y=y0 + 0.12 * (ax.get_ylim()[1] - y0))

    # error over time, log scale
    for za, zb in rt["turbid"].values():
        ae.axvspan(za, zb, color=S.ZONE, lw=0, zorder=0)
    ae.axvspan(a, b, color=RED_ZONE, lw=0, zorder=0)
    for name in ("mmcn_no_checks", "mmcn"):
        t, e = C.online_error(run, name, gt)
        ae.plot(t, e, color=S.COLOR[name], lw=0.8, zorder=3)
    ae.set_yscale("log")
    ae.set_ylim(0.1, 60)
    ae.set_yticks([0.1, 0.3, 1, 3, 10, 30])
    ae.set_yticklabels(["0.1", "0.3", "1", "3", "10", "30"])
    ae.set_xlim(0, run["mmcn/t"][-1])
    ae.grid(axis="y", color=S.GRID, lw=0.5)
    ae.set_axisbelow(True)
    ae.set_xlabel("time [s]")
    ae.set_ylabel("horizontal error [m] (log)")

    handles = [Line2D([], [], color="black", lw=1.0, label="ground truth"),
               Line2D([], [], color=S.COLOR["mmcn"], lw=1.0, label="MMCN"),
               Line2D([], [], color=S.COLOR["mmcn_no_checks"], lw=1.0, label="MMCN, no health checks"),
               Line2D([], [], color=RED, lw=1.4, label="no checks, 340–470 s, ORB-SLAM3 map with wrong scale"),
               Patch(color=S.ZONE, label="turbid zones")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0), handlelength=2.0)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.25, top=0.98, wspace=0.18)
    S.save(fig, "fig_seed7_no_health_checks")


if __name__ == "__main__":
    main()
