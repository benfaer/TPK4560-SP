"""fig:res-growth. Error added in each passage, for MMCN, sonar only and IMU + ORB-SLAM3.

    python fig_error_added.py

Left, the eight passages through turbid water, where the camera is blind. Middle, the two passages along the
smooth stretch, where the FLS is degenerate. Right, all other stretches of clear water between these places,
where both sensors work (common.passages). The error added is the length of the change of the error vector
from 2 s before to 2 s after a passage. Each dot is one passage in one seed, and the number is the median.
"""
import matplotlib.pyplot as plt
import numpy as np

import common as C
import style as S

ROWS = [("mmcn", "MMCN"), ("sonar_only", "Sonar only"), ("imu_orbslam3", "IMU +\nORB-SLAM3")]
PANELS = [("turbid", "Turbid zones,\ncamera blind", "8 zones"),
          ("stretch", "Smooth stretch,\nFLS degenerate", "2 passages"),
          ("clear", "Clear water,\nboth sensors work", "all other stretches")]


def error_added_by_kind(gt, rt, names):
    """Error added per passage, by variant and kind of passage, over all seeds."""
    places = C.passages(rt, gt)
    out = {name: {kind: [] for kind in places} for name in names}
    for seed in C.SEEDS:
        run = C.load_seed(seed)
        for name in names:
            t, ev = C.error_vector(run, name, gt)
            for kind, spans in places.items():
                out[name][kind] += [C.error_added(t, ev, a, b) for a, b in spans]
    return out


def main():
    gt, rt = C.ground_truth(), C.route()
    added = error_added_by_kind(gt, rt, [name for name, _ in ROWS])
    fig, axs = plt.subplots(1, 3, figsize=(S.WIDTH, 0.42 * S.WIDTH), sharey=True)
    rng = np.random.default_rng(2)
    for ax, (kind, title, count) in zip(axs, PANELS):
        for i, (name, _) in enumerate(ROWS):
            v = np.array(added[name][kind])
            color = S.COLOR[name]
            ax.boxplot([v], positions=[i], widths=0.55, whis=(0, 100), showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor="white", edgecolor=color, lw=0.9),
                       medianprops=dict(color=color, lw=1.6),
                       whiskerprops=dict(color=color, lw=0.8), capprops=dict(color=color, lw=0.8))
            ax.scatter(i + rng.uniform(-0.17, 0.17, len(v)), v, s=4, color=S.INK, alpha=0.45, lw=0, zorder=4)
            ax.text(i + 0.33, np.median(v), f"{np.median(v):.2f}", va="center", ha="left", fontsize=6.3, color=S.INK)
        ax.set_xticks(range(len(ROWS)))
        ax.set_xticklabels([label for _, label in ROWS], fontsize=6.6)
        ax.tick_params(axis="x", length=0)
        ax.set_title(title, loc="center", fontweight="bold", pad=4)
        ax.text(0.5, -0.27, f"{count} × 10 seeds", transform=ax.transAxes, ha="center", fontsize=6.3, color=S.INK2)
        ax.set_yscale("log")
        ax.grid(axis="y", color=S.GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.set_xlim(-0.6, len(ROWS) - 0.2)
    yt = [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10]
    axs[0].set_yticks(yt)
    axs[0].set_yticklabels([f"{v:g}" for v in yt])
    axs[0].set_ylim(0.015, 15)
    axs[0].set_ylabel("error added [m] (log)")
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.25, top=0.86, wspace=0.06)
    S.save(fig, "fig_res_growth")


if __name__ == "__main__":
    main()
