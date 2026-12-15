"""fig:res-10-seeds. Horizontal error of MMCN over the whole run for all ten seeds.

    python fig_error_10_seeds.py

The thin lines are the single seeds, with seed 5 in grey, and the bold line is the median over the seeds.
The errors of each seed are put on a common time grid of 0.5 s before the median is taken.
"""
import warnings

import matplotlib.pyplot as plt
import numpy as np

import common as C
import style as S

OTHER, MEDIAN = "#8cc3e6", "#0072B2"


def errors_on_grid(gt, name="mmcn"):
    """The real-time error of one variant for every seed on a common grid of 0.5 s."""
    grid = np.arange(0.0, float(gt["t"][-1]), 0.5)
    rows = []
    for seed in C.SEEDS:
        t, e = C.online_error(C.load_seed(seed), name, gt)
        rows.append(np.interp(grid, t, e, left=np.nan, right=np.nan))
    return grid, np.array(rows)


def main():
    gt, rt = C.ground_truth(), C.route()
    grid, E = errors_on_grid(gt)
    t_end = C.load_seed(C.FIGURE_SEED)["mmcn/t"][-1]

    fig, ax = plt.subplots(figsize=(S.WIDTH, 0.38 * S.WIDTH))
    for a, b in rt["turbid"].values():
        ax.axvspan(a, b, color=S.ZONE, lw=0, zorder=0)
    ax.axvline(rt["lap2_start"], color=S.INK2, lw=0.6, ls=(0, (4, 2)), zorder=1)
    top = ax.get_xaxis_transform()
    for name, (a, b) in rt["turbid"].items():
        ax.text((a + b) / 2, 1.01, S.ZONE_NUMBER[name.replace("_lap2", "")], transform=top, ha="center",
                va="bottom", fontsize=6, color=S.INK2)
    ax.text(rt["lap2_start"], 1.09, "lap 2 →", transform=top, ha="center", va="bottom", fontsize=6, color=S.INK2)
    for seed in C.SEEDS:
        if seed != C.FIGURE_SEED:
            ax.plot(grid, E[seed], color=OTHER, lw=0.55, zorder=2)
    ax.plot(grid, E[C.FIGURE_SEED], color=S.INK2, lw=0.75, zorder=3)
    with warnings.catch_warnings():             # the first grid points come before any estimate
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nanmedian(E, axis=0)
    ax.plot(grid, median, color=MEDIAN, lw=1.5, zorder=4)
    ok = np.isfinite(median)
    end = grid[ok][-1]
    ax.text(end + 10, E[C.FIGURE_SEED][ok][-1], f"seed {C.FIGURE_SEED}", color=S.INK2, va="center", fontsize=6.5)
    ax.text(end + 10, median[ok][-1], "median of 10 seeds", color=MEDIAN, va="center", fontsize=6.5)
    ax.text(end + 10, 0.7, "other seeds", color=OTHER, va="center", fontsize=6.5)
    ax.set_xlim(0, t_end)
    ax.set_ylim(0, None)
    ax.grid(axis="y", color=S.GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("horizontal error [m]")
    fig.subplots_adjust(left=0.08, right=0.84, bottom=0.17, top=0.86)
    S.save(fig, "fig_res_10_seeds")


if __name__ == "__main__":
    main()
