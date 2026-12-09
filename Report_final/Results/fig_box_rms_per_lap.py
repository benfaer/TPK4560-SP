"""fig:res-box. RMS horizontal error per lap over the ten seeds, for the four variants of MMCN.

    python fig_box_rms_per_lap.py

Each dot is one seed. The boxes show the median and the quartiles, and the whiskers the smallest and largest
value. The first box of each pair is lap 1 and the filled box lap 2. The axis is logarithmic.
"""
import matplotlib.pyplot as plt
import numpy as np

import common as C
import style as S

ROWS = [("mmcn", "MMCN"), ("sonar_only", "Sonar only"), ("imu_orbslam3", "IMU + ORB-SLAM3"),
        ("mmcn_no_checks", "No health checks")]


def rms_per_lap(gt, rt):
    """RMS error of the real-time estimate per variant, lap and seed."""
    out = {name: {"lap1": [], "lap2": []} for name, _ in ROWS}
    for seed in C.SEEDS:
        run = C.load_seed(seed)
        for name, _ in ROWS:
            t, e = C.online_error(run, name, gt)
            for lap in ("lap1", "lap2"):
                out[name][lap].append(C.rms_in_window(t, e, rt["laps"][lap]))
    return out


def main():
    gt, rt = C.ground_truth(), C.route()
    rms = rms_per_lap(gt, rt)
    fig, ax = plt.subplots(figsize=(S.WIDTH, 0.4 * S.WIDTH))
    rng = np.random.default_rng(1)
    ticks, tick_labels = [], []
    for i, (name, label) in enumerate(ROWS):
        color = S.COLOR[name]
        for j, lap in enumerate(("lap1", "lap2")):
            v = np.array(rms[name][lap])
            x = i * 3 + j
            ax.boxplot([v], positions=[x], widths=0.6, whis=(0, 100), showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor="white" if j == 0 else color, edgecolor=color, lw=0.9),
                       medianprops=dict(color=S.INK if j == 1 else color, lw=1.3),
                       whiskerprops=dict(color=color, lw=0.8), capprops=dict(color=color, lw=0.8))
            ax.scatter(x + rng.uniform(-0.18, 0.18, len(v)), v, s=5, color=S.INK, alpha=0.55, lw=0, zorder=4)
            ticks.append(x)
            tick_labels.append(f"lap {j + 1}")
        ax.text(i * 3 + 0.5, 1.0, label, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontweight="bold")
    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_labels)
    ax.tick_params(axis="x", length=0)
    ax.set_yscale("log")
    yt = [0.5, 1, 2, 5, 10, 20]
    ax.set_yticks(yt)
    ax.set_yticklabels([f"{v:g}" for v in yt])
    ax.set_ylabel("RMS horizontal error [m] (log)")
    ax.grid(axis="y", color=S.GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xlim(-0.8, len(ROWS) * 3 - 1.2)
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.1, top=0.9)
    S.save(fig, "fig_res_box")


if __name__ == "__main__":
    main()
