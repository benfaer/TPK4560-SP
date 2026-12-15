"""fig:res-overlay. Trajectories in the first lap of seed 5, drawn on top of each other.

    python fig_tracks_lap1.py

MMCN, sonar only and IMU + ORB-SLAM3 are the real-time estimates of seed 5, shifted so that they start at the
true start position. SVIn2 is the better of its two runs by the RMS error in lap 1. It leaves the cave
and is cut at the edge of the frame. The grey points are the cave walls at the depth of the vehicle.
"""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import common as C
import style as S


def main():
    gt, rt = C.ground_truth(), C.route()
    run = C.load_seed(C.FIGURE_SEED)
    lap1 = rt["lap1_end"]

    fig, ax = plt.subplots(figsize=(S.WIDTH, 0.82 * S.WIDTH))
    S.cave_walls(ax)
    handles = [Line2D([], [], color="black", lw=1.0, label="ground truth")]
    for name, label in (("mmcn", "MMCN"), ("sonar_only", "Sonar only"), ("imu_orbslam3", "IMU + ORB-SLAM3")):
        t, xy = C.online_track(run, name)
        xy = C.aligned_to_start(t, xy, gt)[t <= lap1]
        ax.plot(xy[:, 0], xy[:, 1], color=S.COLOR[name], lw=0.45, zorder=3 if name == "mmcn" else 2)
        handles.append(Line2D([], [], color=S.COLOR[name], lw=1.0, label=label))
    # SVIn2: the better of its two runs, by the RMS error in lap 1
    lap1_rms = {}
    for version in ("vi", "vi_sonar"):
        t, xy, e = C.svin2(version)
        lap1_rms[version] = C.rms_in_window(t, e, rt["laps"]["lap1"])
    best = min(lap1_rms, key=lap1_rms.get)
    t, xy, _ = C.svin2(best)
    xy = xy[t <= lap1]
    ax.plot(xy[:, 0], xy[:, 1], color=S.COLOR["svin2"], lw=0.45, zorder=2)
    label = {"vi": "SVIn2 VI", "vi_sonar": "SVIn2 VI + sonar"}[best] + ", best of two runs"
    handles.append(Line2D([], [], color=S.COLOR["svin2"], lw=1.0, label=label))

    truth = gt["p"][gt["t"] <= lap1]
    ax.plot(truth[:, 0], truth[:, 1], color="black", lw=0.5, zorder=4)
    ax.plot(*gt["p"][0, :2], "o", color="black", ms=3, zorder=5)
    S.top_view(ax)
    S.scalebar(ax)
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.0), handlelength=2.0)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.07, top=0.99)
    S.save(fig, "fig_res_overlay")


if __name__ == "__main__":
    main()
