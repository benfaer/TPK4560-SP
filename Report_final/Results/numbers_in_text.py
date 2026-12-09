"""The numbers in the running text of the results chapter that are not in a table, computed from the logs.

    python numbers_in_text.py

Writes output/numbers.md and prints the same. The numbers come in the order of the chapter. The tables
themselves are made by make_tables.py.
"""
import warnings

import numpy as np

import common as C
from fig_map_best_seed import best_seed, smoothed_pose
from fig_mean_error import mean_errors


def rng(v, digits=2):
    v = np.asarray(v, float)
    return f"{np.median(v):.{digits}f} in median, from {v.min():.{digits}f} to {v.max():.{digits}f}"


def overall(gt, rt):
    out = ["## Overall accuracy", ""]
    p, t = gt["p"][:, :2], gt["t"]
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    lap1 = np.interp(rt["lap1_end"], t, s)
    lap2 = s[-1] - np.interp(rt["lap2_start"], t, s)
    out.append(f"- Length of the route: lap 1 {lap1:.1f} m, lap 2 {lap2:.1f} m, whole run {s[-1]:.1f} m.")
    ends = [C.online_error(C.load_seed(k), "mmcn", gt)[1][-1] for k in C.SEEDS]
    out.append(f"- Error of MMCN at the end of the run: {rng(ends)} m, which is {100 * np.median(ends) / s[-1]:.2f} % "
               f"of the distance travelled.")
    for version, label in (("vi", "visual-inertial"), ("vi_sonar", "with sonar")):
        tt, _, e = C.svin2(version, realtime_settings=True)
        out.append(f"- SVIn2 {label} with the authors' real-time settings: RMS {C.rms_in_window(tt, e, rt['laps']['all']):.1f} m "
                   f"over the whole run.")
    out.append("- ORB-SLAM3 alone: the number of new maps and its RMS error per lap are given under the RMS table "
               "in tables.md.")
    out.append("")
    return out


def over_time(gt, rt):
    out = ["## Error over time and from lap 1 to lap 2", ""]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        grid, mean = mean_errors(gt)
    names = list(mean)
    A = np.array([mean[n] for n in names])
    ok = np.all(np.isfinite(A), axis=0)
    lowest = np.argmin(A[:, ok], axis=0)
    label = dict(C.ESTIMATORS, orbslam3_alone="ORB-SLAM3 alone", svin2="SVIn2, mean of two runs")
    shares = ", ".join(f"{label[names[i]]} {100 * np.mean(lowest == i):.0f} %"
                       for i in np.unique(lowest))
    out.append(f"- Share of the run where each estimator has the lowest mean error: {shares}.")
    io = mean["imu_orbslam3"][ok]
    out.append(f"- Mean error of IMU + ORB-SLAM3: between 5 m and 6 m in {100 * np.mean((io >= 5) & (io <= 6)):.0f} % "
               f"of the run, median {np.median(io):.2f} m.")
    late = grid >= 300
    out.append(f"- From 300 s on, the lowest mean error of ORB-SLAM3 alone is {np.nanmin(mean['orbslam3_alone'][late]):.1f} m "
               f"and of the mean of the two SVIn2 runs {np.nanmin(mean['svin2'][late]):.1f} m.")
    out.append("- Mean error at the start and end of each turbid zone, and how much it falls in the 20 s after it [m]:")
    out.append("")
    out.append("| Zone | IMU + ORB-SLAM3 start → end | falls after | MMCN change | Sonar only change |")
    out.append("|---|---|---|---|---|")
    for zone, (a, b) in rt["turbid"].items():
        at = {n: (np.interp(a, grid, mean[n]), np.interp(b, grid, mean[n])) for n in ("imu_orbslam3", "mmcn", "sonar_only")}
        after = (grid >= b) & (grid <= b + 20)
        fall = at["imu_orbslam3"][1] - np.nanmin(mean["imu_orbslam3"][after])
        out.append(f"| {zone} | {at['imu_orbslam3'][0]:.2f} → {at['imu_orbslam3'][1]:.2f} | {fall:.2f} | "
                   f"{at['mmcn'][1] - at['mmcn'][0]:+.2f} | {at['sonar_only'][1] - at['sonar_only'][0]:+.2f} |")
    out.append("")
    rises = []
    for k in C.SEEDS:
        t, e = C.online_error(C.load_seed(k), "mmcn", gt)
        rises.append(e[-1] - np.interp(t[-1] - 60.0, t, e))
    rises = np.array(rises)
    out.append(f"- Change of the error of MMCN over the last minute: it rises in {np.sum(rises > 0)} of 10 seeds, by "
               f"{rises[rises > 0].min():.2f} m to {rises.max():.2f} m. Seed {C.FIGURE_SEED}: {rises[C.FIGURE_SEED]:.2f} m.")
    est, ahrs = zip(*[C.heading_error_end(C.load_seed(k), "mmcn", gt) for k in C.SEEDS])
    est, ahrs = np.array(est), np.array(ahrs)
    out.append(f"- Heading error of MMCN at the end: {rng(np.abs(est), 1)} degrees. Signs: "
               f"{', '.join(f'{v:+.1f}' for v in est)}.")
    out.append(f"- Heading error of the AHRS alone at the end: from {np.abs(ahrs).min():.1f} to {np.abs(ahrs).max():.1f} "
               f"degrees. MMCN ends further from the true heading than the AHRS in {np.sum(np.abs(est) > np.abs(ahrs))} of 10 seeds.")
    worst = float(np.max(np.abs(est)))
    out.append(f"- A heading error of {worst:.1f} degrees over a straight stretch of 22 m gives "
               f"{22 * np.sin(np.radians(worst)):.1f} m.")
    out.append("")
    return out


def map_seed(gt, rt):
    out = ["## Map from the best seed", ""]
    seed = best_seed(gt, rt)
    run = C.load_seed(seed)
    t, e = C.online_error(run, "mmcn", gt)
    out.append(f"- Best seed: {seed}, RMS {C.rms_in_window(t, e, rt['laps']['lap1']):.2f} m in lap 1 and "
               f"{C.rms_in_window(t, e, rt['laps']['lap2']):.2f} m in lap 2.")
    ts, xy, _ = smoothed_pose(run, gt)
    d = np.linalg.norm(xy - C.truth_xy(gt, ts), axis=1)
    m = ts <= rt["lap1_end"]
    i = np.argmax(np.where(m, d, -1))
    zone = [z for z, (a, b) in rt["turbid"].items() if a <= ts[i] <= b]
    where = f"in turbid zone '{zone[0]}'" if zone else "outside the turbid zones"
    out += [f"- Largest distance between the smoothed track and the truth in lap 1: {d[i]:.2f} m, at {ts[i]:.0f} s, "
            f"{where}.", ""]
    return out


def degraded(gt, rt):
    out = ["## Results in degraded conditions", ""]
    places = C.passages(rt, gt)
    turbid = places["turbid"]

    def inside(t, spans):
        return np.any([(t >= a) & (t <= b) for a, b in spans], axis=0)

    shrink, fls_zone, n_zone, rejected, kf_used = [], [], 0, [], []
    for k in C.SEEDS:
        run = C.load_seed(k)
        t, ev = C.error_vector(run, "imu_orbslam3", gt)
        for a, b in places["clear"]:
            before = np.linalg.norm([np.interp(a - C.RAMP, t, ev[:, j]) for j in range(2)])
            after = np.linalg.norm([np.interp(b + C.RAMP, t, ev[:, j]) for j in range(2)])
            shrink.append(after < before)
        t = run["mmcn/t"]
        cam, fls = C.health(run, "mmcn")
        z = inside(t, turbid)
        n_zone += int(z.sum())
        fls_zone.append(fls[z])
        rejected += list(t[(cam == 2) & ~z])
        ct = run["mmcn_no_checks/cam_t"]
        kf_used += list(run["mmcn_no_checks/cam_ok"].astype(bool)[inside(ct, turbid)])
    fls_zone = np.concatenate(fls_zone)
    rejected = np.array(rejected)
    after_zone = np.any([(rejected > b) & (rejected <= b + 20) for _, b in turbid], axis=0)
    out += [f"- IMU + ORB-SLAM3: its error shrinks in {100 * np.mean(shrink):.0f} % of the clear-water passages.",
            f"- Turbid zones: {n_zone} states of MMCN. FLS factor used in {100 * np.mean(fls_zone == 1):.1f} %, "
            f"degenerate in {int(np.sum(fls_zone == 2))} states.",
            f"- Gyro-check rejections outside the turbid zones: {len(rejected)} states. {100 * np.mean(after_zone):.0f} % "
            f"within 20 s after a zone, {100 * np.mean(rejected <= 30):.0f} % in the first 30 s of the run.",
            f"- Without health checks, {100 * np.mean(kf_used):.0f} % of the camera keyframes in the turbid zones were used."]
    run = C.load_seed(C.FIGURE_SEED)
    a, b = rt["stretch"][1]
    t, ev = C.error_vector(run, "sonar_only", gt)
    t2, ev2 = C.error_vector(run, "mmcn", gt)
    out += [f"- Seed {C.FIGURE_SEED} on the smooth stretch in lap 2 ({a:.0f}–{b:.0f} s): sonar only adds "
            f"{C.error_added(t, ev, a, b):.2f} m, MMCN {C.error_added(t2, ev2, a, b):.2f} m.", ""]
    return out


def main():
    gt, rt = C.ground_truth(), C.route()
    lines = ["# Numbers in the text of the results chapter", "",
             "Computed from the logs in data/. The tables are in tables.md.", ""]
    lines += overall(gt, rt) + over_time(gt, rt) + map_seed(gt, rt) + degraded(gt, rt)
    C.OUT.mkdir(exist_ok=True)
    (C.OUT / "numbers.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
