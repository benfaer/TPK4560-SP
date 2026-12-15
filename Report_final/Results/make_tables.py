"""The numbers of the results chapter, computed from the logs in data/.

    python make_tables.py

Writes output/tables.md and prints the same. It holds
  1. the RMS error of each estimator per lap, as the median over the ten seeds with the smallest and
     largest value, and the number of seeds in which MMCN has the lower error (the RMS table of the report)
  2. the share of the states of MMCN in each health state, by the kind of place (the health table)
  3. the error added per passage, in the turbid zones, on the smooth stretch and in clear water (fig:res-growth)
"""
import numpy as np

import common as C


def fmt(values):
    v = np.asarray(values)
    return f"{np.median(v):.2f} [{v.min():.2f}–{v.max():.2f}]"


def rms_table(gt, rt):
    """RMS error of the real-time estimate per seed, estimator and lap."""
    rms = {name: {lap: [] for lap in rt["laps"]} for name in C.ESTIMATORS}
    for seed in C.SEEDS:
        run = C.load_seed(seed)
        for name in C.ESTIMATORS:
            t, e = C.online_error(run, name, gt)
            for lap, window in rt["laps"].items():
                rms[name][lap].append(C.rms_in_window(t, e, window))
    lines = ["## RMS horizontal error of the real-time estimate [m]", "",
             "Median over the ten seeds with the smallest and largest value. The last column counts the seeds "
             "in which MMCN has a lower RMS error over the whole run.", "",
             "| Estimator | Lap 1 | Lap 2 | Whole run | MMCN better |", "|---|---|---|---|---|"]
    mmcn = np.array(rms["mmcn"]["all"])
    for name, label in C.ESTIMATORS.items():
        wins = "–" if name == "mmcn" else f"{int(np.sum(mmcn < np.array(rms[name]['all'])))} of 10"
        lines.append(f"| {label} | {fmt(rms[name]['lap1'])} | {fmt(rms[name]['lap2'])} | {fmt(rms[name]['all'])} | {wins} |")
    for version, label in (("vi", "SVIn2, visual-inertial"), ("vi_sonar", "SVIn2 with sonar")):
        t, _, e = C.svin2(version)
        row = [f"{C.rms_in_window(t, e, rt['laps'][lap]):.1f}" for lap in ("lap1", "lap2", "all")]
        lines.append(f"| {label} | {row[0]} | {row[1]} | {row[2]} | – |")
    lines += ["", "SVIn2 is one run of each version, so it has no range.", "",
              "MMCN better per lap: " + ", ".join(
                  f"{C.ESTIMATORS[n]} {int(np.sum(np.array(rms['mmcn'][lap]) < np.array(rms[n][lap])))} of 10 in {lap}"
                  for n in ("mmcn_no_checks", "sonar_only", "imu_orbslam3") for lap in ("lap1", "lap2")), ""]
    lines += orbslam3_alone_summary(gt, rt)
    return lines


def orbslam3_alone_summary(gt, rt):
    """ORB-SLAM3 alone is left out of the RMS table. This gives its new maps and RMS range over the seeds."""
    new_maps, jumps, rms = [], [], []
    for seed in C.SEEDS:
        log = np.genfromtxt(C.DATA / "orbslam3" / f"seed{seed}.csv", delimiter=",", names=True)
        map_id = log["map_id"][log["state"] == 2]
        new_maps.append(int(np.sum(np.diff(map_id) != 0)))
        t, xy, n = C.orbslam3_alone(seed, gt)
        e = np.linalg.norm(xy - C.truth_xy(gt, t), axis=1)
        jumps.append(n)
        rms += [C.rms_in_window(t, e, rt["laps"][lap]) for lap in ("lap1", "lap2")]
    return [f"ORB-SLAM3 alone starts {min(new_maps)} to {max(new_maps)} new maps per run. Its RMS error per lap "
            f"lies between {min(rms):.1f} m and {max(rms):.1f} m. It also moves its whole map {min(jumps)} to "
            f"{max(jumps)} times per run, and these jumps are left out of its track (common.orbslam3_alone).", ""]


def health_table(rt):
    """Share of the states of MMCN in each health state, over all seeds, by the kind of place."""
    cam, fls, place = [], [], []
    for seed in C.SEEDS:
        run = C.load_seed(seed)
        c, f = C.health(run, "mmcn")
        cam.append(c)
        fls.append(f)
        place.append(C.place_of(run["mmcn/t"], rt))
    cam, fls, place = map(np.concatenate, (cam, fls, place))
    kinds = ("turbid", "stretch", "clear")
    rows = [("Camera used", cam, 0), ("Camera lost", cam, 1), ("Camera rejected by gyro check", cam, 2),
            ("FLS factor used", fls, 1), ("FLS degenerate", fls, 2), ("FLS rejected or missing", fls, 0)]
    lines = ["## Health of the managers by place", "",
             "Share of the states of MMCN in each health state over all ten seeds. Clear water is everything "
             "outside the turbid zones and the smooth stretch.", "",
             "| | Turbid zones | Smooth stretch | Clear water |", "|---|---|---|---|",
             "| Number of states | " + " | ".join(str(int(np.sum(place == k))) for k in kinds) + " |"]
    for label, code, value in rows:
        lines.append(f"| {label} | " + " | ".join(f"{100 * np.mean(code[place == k] == value):.0f} %" for k in kinds) + " |")
    return lines + [""]


def growth_table(gt, rt):
    """Error added per passage: 8 through turbid water, 2 along the smooth stretch and the clear water between."""
    places = C.passages(rt, gt)
    added = {name: {kind: [] for kind in places} for name in C.ESTIMATORS}
    for seed in C.SEEDS:
        run = C.load_seed(seed)
        for name in C.ESTIMATORS:
            t, ev = C.error_vector(run, name, gt)
            for kind, spans in places.items():
                added[name][kind] += [C.error_added(t, ev, a, b) for a, b in spans]
    n = {kind: 10 * len(spans) for kind, spans in places.items()}
    lines = ["## Error added per passage [m]", "",
             "The change of the error vector from 2 s before to 2 s after each passage. Median with the smallest "
             "and largest value over all passages and seeds. Clear water is the stretches between the turbid "
             "zones and the smooth stretch (common.passages).", "",
             f"| Estimator | Turbid zones, {n['turbid']} passages | Smooth stretch, {n['stretch']} passages | "
             f"Clear water, {n['clear']} passages |", "|---|---|---|---|"]
    for name, label in C.ESTIMATORS.items():
        lines.append(f"| {label} | {fmt(added[name]['turbid'])} | {fmt(added[name]['stretch'])} | "
                     f"{fmt(added[name]['clear'])} |")
    return lines + [""]


def main():
    gt, rt = C.ground_truth(), C.route()
    lines = ["# Results computed from the logs", ""]
    lines += rms_table(gt, rt) + health_table(rt) + growth_table(gt, rt)
    C.OUT.mkdir(exist_ok=True)
    (C.OUT / "tables.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
