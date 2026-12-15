"""Loading the logs and computing the errors used in the results chapter.

Every number and figure in this package is computed from the files in data/ with the functions below.
The horizontal error is the distance in the horizontal plane between an estimate and the ground truth
at the same time. The results use the real-time estimate of each state, which is the state right after
its own update, so it is what the vehicle would know at that time.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "output"

SEEDS = list(range(10))
FIGURE_SEED = 5          # the seed used for figures of a single run, closest to the median by RMS error

# The four variants of MMCN, all run once per seed, with their names in the report.
ESTIMATORS = {
    "mmcn": "MMCN",
    "mmcn_no_checks": "MMCN, no health checks",
    "sonar_only": "Sonar only",
    "imu_orbslam3": "IMU + ORB-SLAM3",
}


# ----------------------------------------------------------------------------- route and ground truth
def route():
    """Lap windows, turbid zones and smooth-stretch passes, in seconds from the start of the run."""
    r = json.loads((DATA / "route.json").read_text())
    lap2 = r["lap_starts"][1]
    lap1_end = lap2 - r["turn_duration"]              # the vehicle turns in chamber A between the laps
    return dict(
        laps={"lap1": (0.0, lap1_end), "lap2": (lap2, np.inf), "all": (0.0, np.inf)},
        lap1_end=lap1_end, lap2_start=lap2,
        turbid=r["turbid_zones"],                     # name -> (start, end), both laps
        stretch=list(r["smooth_stretch"].values()),  # one pass per lap
    )


def ground_truth():
    """Ground truth of the body origin: time [s], position x, y, z [m] and heading [rad]."""
    g = np.load(DATA / "ground_truth.npz")
    return dict(t=g["t"], p=g["p"], yaw=g["yaw"])


def truth_xy(gt, t):
    """True horizontal position at the times t."""
    return np.column_stack([np.interp(t, gt["t"], gt["p"][:, k]) for k in range(2)])


# ----------------------------------------------------------------------------- estimator logs
def load_seed(seed):
    """The log of one seed, with all four MMCN variants."""
    return dict(np.load(DATA / "estimator_runs" / f"seed{seed}.npz"))


def online_track(run, name):
    """Times and real-time horizontal positions of one variant."""
    return run[f"{name}/t"], run[f"{name}/x_online"][:, :2]


def online_error(run, name, gt):
    """Times and horizontal error of the real-time estimate of one variant."""
    t, xy = online_track(run, name)
    return t, np.linalg.norm(xy - truth_xy(gt, t), axis=1)


def rms_in_window(t, e, window):
    """RMS of the error e over the samples with window[0] <= t <= window[1]."""
    a, b = window
    m = (t >= a) & (t <= b)
    return float(np.sqrt(np.mean(e[m] ** 2)))


def aligned_to_start(t, xy, gt):
    """Shift a track so that it starts at the true start position. Used for drawing the tracks only."""
    return xy - xy[0] + truth_xy(gt, t[:1])[0]


# ----------------------------------------------------------------------------- SVIn2
def svin2(version, realtime_settings=False):
    """SVIn2, one run, version 'vi' (visual-inertial) or 'vi_sonar' (with the profiling sonar).

    The runs in the results use no time limit on the optimisation, SVIn2's contrast enhancement (CLAHE) and a
    detection threshold of 30, chosen once from SVIn2's own underwater configurations. The depth sensor is off.
    With realtime_settings=True the function loads the first runs instead, made with the authors' real-time
    settings. The text compares the two.

    The track is already rotated and shifted so that it starts at the true pose. Its truth is the
    position of the pressure sensor, which is where SVIn2's estimate is evaluated.
    """
    folder = DATA / "svin2" / ("realtime_settings" if realtime_settings else "")
    z = np.load(folder / f"svin2_{version}.npz")
    t, xy = z["t"], z["x"][:, :2]
    return t, xy, np.linalg.norm(xy - z["truth"][:, :2], axis=1)


# ----------------------------------------------------------------------------- ORB-SLAM3 alone
R_BODY_CAM = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)     # left camera in the body frame
P_BODY_CAM = np.array([0.159, 0.0447, 0.0])


def _pose(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def _quat_to_R(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def orbslam3_alone(seed, gt, v_max=0.35, w_max_deg=22.6):
    """The track that ORB-SLAM3 gives on its own, from its pose log for one seed.

    The track chains ORB-SLAM3's relative motion between tracked frames in the same map. When ORB-SLAM3
    starts a new map, the new map has no relation to the old one, so the track holds its last pose and
    goes on from there. A step larger than the vehicle can move (twice its top speed and turn rate, plus
    0.1 m and 5 degrees) comes from ORB-SLAM3 moving its whole map. It is treated like a new map and left
    out, which favours ORB-SLAM3. The track starts at the true pose. Returns times, positions, number of jumps.
    """
    a = np.genfromtxt(DATA / "orbslam3" / f"seed{seed}.csv", delimiter=",", names=True)
    T_cam_body = np.linalg.inv(_pose(R_BODY_CAM, P_BODY_CAM))
    T_world_body = [_pose(_quat_to_R(r["qx"], r["qy"], r["qz"], r["qw"]), [r["tx"], r["ty"], r["tz"]]) @ T_cam_body
                    for r in a]
    t, state, map_id = a["t"], a["state"].astype(int), a["map_id"].astype(int)
    tracked = np.where(state == 2)[0]
    i0 = tracked[0]
    p = truth_xy(gt, t[i0:i0 + 1])[0]
    yaw = float(gt["yaw"][np.argmin(abs(gt["t"] - t[i0]))])
    out_t, out_p, last, jumps = [t[i0]], [p.copy()], i0, 0
    for i in tracked[1:]:
        if map_id[i] == map_id[last]:
            T_rel = np.linalg.inv(T_world_body[last]) @ T_world_body[i]
            dt = t[i] - t[last]
            dyaw = float(np.arctan2(T_rel[1, 0], T_rel[0, 0]))
            if (np.linalg.norm(T_rel[:3, 3]) > 0.1 + 2 * v_max * dt
                    or abs(np.degrees(dyaw)) > 5 + 2 * w_max_deg * dt):
                jumps += 1
            else:
                c, s = np.cos(yaw), np.sin(yaw)
                p = p + np.array([[c, -s], [s, c]]) @ T_rel[:2, 3]
                yaw += dyaw
        last = i
        out_t.append(t[i])
        out_p.append(p.copy())
    return np.array(out_t), np.array(out_p), jumps


# ----------------------------------------------------------------------------- health of the managers
def health(run, name="mmcn"):
    """Health of the two managers at each state of one variant.

    The camera log gives a reason for each unhealthy keyframe: 1 ORB-SLAM3 itself (lost, few points), 2 the gyro
    check, 3 recovering. The camera counts as used at a state if the newest keyframe is at most 1.5 s old and healthy.

    camera: 0 used, 1 lost (ORB-SLAM3 not tracking), 2 rejected by the gyro check
    fls:    1 factor used, 2 registration degenerate (weak direction left out), 0 no factor
    """
    t = run[f"{name}/t"]
    cam_t, cam_ok, cam_why = run[f"{name}/cam_t"], run[f"{name}/cam_ok"].astype(bool), run[f"{name}/cam_why"]
    fls_rec = run[f"{name}/fls_rec"]   # per FLS registration: t_from, t_to, accepted (1) or rejected (0), degenerate (1) or not (0)
    cam = np.zeros(len(t), int)
    fls = np.zeros(len(t), int)
    for i, ti in enumerate(t):
        j = np.searchsorted(cam_t, ti, side="right") - 1          # the newest camera keyframe
        if not (j >= 0 and ti - cam_t[j] <= 1.5 and cam_ok[j]):
            why = cam_why[j] if j >= 0 else 1
            while why == 3 and j > 0:          # 3 = recovering after a failure, use the reason before it
                j -= 1
                why = cam_why[j]
            cam[i] = 2 if why == 2 else 1
        used = fls_rec[(fls_rec[:, 2] == 1) & (fls_rec[:, 0] <= ti + 1e-6) & (fls_rec[:, 1] >= ti - 1e-6)]
        fls[i] = 0 if len(used) == 0 else (2 if used[:, 3].any() else 1)
    return cam, fls


def place_of(t, rt):
    """'turbid', 'stretch' or 'clear' for each time t."""
    def inside(spans):
        return np.any([(t >= a) & (t <= b) for a, b in spans], axis=0)
    return np.where(inside(rt["turbid"].values()), "turbid", np.where(inside(rt["stretch"]), "stretch", "clear"))


# ----------------------------------------------------------------------------- heading
def wrap(a):
    """Angle wrapped to [-pi, pi)."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def heading_error_end(run, name, gt):
    """Heading error at the last state, in degrees, of the estimate and of the AHRS alone.

    The estimated heading is the AHRS heading plus the estimated heading offset. Both are compared with the
    true heading at the same time.
    """
    t = run[f"{name}/t"]
    true_yaw = np.interp(t[-1], gt["t"], np.unwrap(gt["yaw"]))
    ahrs = run[f"{name}/yaw_ahrs"][-1]
    estimate = ahrs + run[f"{name}/psi"][-1]
    return float(np.degrees(wrap(estimate - true_yaw))), float(np.degrees(wrap(ahrs - true_yaw)))


# ----------------------------------------------------------------------------- FLS scans and the map
FLS_RANGE, FLS_CELLS, FLS_BEAMS = 9.0, 608, 256          # m, cells along a beam, beams over 120 degrees
FLS_PITCH = np.radians(10.0)                             # the beam points 10 degrees down
FLS_LEVER = np.array([0.09, 0.04])                       # position of the sonar on the vehicle, x forward, y starboard


def fls_scans():
    """The FLS detections of every second frame, as points in the body frame.

    The log holds the row and the column of each cell that SOCA-CFAR kept, after the thinning to one point per
    5 cm square. The row gives the range and the column the bearing, and the point follows from the
    equations of the method chapter. Returns the frame times and one (n, 2) array of points per frame.
    """
    z = np.load(DATA / "fls_detections.npz")
    r = (z["row"] + 0.5) * FLS_RANGE / FLS_CELLS
    bearing = np.radians((z["col"] + 0.5) * 120.0 / FLS_BEAMS - 60.0)
    rh = r * np.cos(FLS_PITCH)
    pts = FLS_LEVER + rh[:, None] * np.column_stack([np.cos(bearing), np.sin(bearing)])
    return z["t"], np.split(pts, np.cumsum(z["n"])[:-1])


def place_scans(scan_t, scans, t, xy, yaw):
    """Put each scan at the pose (xy, yaw) interpolated at its own time. Scans outside t are left out.

    Returns the points in the horizontal plane and the time of each point.
    """
    pts, times = [], []
    for ts, p in zip(scan_t, scans):
        if len(p) == 0 or ts < t[0] or ts > t[-1]:
            continue
        x = np.array([np.interp(ts, t, xy[:, k]) for k in range(2)])
        a = np.interp(ts, t, yaw)
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        pts.append(p @ R.T + x)
        times.append(np.full(len(p), ts))
    return np.vstack(pts), np.concatenate(times)


def cave_walls(gt, share=0.25, seed=0):
    """The cave walls at the depth of the vehicle: the FLS scans of the run placed at the true pose.

    The scans are those within the run of MMCN in the figure seed. A random share of the points is kept,
    which is enough to draw the walls.
    """
    scan_t, scans = fls_scans()
    t = load_seed(FIGURE_SEED)["mmcn/t"]
    inside = (scan_t >= t[0]) & (scan_t <= t[-1])
    walls, _ = place_scans(scan_t[inside], [s for s, k in zip(scans, inside) if k],
                           gt["t"], gt["p"][:, :2], np.unwrap(gt["yaw"]))
    keep = np.random.default_rng(seed).random(len(walls)) < share
    return walls[keep]


# ----------------------------------------------------------------------------- error added in a passage
def error_vector(run, name, gt):
    """Horizontal error vector of the real-time estimate, with the track started at the true start."""
    t, xy = online_track(run, name)
    p = truth_xy(gt, t)
    return t, xy - (p - p[0] + xy[0])


RAMP = 2.0    # s, the ramp of a turbid zone. The error added is taken from RAMP before a passage to RAMP after it.


def passages(rt, gt):
    """Every passage of the run, by kind: 'turbid' (8), 'stretch' (2) and 'clear' (the stretches between them).

    A clear-water passage is the gap between two degraded places, shrunk by 2 RAMP at both ends. Its window
    for the error added then starts where the window of the place before it ends and stops where the next
    one begins. The first starts just after the start of the run and the last ends just before the end.
    Gaps shorter than 5 s are left out.
    """
    degraded = sorted([tuple(v) for v in rt["turbid"].values()] + [tuple(v) for v in rt["stretch"]])
    t_end = float(gt["t"][-1])
    gaps = ([(0.5 - RAMP, degraded[0][0])] + [(degraded[i][1], degraded[i + 1][0]) for i in range(len(degraded) - 1)]
            + [(degraded[-1][1], t_end - 1.0 + RAMP)])
    clear = []
    for i, (end_before, start_next) in enumerate(gaps):
        a = end_before + 2 * RAMP if i else 0.5 + RAMP
        b = start_next - 2 * RAMP if i < len(gaps) - 1 else t_end - 1.0 - RAMP
        if b - a > 5:
            clear.append((a, b))
    return dict(turbid=list(rt["turbid"].values()), stretch=list(rt["stretch"]), clear=clear)


def error_added(t, ev, start, end, margin=RAMP):
    """Error added over a passage: the length of the change of the error vector from margin seconds
    before the passage to margin seconds after it. It is never negative."""
    before = np.array([np.interp(start - margin, t, ev[:, k]) for k in range(2)])
    after = np.array([np.interp(end + margin, t, ev[:, k]) for k in range(2)])
    return float(np.linalg.norm(after - before))
