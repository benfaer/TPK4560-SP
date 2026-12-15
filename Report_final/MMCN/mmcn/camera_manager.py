"""The camera manager: the relative motion of ORB-SLAM3 (stereo-inertial) between keyframes 1 s apart.

A keyframe is bad when ORB-SLAM3 does not report state OK, when it tracks fewer than 30 map points, or when its
turn over the last 10 s of the segment disagrees with the gyro. The bad keyframes drive the health monitor.
A factor is only added between two consecutive good keyframes in the same segment while the camera is healthy.
A segment is a run of consecutive images that ORB-SLAM3 tracks with state OK in the same map.

With checks=False (MMCN without health checks) every keyframe at which ORB-SLAM3 reports state OK is used.
"""

import numpy as np

from . import config as C
from . import factors as F
from .geometry import wrap
from .health import HealthMonitor

STATE_OK = 2


def _T(R, p):
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = p
    return M


def _quat_R(q):  # x, y, z, w
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class CameraManager:
    def __init__(self, orb, att, gyro=None, checks=True):
        """orb: data.load_orbslam3. att: backbone.Attitude. gyro: (t, angular rate) of the IMU, None for no gyro check."""
        c = C.CAMERA
        self.t, self.state = orb["t"], orb["state"].astype(int)
        self.n, self.map = orb["n_tracked"].astype(int), orb["map_id"].astype(int)
        brk = np.r_[True, (self.state[1:] != STATE_OK) | (self.state[:-1] != STATE_OK) | (self.map[1:] != self.map[:-1])]
        self.seg = np.cumsum(brk)                          # segment number of every image
        T_cb = np.linalg.inv(_T(C.R_BC, C.P_BC))
        self.Twb = [_T(_quat_R(q), p) @ T_cb for q, p in zip(
            np.column_stack([orb["qx"], orb["qy"], orb["qz"], orb["qw"]]),
            np.column_stack([orb["tx"], orb["ty"], orb["tz"]]))]
        self.att = att
        self.kf_dt, self.max_dt, self.min_tracked = c["kf_dt"], c["max_dt"], c["min_tracked"]
        self.sigma_t, self.sigma_rel, self.sigma_th = c["sigma_t"], c["sigma_rel"], np.radians(c["sigma_th_deg"])
        self.mon = HealthMonitor("camera", c["health_window"], c["health_bad_frac"], c["health_recover"])
        self.checks = checks
        self.n_kf_all = self.n_kf = self.n_fac = 0         # keyframes, keyframes used, factors
        self.last = None                                   # (k, t, image index) of the previous keyframe used
        self.t_last = -np.inf
        self.records = []
        self.gate_log = []                                 # (t, span, residual deg, sigma deg, ok)
        self.gate_window, self.gyro_nd, self.gyro_b0 = c["gate_window"], c["gyro_nd"], c["gyro_b0"]
        self.gyro = None
        if gyro is not None and checks:
            from scipy.spatial.transform import Rotation as Rot
            from scipy.stats import norm
            tg, wg = gyro
            dt = np.diff(tg, append=tg[-1])
            rv = wg * dt[:, None]
            q = np.empty((len(tg), 4))
            cur = Rot.identity()
            inc = Rot.from_rotvec(rv)
            q[0] = cur.as_quat()
            for i in range(len(tg) - 1):                   # body orientation from the raw gyro, from the start
                cur = cur * inc[i]
                q[i + 1] = cur.as_quat()
            self.gyro = (tg, Rot.from_quat(q))
            self.gyro_turned = np.r_[0.0, np.cumsum(np.abs(rv[:-1, 2]))]     # angle turned about z so far
            self.gate_z = float(norm.ppf(0.5 + c["gate_p"] / 2))            # 2.58

    # ------------------------------------------------------------------ checks
    def _gyro_check(self, i):
        """Does the turn of ORB-SLAM3 over the last 10 s of the segment agree with the raw gyro?"""
        if self.gyro is None:
            return True, ""
        t1 = self.t[i]
        j = int(np.searchsorted(self.t, t1 - self.gate_window))
        while j < i and self.seg[j] != self.seg[i]:
            j += 1
        span = t1 - self.t[j]
        if span < self.kf_dt:
            return True, ""                                # the segment is too short to test
        Ro = (np.linalg.inv(self.Twb[j]) @ self.Twb[i])[:3, :3]
        tg, Rg = self.gyro
        a, b = int(np.searchsorted(tg, self.t[j])), int(np.searchsorted(tg, t1))
        Rgr = (Rg[min(a, len(tg) - 1)].inv() * Rg[min(b, len(tg) - 1)]).as_matrix()
        E = Ro.T @ Rgr
        e = np.arctan2(E[1, 0], E[0, 0])                   # heading part of the difference
        turned = abs(self.gyro_turned[min(b, len(tg) - 1)] - self.gyro_turned[min(a, len(tg) - 1)])
        sig = np.sqrt((self.gyro_b0 * span) ** 2 + self.gyro_nd ** 2 * span + self.sigma_th ** 2
                      + (self.sigma_rel * turned) ** 2)
        ok = abs(e) <= self.gate_z * sig
        self.gate_log.append((t1, span, np.degrees(e), np.degrees(sig), ok))
        return ok, "" if ok else f"heading {np.degrees(e):.1f} deg off the gyro over {span:.0f} s"

    def _frame(self, t):
        i = int(np.argmin(np.abs(self.t - t)))
        return i if abs(self.t[i] - t) <= self.max_dt else None

    def _good(self, i):
        if i is None:
            return False, "no image"
        if self.state[i] != STATE_OK:
            return False, f"tracking state {self.state[i]}"
        if not self.checks:
            return True, ""
        if self.n[i] < self.min_tracked:
            return False, f"{self.n[i]} tracked points"
        return self._gyro_check(i)

    # ------------------------------------------------------------------ at every state
    def at_state(self, est, k, t):
        from .estimator import H, X
        if t - self.t_last < self.kf_dt:
            return
        self.t_last = t
        self.n_kf_all += 1
        i = self._frame(t)
        ok, why = self._good(i)
        self.mon.update(t, not ok, why)
        healthy = ok and (not self.checks or self.mon.healthy)
        if not healthy:
            self.records.append(dict(t=t, ok=False, why=why or "recovering"))
            self.last = None
            return
        self.n_kf += 1
        same_segment = self.last is not None and self.seg[self.last[2]] == self.seg[i]
        if not same_segment:
            self.records.append(dict(t=t, ok=True, factor=False, n=int(self.n[i])))   # starts a new chain
        else:
            kj, tj, j = self.last
            Tr = np.linalg.inv(self.Twb[j]) @ self.Twb[i]          # body j -> body i
            d_b = Tr[:3, 3]
            dyaw = np.arctan2(Tr[1, 0], Tr[0, 0])
            fj, fi = float(self.t[j]), float(self.t[i])            # image times
            d = self.att.R(fj) @ d_b                               # translation in the AHRS frame at j
            s = self.sigma_t + self.sigma_rel * np.linalg.norm(d)
            est.sm.add(F.relative(X(kj), X(k), H(kj), 1.0 * d, F.robust(F.iso(3, s))), "camera")
            m = wrap(dyaw - (self.att.yaw(fi) - self.att.yaw(fj)))
            est.sm.add(F.heading(H(kj), H(k), m, F.robust(F.iso(1, self.sigma_th))), "camera")
            self.n_fac += 1
            self.records.append(dict(t=t, ok=True, factor=True, d=float(np.linalg.norm(d)), n=int(self.n[i]),
                                     tj=tj, dyaw=float(dyaw)))
        self.last = (k, t, i)

    def why_codes(self):
        """Per keyframe: 0 used, 1 bad by the data of ORB-SLAM3, 2 bad by the gyro check, 3 recovering."""
        return np.array([0 if q["ok"] else 2 if q.get("why", "").startswith("heading")
                         else 3 if q.get("why", "") in ("", "recovering") else 1 for q in self.records])
