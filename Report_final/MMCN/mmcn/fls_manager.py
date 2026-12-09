"""The FLS manager: horizontal motion (surge, sway and yaw) from the FLS points between keyframes 2 s apart.

At every keyframe the points are registered with ICP against a local map made of the scans of the last five
keyframes, placed with their current estimates in the frame of the previous keyframe. The first guess comes
from the navigation track of the backbone. A registration is rejected when fewer than 40 points remain, when
less than 30 % of the scan lies within 20 cm of the map, when the median residual is above 3 cm, or when the
depth has changed by more than 1 m. A translation direction that the walls cannot fix (degenerate) is left out.
An accepted registration becomes a translation factor and a heading factor.

With checks=False (MMCN without health checks) every registration that can be computed is added, with a fixed
covariance of 5 cm and 0.5 deg, so a degenerate direction is not left out.
"""

import numpy as np

from . import config as C
from . import factors as F
from .geometry import rz2, wrap_mod
from .registration import icp, information


class FlsManager:
    def __init__(self, fls, nav, checks=True):
        """fls: (t, [points of each frame]) from fls_detector.load_points. nav: backbone.NavigationTrack."""
        c = C.FLS_MANAGER
        self.ft, self.fp = fls
        self.nav = nav
        self.checks = checks
        self.kf_dt, self.max_dt, self.min_points = c["kf_dt"], c["max_dt"], c["min_points"]
        self.submap, self.submap_radius, self.max_dz = c["submap"], c["submap_radius"], c["max_dz"]
        self.submap_max_points = c["submap_max_points"]
        self.sigma, self.corr, self.deg_thr = c["sigma"], c["corr"], c["deg_thr"]
        self.min_overlap, self.min_matches, self.max_median = c["min_overlap"], c["min_matches"], c["max_median"]
        self.t_floor, self.th_floor = c["t_floor"], c["th_floor_deg"]
        self.huber = C.GRAPH["huber"]
        self.kf = []                                   # (k, t, points)
        self.kf_z = {}                                 # depth of each keyframe
        self.records = []                              # one per registration
        self.n_odo = 0

    # ------------------------------------------------------------------ helpers
    def _scan(self, t):
        """The FLS frame nearest the state, if it is close enough and has enough points."""
        i = int(np.argmin(np.abs(self.ft - t)))
        if abs(self.ft[i] - t) > self.max_dt or len(self.fp[i]) < self.min_points:
            return None
        return self.fp[i]

    def _ft(self, t):
        """Time of the FLS frame of the keyframe at state time t (the attitude is taken there)."""
        i = int(np.argmin(np.abs(self.ft - t)))
        return float(self.ft[i]) if abs(self.ft[i] - t) <= self.max_dt else t

    def _pose(self, est, k, t):
        """Estimated (x, y, heading) of state k."""
        from .estimator import H, X
        x = est.sm.value(X(k))
        return np.array([x[0], x[1], self.nav.yaw(t) + float(est.sm.value(H(k))[0])])

    def _local_map(self, est):
        """The scans of the last keyframes within 8 m and 1 m of depth, placed with the current estimate in the
        frame of the previous keyframe, thinned to at most 900 points."""
        kj, tj, Qj = self.kf[-1]
        pj = self._pose(est, kj, tj)
        Rj = rz2(pj[2])
        out = [Qj]
        for ki, ti, Qi in self.kf[-self.submap:-1]:
            pi = self._pose(est, ki, ti)
            if np.linalg.norm(pi[:2] - pj[:2]) > self.submap_radius or abs(self.kf_z[ki] - self.kf_z[kj]) > self.max_dz:
                continue
            W = Qi @ rz2(pi[2]).T + pi[:2]
            out.append((W - pj[:2]) @ Rj)
        Q = np.vstack(out)
        if len(Q) > self.submap_max_points:
            Q = Q[np.linspace(0, len(Q) - 1, self.submap_max_points).astype(int)]
        return Q

    def _accept(self, res):
        if res is None:
            return False, "no match"
        if not self.checks:
            return True, ""
        if res["overlap"] < self.min_overlap or res["n"] < self.min_matches or res["med"] > self.max_median:
            return False, f"poor fit (overlap {res['overlap']:.2f}, n {res['n']}, med {res['med']:.3f})"
        return True, ""

    # ------------------------------------------------------------------ factors
    def _add(self, est, ka, kb, ta, tb, res):
        from .estimator import H, X
        C2, s_th, lam, V = information(res, self.sigma, self.corr, self.deg_thr, self.t_floor, self.th_floor)
        ya = self.nav.yaw(self._ft(ta))                # AHRS heading at the time of the scan
        Ra = rz2(ya)
        Cov = np.eye(3) * 100.0                        # no information on the vertical
        if self.checks:
            Cov[:2, :2] = Ra @ C2 @ Ra.T               # degenerate directions left out
        else:
            Cov[:2, :2] = np.eye(2) * self.t_floor ** 2
            s_th = np.radians(self.th_floor)
        dp = np.r_[Ra @ res["t"], 0.0]
        est.sm.add(F.relative(X(ka), X(kb), H(ka), dp, F.robust(F.cov(Cov), self.huber)), "fls")
        m = wrap_mod(res["theta"] - (self.nav.yaw(self._ft(tb)) - ya))
        est.sm.add(F.heading(H(ka), H(kb), m, F.robust(F.iso(1, s_th), self.huber)), "fls")
        deg = lam <= self.deg_thr
        self.records.append(dict(kind="odo", ta=ta, tb=tb, lam=lam, degenerate=bool(deg.any()), med=res["med"],
                                 s_th=s_th, theta=float(res["theta"]), t=np.asarray(res["t"], float).copy()))
        self.n_odo += 1

    # ------------------------------------------------------------------ at every state
    def at_state(self, est, k, t):
        from .estimator import X
        if self.kf and t - self.kf[-1][1] < self.kf_dt:
            return
        P = self._scan(t)
        if P is None:
            return
        if self.kf and abs(self.kf_z[self.kf[-1][0]] - float(est.sm.value(X(k))[2])) > self.max_dz:
            self.records.append(dict(kind="odo-rejected", ta=self.kf[-1][1], tb=t, why="depth changed"))
        elif self.kf:
            kj, tj, _ = self.kf[-1]
            Q = self._local_map(est)
            pj, pk = self.nav.pos(tj), self.nav.pos(t)
            th0 = self.nav.yaw(t) - self.nav.yaw(tj)
            t0 = rz2(self.nav.yaw(tj)).T @ (pk - pj)
            res = icp(P, Q, th0, t0, self.sigma)
            ok, why = self._accept(res)
            if ok:
                self._add(est, kj, k, tj, t, res)
            else:
                self.records.append(dict(kind="odo-rejected", ta=tj, tb=t, why=why))
        self.kf.append((k, t, P))
        self.kf_z[k] = float(est.sm.value(X(k))[2])
