"""The main loop of MMCN.

A new state is created every 0.5 s. It holds the position x (world, z down), the velocity v (AHRS frame), the
accelerometer bias b (body), the heading offset psi (added to the AHRS heading to give the heading in the world)
and its drift rate g. Between two states the IMU is preintegrated with the AHRS attitude. Then the depth and the
managers add their factors, and the fixed-lag smoother updates the estimate.

Two estimates are kept. The real-time estimate is the newest state right after its update (x_online). The
smoothed estimate of a state is its value when it leaves the 20 s window (x_smoothed).
"""

import time

import gtsam
import numpy as np

from . import config as C
from . import factors as F
from .backbone import DepthManager, ImuPreintegration, NavigationTrack
from .geometry import rz
from .smoother import Smoother


def X(k): return gtsam.symbol("x", int(k))      # position
def V(k): return gtsam.symbol("v", int(k))      # velocity
def A(k): return gtsam.symbol("a", int(k))      # accelerometer bias
def H(k): return gtsam.symbol("h", int(k))      # heading offset psi
def G(k): return gtsam.symbol("g", int(k))      # drift rate of psi


class MMCN:
    def __init__(self, att, depth, imu, managers=()):
        """att: backbone.Attitude. depth: (t, z). imu: (t, specific force). managers: objects with at_state(est, k, t)."""
        g, b = C.GRAPH, C.BACKBONE
        self.att, self.imu, self.dep = att, imu, depth
        self.sm = Smoother(g["lag"], g["relin_threshold"], g["relin_skip"], g["factorization"])
        self.depth = DepthManager()
        self.managers = [m for m in managers if m is not None]
        self.kf_dt = g["kf_dt"]
        q_att = (9.807 * np.radians(b["att_sigma_deg"])) ** 2 / b["att_hz"]
        self.q = b["accel_nd"] ** 2 + q_att            # PSD of the acceleration error per axis
        self.b = b
        self.nav = NavigationTrack(att)

    def run(self, x0, t0):
        b, sm = self.b, self.sm
        ti, f = self.imu
        di = 0
        dt_, dz_ = self.dep
        while di < len(dt_) and dt_[di] <= t0:
            self.depth.on_depth(dt_[di], dz_[di])
            di += 1
        # ---- first state and its priors
        k, tk = 0, t0
        sm.insert(X(0), x0, t0)
        sm.add(gtsam.PriorFactorPoint3(X(0), np.asarray(x0, float), F.diag([b["x0_sigma_xy"], b["x0_sigma_xy"], b["depth_sigma"]])), "prior")
        sm.insert(V(0), np.zeros(3), t0)
        sm.add(gtsam.PriorFactorVector(V(0), np.zeros(3), F.iso(3, b["v0_sigma"])), "prior")
        sm.insert(A(0), np.zeros(3), t0)
        sm.add(gtsam.PriorFactorVector(A(0), np.zeros(3), F.iso(3, b["bias_prior"])), "prior")
        sm.insert(H(0), [0.0], t0)
        sm.add(gtsam.PriorFactorVector(H(0), np.zeros(1), F.iso(1, np.radians(b["psi_fixed_deg"]))), "prior")
        sm.insert(G(0), [0.0], t0)
        sm.add(gtsam.PriorFactorVector(G(0), np.zeros(1), F.iso(1, np.radians(b["drift_prior_dps"]))), "prior")
        self.depth.at_state(self, 0, t0)
        sm.update(t0)
        out_t, nav_p, nav_v = [t0], np.zeros(3), np.zeros(3)
        online = [np.asarray(x0, float).copy()]
        self.nav.t, self.nav.p = [t0], [nav_p.copy()]
        pre = ImuPreintegration()
        i = int(np.searchsorted(ti, t0, side="right"))
        t_prev = t0
        while i < len(ti):
            t = ti[i]
            while di < len(dt_) and dt_[di] <= t:
                self.depth.on_depth(dt_[di], dz_[di])
                di += 1
            dt = t - t_prev
            R = self.att.R(t_prev)
            pre.add(R, f[i - 1] if i > 0 else f[i], dt)
            # navigation track (AHRS frame), integrated with the newest bias
            b_now = sm.value(A(k))
            a_nav = R @ (f[i - 1] - b_now) + C.GRAVITY
            nav_p = nav_p + nav_v * dt + 0.5 * a_nav * dt * dt
            nav_v = nav_v + a_nav * dt
            if i % b["nav_every"] == 0:
                self.nav.push(t, nav_p)
            t_prev = t
            i += 1
            if t - tk < self.kf_dt:
                continue
            # ---- new state
            ka, kb = k, k + 1
            xa, va, ba = sm.value(X(ka)), sm.value(V(ka)), sm.value(A(ka))
            psi = float(sm.value(H(ka))[0])
            T = pre.T
            sm.insert(X(kb), xa + rz(psi) @ (va * T + pre.dp - pre.Jp @ ba), t)
            sm.insert(V(kb), va + pre.dv - pre.Jv @ ba, t)
            sm.insert(A(kb), ba, t)
            sm.add(F.imu(X(ka), X(kb), V(ka), V(kb), H(ka), A(ka), pre, F.imu_noise(T, self.q)), "imu")
            sm.add(F.rw(A(ka), A(kb), F.iso(3, b["accel_rw"] * np.sqrt(T))), "bias")
            s_psi = F.iso(1, np.radians(b["psi_rw_deg"]) * np.sqrt(T))
            g_a = sm.value(G(ka))
            sm.insert(H(kb), [psi + g_a[0] * T], t)
            sm.insert(G(kb), g_a, t)
            sm.add(F.psi_drift(H(ka), H(kb), G(ka), T, s_psi), "heading")
            sm.add(F.rw(G(ka), G(kb), F.iso(1, np.radians(b["drift_rw_dps"]) * np.sqrt(T))), "drift")
            k, tk = kb, t
            self.depth.at_state(self, k, t)
            for mg in self.managers:
                mg.at_state(self, k, t)
            sm.update(t)
            out_t.append(t)
            online.append(sm.value(X(k)).copy())               # what the vehicle knew at t
            nav_v = sm.value(V(k)).copy()                       # correct the velocity of the track, not its position
            pre = ImuPreintegration()
        sm.finalize()
        n = k + 1
        return dict(t=np.array(out_t), x_online=np.array(online),
                    x_smoothed=np.array([sm.value(X(j)) for j in range(n)]),
                    psi=np.array([sm.value(H(j))[0] for j in range(n)]),
                    factors=dict(sm.counts), ms=np.array(sm.times_ms))
