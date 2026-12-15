"""The inertial backbone: accelerometer preintegration with the AHRS attitude, the attitude itself, the depth
and the navigation track that gives the FLS registration its first guess."""

import numpy as np

from . import config as C
from . import factors as F
from .geometry import rot_ned
from .health import HealthMonitor


class ImuPreintegration:
    """Accelerations rotated with the AHRS attitude and gravity added, summed between two states, with the
    Jacobians of dp and dv with respect to the accelerometer bias.

        a = R f + g,  dv = sum a dt,  dp = sum (dv dt + a dt^2 / 2)
    """

    def __init__(self):
        self.dp, self.dv = np.zeros(3), np.zeros(3)
        self.Jp, self.Jv = np.zeros((3, 3)), np.zeros((3, 3))
        self.T = 0.0

    def add(self, R, f, dt):
        a = R @ f + C.GRAVITY
        self.dp = self.dp + self.dv * dt + 0.5 * a * dt * dt
        self.Jp = self.Jp + self.Jv * dt + 0.5 * R * dt * dt
        self.dv = self.dv + a * dt
        self.Jv = self.Jv + R * dt
        self.T += dt


class Attitude:
    """AHRS roll, pitch and heading (unwrapped), interpolated in time."""

    def __init__(self, ta, rpy):
        self.t = np.asarray(ta, float)
        rpy = np.array(rpy, float)
        rpy[:, 2] = np.unwrap(rpy[:, 2])
        self.rpy = rpy

    def at(self, t):
        return np.array([np.interp(t, self.t, self.rpy[:, i]) for i in range(3)])

    def R(self, t):
        return rot_ned(*self.at(t))

    def yaw(self, t):
        return float(np.interp(t, self.t, self.rpy[:, 2]))


class NavigationTrack:
    """A continuous track in the AHRS frame, integrated from the IMU with the newest bias and velocity of the
    estimate. Its velocity is reset to the estimate at every state, its position never jumps. The FLS manager
    uses it only for the first guess of each registration."""

    def __init__(self, att):
        self.att = att
        self.t, self.p = [0.0], [np.zeros(3)]
        self._ta = self._pa = None

    def push(self, t, p):
        self.t.append(t)
        self.p.append(p.copy())
        self._ta = None

    def _arr(self):
        if self._ta is None:
            self._ta, self._pa = np.array(self.t), np.array(self.p)
        return self._ta, self._pa

    def pos(self, t):
        ta, pa = self._arr()
        return np.array([np.interp(t, ta, pa[:, 0]), np.interp(t, ta, pa[:, 1])])

    def yaw(self, t):
        return self.att.yaw(t)


class DepthManager:
    """The newest depth as a factor on z at every state. The sigma grows if the depth is old."""

    def __init__(self):
        b = C.BACKBONE
        self.sigma, self.max_age, self.growth = b["depth_sigma"], b["depth_max_age"], b["depth_stale_growth"]
        self.t, self.d = None, None
        self.mon = HealthMonitor("depth", 2.0, 0.5, 1.0)

    def on_depth(self, t, d):
        self.t, self.d = t, float(d)

    def at_state(self, est, k, t):
        from .estimator import X
        if self.t is None:
            return
        age = t - self.t
        self.mon.update(t, age > self.max_age, f"depth {age:.1f} s old")
        sigma = self.sigma + self.growth * max(age - self.max_age, 0.0)
        est.sm.add(F.depth(X(k), self.d, sigma), "depth")
