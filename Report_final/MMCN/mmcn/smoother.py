"""The fixed-lag smoother (GTSAM IncrementalFixedLagSmoother).

States older than the lag are marginalised. Their information stays as a prior on the states that remain,
and they are never corrected again, so the cost of an update stays bounded.

    add(factor, sensor)    buffer a factor (sensor: the name it is counted under)
    insert(key, value, t)  buffer a new variable with its time
    update(t)              solve
    value(key)             the newest value; a marginalised state keeps the value it had when it left the
                           window, which is its smoothed value
"""

import time

import gtsam
import numpy as np


class Smoother:
    def __init__(self, lag, relin_threshold=0.01, relin_skip=1, factorization="QR"):
        p = gtsam.ISAM2Params()
        p.setRelinearizeThreshold(relin_threshold)
        p.relinearizeSkip = int(relin_skip)
        p.setFactorization(str(factorization).upper())
        p.findUnusedFactorSlots = True            # required by the fixed-lag smoother
        self.lag = float(lag)
        self.s = gtsam.IncrementalFixedLagSmoother(self.lag, p)
        self._g = gtsam.NonlinearFactorGraph()
        self._v = gtsam.Values()
        self._ts = {}
        self.est = gtsam.Values()
        self.last = {}                            # key -> value, kept after marginalisation
        self.counts = {}                          # sensor -> number of factors
        self.times_ms = []
        self.t_now = -np.inf

    def add(self, factor, sensor=""):
        self._g.add(factor)
        self.counts[sensor] = self.counts.get(sensor, 0) + 1

    def insert(self, key, value, t):
        self._v.insert(key, np.asarray(value, float))
        self._ts[key] = float(t)

    def update(self, t):
        self.t_now = max(self.t_now, float(t))
        if self._g.size() == 0 and self._v.size() == 0:
            return self.est
        t0 = time.perf_counter()
        self.s.update(self._g, self._v, dict(self._ts))
        self._g, self._v, self._ts = gtsam.NonlinearFactorGraph(), gtsam.Values(), {}
        self.est = self.s.calculateEstimate()
        for key in self.est.keys():
            if self.est.exists(key):
                self.last[key] = self._get(self.est, key)
        self.times_ms.append((time.perf_counter() - t0) * 1e3)
        return self.est

    def finalize(self):
        self.update(self.t_now)

    @staticmethod
    def _get(values, key):
        c = chr(gtsam.Symbol(key).chr())
        return np.asarray(values.atPoint3(key) if c == "x" else values.atVector(key), float)

    def value(self, key):
        if self._v.exists(key):
            return self._get(self._v, key)
        if key in self.last:
            return self.last[key]
        raise KeyError(gtsam.Symbol(key).string())
