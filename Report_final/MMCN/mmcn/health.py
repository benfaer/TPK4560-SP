"""Health state of a manager, the same state machine for every manager.

    healthy    -> unhealthy   when the share of bad measurements in the last `window` seconds exceeds bad_frac
    unhealthy  -> recovering  at the first good measurement
    recovering -> healthy     when no bad measurement has been seen for `recover` seconds
    recovering -> unhealthy   at a bad measurement
"""

from collections import deque

import numpy as np

HEALTHY, UNHEALTHY, RECOVERING = "healthy", "unhealthy", "recovering"


class HealthMonitor:
    def __init__(self, name, window, bad_frac, recover):
        self.name = name
        self.window, self.bad_frac, self.recover = window, bad_frac, recover
        self.hist = deque()
        self.state = HEALTHY
        self.t_last_bad = -np.inf
        self.changes = []                         # (t, new state, reason)

    @property
    def healthy(self):
        return self.state == HEALTHY

    def update(self, t, bad, reason=""):
        self.hist.append((t, bad))
        while self.hist and t - self.hist[0][0] > self.window:
            self.hist.popleft()
        if bad:
            self.t_last_bad = t
        frac = sum(b for _, b in self.hist) / len(self.hist)
        new = self.state
        if self.state == HEALTHY and frac > self.bad_frac:
            new = UNHEALTHY
        elif self.state == UNHEALTHY and not bad:
            new = RECOVERING
        elif self.state == RECOVERING:
            if bad:
                new = UNHEALTHY
            elif t - self.t_last_bad >= self.recover:
                new = HEALTHY
        if new != self.state:
            self.state = new
            self.changes.append((float(t), new, reason if new == UNHEALTHY else ""))
        return self.state == HEALTHY
