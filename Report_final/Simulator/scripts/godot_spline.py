"""
The pose spline of the Godot simulator (addons/uuv_simulator/Tools and dataclasses/Spline/pose_spline.gd),
reproduced in Python, plus the frame conversions used for the cave scene.

Godot: X, Y up, Z.  World (ours): x = Godot X, y = Godot Z, z = down = -Godot Y.
The vehicle's local axes in Godot: +X forward, +Y up, +Z right, so body FRD = (X, Z, -Y) locally.

keypoints file rows: t, X, Y, Z, ex, ey, ez   (Godot position; Euler angles, Godot YXZ order:
Basis = Ry(ey) Rx(ex) Rz(ez), as Quaternion.from_euler)
sample(t): position = Vector3.cubic_interpolate (Catmull-Rom on the neighbouring keys),
rotation = slerp between the two keys.
"""

from __future__ import annotations

import numpy as np

M_WG = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])     # world -> Godot:  g = M w
M_GW = M_WG.T


def rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def euler_yxz(B):
    """Godot Basis.get_euler(YXZ) for B = Ry(y) Rx(x) Rz(z)."""
    x = np.arcsin(np.clip(-B[1, 2], -1, 1))
    y = np.arctan2(B[0, 2], B[2, 2])
    z = np.arctan2(B[1, 0], B[1, 1])
    return np.array([x, y, z])


def from_euler_yxz(e):
    return ry(e[1]) @ rx(e[0]) @ rz(e[2])


def R_wb_to_godot_basis(R_wb):
    """Body FRD -> world rotation  ->  Godot node basis (columns = local X, Y, Z in Godot)."""
    f, r, d = R_wb[:, 0], R_wb[:, 1], R_wb[:, 2]
    return np.column_stack([M_WG @ f, -(M_WG @ d), M_WG @ r])


def godot_basis_to_R_wb(B):
    X, Y, Z = B[:, 0], B[:, 1], B[:, 2]
    return np.column_stack([M_GW @ X, M_GW @ Z, -(M_GW @ Y)])


# -------------------------------------------------------------------- quaternions (w, x, y, z)
def mat2quat(R):
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def quat2mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def slerp(q1, q2, u):
    """Godot Quaternion.slerp (takes the short way)."""
    c = float(np.dot(q1, q2))
    if c < 0:
        q2, c = -q2, -c
    if 1 - c > 1e-6:
        om = np.arccos(np.clip(c, -1, 1))
        s = np.sin(om)
        a, b = np.sin((1 - u) * om) / s, np.sin(u * om) / s
    else:
        a, b = 1 - u, u
    q = a * q1 + b * q2
    return q / np.linalg.norm(q)


def cubic(p0, p1, p2, p3, u):
    """Godot Vector3.cubic_interpolate(b=p2, pre_a=p0, post_b=p3, weight=u) from p1."""
    u2, u3 = u * u, u * u * u
    return 0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u2
                  + (-p0 + 3 * p1 - 3 * p2 + p3) * u3)


class GodotSpline:
    def __init__(self, path):
        a = np.loadtxt(path, delimiter=",")
        self.t, self.P = a[:, 0], a[:, 1:4]
        self.Q = np.array([mat2quat(from_euler_yxz(e)) for e in a[:, 4:7]])

    def sample(self, t):
        """Godot position (3,) and basis (3,3) at time t."""
        T, n = self.t, len(self.t)
        if t <= T[0]:
            return self.P[0].copy(), quat2mat(self.Q[0])
        if t >= T[-1]:
            return self.P[-1].copy(), quat2mat(self.Q[-1])
        i = int(np.searchsorted(T, t, side="left")) - 1
        i = max(i, 0)
        while T[i + 1] < t:
            i += 1
        u = (t - T[i]) / (T[i + 1] - T[i])
        i0, i1, i2, i3 = max(i - 1, 0), i, i + 1, min(i + 2, n - 1)
        p = cubic(self.P[i0], self.P[i1], self.P[i2], self.P[i3], u)
        return p, quat2mat(slerp(self.Q[i1], self.Q[i2], u))

    def world(self, t, lever=(0.0, 0.0, 0.0)):
        """World position (of a point at `lever` in body FRD) and R_wb at time t."""
        p, B = self.sample(t)
        R = godot_basis_to_R_wb(B)
        return M_GW @ p + R @ np.asarray(lever, float), R
