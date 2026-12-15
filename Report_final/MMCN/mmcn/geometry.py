"""Small rotation helpers."""

import numpy as np


def rz(psi):
    """Rotation about the down axis (3x3)."""
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def drz(psi):
    """d rz / d psi (3x3)."""
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[-s, -c, 0.0], [c, -s, 0.0], [0.0, 0.0, 0.0]])


def rz2(a):
    """Rotation in the horizontal plane (2x2)."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def rot_ned(roll, pitch, yaw):
    """Body to world (north-east-down), ZYX convention."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def rpy_from_R(R):
    """ZYX roll, pitch and yaw from body to world rotations (n, 3, 3)."""
    yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    pitch = -np.arcsin(np.clip(R[:, 2, 0], -1, 1))
    roll = np.arctan2(R[:, 2, 1], R[:, 2, 2])
    return np.column_stack([roll, pitch, yaw])


def wrap(a):
    """Wrap angle(s) to (-pi, pi]."""
    return np.arctan2(np.sin(a), np.cos(a))


def wrap_mod(a):
    """Wrap angle(s) to [-pi, pi). Used by the heading factor and the FLS manager. The two wraps differ only
    exactly at +-pi, and both are kept so that the results of the report are reproduced bit for bit."""
    return (a + np.pi) % (2 * np.pi) - np.pi
