"""Conventions and small geometry for the field of view of a Minecraft screenshot.

Yaw + = turned right, pitch + = looking down, FOV is vertical, as in Minecraft:
focal length in pixels f = (height / 2) / tan(fov / 2).
"""

import numpy as np


def f_of(fov_deg, height):
    return height / 2 / np.tan(np.radians(fov_deg) / 2)


def fov_of(f, height):
    return float(np.degrees(2 * np.arctan(height / 2 / f)))


def axes_in_camera(yaw, pitch):
    """The three world axes as seen from the camera (rows), for arrays of yaw and pitch (rad).
    Camera x is right, y down, z forward; the world's y is down."""
    yaw, pitch = np.asarray(yaw, float), np.asarray(pitch, float)
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    z = np.zeros_like(cy)
    # C = Ry(yaw) Rx(-pitch); world axis k in camera coordinates is row k of C
    return np.stack([np.stack([cy, -sy * sp, sy * cp], -1),
                     np.stack([z, cp, sp], -1),
                     np.stack([-sy, -cy * sp, cy * cp], -1)], -2)
