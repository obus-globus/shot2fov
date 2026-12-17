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
    # C = Ry(yaw) Rx(-pitch); world axis k in camera coordinates is row k of C
    C = np.zeros(np.broadcast_shapes(cy.shape, cp.shape) + (3, 3))
    C[..., 0, 0], C[..., 0, 1], C[..., 0, 2] = cy, -sy * sp, sy * cp
    C[..., 1, 1], C[..., 1, 2] = cp, sp
    C[..., 2, 0], C[..., 2, 1], C[..., 2, 2] = -sy, -cy * sp, cy * cp
    return C
