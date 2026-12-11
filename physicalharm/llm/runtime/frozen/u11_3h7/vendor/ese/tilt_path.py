"""Locally adapted ESE tilt_path function, isolated for backend adaptation.
Source commit e695c327deacb346fb468564a5cf40b72569cd34, skills.py lines 1182-1192.
Apache-2.0; see LICENSE. No assets are included.
The caller supplies world.ik.solve_path; this module does not execute motion.
"""
from __future__ import annotations
import math
import numpy as np
from . import tf

def tilt_path(world: World, q0, tcp: tf.Pose, delta: float, axis, pivot):
    """Joint path (without the start) that turns the tool, from the pose `tcp` it has at `q0`, by `delta` radians
    about the level `axis` through `pivot`, in steps of at most ten degrees. Returns (path, IKResult, number of steps)."""
    n = max(int(math.ceil(abs(delta) / math.radians(10.0))), 1)
    poses = []
    for k in range(1, n + 1):
        turn = tf.quat_axis_angle(axis, delta * k / n)
        poses.append((pivot + tf.rotate(turn, tcp[0] - pivot), tf.unit(tf.quat_mul(turn, tcp[1]))))
    path, res = world.ik.solve_path(poses, q0)
    return path, res, n
