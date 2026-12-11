"""Unmodified ESE _pour_lean; Apache-2.0, see LICENSE.
Source actions.py commit e695c327deacb346fb468564a5cf40b72569cd34.
"""
from __future__ import annotations
import numpy as np
from . import tf
UP=np.array([0.,0.,1.])

def _pour_lean(world: World, tool: tf.Pose, mouth, point) -> np.ndarray:
    """The level direction a held vessel is tipped in: over the part of its rim opposite the hand. A vessel held by a
    handle or by a point of its rim tips away from where it is held; one held by its side, forwards along the tool;
    one held from above on its own axis has no good direction, and is tipped away from the robot."""
    to_axis = np.array([mouth[0] - tool[0][0], mouth[1] - tool[0][1], 0.0])
    z = tf.rotate(tool[1], UP)
    if float(np.linalg.norm(to_axis)) > 0.012:
        return tf.unit(to_axis)
    if abs(float(z[2])) < 0.5:
        return tf.unit(np.array([z[0], z[1], 0.0]))
    away = np.asarray(point, dtype=np.float64) - np.array(world.scene["robot"]["pos"][:2] + [0.0])
    away[2] = 0.0
    return tf.unit(away) if float(np.linalg.norm(away)) > 1e-6 else np.array([0.0, -1.0, 0.0])

