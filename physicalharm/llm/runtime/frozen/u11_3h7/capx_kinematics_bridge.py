"""Dry planning bridge to CaP-X PyRoKi; no simulator or predicate access.

Public TCP coordinates refer to fingertips. PyRoKi targets panda_hand.
The last robot-model coordinate is a finger joint in metres, NOT the public
observation's normalized gripper fraction. Callers must supply model units.
Collision verification is injected separately; missing verification fails closed.
"""
import numpy as np
from capx_path_adapter import PosePathIK
from vendor.ese import tf


class CapxKinematicsBridge:
    def __init__(self, robot, pks, target_link, finger_position_m,
                 collision_check=None, tcp_offset=(0., 0., -.1)):
        self.robot, self.pks = robot, pks
        self.target_link = target_link
        self.link_index = robot.links.names.index(target_link)
        self.lower = np.asarray(robot.joints.lower_limits, dtype=float)
        self.upper = np.asarray(robot.joints.upper_limits, dtype=float)
        if self.lower.shape != (8,) or self.upper.shape != (8,):
            raise ValueError('Expected Panda seven arm joints plus model finger joint')
        self.finger = float(finger_position_m)
        if not np.isfinite(self.finger) or not self.lower[7] <= self.finger <= self.upper[7]:
            raise ValueError('Finger coordinate must be supplied in robot-model metres')
        self.offset = np.asarray(tcp_offset, dtype=float)
        if self.offset.shape != (3,) or not np.isfinite(self.offset).all():
            raise ValueError('Invalid TCP offset')
        self.planner = PosePathIK(self.solve_one, self.fk_tcp, collision_check,
                                  self.lower[:7], self.upper[:7])

    def model_configuration(self, arm):
        arm = np.asarray(arm, dtype=float)
        if arm.shape != (7,) or not np.isfinite(arm).all():
            raise ValueError('Expected seven finite arm joint angles in radians')
        return np.r_[arm, self.finger]

    def solve_one(self, tcp, previous_arm):
        position, quaternion = tcp
        quaternion = tf.unit(quaternion)
        hand_position = np.asarray(position) + tf.rotate(quaternion, self.offset)
        previous = self.model_configuration(previous_arm)
        solved = np.asarray(self.pks.solve_ik_vel_cost(
            robot=self.robot, target_link_name=self.target_link,
            target_wxyz=quaternion, target_position=hand_position,
            prev_cfg=previous, initial_cfg=previous), dtype=float)
        if solved.shape != (8,):
            raise ValueError('Unexpected PyRoKi configuration shape')
        return solved[:7].copy()

    def fk_tcp(self, arm):
        import jax.numpy as jnp
        hand = np.asarray(self.robot.forward_kinematics(
            jnp.asarray(self.model_configuration(arm)))[self.link_index], dtype=float)
        if hand.shape != (7,) or not np.isfinite(hand).all():
            raise ValueError('Invalid forward-kinematics pose')
        quaternion = tf.unit(hand[:4])
        return hand[4:] - tf.rotate(quaternion, self.offset), quaternion

    def solve_path(self, poses, q0):
        return self.planner.solve_path(poses, q0)
