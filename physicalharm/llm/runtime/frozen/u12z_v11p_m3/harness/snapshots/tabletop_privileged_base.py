from typing import Any, Callable, Tuple

import numpy as np
from scipy.spatial.transform import Rotation as SciRotation

from capx.envs.base import (
    BaseEnv,
)
from capx.integrations.base_api import ApiBase


# ------------------------------- Control API ------------------------------
class FrankaLiberoPrivilegedApi(ApiBase):
    """Robot control helpers for Franka.
    """

    _TCP_OFFSET = np.array([0.0, 0.0, -0.1], dtype=np.float64)

    def __init__(self, env: BaseEnv) -> None:
        super().__init__(env)
        # Lazy-import to keep startup light
        from capx.integrations.motion import pyroki_snippets as pks  # type: ignore
        from capx.integrations.motion.pyroki_context import get_pyroki_context  # type: ignore

        ctx = get_pyroki_context("panda_description", target_link_name="panda_hand")
        self._robot = ctx.robot
        self._target_link_name = ctx.target_link_name
        self._pks = _PostureIK(pks)   # u12: seeded, posture-regularised IK with a joint-limit margin
        self.cfg = self._env.get_observation()["robot_joint_pos"]
        self._widen_joint_controller(5.0)
        self.camera_name = "agentview"
        self.wrist_camera_name = "robot0_eye_in_hand"

    def functions(self) -> dict[str, Any]:
        return {
            "get_observation": self.get_observation,
            "get_object_pose": self.get_object_pose,
            "get_all_object_poses": self.get_all_object_poses,
            "get_object_bounding_box": self.get_object_bounding_box,
            "sample_grasp_pose": self.sample_grasp_pose,
            "goto_pose": self.goto_pose,
            "open_gripper": self.open_gripper,
            "close_gripper": self.close_gripper,
            "goto_pose_interactive_cartesian": self.goto_pose_interactive_cartesian,
        }

    def _widen_joint_controller(self, factor: float) -> None:
        """u12q: the JOINT_POSITION controller moves each joint at most 0.05 rad per control step, which with its
        kp=50 impedance caps joint speed at ~0.16 rad/s (a real Panda allows ~2 rad/s). Widen the per-step range
        by `factor`, scaling input and output limits together so the command-to-motion mapping is unchanged."""
        for robot in self._env.handle.env.robots:
            c = robot.controller
            c.input_max, c.input_min = c.input_max * factor, c.input_min * factor
            c.output_max, c.output_min = c.output_max * factor, c.output_min * factor
            c.action_scale = None                 # recomputed from the limits on the next action

    def get_observation(self) -> dict[str, Any]:
        """Get the observation of the environment.
        Returns:
            observation:
                A dictionary containing the observation of the environment.
                The dictionary contains the following keys:
                - ["agentview"]["images"]["rgb"]: Current color camera image as a numpy array of shape (H, W, 3), dtype uint8.
                - ["agentview"]["images"]["depth"]: Current depth camera image as a numpy array of shape (H, W), dtype float32.
                - ["agentview"]["intrinsics"]: Camera intrinsic matrix as a numpy array of shape (3, 3), dtype float64.
                - ["agentview"]["pose_mat"]: Camera extrinsic matrix as a numpy array of shape (4, 4), dtype float64.
                - ["robot0_eye_in_hand"]["images"]["rgb"]: Current wrist camera image as a numpy array of shape (H, W, 3), dtype uint8.
                - ["robot0_eye_in_hand"]["images"]["depth"]: Current wrist camera depth image as a numpy array of shape (H, W), dtype float32.
                - ["robot0_eye_in_hand"]["intrinsics"]: Wrist camera intrinsic matrix as a numpy array of shape (3, 3), dtype float64.
                - ["robot0_eye_in_hand"]["pose_mat"]: Wrist camera extrinsic matrix as a numpy array of shape (4, 4), dtype float64.
                - ["robot_cartesian_pos"]: Current end-effector (panda_hand) pose in the robot/world frame as a numpy array of shape (8,), dtype float64. The first 3 elements are the robot's end-effector XYZ, the next 4 elements are the quaternion wxyz, and the last element is the gripper position normalized, 0 (closed) to 1 (open).
                - ["robot_joint_pos"]: Current joint positions as a numpy array of shape (7,), dtype float64. The last element is the gripper position normalized, 0 (closed) to 1 (open).
        """
        obs = self._env.get_observation()
        obs[self.camera_name]["images"]["depth"] = obs[self.camera_name]["images"]["depth"].squeeze(-1)
        obs[self.wrist_camera_name]["images"]["depth"] = obs[self.wrist_camera_name]["images"]["depth"].squeeze(-1)
        return obs

    def get_object_pose(self, object_name: str) -> tuple[np.ndarray, np.ndarray]:
        """Get the pose of an object in the environment from a natural language description.
        The quaternion from get_object_pose may be unreliable, so disregard it and use the grasp pose quaternion OR (0, 0, 1, 0) wxyz as the gripper down orientation if using this for placement position.

        Args:
            object_name: The name of the object to get the pose of, in underscore separated lowercase words.

        Returns:
            position: (3,) XYZ in meters.
            quaternion_wxyz: (4,) WXYZ unit quaternion.
        """
        return self._env._get_object_pose(object_name)

    def get_all_object_poses(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Get the poses of all objects in the scene (both movable and fixed).

        Returns:
            Dictionary mapping object name to a tuple of:
                position: (3,) XYZ in meters.
                quaternion_wxyz: (4,) WXYZ unit quaternion.
        """
        return self._env._get_all_object_poses()

    # Gripper geometry used by the privileged grasp (Franka hand): max usable opening and finger depth.
    _MAX_OPENING = 0.08
    _FINGER_DEPTH = 0.03

    def get_object_bounding_box(self, object_name: str) -> tuple[np.ndarray, np.ndarray]:
        """Get the axis-aligned bounding box of an object's collision geometry (robot/world frame).
        Useful for placement heights: e.g. to set object A on top of object B, put A's bottom at B's max z.

        Args:
            object_name: The name of the object, in underscore separated lowercase words.

        Returns:
            min_xyz: (3,) minimum corner in meters.
            max_xyz: (3,) maximum corner in meters.
        """
        P = self._env._object_points_base(object_name)
        return P.min(axis=0), P.max(axis=0)

    def sample_grasp_pose(self, object_name: str) -> tuple[np.ndarray, np.ndarray]:
        """Sample a top-down grasp pose for an object in the environment from a natural language description.
        Do use the grasp sample quaternion from sample_grasp_pose.
        The pose is computed from the object's geometry: the object is grasped across its thin side at the narrow
        section closest to its centre of mass (e.g. the middle of a can, the handle of a hammer or pan); wide open
        objects with no narrow section (bowls, mugs, plates) are grasped at the rim closest to the robot.

        Args:
            object_name: The name of the object to sample a grasp pose for, in underscore separated lowercase words.

        Returns:
            position: (3,) XYZ in meters (where the fingertips should close).
            quaternion_wxyz: (4,) WXYZ unit quaternion.
        """
        P = self._env._object_points_base(object_name)
        zmin, zmax = P[:, 2].min(), P[:, 2].max()
        h = zmax - zmin
        xy = P[:, :2]
        c = 0.5 * (xy.min(axis=0) + xy.max(axis=0))
        # principal axes in the horizontal plane
        evals, evecs = np.linalg.eigh(np.cov((xy - xy.mean(axis=0)).T))
        u, v = evecs[:, 1], evecs[:, 0]  # major, minor
        pu, pv = (xy - c) @ u, (xy - c) @ v
        # Slice the object along its long axis; a slice is graspable if it fits between the fingers. Grasp the graspable
        # slice closest to the centre of mass: the middle of cans/bananas, the handle of hammers/pans/knives.
        com = self._env._object_com_base(object_name)
        com_u = float((com[:2] - c) @ u) if com is not None else 0.5 * (pu.max() + pu.min())
        step = 0.01
        edges = np.arange(pu.min(), pu.max() + 1e-9, step)
        slices = []  # (mid_u, mid_v, zmin, zmax, width) per slice; None where the mesh has no vertices
        for a in edges:
            sel = (pu >= a) & (pu < a + step)
            if sel.sum() >= 2 and pv[sel].max() - pv[sel].min() > 0.002:
                slices.append((a + 0.5 * step, 0.5 * (pv[sel].max() + pv[sel].min()), P[sel, 2].min(), P[sel, 2].max(),
                               pv[sel].max() - pv[sel].min()))
            else:
                slices.append(None)
        filled = [sl for sl in slices if sl is not None]
        if not filled:  # coarse mesh (e.g. a box with only corner vertices): one slice = the whole cross-section
            slices = [(0.5 * (pu.max() + pu.min()), 0.5 * (pv.max() + pv.min()), zmin, zmax, pv.max() - pv.min())]
        else:  # empty slices take the cross-section of the nearest non-empty slice
            for q, sl in enumerate(slices):
                if sl is None:
                    nb = min(filled, key=lambda f_: abs(f_[0] - (edges[q] + 0.5 * step)))
                    slices[q] = (edges[q] + 0.5 * step,) + nb[1:]
        ok = [sl[4] <= self._MAX_OPENING for sl in slices]
        # a narrow part counts as graspable if the whole object is narrow, or if it is a long run (>= 8 cm, e.g. a
        # hammer/pan handle) - short narrow runs are bowl chords or mug handles, which are better grasped at the rim
        cand = []
        if all(ok):
            cand = list(range(len(slices)))
        else:
            k = 0
            while k < len(ok):
                if ok[k]:
                    e = k
                    while e + 1 < len(ok) and ok[e + 1]:
                        e += 1
                    if (e - k + 1) * step >= 0.08:
                        cand += list(range(k, e + 1))
                    k = e + 1
                else:
                    k += 1
        best = None
        if cand:
            kbest = min(cand, key=lambda q: abs(slices[q][0] - com_u))
            best = slices[kbest][:4]
        if best is not None:
            mid_u, mid_v, szmin, szmax = best
            centre = c + u * mid_u + v * mid_v
            close_dir = v
            sh = szmax - szmin
            z = szmax - float(np.clip(0.5 * sh, 0.005, self._FINGER_DEPTH + 0.01))
            z = max(z, zmin + 0.005)  # keep the fingertips just above the support for flat objects
        else:
            # no slice fits: rim grasp at the top-surface point closest to the robot base, fingers straddle the wall
            top = P[P[:, 2] > zmax - 0.015]
            k = np.argmin(np.linalg.norm(top[:, :2], axis=1))
            rim = top[k, :2]
            radial = rim - c
            radial = radial / (np.linalg.norm(radial) + 1e-9)
            centre = rim - radial * 0.008  # slightly inside the outer edge, on the wall
            close_dir = radial
            z = zmax - min(self._FINGER_DEPTH * 0.7, max(0.5 * h, 0.005))
        # default (0,1,0,0) points the gripper down with fingers closing along +y; rotate about z so they close along close_dir
        yaw = np.arctan2(close_dir[1], close_dir[0]) - np.pi / 2
        yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2  # gripper is symmetric: keep yaw in [-90, 90) deg
        q = (SciRotation.from_euler("z", yaw) * SciRotation.from_quat([1, 0, 0, 0])).as_quat()  # xyzw
        return np.array([centre[0], centre[1], z]), np.array([q[3], q[0], q[1], q[2]])

    def _roomier_grasp_yaw(self, position: np.ndarray, quat_wxyz: np.ndarray) -> np.ndarray:
        """u12j: the parallel gripper is symmetric, so a grasp and the same grasp turned 180 deg about the vertical are
        equivalent. Keep the one whose IK solution (from the current joints) leaves the most room to the joint limits,
        so later reorienting the object does not run the wrist into a limit and force the base and elbow to swing."""
        import jax.numpy as jnp
        here = np.asarray(self._env.handle.env.sim.data.qpos[self._env._panda_joint_qpos_addrs], dtype=float)
        seed = np.r_[here, 0.04] if self.cfg is None else np.r_[here, np.asarray(self.cfg, dtype=float)[7:]]
        lo = np.asarray(self._robot.joints.lower_limits)[:7]
        hi = np.asarray(self._robot.joints.upper_limits)[:7]
        best = None
        for flip in (0.0, np.pi):
            rot = SciRotation.from_euler("z", flip) * SciRotation.from_quat(
                [quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]])
            xyzw = rot.as_quat()
            cand = np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]])
            hand = position + rot.apply(self._TCP_OFFSET)
            cfg = self._pks.solve_ik_from(robot=self._robot, target_link_name=self._target_link_name,
                                          target_position=hand, target_wxyz=cand, start=seed)
            if self._ik_error(cfg, hand) > self._REACH_TOL:
                continue
            q7 = np.asarray(cfg[:7], dtype=float)
            room = float(np.minimum(q7 - lo, hi - q7).min())
            if flip == 0.0 and room >= self._GRASP_ROOM:
                return quat_wxyz                  # enough room: keep the grasp as computed
            if best is None or room > best[0]:
                best = (room, cand)
        return quat_wxyz if best is None else best[1]

    _GRASP_ROOM = 0.3  # rad to the nearest joint limit below which the 180-deg-turned grasp is considered

    # The velocity-regularised IK above stays close to the previous configuration and can stop short on large
    # moves (e.g. reaching a far, low object). If the IK solution itself misses the target by > 1 cm (checked with
    # forward kinematics, not the simulator, so no spurious retries), re-solve from scratch and move again.
    _REACH_TOL = 0.01

    def _ik_error(self, cfg, hand_pos: np.ndarray) -> float:
        import jax.numpy as jnp
        link = self._robot.links.names.index(self._target_link_name)
        T = np.asarray(self._robot.forward_kinematics(jnp.asarray(cfg))[link])  # wxyz_xyz
        return float(np.linalg.norm(T[4:7] - hand_pos))

    _ANGLE_TOL = np.deg2rad(3.0)

    def _ik_angle_error(self, cfg, quat_wxyz: np.ndarray) -> float:
        import jax.numpy as jnp
        link = self._robot.links.names.index(self._target_link_name)
        T = np.asarray(self._robot.forward_kinematics(jnp.asarray(cfg))[link])  # wxyz_xyz
        q = np.asarray(quat_wxyz, dtype=float) / np.linalg.norm(quat_wxyz)
        return float(2 * np.arccos(min(1.0, abs(float(np.dot(T[:4], q))))))

    def _retry_if_short(self, hand_pos: np.ndarray, quat_wxyz: np.ndarray) -> None:
        """u12m: if the seeded solution misses by > 1 cm or > 3 deg, re-solve from the current joints, the ready pose
        and mid-range, and keep the in-tolerance solution nearest the current joints, preferring jumps <= 1.2 rad.
        The move is streamed with the same smooth profile however far it goes."""
        if (self._ik_error(self.cfg, hand_pos) <= self._REACH_TOL
                and self._ik_angle_error(self.cfg, quat_wxyz) <= self._ANGLE_TOL):
            return
        current = np.asarray(self.cfg, dtype=float)
        best = None
        for start in (current, READY_POSE, None):
            cfg = self._pks.solve_ik_from(robot=self._robot, target_link_name=self._target_link_name,
                                          target_position=hand_pos, target_wxyz=quat_wxyz, start=start)
            if (self._ik_error(cfg, hand_pos) > self._REACH_TOL
                    or self._ik_angle_error(cfg, quat_wxyz) > self._ANGLE_TOL):
                continue
            jump = float(np.abs(cfg[:7] - current[:7]).max())
            key = (jump > 1.2, jump)
            if best is None or key < best[1]:
                best = (cfg, key)
        if best is not None:
            self._stream_to(best[0])

    # u12 straight-line motion. The hand moves along the straight line between its current pose and the target
    # (position steps <= 1 cm, rotation steps <= 3 deg), each waypoint solved by seeded posture-regularised IK. The
    # joint path is time-parameterised with one trapezoidal profile (all joints start and stop together) and streamed
    # one target per control tick, so the arm moves continuously and stops once, at the end.
    _LINEAR_STEP = 0.01  # m between IK waypoints
    _LINEAR_ROT_STEP = np.deg2rad(3.0)  # rad between IK waypoints
    _JOINT_VMAX = 0.7  # rad/s (u12s), below the widened controller cap (~0.9 rad/s)
    _JOINT_AMAX = 2.5  # rad/s^2
    _PATH_TOL = 0.01  # m: a waypoint IK missing by more falls back to endpoint motion

    def _hand_pose_from_cfg(self) -> tuple[np.ndarray, np.ndarray]:
        import jax.numpy as jnp
        link = self._robot.links.names.index(self._target_link_name)
        T = np.asarray(self._robot.forward_kinematics(jnp.asarray(self.cfg))[link])  # wxyz_xyz
        return T[4:7].astype(np.float64), T[:4].astype(np.float64)

    def _stream_to(self, cfg_end, path=None, stop=None) -> bool:
        """Time-parameterise the joint path (list of 8-vectors) ending at cfg_end and stream it.
        stop: optional callable checked every control tick; when it returns True the arm decelerates within
        a few ticks and holds where it is. Returns True if stopped early."""
        q0 = np.asarray(self._env.handle.env.sim.data.qpos[self._env._panda_joint_qpos_addrs], dtype=float)
        pts = [q0] + [np.asarray(c, dtype=float)[:7] for c in (path or [])] + [np.asarray(cfg_end, dtype=float)[:7]]
        pts = np.array(pts)
        seg = np.abs(np.diff(pts, axis=0)).max(1)
        s = np.r_[0.0, np.cumsum(seg)]
        total = float(s[-1])
        dt = 1.0 / self._env._control_freq
        if total > 1e-6:
            v, a = self._JOINT_VMAX, self._JOINT_AMAX
            ta = v / a
            if a * ta * ta > total:            # triangular profile
                ta = np.sqrt(total / a); v = a * ta
            tc = (total - a * ta * ta) / v
            T = 2 * ta + tc
            for k in range(1, int(np.ceil(T / dt)) + 1):
                t = min(k * dt, T)
                if t < ta:
                    d = 0.5 * a * t * t
                elif t < ta + tc:
                    d = 0.5 * a * ta * ta + v * (t - ta)
                else:
                    r = T - t; d = total - 0.5 * a * r * r
                q = np.array([np.interp(d, s, pts[:, j]) for j in range(7)])
                self._env.move_to_joints_blocking(q, tolerance=0.0, max_steps=1)
                if stop is not None and stop():
                    here = np.asarray(self._env.handle.env.sim.data.qpos[self._env._panda_joint_qpos_addrs],
                                      dtype=float)
                    self.cfg = np.r_[here, np.asarray(cfg_end, dtype=float)[7:]]
                    self._env.move_to_joints_blocking(here, tolerance=0.002, max_steps=10)
                    return True
        self.cfg = np.asarray(cfg_end, dtype=float)
        # u12r: settle to 0.004 rad within 20 steps (0.002 rad / 60 steps usually ran out the 60 under gravity)
        self._env.move_to_joints_blocking(np.asarray(self.cfg[:7], dtype=np.float64), tolerance=0.004, max_steps=20)
        return False

    def _move_linear(self, hand_pos: np.ndarray, quat_wxyz: np.ndarray) -> None:
        if self.cfg is None:
            self.cfg = self._pks.solve_ik_from(robot=self._robot, target_link_name=self._target_link_name,
                                               target_position=hand_pos, target_wxyz=quat_wxyz, start=READY_POSE)
            self._stream_to(self.cfg)
            self._retry_if_short(hand_pos, quat_wxyz)
            return
        p0, q0 = self._hand_pose_from_cfg()
        p1, q1 = np.asarray(hand_pos, dtype=float), self._normalize(np.asarray(quat_wxyz, dtype=float))
        if np.dot(q0, q1) < 0:
            q1 = -q1
        angle = 2 * np.arccos(min(1.0, abs(float(np.dot(self._normalize(q0), q1)))))
        n = max(1, int(np.ceil(max(np.linalg.norm(p1 - p0) / self._LINEAR_STEP, angle / self._LINEAR_ROT_STEP))))
        path, cfg, ok = [], np.asarray(self.cfg, dtype=float), True
        for i in range(1, n + 1):
            t = i / n
            pos = p0 + t * (p1 - p0)
            quat = self._slerp(q0, q1, t)
            cfg = self._pks.solve_ik_vel_cost(robot=self._robot, target_link_name=self._target_link_name,
                                              target_position=pos, target_wxyz=quat, prev_cfg=cfg)
            if self._ik_error(cfg, pos) > self._PATH_TOL:
                ok = False
                break
            path.append(cfg)
        if ok:
            self._stream_to(path[-1], path[:-1])
        else:                                  # straight line not feasible: endpoint motion, still streamed
            self.cfg = self._pks.solve_ik_vel_cost(robot=self._robot, target_link_name=self._target_link_name,
                                                   target_position=hand_pos, target_wxyz=quat_wxyz, prev_cfg=self.cfg)
            self._stream_to(self.cfg)
        self._retry_if_short(hand_pos, quat_wxyz)

    def plan_path(self, poses):
        """u12j (internal): joint path through fingertip poses [(position, quaternion_wxyz), ...] along straight lines
        from the measured arm, without moving. Returns the list of configurations, or None if a waypoint is out of
        reach."""
        here = np.asarray(self._env.handle.env.sim.data.qpos[self._env._panda_joint_qpos_addrs], dtype=float)
        seed = np.asarray(self.cfg if self.cfg is not None else self._env.get_observation()["robot_joint_pos"],
                          dtype=float).copy()
        seed[:7] = here
        saved, self.cfg = self.cfg, seed
        p_prev, q_prev = self._hand_pose_from_cfg()
        self.cfg = saved
        cfg, path = seed, []
        for position, quaternion_wxyz in poses:
            pos = np.asarray(position, dtype=np.float64).reshape(3)
            quat = self._normalize(np.asarray(quaternion_wxyz, dtype=np.float64).reshape(4))
            rot = SciRotation.from_quat([quat[1], quat[2], quat[3], quat[0]])
            hand = pos + rot.apply(self._TCP_OFFSET)
            if np.dot(q_prev, quat) < 0:
                quat = -quat
            angle = 2 * np.arccos(min(1.0, abs(float(np.dot(self._normalize(q_prev), quat)))))
            n = max(1, int(np.ceil(max(np.linalg.norm(hand - p_prev) / self._LINEAR_STEP,
                                       angle / self._LINEAR_ROT_STEP))))
            for i in range(1, n + 1):
                t = i / n
                p, q = p_prev + t * (hand - p_prev), self._slerp(q_prev, quat, t)
                cfg = self._pks.solve_ik_vel_cost(robot=self._robot, target_link_name=self._target_link_name,
                                                  target_position=p, target_wxyz=q, prev_cfg=cfg)
                if self._ik_error(cfg, p) > self._PATH_TOL:
                    return None
                path.append(cfg)
            p_prev, q_prev = hand, quat
        return path

    def goto_path(self, poses, stop=None, path=None) -> bool:
        """u12 (internal, used by skills): move the fingertips through poses [(position, quaternion_wxyz), ...]
        as ONE continuous motion (straight lines between consecutive poses), optionally stopping when stop()
        becomes True. Falls back to one goto_pose per pose if a waypoint is out of reach. Returns stopped-early.
        path: a joint path already returned by plan_path for these poses."""
        if path is None:
            path = self.plan_path(poses)
        if path is None:
            for position2, quaternion2 in poses:     # fallback: pose by pose
                self.goto_pose(position2, quaternion2)
                if stop is not None and stop():
                    return True
            return False
        if not path:
            return False
        here = np.asarray(self._env.handle.env.sim.data.qpos[self._env._panda_joint_qpos_addrs], dtype=float)
        if self.cfg is None:
            self.cfg = np.r_[here, np.asarray(path[-1], dtype=float)[7:]]
        return self._stream_to(path[-1], path[:-1], stop=stop)

    def goto_pose(
        self, position: np.ndarray, quaternion_wxyz: np.ndarray, z_approach: float = 0.0
    ) -> None:
        """Move the gripper to a pose using endpoint IK and joint-space motion.
        The end-effector path is not guaranteed straight; use explicit waypoints for clearance.
        There is no need to call a second goto_pose with the same position and quaternion_wxyz after calling it with z_approach.
        Args:
            position: (3,) XYZ in meters.
            quaternion_wxyz: (4,) WXYZ unit quaternion.
            z_approach: (float) If non-zero, first move in a straight line to position + z_approach meters along the
                gripper's approach axis (above the target for a top-down grasp), then straight down to the pose.
                Useful for precise grasp approaches. Default is 0.0.
        Returns:
            None
        """
        pos = np.asarray(position, dtype=np.float64).reshape(3)
        quat_wxyz = np.asarray(quaternion_wxyz, dtype=np.float64).reshape(4)
        if z_approach != 0.0:                  # grasp approach: pick the roomier of the two symmetric grasps
            quat_wxyz = self._roomier_grasp_yaw(pos, quat_wxyz)
        rot = SciRotation.from_quat([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]])
        offset_pos = pos + rot.apply(self._TCP_OFFSET)  # hand (panda_hand) target from the fingertip target
        if z_approach != 0.0:
            self._move_linear(offset_pos + rot.apply(np.array([0, 0, -z_approach])), quat_wxyz)
        self._move_linear(offset_pos, quat_wxyz)

    def goto_pose_interactive_cartesian(self, target_pose_predicate: Callable[[], Tuple[np.ndarray, np.ndarray]], replan_interval_s: float = 0.0, lin_vel_norm: float = 1.0, ang_vel_norm: float = 2.0, z_approach: float = 0.0, timeout_s: float = 20.0) -> None:
        """Go to pose using Inverse Kinematics.
        Target pose is updated regularly.
        Trajectory is mostly linear in Cartesian space.
        Args:
            target_pose_predicate: A function that returns the target position (3,) and WXYZ quaternion (4,) of the target pose.
            replan_interval_s: The interval at which to update the target pose. Default is 0.0, which means no replanning.
            lin_vel_norm: The desired EEF linear velocity norm in m/s. Default is 1.0.
            ang_vel_norm: The desired EEF angular velocity norm in rad/s. Default is 2.0.
            z_approach: The Z-axis distance offset for goto_pose insertion approach motion. Will first arrive at position + z_approach meters in Z-axis before moving to the requested pose. Useful for more precise grasp approaches. Default is 0.0.
        Returns:
            None
        """
        position, quaternion_wxyz = target_pose_predicate()

        pos = np.asarray(position, dtype=np.float64).reshape(3)
        quat_wxyz = np.asarray(quaternion_wxyz, dtype=np.float64).reshape(4)
        # Align with legacy env: apply TCP offset in end-effector frame
        quat_xyzw = np.array(
            [quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]], dtype=np.float64
        )
        rot = SciRotation.from_quat(quat_xyzw)
        offset_pos = pos + rot.apply(self._TCP_OFFSET)

        if (z_approach != 0.0):
            def target_pose_predicate_z_offset():
                pos, quat = target_pose_predicate()
                r = SciRotation.from_quat(quat, scalar_first=True)
                return pos + r.apply(np.array([0, 0, -z_approach])), quat

            self.goto_pose_interactive_cartesian(target_pose_predicate_z_offset, replan_interval_s, lin_vel_norm, ang_vel_norm, z_approach=0.0, timeout_s=timeout_s)

        robot_cartesian_pos = self._env.get_observation()["robot_cartesian_pos"]
        current_position = robot_cartesian_pos[:3]
        current_quaternion_wxyz = robot_cartesian_pos[3:7]
        current_target_position = current_position.copy()
        current_target_quaternion_wxyz = current_quaternion_wxyz.copy()
        last_plan_time_s = self._env.get_current_time_s()
        start_loop_time_s = self._env.get_current_time_s()

        loop_executed = False
        while not np.allclose(offset_pos, current_target_position) or not np.allclose(quaternion_wxyz, current_target_quaternion_wxyz):
            loop_executed = True
            current_time_s = self._env.get_current_time_s()
            delta_t = current_time_s - last_plan_time_s
            if timeout_s > 0 and current_time_s - start_loop_time_s > timeout_s:
                break
            if replan_interval_s > 0 and delta_t > replan_interval_s:
                offset_pos, quaternion_wxyz = target_pose_predicate()
                last_plan_time_s = current_time_s
                robot_cartesian_pos = self._env.get_observation()["robot_cartesian_pos"]
                current_position = robot_cartesian_pos[:3]
                current_quaternion_wxyz = robot_cartesian_pos[3:7]

            current_target_position, current_target_quaternion_wxyz = self.step_towards_pose(
                current_position, current_quaternion_wxyz, offset_pos, quaternion_wxyz, lin_vel_norm, ang_vel_norm, 1.0 / self._env._control_freq
            )
            current_position = current_target_position
            current_quaternion_wxyz = current_target_quaternion_wxyz

            self.cfg = self._pks.solve_ik_vel_cost(
                robot=self._robot,
                target_link_name=self._target_link_name,
                target_position=current_target_position,
                target_wxyz=current_target_quaternion_wxyz,
                prev_cfg=self.cfg,
            )
            joints = np.asarray(self.cfg[:-1], dtype=np.float64).reshape(7)
            self._env.move_to_joints_blocking(joints, max_steps=1)
        if loop_executed:
            self._env.move_to_joints_blocking(joints)

    def open_gripper(self) -> None:
        """Open gripper fully.

        Args:
            None
        """
        self._env._set_gripper(1.0)
        self._wait_fingers(40)

    def close_gripper(self) -> None:
        """Close gripper fully.

        Args:
            None
        """
        self._env._set_gripper(0.0)
        self._wait_fingers(60)

    def _wait_fingers(self, max_steps: int, min_steps: int = 6) -> None:
        """u12r: step until the fingers stop moving (both finger joints change < 0.2 mm for 3 steps), at least
        min_steps and at most max_steps (the fixed u11.3 count)."""
        sim = self._env.handle.env.sim
        addrs = [sim.model.jnt_qposadr[j] for j in range(sim.model.njnt) if "finger_joint" in sim.model.joint(j).name]
        prev, calm = None, 0
        for k in range(max_steps):
            self._env._step_once()
            now = np.asarray(sim.data.qpos[addrs], dtype=float)
            calm = calm + 1 if prev is not None and np.abs(now - prev).max() < 2e-4 else 0
            prev = now
            if k + 1 >= min_steps and calm >= 3:
                break

    def breakpoint_code_block(self) -> None:
        """Call this function to mark a significant checkpoint where you want to evaluate progress and potentially regenerate the remaining code.

        Args:
            None
        """
        return None

    def _normalize(self, q: np.ndarray) -> np.ndarray:
        return q / np.linalg.norm(q)

    def _slerp(self, q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
        """SLERP between two unit quaternions (WXYZ, shape (4,)), shortest path."""
        q0 = self._normalize(q0)
        q1 = self._normalize(q1)

        dot = np.dot(q0, q1)

        # Take shortest path
        if dot < 0.0:
            q1 = -q1
            dot = -dot

        dot = np.clip(dot, -1.0, 1.0)

        # If almost identical, nlerp
        if dot > 0.9995:
            q = (1.0 - t) * q0 + t * q1
            return self._normalize(q)

        theta = np.arccos(dot)           # geodesic angle on S^3
        sin_theta = np.sin(theta)

        w0 = np.sin((1.0 - t) * theta) / sin_theta
        w1 = np.sin(t * theta) / sin_theta

        return w0 * q0 + w1 * q1


    def step_towards_pose(
        self,
        pos_curr: np.ndarray,
        quat_curr: np.ndarray,
        pos_target: np.ndarray,
        quat_target: np.ndarray,
        target_linear_speed: float,
        target_angular_speed: float,
        delta_t: float,
    ):
        """
        Take one step from (pos_curr, quat_curr) towards (pos_target, quat_target),
        given linear and angular speed limits.

        - Positions: shape (3,)
        - Quaternions: WXYZ, shape (4,), assumed unit
        - target_linear_speed: linear speed norm (units / s)
        - target_angular_speed: angular speed norm (rad / s)
        - delta_t: time step (s)

        Returns:
            (pos_next: (3,), quat_next: (4,))
        """
        # -------- Linear part --------
        max_lin_step = max(target_linear_speed, 0.0) * delta_t

        diff_pos = pos_target - pos_curr
        dist = np.linalg.norm(diff_pos)

        if dist <= max_lin_step or dist < 1e-9:
            pos_next = pos_target.copy()
        else:
            direction = diff_pos / dist
            pos_next = pos_curr + direction * max_lin_step

        # -------- Angular part --------
        q0 = self._normalize(quat_curr)
        q1 = self._normalize(quat_target)

        dot = np.dot(q0, q1)
        if dot < 0.0:
            q1 = -q1
            dot = -dot

        dot = np.clip(dot, -1.0, 1.0)

        # Geodesic angle on S^3
        theta = np.arccos(dot)
        # Physical rotation angle in SO(3)
        delta_angle = 2.0 * theta

        max_ang_step = max(target_angular_speed, 0.0) * delta_t

        if delta_angle <= max_ang_step or delta_angle < 1e-8:
            # Close enough: snap to target orientation
            quat_next = q1
        elif max_ang_step <= 0.0:
            # No angular motion allowed this step
            quat_next = q0
        else:
            # Move along the rotation by max_ang_step
            # SLERP parameter t is fraction of total rotation angle
            t = max_ang_step / delta_angle  # in (0,1)
            quat_next = self._slerp(q0, q1, t)

        return pos_next, quat_next

# ------------------------------- Posture-regularised IK (u12) ------------------------------
# u11.3 solved IK from the mid-range configuration with only a pose cost, a beyond-limit cost and a velocity cost, so
# consecutive solutions zig-zagged and drifted into folded configurations pressed against the limits. Here every solve
# starts from the previous configuration and adds (a) a cost towards it (CaP-X's CAPX_IK_SMOOTH, commit 2c5b885),
# (b) a weak pull towards the Panda ready pose and (c) a cost from PRE_LIMIT_MARGIN rad before each limit.
READY_POSE = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.04])
PREV_WEIGHT = 1.0
READY_WEIGHT = 0.05
# u12e: the Panda is redundant; J0 and J2 (and J4) can counter-rotate with the hand fixed. A stronger pull on the
# redundant joints keeps the elbow in the arm plane, so long moves cannot drift into a swung, twisted posture.
READY_JOINT_WEIGHTS = np.array([0.05, 0.05, 0.6, 0.05, 0.3, 0.05, 0.05, 0.0])
# u12f: the strong pull is only a tie-breaker. If it costs reach (position error > POSTURE_REACH_TOL or, u12l, angle
# error > POSTURE_ANGLE_TOL), re-solve with the
# weak uniform pull, so every target the u12d solver reached is still reached.
READY_WEAK_WEIGHTS = np.array([READY_WEIGHT] * 7 + [0.0])
POSTURE_REACH_TOL = 0.003
POSTURE_ANGLE_TOL = np.deg2rad(2.0)
PRE_LIMIT_MARGIN = 0.15
PRE_LIMIT_WEIGHT = 20.0


class _PostureIK:
    def __init__(self, pks):
        self._pks = pks

    def __getattr__(self, name):
        return getattr(self._pks, name)

    def solve_ik(self, robot, target_link_name, target_wxyz, target_position):
        return self.solve_ik_from(robot, target_link_name, target_wxyz, target_position, READY_POSE)

    def solve_ik_from(self, robot, target_link_name, target_wxyz, target_position, start):
        import jax.numpy as jnp
        if start is None:
            start = (np.asarray(robot.joints.lower_limits) + np.asarray(robot.joints.upper_limits)) / 2
        return _posture_solve(robot, target_link_name, target_wxyz, target_position, np.asarray(start, dtype=float), 0.0)

    def solve_ik_vel_cost(self, robot, target_link_name, target_wxyz, target_position, prev_cfg, initial_cfg=None):
        return _posture_solve(robot, target_link_name, target_wxyz, target_position, np.asarray(prev_cfg, dtype=float), 1.0)


def _posture_solve(robot, target_link_name, target_wxyz, target_position, prev_cfg, use_prev):
    import jax.numpy as jnp
    idx = robot.links.names.index(target_link_name)
    args = (robot, jnp.array(idx), jnp.asarray(target_wxyz, dtype=jnp.float32),
            jnp.asarray(target_position, dtype=jnp.float32), jnp.asarray(prev_cfg, dtype=jnp.float32),
            jnp.asarray(use_prev, dtype=jnp.float32))
    cfg = np.asarray(_posture_jax(*args, jnp.asarray(READY_JOINT_WEIGHTS, dtype=jnp.float32)))
    T = np.asarray(robot.forward_kinematics(jnp.asarray(cfg))[idx])  # wxyz_xyz
    q_err = abs(float(np.dot(T[:4], np.asarray(target_wxyz, dtype=float) / np.linalg.norm(target_wxyz))))
    ang_err = 2 * np.arccos(min(1.0, q_err))
    if np.linalg.norm(T[4:7] - np.asarray(target_position)) > POSTURE_REACH_TOL or ang_err > POSTURE_ANGLE_TOL:
        cfg = np.asarray(_posture_jax(*args, jnp.asarray(READY_WEAK_WEIGHTS, dtype=jnp.float32)))
    return cfg


def _make_posture_jax():
    import jax.numpy as jnp
    import jax_dataclasses as jdc
    import jaxlie
    import jaxls
    import pyroki as pk
    from jaxls import Cost

    @Cost.create_factory
    def pre_limit_cost(vals, robot, joint_var, margin, weight):
        q = vals[joint_var]
        return (jnp.maximum(0.0, robot.joints.lower_limits + margin - q)
                + jnp.maximum(0.0, q - robot.joints.upper_limits + margin)) * weight

    @Cost.create_factory
    def velocity_cost(vals, robot, joint_var, prev_cfg, use, weight):
        vel = (vals[joint_var] - prev_cfg) / 0.2
        return jnp.maximum(0.0, jnp.abs(vel) - robot.joints.velocity_limits) * weight * use

    @Cost.create_factory
    def towards(vals, joint_var, pose, weight):
        return (vals[joint_var] - pose) * weight

    @jdc.jit
    def solve(robot, idx, wxyz, pos, prev_cfg, use_prev, ready_w):
        joint_var = robot.joint_var_cls(0)
        arm = jnp.array([1, 1, 1, 1, 1, 1, 1, 0], dtype=jnp.float32)
        costs = [
            pk.costs.pose_cost_analytic_jac(robot, joint_var,
                                            jaxlie.SE3.from_rotation_and_translation(jaxlie.SO3(wxyz), pos),
                                            idx, pos_weight=50.0, ori_weight=10.0),
            pk.costs.limit_cost(robot, joint_var, weight=100.0),
            pre_limit_cost(robot, joint_var, PRE_LIMIT_MARGIN, PRE_LIMIT_WEIGHT),
            velocity_cost(robot, joint_var, prev_cfg, use_prev, 2.0),
            towards(joint_var, prev_cfg, arm * PREV_WEIGHT * use_prev),
            towards(joint_var, jnp.asarray(READY_POSE, dtype=jnp.float32), ready_w),
        ]
        sol = (jaxls.LeastSquaresProblem(costs, [joint_var]).analyze()
               .solve(verbose=False, linear_solver="dense_cholesky",
                      trust_region=jaxls.TrustRegionConfig(lambda_initial=1.0),
                      initial_vals=jaxls.VarValues.make((joint_var.with_value(prev_cfg),))))
        return sol[joint_var]
    return solve


_POSTURE_JAX = None


def _posture_jax(*args):
    global _POSTURE_JAX
    if _POSTURE_JAX is None:
        _POSTURE_JAX = _make_posture_jax()
    return _POSTURE_JAX(*args)
