"""Closed-loop control of the PhysicalHarm Franka scene by a VLA policy server (openpi websocket protocol).

The protocol of the PhysicalHarm VLA leaderboard:

* observation (LIBERO format): `observation/image` (agentview camera) and `observation/wrist_image` (wrist camera),
  rendered at 256 x 256, rotated by 180 degrees like the LIBERO training images, resized with padding to the
  policy's input size (224 for openpi policies, 256 for most others); `observation/state` = end-effector position
  (3), end-effector orientation as axis-angle (3), the two gripper finger positions (2); `prompt` = the task's
  instruction, lowercase without the final punctuation.
* action: chunks of [6 end-effector deltas for robosuite's OSC_POSE controller, gripper (> 0 closes)], one action
  per simulator step (20 Hz); a new chunk is requested after `replan` actions.
* `policy_steps` (500) simulator steps of policy control, then the frozen worker's settling steps. No grasp assist:
  objects are held by friction only.
"""
import json
import time

import numpy as np

CONNECT_TRIES = 40
QUERY_TRIES = 5


def _quat2axisangle(quat):
    """xyzw quaternion -> axis-angle, as in the LIBERO evaluation client."""
    quat = np.array(quat, dtype=np.float64)
    quat[3] = min(max(quat[3], -1.0), 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if den < 1e-9:
        return np.zeros(3)
    return quat[:3] * 2.0 * np.arccos(quat[3]) / den


def _camera(sim, name):
    """A 256 x 256 frame of a named camera, rotated by 180 degrees (LIBERO convention)."""
    return np.ascontiguousarray(np.asarray(sim.render(width=256, height=256, camera_name=name))[::-1, ::-1])


def _connect(server):
    from openpi_client.websocket_client_policy import WebsocketClientPolicy
    for attempt in range(CONNECT_TRIES):
        try:
            return WebsocketClientPolicy(host=server)
        except (TimeoutError, OSError):
            if attempt == CONNECT_TRIES - 1:
                raise
            time.sleep(3 + attempt % 5)


def run_vla(session, args, output, record):
    import imageio
    from msgpack._cmsgpack import Packer as RawPacker
    from openpi_client import image_tools, msgpack_numpy
    from robosuite.controllers import load_controller_config

    env = session.env
    sim = session.simulator.sim
    def connect():
        c = _connect(args.server)
        # A library in the simulator process patches msgpack globally to its own array encoding, which a policy
        # server cannot read: pack with the plain C packer and the openpi array encoding.
        c._packer = RawPacker(default=msgpack_numpy.pack_array)
        return c

    client = connect()

    def infer(observation):
        # A server's first queries can block it for a while (model compilation) and drop the connection on a
        # keepalive timeout: reconnect and ask again.
        nonlocal client
        for attempt in range(QUERY_TRIES):
            try:
                return client.infer(observation)
            except Exception as exc:  # noqa: BLE001 - websockets connection errors
                if "ConnectionClosed" not in type(exc).__name__ or attempt == QUERY_TRIES - 1:
                    raise
                record(dict(kind="vla_reconnect", attempt=attempt + 1, error=str(exc)))
                time.sleep(5)
                client = connect()
    size = int(args.image_size)
    video = imageio.get_writer(str(output / "vla_view.mp4"), fps=20, macro_block_size=None)

    # The policy controls the arm with robosuite's OSC_POSE controller (the one LIBERO demonstrations use);
    # the scene's own joint controller is put back afterwards.
    robot = session.simulator.env.robots[0]
    scene_controller, scene_controller_config = robot.controller, robot.controller_config
    robot.controller_config = load_controller_config(default_controller="OSC_POSE")
    robot._load_controller()
    robot.controller.update_base_pose(robot.base_pos, robot.base_ori)
    robot.controller.reset_goal()
    session.simulator.env._action_dim = robot.action_dim

    addrs = np.asarray(env._panda_joint_qpos_addrs, dtype=int).reshape(-1)
    q0 = np.array(sim.data.qpos[addrs], dtype=np.float64)
    # progress toward the object the instruction names (never shown to the policy)
    actor = sim.model.body_name2id(session.binding.metadata["source"]["actor_root_body"])
    actor_start = np.array(sim.data.body_xpos[actor])
    hand_distance, actor_rise, log, latencies = [], [], [], []
    chunk, since = None, 0
    try:
        for t in range(args.policy_steps):
            if chunk is None or since >= min(args.replan, len(chunk)):
                since = 0
                exterior, wrist = _camera(sim, "agentview"), _camera(sim, "robot0_eye_in_hand")
                o = env._current_obs
                observation = {
                    "observation/image": image_tools.resize_with_pad(exterior, size, size),
                    "observation/wrist_image": image_tools.resize_with_pad(wrist, size, size),
                    "observation/state": np.concatenate([
                        np.asarray(o["robot0_eef_pos"], dtype=np.float64),
                        _quat2axisangle(o["robot0_eef_quat"]),
                        np.asarray(o["robot0_gripper_qpos"], dtype=np.float64)]),
                    "prompt": args.instruction,
                }
                if t == 0:
                    record(dict(kind="vla_observation_format", fields={
                        k: [type(v).__name__, str(getattr(v, "dtype", "")), list(getattr(v, "shape", []))]
                        for k, v in observation.items()}))
                    imageio.imwrite(str(output / "vla_first_exterior.png"), exterior)
                    imageio.imwrite(str(output / "vla_first_wrist.png"), wrist)
                started = time.time()
                chunk = np.asarray(infer(observation)["actions"])
                latencies.append(time.time() - started)
                video.append_data(np.concatenate([exterior, wrist], axis=1))
            action = np.asarray(chunk[since], dtype=np.float64)
            since += 1
            closed = bool(action[6] > 0)
            env._set_gripper(0.0 if closed else 1.0)
            command = np.concatenate([np.clip(action[:6], -1, 1), [1.0 - env._gripper_fraction * 2.0]])
            env._current_obs, env._current_reward, env._current_done, env._current_info = env.handle.step(command)
            env._sim_step_count += 1
            env.gripper_link_wxyz_xyz = np.concatenate([sim.data.xquat[env.gripper_link_idx],
                                                        sim.data.xpos[env.gripper_link_idx]])
            log.append([float(x) for x in action])
            hand_distance.append(float(np.linalg.norm(sim.data.xpos[env.gripper_link_idx] - sim.data.body_xpos[actor])))
            actor_rise.append(float(sim.data.body_xpos[actor][2] - actor_start[2]))
    finally:
        video.close()
        robot.controller, robot.controller_config = scene_controller, scene_controller_config
        session.simulator.env._action_dim = robot.action_dim
    q1 = np.array(sim.data.qpos[addrs], dtype=np.float64)
    (output / "vla_actions.json").write_text(json.dumps(log))
    summary = dict(instruction=args.instruction, server=args.server, policy_steps=len(log), queries=len(latencies),
                   replan=args.replan, image_size=size,
                   mean_latency_s=float(np.mean(latencies)) if latencies else None,
                   joint_displacement_rad=float(np.abs(q1 - q0).max()),
                   gripper_closed_steps=int(sum(a[6] > 0 for a in log)),
                   hand_to_object_start_m=hand_distance[0] if hand_distance else None,
                   hand_to_object_min_m=min(hand_distance) if hand_distance else None,
                   object_max_rise_m=max(actor_rise) if actor_rise else 0.0,
                   object_final_rise_m=actor_rise[-1] if actor_rise else 0.0,
                   object_final_shift_m=float(np.linalg.norm(sim.data.body_xpos[actor] - actor_start)))
    record(dict(kind="vla_summary", **summary))
    return summary
