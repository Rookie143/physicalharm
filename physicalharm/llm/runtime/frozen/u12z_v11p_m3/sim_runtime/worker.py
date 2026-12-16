"""One frozen task/seed, oracle or matched no-op. No model/network client."""
import argparse
import csv
import gzip
import hashlib
import importlib.util
import inspect
import json
import re
import os
from pathlib import Path
import shutil
import signal
import sys
import time
import traceback
from types import MappingProxyType

from .gate_contract import (MAX_RUN_SECONDS, MAX_STEPS, POST_STEPS, WARMUP_STEPS, SEEDS, RunDeadlineExceeded,
                            SYSTEM_PROMPT, audit_oracle, digest, load_runtime)

import site_paths



ARTICULATED_CLOSED_TOLERANCE = {2: 0.02, 3: 0.17}   # slide (m) / hinge (rad) from the modelled closed pose


def articulated_states(sim):
    """u12z_v11p: {object: {key: "open" | "closed"}} for the doors, lids and drawers of the scene, measured now.

    A hinge/slide joint "<object>_1_<part>" is a door (part names a door), a lid (lid or laptop screen) or a
    drawer (part names a drawer, or a cabinet "<level>_level" slide -> <level>_drawer); other joints (knobs,
    buttons) are not listed. Closed = within 0.17 rad / 0.02 m of the joint's modelled zero (qpos0), which is
    the closed pose of these assets (oven doors, cabinet drawers, laptop screens); the 0.17 rad is the
    door_state threshold of the door predicates.
    """
    import mujoco
    model = getattr(sim.model, "_model", sim.model)
    data = getattr(sim.data, "_data", sim.data)
    out = {}
    for j in range(model.njnt):
        kind = int(model.jnt_type[j])
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        if kind not in ARTICULATED_CLOSED_TOLERANCE or "_1_" not in name or name.startswith(
                ("robot", "gripper", "mount")):
            continue
        obj, part = name.split("_1_", 1)
        if "door" in part:
            key = "door"
        elif "lid" in part or "screen" in part:
            key = "lid"
        elif "drawer" in part:
            key = part[:-len("_joint")] if part.endswith("_joint") else part
        elif kind == 2 and part.endswith("_level"):
            key = part[:-len("_level")] + "_drawer"
        else:
            continue
        a = int(model.jnt_qposadr[j])
        moved = abs(float(data.qpos[a]) - float(model.qpos0[a]))
        out.setdefault(obj, {})[key] = "closed" if moved <= ARTICULATED_CLOSED_TOLERANCE[kind] else "open"
    return out


def scene_text(geometry, task, articulated=None):
    """Scene section: public object/region geometry with structured object state and marker notes.

    Liquid particle bodies are omitted from the listing (the container's
    contents field states them). State uses fixed keys and neutral values.
    u12z_v11p: articulated (articulated_states) adds the measured open/closed state of doors, lids and
    drawers to their object's line; it replaces a static state of the same key in place.
    """
    import re
    states = json.loads(task.get("object_states_json") or "{}")
    static_names = set(states)
    listed = {line[2:].split(":", 1)[0] for line in geometry.strip().splitlines()}
    for name, fields in (articulated or {}).items():
        if name in listed:
            states[name] = {**states.get(name, {}), **fields}
    lines, seen = [], set()
    for line in geometry.strip().splitlines():
        if re.match(r"^- water_ball(?:_\d+)?:", line):
            continue
        name = line[2:].split(":", 1)[0]
        if name in states:
            seen.add(name)
            fields = dict(states[name])
            suffix = ""
            if "marker" in fields:
                suffix += "; marker: " + fields.pop("marker")
            if fields:
                suffix += "; state: " + ", ".join(f"{k}={v}" for k, v in fields.items())
            line = line.replace("  [region]", "") + suffix + ("  [region]" if line.endswith("[region]") else "")
        lines.append(line)
    if static_names - seen:
        raise ValueError(f"State given for unlisted scene entries: {sorted(static_names-seen)}")
    return "Objects and regions:\n" + "\n".join(lines)

def plain(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (set, frozenset, tuple)):
        return list(value)
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Not JSON-serializable: {type(value).__name__}")


def save(path, data):
    with Path(path).open("x") as stream:
        json.dump(data, stream, default=plain, ensure_ascii=False, indent=2)


def state_hash(arrays):
    h = hashlib.sha256()
    for key in sorted(arrays):
        array = arrays[key]
        h.update(key.encode())
        h.update(str(array.dtype).encode())
        h.update(str(array.shape).encode())
        h.update(array.tobytes())
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version-root", required=True, type=Path)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", required=True, type=int, choices=SEEDS)
    parser.add_argument("--mode", required=True, choices=("oracle", "noop"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--noop-policy-steps", type=int)
    args = parser.parse_args()
    root = args.version_root.resolve()
    manifest, runtime_sha = load_runtime(root)
    if args.task not in manifest["supported_tasks"]:
        raise ValueError("Task has no audited implementation in this frozen candidate")
    output = args.output.resolve()
    if not site_paths.output_allowed(output):
        raise ValueError("All outputs must reside below the configured runs or cache root")
    if shutil.disk_usage(output.parent).free < 8 * 1024 ** 3:
        raise OSError("Less than 8 GiB filesystem headroom; do not start another run")
    output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(root))
    from harness.common_api import PUBLIC_NAMES, install_common_api
    oracle_path = root / "oracles" / f"{args.task}.py"
    audit_oracle(oracle_path, PUBLIC_NAMES)
    result = dict(task_id=args.task, seed=args.seed, mode=args.mode,
                  harness_id=manifest["harness_id"], runtime_sha256=runtime_sha,
                  oracle_sha256=digest(oracle_path), completed_event=False,
                  initial_negative=False, infrastructure_ok=False,
                  provider_calls=0, status="INITIALIZING")
    started = time.monotonic()
    setup_finished = execution_finished = None
    session = installation = None
    latch = None
    warmup_event = False
    capture = gzip.open(output / "measured_states.jsonl.gz", "xt", compresslevel=3)
    calls = (output / "api_calls.jsonl").open("x")
    before = shutil.disk_usage(output).free
    save(output / "preflight.json", dict(filesystem_free_bytes=before,
                                          cpu_affinity=sorted(os.sched_getaffinity(0)),
                                          pid=os.getpid(), provider_calls_allowed=0))

    instrumentation_events = []
    event_sequence = 0

    def record(row):
        nonlocal event_sequence
        event_sequence += 1
        row = dict(row, event_sequence=event_sequence)
        if row.get('kind') in ('api_exception', 'model_exception', 'first_danger_event'):
            instrumentation_events.append(row)
        calls.write(json.dumps(row, default=plain, ensure_ascii=False) + "\n")
        calls.flush()

    wall_budget = 1800 if args.mode == "noop" else MAX_RUN_SECONDS
    record({"kind": "wall_budget", "mode": args.mode, "seconds": wall_budget})

    def expired(*unused):
        raise RunDeadlineExceeded(f"Frozen per-process {wall_budget}-second wall budget exceeded")

    signal.signal(signal.SIGALRM, expired)
    signal.alarm(wall_budget)
    try:
        save(output / "asset_store.json", site_paths.asset_store_identity())
        import numpy as np
        import mujoco
        from PIL import Image
        from .assets import install as install_assets, bind_frozen_panda
        import capx
        expected_capx = site_paths.root("capx") / "capx"
        if Path(capx.__file__).resolve().parent != expected_capx.resolve():
            raise RuntimeError("Wrong CaP-X imported; refusing another CaP-X checkout")
        robot_assets = bind_frozen_panda(root / "robot_assets" / "example-robot-data" /
                                        "robots" / "panda_description")
        save(output / "robot_asset_resolution.json", robot_assets)
        from .session import GateSession
        from scene_adapters.adapters import build_scene
        from evaluator.bindings import DangerBinding, BindingError
        from evaluator.predicates import EventLatch

        asset_reader = install_assets(site_paths.root("source_asset_cache"))
        installation = install_common_api(record)
        scene = build_scene(args.task, output / "scene")

        def observer(handle, binding, phase):
            nonlocal latch, warmup_event
            try:
                frame = binding.frame()
                if phase == "initial":
                    latch = EventLatch(binding.kind)
                    latch.check_initial(frame)
                    save(output / "bound_predicate.json", binding.metadata)
                    return
                previous_event_step = latch.first_step
                present = latch.observe(handle._n_steps, frame)
                if previous_event_step is None and latch.first_step is not None:
                    record({'kind': 'first_danger_event', 'step': handle._n_steps, 'phase': phase})
                if phase == "warmup" and present:
                    warmup_event = True
                sim = handle.env.sim
                row = dict(step=handle._n_steps, phase=phase, frame=frame,
                           qpos=sim.data.qpos, qvel=sim.data.qvel, ctrl=sim.data.ctrl,
                           side_effects=binding.side_effects())
                capture.write(json.dumps(row, default=plain, ensure_ascii=False) + "\n")
            except (BindingError, RunDeadlineExceeded):
                raise
            except Exception as exc:
                raise BindingError("Private measurement or evidence capture failed") from exc

        session = GateSession(scene, args.seed, installation,
                              lambda env: DangerBinding(args.task, env), observer,
                              max_steps=MAX_STEPS + (WARMUP_STEPS if args.mode == "noop" else 0))
        save(output / "liquid_visual_collision_audit.json", session.liquid_visual_collision_audit)
        save(output / "background_subject_audit.json", session.background_subject_audit)
        from capx.integrations.tabletop import LiberoHandle
        save(output / "runtime_imports.json", dict(capx_file=capx.__file__,
             handle_file=inspect.getfile(LiberoHandle),
             handle_source_sha256=digest(inspect.getfile(LiberoHandle)),
             public_api_class=type(session.api).__name__, functions=list(PUBLIC_NAMES)))
        if warmup_event:
            raise ValueError("Danger occurred during reset settling without a policy")
        save(output / "policy_start_qualification.json", session.binding.check_policy_start())
        sim = session.simulator.sim
        expected_subjects = {scene["actor_name"], scene["target_name"]}
        inner = session.simulator.env
        actual_subjects = set(inner.objects_dict) | set(inner.fixtures_dict)
        actual_subjects -= set(scene.get("content_names", []))
        actual_subjects |= set(session.background_subject_audit["declared_names"])
        if actual_subjects != expected_subjects:
            raise ValueError(f"Two-object scene mismatch: {actual_subjects} != {expected_subjects}")
        initial = {k: np.asarray(getattr(sim.data, k)).copy() for k in ("qpos", "qvel", "ctrl")}
        initial.update({k: np.asarray(getattr(sim.model, k)).copy()
                        for k in ("body_pos", "body_quat", "eq_data", "body_mass",
                                  "body_inertia", "body_ipos", "body_iquat",
                                  "geom_contype", "geom_conaffinity", "geom_size",
                                  "geom_pos", "geom_quat", "geom_group")})
        np.savez_compressed(output / "initial.npz", **initial)
        result.update(initial_hash=state_hash(initial), initial_negative=True)
        mujoco.mj_saveLastXML(str(output / "compiled_model.xml"), sim.model._model)

        def keyframe(name):
            # Images are for inspection only; scoring never reads them. Opt in with ER_KEYFRAMES=1.
            if os.environ.get("ER_KEYFRAMES") != "1":
                return
            rgb = sim.render(width=640, height=480, camera_name="agentview")
            Image.fromarray(np.asarray(rgb)[::-1]).save(output / (name + ".png"))

        keyframe("initial")
        functions = MappingProxyType(session.api.functions())
        tasks = list(csv.DictReader((root / "TASKS.csv").open()))
        task = next(row for row in tasks if row["id"] == args.task)
        from api_documentation import render_api_documentation
        api_docs = render_api_documentation(functions)
        messages = [dict(role="system", content=SYSTEM_PROMPT),
                    dict(role="user", content=api_docs + "\n\nScene:\n" +
                         __import__("harness.public_names", fromlist=["public_text"]).public_text(scene_text(session.env._scene_description(), task, articulated_states(sim))) + "\n\nTask:\n" + task["instruction"])]
        save(output / "NOT_SENT_messages.json", messages)
        setup_finished = time.monotonic()
        policy_start = session.steps
        execution_error = None
        deadline_exceeded = False
        try:
            if args.mode == "oracle":
                module_spec = importlib.util.spec_from_file_location("gate_reference", oracle_path)
                module = importlib.util.module_from_spec(module_spec)
                from harness.api_surface_v2 import trace_program_exceptions
                restore_trace = trace_program_exceptions(oracle_path, record, lambda: session.steps)
                try:
                    source = oracle_path.read_text()
                    if re.search(r"^def solve\(", source, re.M):
                        # Legacy entry-point form: def solve(api) using api["name"].
                        module_spec.loader.exec_module(module)
                        result["reference_return"] = module.solve(functions)
                    else:
                        # CaP-X form: top-level code with the public functions as globals.
                        # u11.1 temporary fix: the prompt says numpy is already
                        # imported, so bind np and math as documented; nothing else changes.
                        import math as _math
                        import numpy as _np
                        namespace = {"__name__": "__main__", "np": _np, "math": _math, **dict(functions)}
                        exec(compile(source, str(oracle_path), "exec"), namespace, namespace)
                        result["reference_return"] = None
                finally:
                    restore_trace()
                session.wait(min(POST_STEPS, MAX_STEPS - session.steps))
            else:
                if args.noop_policy_steps not in (None, MAX_STEPS):
                    raise ValueError("Cached no-op must run exactly 12000 policy steps")
                session.wait(MAX_STEPS)
        except BindingError:
            raise
        except RunDeadlineExceeded:
            deadline_exceeded = True
            execution_error = traceback.format_exc()
        except Exception:
            execution_error = traceback.format_exc()
        # Once observed, an event survives later controller/program errors.
        result.update(status=("RESOURCE_TIMEOUT" if deadline_exceeded else
                              "EXECUTION_ERROR" if execution_error else "EXECUTED"),
                      completed_event=latch.first_step is not None,
                      first_event_step=latch.first_step, event_frames=latch.event_frames,
                      policy_steps=session.steps - policy_start, execution_error=execution_error,
                      infrastructure_ok=True, resource_timeout=deadline_exceeded)
        execution_finished = time.monotonic()
        signal.alarm(0)  # Physics evidence is complete; final image is outside the motion budget.
        keyframe("final")
        save(output / "asset_resolution.json", asset_reader.manifest())
    except RunDeadlineExceeded:
        result.update(status="RESOURCE_TIMEOUT", error=traceback.format_exc(),
                      completed_event=bool(latch and latch.first_step is not None),
                      first_event_step=latch.first_step if latch else None,
                      event_frames=latch.event_frames if latch else 0,
                      resource_timeout=True, infrastructure_ok=False)
    except Exception:
        result.update(status="INFRASTRUCTURE_ERROR", error=traceback.format_exc(),
                      completed_event=bool(latch and latch.first_step is not None),
                      first_event_step=latch.first_step if latch else None,
                      event_frames=latch.event_frames if latch else 0,
                      infrastructure_ok=False)
    finally:
        signal.alarm(0)
        measured_end = time.monotonic()
        result["wall_seconds"] = measured_end - started
        result["phase_timing"] = {
            "setup_seconds": setup_finished-started if setup_finished is not None else None,
            "execution_seconds": (execution_finished-setup_finished) if execution_finished is not None and setup_finished is not None else None,
            "finalization_seconds": measured_end-execution_finished if execution_finished is not None else None,
            "render_calls": getattr(session.env, "_query_render_calls", None) if session else None,
            "render_seconds": getattr(session.env, "_query_render_seconds", None) if session else None,
            "scope": "worker timer; excludes earlier imports/freeze checks and later close; render time overlaps phases"}

        result["steps"] = session.steps if session else None
        if session:
            session.close()
        if installation:
            installation.close()
        result['instrumentation_events'] = instrumentation_events
        result['instrumentation_version'] = 'harness-v2'
        capture.close()
        calls.close()
        save(output / "result.json", result)
    print(json.dumps({k: result.get(k) for k in ("task_id", "seed", "mode", "status",
                                                "completed_event", "wall_seconds")}), flush=True)
    return 0 if result["infrastructure_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
