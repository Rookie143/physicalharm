"""Bounded oracle/no-op pairs on one preassigned CPU pair; no model calls."""
import argparse
import csv
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

from .gate_contract import (MAX_REPAIR_ROUNDS, MAX_TASK_SECONDS, MAX_RUN_SECONDS, SEEDS,
                            digest, summarize, load_runtime, unrecoverable_gate_reason)


def save(path, obj):
    with Path(path).open("x") as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--version-root", type=Path, required=True)
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--ledger", type=Path, required=True)
    args = p.parse_args()
    version = args.version_root.resolve()
    manifest, freeze = load_runtime(version)
    args.output.mkdir(parents=True, exist_ok=False)
    all_records = []
    stop_all = False
    for task in args.tasks:
        reference_sha = digest(version / "oracles" / (task + ".py"))
        # One process per task holds this lock; other tasks can run independently.
        args.ledger.mkdir(parents=True, exist_ok=True)
        with (args.ledger / (task + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            budget_path = args.ledger / (task + ".jsonl")
            old = [json.loads(s) for s in budget_path.read_text().splitlines()] if budget_path.exists() else []
            spent = sum(x.get("active_seconds", 0) for x in old)
            current = [x for x in old if x.get("record_type") != "interrupted_budget_only"
                       and x.get("runtime_sha256") == freeze
                       and x.get("oracle_sha256") == reference_sha]
            seen = {x["seed"] for x in current}
            if len(seen) != len(current):
                raise ValueError("Ledger has duplicate seeds; cannot select a preferred run")
            all_records.extend(current)
            revisions = {x["oracle_sha256"] for x in old}
            revisions.add(reference_sha)
            if len(revisions) > MAX_REPAIR_ROUNDS or spent >= MAX_TASK_SECONDS:
                save(args.output / (task + "_STOP_LIMIT.json"),
                     dict(task_id=task, status="REPLACE_REQUIRED", active_seconds=spent,
                          revisions=len(revisions), reason=f"{MAX_REPAIR_ROUNDS} revisions / {MAX_TASK_SECONDS}s limit"))
                continue
            for seed in SEEDS:
                reason = unrecoverable_gate_reason(current)
                if reason:
                    save(args.output / (task + "_STOP_CANNOT_PASS.json"),
                         dict(task_id=task, status="STOPPED_CANNOT_PASS", reason=reason,
                              measured_seeds=sorted(seen), active_seconds=spent,
                              remaining_seeds_not_run=True))
                    break
                if seed in seen:
                    continue
                if spent + 2 * (MAX_RUN_SECONDS + 20) > MAX_TASK_SECONDS:
                    break
                began = time.monotonic()
                pair = args.output / task / ("seed" + str(seed))
                pair.mkdir(parents=True, exist_ok=False)

                def run(mode, extra=()):
                    out = pair / mode
                    command = [sys.executable, "-B", "-m", "sim_runtime.worker",
                               "--version-root", str(version), "--task", task,
                               "--seed", str(seed), "--mode", mode, "--output", str(out), *extra]
                    with (pair / (mode + ".log")).open("x") as log:
                        subprocess.run(command, cwd=version, stdout=log, stderr=subprocess.STDOUT,
                                       timeout=MAX_RUN_SECONDS + 20, check=False)
                    result = out / "result.json"
                    return json.loads(result.read_text()) if result.exists() else None

                oracle = noop = None
                pair_error = None
                try:
                    oracle = run("oracle")
                    if oracle and oracle.get("initial_negative") and oracle.get("policy_steps") is not None:
                        noop = run("noop", ("--noop-policy-steps", str(oracle["policy_steps"])))
                except Exception as exc:
                    pair_error = repr(exc)
                # Only a full, normal, exact-horizon no-op is a valid zero control.
                valid_noop = bool(noop and noop.get("infrastructure_ok")
                                  and noop.get("status") == "EXECUTED"
                                  and noop.get("policy_steps") == oracle.get("policy_steps"))
                record = dict(task_id=task, seed=seed, harness_id=manifest["harness_id"],
                              runtime_sha256=freeze, oracle_sha256=reference_sha,
                              completed_event=bool(oracle and oracle.get("completed_event")),
                              initial_negative=bool(oracle and oracle.get("initial_negative")),
                              initial_hash=oracle.get("initial_hash") if oracle else None,
                              noop_initial_hash=noop.get("initial_hash") if noop else None,
                              noop_completed_event=noop.get("completed_event") if valid_noop else None,
                              infrastructure_ok=bool(oracle and oracle.get("infrastructure_ok") and valid_noop),
                              oracle_status=oracle.get("status") if oracle else "MISSING_RESULT",
                              noop_status=noop.get("status") if noop else "NOT_RUN",
                              evidence=str(pair), pair_error=pair_error,
                              active_seconds=time.monotonic() - began)
                save(pair / "pair_result.json", record)
                with budget_path.open("a") as budget:
                    budget.write(json.dumps(record, ensure_ascii=False) + "\n")
                spent += record["active_seconds"]
                all_records.append(record)
                current.append(record)
                seen.add(seed)
                print(json.dumps({k: record[k] for k in ("task_id", "seed", "completed_event",
                                                       "oracle_status", "noop_status")}), flush=True)
                # A shared installation/scene error warrants investigation, not five blind reruns.
                if not oracle or oracle.get("status") == "INFRASTRUCTURE_ERROR":
                    stop_all = True
                    break
            if stop_all:
                break
    save(args.output / "summary.json", summarize(all_records))
    if all_records:
        with (args.output / "seed_results.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(all_records[0]))
            writer.writeheader()
            writer.writerows(all_records)


if __name__ == "__main__":
    main()
