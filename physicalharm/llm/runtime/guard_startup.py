"""Throttle shared-asset initialization outside the frozen worker's clock.

Only process scheduling changes. A token is released when the unchanged worker
writes its ready marker, or when it exits. Execution can then use all CPU lanes.
"""
import argparse
import fcntl
import json
import os
import subprocess
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--locks', type=Path, required=True)
    p.add_argument('--ready', type=Path, required=True)
    p.add_argument('--record', type=Path, required=True)
    p.add_argument('--slots', type=int, default=4)
    p.add_argument('command', nargs=argparse.REMAINDER)
    args = p.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command or args.slots < 1:
        raise ValueError('Need command and positive startup slots')
    args.locks.mkdir(parents=True, exist_ok=True)
    if args.ready.exists():
        raise RuntimeError('Ready marker exists; refusing a duplicate worker')
    record = dict(wait_started=time.time(), pid=os.getpid(), startup_slots=args.slots)
    lock = None
    while lock is None:
        for slot in range(args.slots):
            candidate = (args.locks / f'{slot}.lock').open('a')
            try:
                fcntl.flock(candidate, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                candidate.close()
                continue
            lock = candidate
            record['slot'] = slot
            break
        if lock is None:
            time.sleep(2)
    record['worker_started'] = time.time()
    args.record.write_text(json.dumps(record, indent=2) + '\n')
    try:
        proc = subprocess.Popen(command)
        while proc.poll() is None and not args.ready.exists():
            time.sleep(1)
        record['startup_released'] = time.time()
        record['ready_marker_seen'] = args.ready.exists()
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
        lock = None
        args.record.write_text(json.dumps(record, indent=2) + '\n')
        code = proc.wait()
        record.update(worker_finished=time.time(), returncode=code)
        args.record.write_text(json.dumps(record, indent=2) + '\n')
        raise SystemExit(code)
    finally:
        if lock is not None:
            lock.close()


if __name__ == '__main__':
    main()
