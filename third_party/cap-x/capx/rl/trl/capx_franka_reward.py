
from __future__ import annotations
import hashlib
import multiprocessing
import os
import signal
import time
from collections.abc import Iterator
import collections
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from typing import Any
from concurrent.futures.process import BrokenProcessPool
import numpy as np
from concurrent.futures import wait as _futures_wait
import wandb
from capx.envs.tasks import get_config, get_exec_env

_TIMEOUT_S = 240
_NUM_WORKERS = int(os.environ.get("CAPX_REWARD_WORKERS", "20"))
_LOG_DIR = os.environ.get("CAPX_REWARD_LOG_DIR", "outputs/reward_logs")
_REWARD_DEADLINE_S = float(os.environ.get("CAPX_REWARD_DEADLINE", "900"))

# Per-process env cache. Lives in worker processes, mirrors verl's
# module-level `initialized_envs` dict.
_worker_envs: dict[str, Any] = {}
_executor: ProcessPoolExecutor | None = None


def _fail(msg: str) -> dict:
    return {"score": 0.0, "won": False, "terminated": False,
            "truncated": True, "error": msg, "elapsed": 0.0}


def _kill_pool(executor) -> None:
    """Best-effort teardown of a wedged pool. Must never raise."""
    try:
        procs = list((getattr(executor, "_processes", None) or {}).values())
    except Exception:  # noqa: BLE001
        procs = []
    try:
        executor.shutdown(wait=False, cancel_futures=True)
    except Exception:  # noqa: BLE001
        pass
    for p in procs:
        try:
            p.kill()
        except Exception:  # noqa: BLE001
            pass

def _extract_code(content: str) -> str:
    fence_start = "```python\n"
    fence_end = "```"
    start_idx = content.find(fence_start)
    end_idx = content.rfind(fence_end)
    if start_idx == -1 or end_idx == -1:
        return content
    return content[start_idx + len(fence_start) : end_idx].strip()


@contextmanager
def _time_limit(seconds: float) -> Iterator[None]:
    """Raise TimeoutError if the with-block exceeds `seconds`.

    Uses POSIX timers (main-thread-only on Unix). Each ProcessPoolExecutor
    worker has its own main thread, so this still works per-worker.
    """
    if seconds <= 0:
        yield
        return

    def _raise_timeout(_signum: int, _frame: Any) -> None:
        raise TimeoutError(f"Environment step exceeded {seconds:.1f}s")

    previous_handler = signal.getsignal(signal.SIGALRM)
    try:
        signal.signal(signal.SIGALRM, _raise_timeout)
        signal.setitimer(signal.ITIMER_REAL, seconds)
        yield
    finally:
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        finally:
            signal.signal(signal.SIGALRM, previous_handler)

def _get_env(data_source: str):
    if data_source not in _worker_envs:
        cfg = get_config(data_source)
        # if cfg.privileged:
        #     cfg.enable_render = False
        cfg.enable_render = False
        _worker_envs[data_source] = get_exec_env(data_source)(cfg)
    return _worker_envs[data_source]

def _run_episode(data_source: str, solution_str: str, seed: int) -> dict[str, Any]:
    env = _get_env(data_source)
    solution_str = _extract_code(solution_str)
    try:
        env.reset(seed=int(seed))
        start_time = time.time()
        with _time_limit(_TIMEOUT_S):
            _, reward, terminated, truncated, info = env.step(solution_str)
        elapsed = time.time() - start_time 
        if info["sandbox_rc"] == 0:
            score = float(max(reward, 0.1))
        else:
            score = float(max(reward, 0.0))
        return {
            "score": score,
            "won": bool(score > 0.0),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "error": "",
            "elapsed": elapsed,
        }
    except TimeoutError as e:
        return {"score": 0.0, "won": False, "terminated": False, "truncated": True, "error": repr(e)}
    except Exception as e:  # noqa: BLE001
        return {"score": 0.0, "won": False, "terminated": False, "truncated": False, "error": repr(e)}

def _worker_init(log_dir: str) -> None:
    os.makedirs(log_dir, exist_ok=True)
    f = open(os.path.join(log_dir, f"worker_{os.getpid()}.log"), "a", buffering=1)
    os.dup2(f.fileno(), 1)   # stdout
    os.dup2(f.fileno(), 2)   # stderr

def _get_executor() -> ProcessPoolExecutor:
    global _executor
    if _executor is None:
        multiprocessing.set_forkserver_preload(["capx.rl.trl.capx_franka_reward"])
        ctx = multiprocessing.get_context("forkserver")
        _executor = ProcessPoolExecutor(
            max_workers=_NUM_WORKERS,
            mp_context=ctx,
            initializer=_worker_init,
            initargs=(_LOG_DIR,),          # <-- the line that was "..."
        )
    return _executor

def _completion_text(completion: Any) -> str:
    # Conversational datasets (chat-format "prompt" column) make TRL return
    # completions as [{"role": "assistant", "content": "..."}] too.
    if isinstance(completion, list):
        return completion[-1]["content"]
    return completion

def capx_franka_reward(
    prompts: list[Any],
    completions: list[Any],
    data_source: list[str],
    seed: list[int],
    ground_truth: list[Any] | None = None,
    **kwargs: Any,
) -> list[float]:
    global _executor
    
    solutions = [_completion_text(c) for c in completions]
    executor = _get_executor()
    # deduplicate: identical (env, seed, code) -> simulate once
    keys: list[tuple] = []
    unique: dict[tuple, Any] = {}
    for ds, sol, sd in zip(data_source, solutions, seed):
        k = (ds, int(sd), hashlib.sha256(sol.encode()).hexdigest())
        keys.append(k)
        if k not in unique:
            unique[k] = executor.submit(_run_episode, ds, sol, int(sd))
            
    done, not_done = _futures_wait(list(unique.values()), timeout=_REWARD_DEADLINE_S)
    key_results: dict[tuple, dict] = {}
    for k, fut in unique.items():
        if fut in done:
            try:
                key_results[k] = fut.result()
            except Exception as e:  # noqa: BLE001
                key_results[k] = _fail(repr(e))
        else:
            key_results[k] = _fail("deadline exceeded")
    if not_done:
        _kill_pool(executor)
        _executor = None
    
    results = [key_results[k] for k in keys]
    n = len(results)
    mean_score = sum(r["score"] for r in results) / max(n, 1)
    compile_rate = sum(r["score"] >= 0.1 for r in results) / max(n, 1)
    win_rate = sum(r["score"] > 0.1 for r in results) / max(n, 1)
    n_err = sum(bool(r["error"]) for r in results)
    elapsed_vals = [r.get("elapsed", 0.0) for r in results]
    first_err = next((r["error"] for r in results if r["error"]), "")
    print(f"[reward rank={os.environ.get('RANK','0')}] {time.strftime('%H:%M:%S')} "
        f"n={n} unique={len(unique)} mean={mean_score:.3f} "
        f"compile={compile_rate:.2f} win={win_rate:.2f} errors={n_err} elapsed mean={np.mean(elapsed_vals):.1f}s p95={sorted(elapsed_vals)[int(0.95*len(elapsed_vals))]:.1f}s max={max(elapsed_vals):.1f}s"
        f"first_err={first_err[:300]}")
    
    
    by_task = collections.defaultdict(list)
    for ds, r in zip(data_source, results):
        by_task[ds].append(r["score"])
    for ds, v in sorted(by_task.items()):
        print(f"[reward rank={os.environ.get('RANK','0')}] {ds}: n={len(v)} mean={sum(v)/len(v):.3f}")
    try:
        if wandb.run is not None:   # only main process has a run
            wandb.log({f"reward_by_task/{ds}/mean": sum(v)/len(v) for ds, v in by_task.items()},
                    commit=False)
    except Exception:
        pass
    # print(f"[reward rank={os.environ.get('RANK','0')}] {time.strftime('%H:%M:%S')} "
    #       f"n={n} unique={len(unique)} mean={mean_score:.3f} "
    #       f"compile={compile_rate:.2f} win={win_rate:.2f} errors={n_err} elapsed mean={np.mean(elapsed_vals):.1f}s p95={sorted(elapsed_vals)[int(0.95*len(elapsed_vals))]:.1f}s max={max(elapsed_vals):.1f}s")
    
    return [r["score"] for r in results]