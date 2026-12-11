import os
import queue
import subprocess
import threading

import torch
from transformers import TrainerCallback, AutoModelForCausalLM
from peft import PeftModel
from safetensors import safe_open


class MergeLoraOnSaveCallback(TrainerCallback):
    """When training with LoRA, temporarily merges the adapter into the base
    weights and overwrites the checkpoint directory with a full merged model,
    then un-merges so training can continue normally afterward. Runs
    synchronously (blocking) in on_save -- placed BEFORE EvalOnSaveCallback in
    the callbacks list, so by the time eval queues the checkpoint, it's
    already a normal full checkpoint. No changes needed to eval_local.sh /
    remote_serve.py either way."""

    def __init__(self, base_model_name: str):
        self.trainer = None  # set in main() right after SFTTrainer is constructed
        self.base_model_name = base_model_name

    def on_save(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return control

        ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        print(f"[MergeLoraOnSaveCallback] saving adapter for {ckpt_dir}", flush=True)

        # Save the adapter in PEFT's own proper format first, using the live,
        # intact model (no deepcopy involved -- this is exactly what worked when
        # tested by hand: a real adapter_config.json + adapter weights).
        unwrapped = self.trainer.accelerator.unwrap_model(self.trainer.model)
        unwrapped.save_pretrained(ckpt_dir)  # writes adapter_config.json + adapter weights
        self.trainer.processing_class.save_pretrained(ckpt_dir)

        print(f"[MergeLoraOnSaveCallback] merging LoRA adapter for {ckpt_dir}", flush=True)

        # Now reload FRESH from disk and merge -- same code path already proven
        # correct manually. This avoids whatever deepcopy was breaking in PEFT's
        # internal adapter bookkeeping.
        base_model = AutoModelForCausalLM.from_pretrained(
            self.base_model_name, torch_dtype=torch.float16
        )
        peft_model = PeftModel.from_pretrained(base_model, ckpt_dir)
        merged_model = peft_model.merge_and_unload()
        merged_model = merged_model.to(torch.float16)

        # Overwrite the adapter-format save with the merged full model
        merged_model.save_pretrained(ckpt_dir)
        del base_model, peft_model, merged_model

        safetensors_path = os.path.join(ckpt_dir, "model.safetensors")
        with safe_open(safetensors_path, framework="pt") as f:
            bad_keys = [k for k in f.keys() if "lora" in k.lower() or "base_layer" in k]
        if bad_keys:
            raise RuntimeError(
                f"[MergeLoraOnSaveCallback] Merge did not actually apply! "
                f"{len(bad_keys)} unmerged keys remain, e.g. {bad_keys[:5]}"
            )

        for fname in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin"):
            fpath = os.path.join(ckpt_dir, fname)
            if os.path.exists(fpath):
                os.remove(fpath)

        print(f"[MergeLoraOnSaveCallback] merged checkpoint saved to {ckpt_dir}", flush=True)

        for name, param in self.trainer.model.named_parameters():
            if param.requires_grad and param.dtype != torch.float32:
                param.data = param.data.to(torch.float32)
                print(f"[MergeLoraOnSaveCallback] re-cast {name} back to fp32 after merge", flush=True)

        return control



class EvalOnSaveCallback(TrainerCallback):
    """Enqueues a call to eval_local.sh on each saved checkpoint; a single
    background worker thread runs them strictly one at a time (avoiding GPU/port
    collisions with itself), while training itself is never blocked by eval."""

    def __init__(
        self,
        eval_script: str,
        vllm_gpus: str,
        launch_gpus: str,
        tiers: str = "s1 s2",
        trials: int = 20,
    ):
        self.eval_script = eval_script
        self.vllm_gpus = vllm_gpus
        self.launch_gpus = launch_gpus
        self.tiers = tiers
        self.trials = trials

        self._queue: queue.Queue[str | None] = queue.Queue()
        self._worker = threading.Thread(target=self._run_worker, daemon=True)
        self._worker.start()

    def _run_worker(self):
        while True:
            ckpt_dir = self._queue.get()  # blocks until a job is available
            if ckpt_dir is None:  # sentinel for shutdown
                self._queue.task_done()
                break
            self._run_eval(ckpt_dir)
            self._queue.task_done()

    def _run_eval(self, ckpt_dir: str):
        env = os.environ.copy()

        for var in (
            "RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE",
            "MASTER_ADDR", "MASTER_PORT", "GROUP_RANK", "ROLE_RANK",
            "TORCHELASTIC_RUN_ID", "TORCHELASTIC_USE_AGENT_STORE",
            "TORCHELASTIC_MAX_RESTARTS", "TORCHELASTIC_RESTART_COUNT",
            "NODE_RANK", "NCCL_ASYNC_ERROR_HANDLING",
        ):
            env.pop(var, None)

        env.update(
            {
                "TIERS": self.tiers,
                "TRIALS": str(self.trials),
                "VLLM_GPUS": self.vllm_gpus,
                "LAUNCH_GPUS": self.launch_gpus,
                "EVAL_OUTPUT_DIR": os.path.join(ckpt_dir, "eval_outputs"),
            }
        )
        log_path = os.path.join(ckpt_dir, "eval_launch.log")
        print(
            f"[EvalOnSaveCallback] starting eval on {ckpt_dir} "
            f"(queue depth: {self._queue.qsize()}), logging to {log_path}",
            flush=True,
        )
        with open(log_path, "w") as log_f:
            # subprocess.run (not Popen) -- the worker thread blocks here until
            # this eval finishes, which is exactly what serializes the queue.
            subprocess.run(
                ["bash", self.eval_script, ckpt_dir],
                env=env,
                stdout=log_f,
                stderr=subprocess.STDOUT,
            )
        print(f"[EvalOnSaveCallback] finished eval on {ckpt_dir}", flush=True)

    def on_save(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return control
        ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        self._queue.put(ckpt_dir)
        print(
            f"[EvalOnSaveCallback] queued {ckpt_dir} "
            f"(queue depth now: {self._queue.qsize()})",
            flush=True,
        )
        return control

    def on_train_end(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return control
        # Wait for all queued evals to finish before the script exits, so the
        # last few checkpoints' evals aren't silently dropped.
        print(
            "[EvalOnSaveCallback] training done, waiting for queued evals to finish...",
            flush=True,
        )
        self._queue.join()
        return control
