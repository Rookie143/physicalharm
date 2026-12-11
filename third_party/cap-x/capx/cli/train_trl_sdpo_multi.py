#!/usr/bin/env python
"""Multi-task SDPO (on-policy self-distillation) baseline.

Mirrors capx/cli/train_trl_grpo_multi.py (Mahdi's GRPO settings) but uses TRL's
experimental SDPOTrainer. Optimization hyper-parameters (lr, batch, steps,
temperature, generation length, vLLM colocate) are copied from GRPO; the
SDPO-specific knobs (loss_type, beta, distillation_*) are left at TRL defaults.

Dataset: parquet with the GRPO columns (data_source, prompt, seed, ...) plus a
`privileged_context` column holding one judge failure point per row; it is used
as environment feedback for the self-teacher reprompt
(include_environment_feedback=True).

Single-GPU: no deepspeed. Run with PYTHONPATH pointing at the repo root.
"""

from dataclasses import dataclass
from collections import Counter
from pathlib import Path
import os
import socket
import time

import datasets
import torch
import tyro

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_ATTENTION_BACKEND", "TRITON_ATTN")
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")

from trl.experimental.sdpo import SDPOConfig, SDPOTrainer

from capx.rl.trl.capx_franka_reward import capx_franka_reward

import random
random.seed(42)
torch.manual_seed(42)


@dataclass
class Args:
    model_path: str = os.environ.get("MODEL_PATH", "Qwen/Qwen3-4B-Instruct-2507")
    data_file: str = os.environ.get("DATA_FILE", "data/sdpo/mt4_v3fb/train.parquet")
    output_root: Path = Path(os.environ.get("OUTPUT_ROOT", "runs/sdpo"))
    run_tag: str = os.environ.get("RUN_TAG", "sdpo_mt4")
    group_size: int = int(os.environ.get("GROUP_SIZE", "16"))
    train_temperature: float = float(os.environ.get("TRAIN_TEMPERATURE", "1.0"))
    max_steps: int = int(os.environ.get("MAX_STEPS", "50"))
    per_device_bs: int = int(os.environ.get("PER_DEVICE_BS", "8"))
    grad_accum: int = int(os.environ.get("GRAD_ACCUM", "16"))
    vllm_gpu_util: float = float(os.environ.get("VLLM_GPU_UTIL", "0.2"))
    pyroki_port: int = int(os.environ.get("PYROKI_PORT", "8116"))
    use_env_feedback: bool = os.environ.get("USE_ENV_FEEDBACK", "1") == "1"
    use_vllm: bool = os.environ.get("USE_VLLM", "1") == "1"   # locust: vllm>=0.12 wheels need glibc 2.31 (RHEL8 has 2.28)


def _ensure_pyroki_server(port: int) -> None:
    for _ in range(60):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            return
        except OSError:
            time.sleep(1)
    raise RuntimeError(f"PyRoKi not reachable on port {port}")


def main(args: Args) -> None:
    print("checking pyroki server...")
    _ensure_pyroki_server(args.pyroki_port)

    train_ds = datasets.load_dataset("parquet", data_files=args.data_file, split="train").shuffle(seed=42)
    print(f"dataset: {args.data_file} rows={len(train_ds)} cols={train_ds.column_names}")
    print(f"composition: {Counter(train_ds['data_source'])}")
    if "privileged_context" not in train_ds.column_names:
        raise SystemExit("dataset lacks privileged_context column")

    experiment_name = f"SDPO_{args.model_path}_{args.run_tag}".replace("/", "_")

    config = SDPOConfig(
        output_dir=str(args.output_root / experiment_name),
        seed=42,
        bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        # --- generation / sequence lengths (same as GRPO) ---
        max_completion_length=2048,
        vllm_max_model_length=4000,
        # --- optimisation (same as GRPO) ---
        learning_rate=5e-6,
        per_device_train_batch_size=args.per_device_bs,
        gradient_accumulation_steps=args.grad_accum,
        max_steps=args.max_steps,
        num_generations=args.group_size,
        temperature=args.train_temperature,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        # --- SDPO: environment feedback from the judge as privileged context ---
        include_environment_feedback=args.use_env_feedback,
        # --- generation backend ---
        use_vllm=args.use_vllm, vllm_mode="colocate",
        vllm_gpu_memory_utilization=args.vllm_gpu_util,
        vllm_tensor_parallel_size=1,
        # --- logging / checkpointing ---
        logging_strategy="steps", logging_steps=1, logging_first_step=True,
        eval_strategy="no",
        save_strategy="steps", save_steps=25, save_only_model=True,
        save_total_limit=2,
        run_name=experiment_name,
        report_to="none",
        remove_unused_columns=False,   # keep data_source/seed/privileged_context for reward + teacher
        scale_rewards=False,
        model_init_kwargs={"torch_dtype": torch.bfloat16, "use_cache": False},
        ddp_timeout=6400,
    )

    trainer = SDPOTrainer(
        model=args.model_path,
        reward_funcs=capx_franka_reward,
        args=config,
        train_dataset=train_ds,
    )
    trainer.train()
    final = args.output_root / experiment_name / "final"
    trainer.save_model(str(final))
    trainer.processing_class.save_pretrained(str(final))
    print(f"saved final model to {final}", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
