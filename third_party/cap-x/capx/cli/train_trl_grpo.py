#!/usr/bin/env python

from typing import Any
import os
from pathlib import Path
from dataclasses import dataclass
import subprocess
import sys
import time
import tyro
import torch
import datasets
from trl import GRPOConfig, GRPOTrainer

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_ATTENTION_BACKEND", "TRITON_ATTN")
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

from capx.rl.trl.capx_franka_reward import capx_franka_reward


@dataclass
class Args:
    model_path: str = os.environ.get("MODEL_PATH", "Qwen/Qwen2.5-Coder-7B-Instruct")
    data_root: Path = Path(os.environ.get("DATA_ROOT", str(Path.home() / "data" / "capx" / "franka")))
    data_source: str = os.environ.get("DATA_SOURCE", "franka_pick_place_code_env")
    group_size: int = int(os.environ.get("GROUP_SIZE", "16"))
    train_dataset_size: int = int(os.environ.get("TRAIN_DATASET_SIZE", "256"))
    val_dataset_size: int = int(os.environ.get("VAL_DATASET_SIZE", "256"))
    train_temperature: float = float(os.environ.get("TRAIN_TEMPERATURE", "1.0"))
    pyroki_port: int = int(os.environ.get("PYROKI_PORT", "8116"))


def _ensure_dataset(args: Args) -> None:
    """Generate dataset if it does not exist.
    """
    if (args.data_root / "train.parquet").exists():
        return
    args.data_root.mkdir(parents=True, exist_ok=True)
    print("Preparing dataset...")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "capx.cli.prepare_trl_dataset",
            "--output-dir",
            str(args.data_root),
            "--train-size",
            str(args.train_dataset_size),
            "--val-size",
            str(args.val_dataset_size),
            "--data-source",
            args.data_source,
        ],
        check=True,
    )

def _ensure_pyroki_server(port: int) -> None:
    """Server is started by the bash launcher; here we only wait for it."""
    import socket
    for _ in range(60):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            return
        except OSError:
            time.sleep(1)
    raise RuntimeError(f"PyRoKi not reachable on port {port}")

def main(args: Args) -> None:
    print("setting up pyroki server...")
    _ensure_pyroki_server(args.pyroki_port)      # no more "pyroki_proc =" (returns nothing)
    _ensure_dataset(args)

    train_ds = datasets.load_dataset("parquet", data_files=str(args.data_root / "train.parquet"), split="train")
    val_ds = datasets.load_dataset("parquet", data_files=str(args.data_root / "test.parquet"), split="train")

    date = time.strftime("%m%d")
    experiment_name = (
        f"test_{args.model_path}_{args.data_source}_{date}"
        f"_temperature_{args.train_temperature}_group_size_{args.group_size}"
    ).replace("/", "_")

    config = GRPOConfig(
        deepspeed=str(Path(__file__).with_name("ds_z2_config.json")),
        output_dir=str(args.data_root / "checkpoints" / "capx" / experiment_name),
        seed=42,
        bf16=True, gradient_checkpointing=True, 
        gradient_checkpointing_kwargs={"use_reentrant": False},
        # --- data / sequence lengths (verl: data.*) ---
        max_completion_length=1024,
        # --- optimization (verl: actor_rollout_ref.actor.*) ---
        loss_type = "grpo",
        learning_rate=5e-6,
        beta=0.02,
        per_device_train_batch_size=8, gradient_accumulation_steps=8,
        max_steps = 50, 
        num_generations=args.group_size,
        temperature=args.train_temperature,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        # --- generation backend ---
        use_vllm=True, vllm_mode="colocate",
        vllm_gpu_memory_utilization=0.45,
        vllm_tensor_parallel_size=1,
        # --- checkpointing / logging (verl: trainer.*) ---
        logging_strategy="steps", logging_steps=1, logging_first_step=True,
        eval_strategy="no",
        save_strategy="steps", save_steps=25, save_only_model= True,
        load_best_model_at_end=False,
        # log_completions=True,
        # Required so data_source/seed columns survive into the reward fn.
        run_name=experiment_name,
        report_to="wandb",
        remove_unused_columns=False,
        scale_rewards= False,
        model_init_kwargs={
            "torch_dtype": torch.bfloat16,
            "use_cache": False,     
        },
    )

    trainer = GRPOTrainer(
        model=args.model_path,
        reward_funcs=capx_franka_reward,
        args=config,
        train_dataset=train_ds,
        eval_dataset=val_ds,
    )

    trainer.train()


if __name__ == "__main__":
    main(tyro.cli(Args))
