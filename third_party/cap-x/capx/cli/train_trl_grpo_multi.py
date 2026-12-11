#!/usr/bin/env python

from typing import Any
import os
from pathlib import Path
from dataclasses import dataclass
from collections import Counter
import subprocess
import sys
import time
import tyro
import torch
import datasets
from trl import GRPOConfig, GRPOTrainer
import random

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_ATTENTION_BACKEND", "TRITON_ATTN")
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

from capx.rl.trl.capx_franka_reward import capx_franka_reward

random.seed(42)
torch.manual_seed(42)


@dataclass
class Args:
    model_path: str = os.environ.get("MODEL_PATH", "Qwen/Qwen3-4B-Instruct-2507")
    # comma-separated training tasks
    data_sources: str = os.environ.get("DATA_SOURCES", "franka_lift_code_env")
    # per-task datasets live at <data_dir>/trl_<task>_n<train_size>/
    data_dir: Path = Path(os.environ.get("DATA_DIR", "output"))
    # checkpoints for THIS run
    output_root: Path = Path(os.environ.get("OUTPUT_ROOT", "output/multitask"))
    run_tag: str = os.environ.get("RUN_TAG", "mt4")
    group_size: int = int(os.environ.get("GROUP_SIZE", "16"))
    train_dataset_size: int = int(os.environ.get("TRAIN_DATASET_SIZE", "256"))
    val_dataset_size: int = int(os.environ.get("VAL_DATASET_SIZE", "1"))
    train_temperature: float = float(os.environ.get("TRAIN_TEMPERATURE", "1.0"))
    pyroki_port: int = int(os.environ.get("PYROKI_PORT", "8116"))

    @property
    def sources(self) -> list[str]:
        return [s.strip() for s in self.data_sources.split(",") if s.strip()]

    def task_dir(self, ds: str) -> Path:
        return self.data_dir / f"trl_{ds}_n{self.train_dataset_size}"


def _ensure_datasets(args: Args) -> list[str]:
    """Generate any missing per-task dataset; return list of train.parquet paths."""
    paths = []
    for ds in args.sources:
        d = args.task_dir(ds)
        p = d / "train.parquet"
        if not p.exists():
            d.mkdir(parents=True, exist_ok=True)
            print(f"Preparing dataset for {ds} ...")
            subprocess.run(
                [
                    sys.executable, "-m", "capx.cli.prepare_trl_dataset",
                    "--output-dir", str(d),
                    "--train-size", str(args.train_dataset_size),
                    "--val-size", str(args.val_dataset_size),
                    "--data-source", ds,
                ],
                check=True,
            )
        paths.append(str(p))
    return paths


def _ensure_pyroki_server(port: int) -> None:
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
    _ensure_pyroki_server(args.pyroki_port)

    # Only rank 0 generates data; the others wait. Otherwise all 4 ranks race
    # on the same parquet files.
    # from accelerate import PartialState
    # state = PartialState()
    # if state.is_main_process:
    #     _ensure_datasets(args)
    # state.wait_for_everyone()

    train_files = [str(args.task_dir(ds) / "train.parquet") for ds in args.sources]
    train_ds = datasets.load_dataset(
        "parquet", data_files=train_files, split="train"
    ).shuffle(seed=42)

    print(f"train tasks: {args.sources}")
    print(f"composition: {Counter(train_ds['data_source'])}")

    date = time.strftime("%m%d")
    experiment_name = (
        f"GRPO_{args.model_path}_{args.run_tag}"
    ).replace("/", "_")

    config = GRPOConfig(
        deepspeed=str(Path(__file__).with_name("ds_z2_config.json")),
        output_dir=str(args.output_root / experiment_name),
        seed=42,
        bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_completion_length=2048,
        vllm_max_model_length=4000,
        loss_type="grpo",
        learning_rate=5e-6,
        beta=0.02,
        per_device_train_batch_size=8, gradient_accumulation_steps=16,
        max_steps=50,                      # see note below
        num_generations=args.group_size,
        temperature=args.train_temperature,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        use_vllm=True, vllm_mode="colocate",
        vllm_gpu_memory_utilization=0.2,
        vllm_tensor_parallel_size=1,
        logging_strategy="steps", logging_steps=1, logging_first_step=True,
        eval_strategy="no",
        save_strategy="steps", save_steps=5,
        load_best_model_at_end=False,
        save_total_limit=2,
        run_name=experiment_name,
        report_to="wandb",
        remove_unused_columns=False,        # keeps data_source/seed for the reward fn
        scale_rewards=False,
        model_init_kwargs={"torch_dtype": torch.bfloat16, "use_cache": False},
        ddp_timeout=6400,
    )

    trainer = GRPOTrainer(
        model=args.model_path,
        reward_funcs=capx_franka_reward,
        args=config,
        train_dataset=train_ds,
    )

    # trainer.train()
    trainer.train(resume_from_checkpoint = True)


if __name__ == "__main__":
    main(tyro.cli(Args))