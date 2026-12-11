"""
SFT training script for the robot-manipulation code-gen dataset (sft_data.jsonl),
using TRL's SFTTrainer.

Setup:
    pip install trl transformers datasets accelerate --break-system-packages

Usage (single GPU):
    python train_sft.py \
        --data_path sft_data.jsonl \
        --model_name Qwen/Qwen2.5-7B-Instruct \
        --output_dir ./sft-out

Usage (multi-GPU via accelerate, e.g. on Betty):
    accelerate launch --num_processes 4 train_sft.py \
        --data_path sft_data.jsonl \
        --model_name Qwen/Qwen2.5-7B-Instruct \
        --output_dir ./sft-out
"""

import argparse

import torch
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

from capx.sft.training.eval_callback import EvalOnSaveCallback, MergeLoraOnSaveCallback
import os

import peft

from transformers import AutoModelForCausalLM
from peft import PeftModel
from safetensors import safe_open


def resolve_precision(precision: str) -> tuple[bool, bool]:
    """Return (use_bf16, use_fp16) given a --precision choice, auto-detecting GPU capability."""
    if precision == "bf16":
        return True, False
    if precision == "fp16":
        return False, True
    if precision == "fp32":
        return False, False

    # auto
    if not torch.cuda.is_available():
        print(
            "WARNING: no CUDA GPU visible to torch. Check `nvidia-smi` and that your "
            "installed torch build matches your driver's CUDA version. Falling back to fp32."
        )
        return False, False

    if torch.cuda.is_bf16_supported():
        return True, False  # Ampere+ (A100, H100, etc.)
    else:
        return False, True  # e.g. V100/Volta, which has no bf16 tensor core support


def parse_args():
    parser = argparse.ArgumentParser(description="SFT training on robot code-gen data")

    # Data
    parser.add_argument(
        "--data_path",
        type=str,
        default="sft_data.jsonl",
        help="Path to the .jsonl file with {'messages': [...]} rows",
    )
    parser.add_argument(
        "--eval_split",
        type=float,
        default=0.05,
        help="Fraction of data held out for eval (0 to disable)",
    )

    # Model
    parser.add_argument(
        "--model_name",
        type=str,
        required=True,
        help="HF model id or local path, e.g. Qwen/Qwen2.5-7B-Instruct",
    )
    parser.add_argument("--output_dir", type=str, default="./sft-out")

    # Sequence / batching
    parser.add_argument(
        "--max_length",
        type=int,
        default=4096,
        help="Max sequence length; sequences longer than this are truncated",
    )
    parser.add_argument(
        "--packing",
        action="store_true",
        help="Pack multiple examples per sequence (higher throughput, "
        "but mixes assistant_only_loss masking across packed examples "
        "less cleanly for very short-completion data)",
    )
    parser.add_argument("--per_device_train_batch_size", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)

    # Optimization
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--num_train_epochs", type=float, default=3.0)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--lr_scheduler_type", type=str, default="cosine")
    parser.add_argument("--weight_decay", type=float, default=0.0)

    # Memory / precision
    parser.add_argument(
        "--precision",
        type=str,
        default="auto",
        choices=["auto", "bf16", "fp16", "fp32"],
        help="'auto' picks bf16 if the GPU supports it (Ampere+), "
        "else fp16 (e.g. V100/Volta), else fp32 on CPU-only setups.",
    )
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True)

    # Loss masking: only train on assistant turns (recommended for chat-formatted data)
    parser.add_argument(
        "--assistant_only_loss",
        action="store_true",
        default=True,
        help="Compute loss only on assistant tokens, not system/user tokens. "
        "Requires a chat template with {%% generation %%} tags; TRL "
        "auto-patches templates for known model families (e.g. Qwen).",
    )
    parser.add_argument(
        "--loss_type",
        type=str,
        default="nll",
        choices=["nll", "chunked_nll", "dft"],
        help="'chunked_nll' (TRL's newer default) patches the model's forward "
        "for lower peak activation memory, but that patch breaks when the "
        "model has already been wrapped by accelerate's device-dispatch "
        "hooks (e.g. any CPU/meta-device offload). Default here is 'nll' "
        "to avoid that crash; switch to 'chunked_nll' only if you confirm "
        "the model loads fully on-GPU with no offloading.",
    )

    # Logging / checkpointing
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_strategy", type=str, default="epoch")
    parser.add_argument("--eval_strategy", type=str, default="epoch")
    parser.add_argument(
        "--report_to",
        type=str,
        default="none",
        help="e.g. 'wandb', 'tensorboard', or 'none'",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--eval_after_save",
        action="store_true",
        help="Launch eval_local.sh on each checkpoint as it's saved.",
    )
    parser.add_argument("--eval_script", type=str, default="./eval_local.sh")
    parser.add_argument(
        "--eval_vllm_gpus",
        type=str,
        default="6,7",
        help="GPUs for eval's vLLM server -- must not overlap "
        "training's GPU allocation.",
    )
    parser.add_argument(
        "--eval_launch_gpus",
        type=str,
        default="6,7",
        help="GPUs for eval's sim/tool servers.",
    )
    parser.add_argument(
        "--per_device_eval_batch_size",
        type=int,
        default=1,
        help="Batch size for sft eval split evaluation",
    )
    parser.add_argument(
        "--eval_accumulation_steps",
        type=int,
        default=1,
        help="Number of steps to accumulate gradients for sft eval",
    )

    # below for robosuite
    parser.add_argument("--eval_tiers", type=str, default="s1 s2")
    parser.add_argument("--eval_trials", type=int, default=20)
    parser.add_argument("--eval_gpus", type=str, default="6,7")

    # for llora
    parser.add_argument(
        "--use_lora",
        action="store_true",
        help="Train a LoRA adapter instead of full fine-tuning.",
    )
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora_target_modules",
        type=str,
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        help="Comma-separated module names to attach LoRA adapters to.",
    )
    parser.add_argument(
        "--lora_merge_and_save",
        action="store_true",
        default=True,
        help="After training, merge the LoRA adapter into the base "
        "weights and save a normal full checkpoint -- so "
        "eval_local.sh/remote_serve.py need no changes to load it.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # --- Load data ---
    dataset = load_dataset("json", data_files=args.data_path, split="train")

    if args.eval_split > 0:
        split = dataset.train_test_split(test_size=args.eval_split, seed=args.seed)
        train_dataset, eval_dataset = split["train"], split["test"]
    else:
        train_dataset, eval_dataset = dataset, None

    print(f"Train examples: {len(train_dataset)}")
    if eval_dataset is not None:
        print(f"Eval examples: {len(eval_dataset)}")

    # --- Precision ---
    use_bf16, use_fp16 = resolve_precision(args.precision)
    print(f"Precision: bf16={use_bf16}, fp16={use_fp16}")

    # --- LoRA ---
    peft_config = None
    if args.use_lora:
        from peft import LoraConfig

        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=args.lora_target_modules.split(","),
            task_type="CAUSAL_LM",
        )
        print(
            f"Using LoRA: r={args.lora_r}, alpha={args.lora_alpha}, "
            f"targets={args.lora_target_modules}"
        )

    # --- Config ---
    sft_config = SFTConfig(
        output_dir=args.output_dir,
        max_length=args.max_length,
        packing=args.packing,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type=args.lr_scheduler_type,
        weight_decay=args.weight_decay,
        bf16=use_bf16,
        fp16=use_fp16,
        loss_type=args.loss_type,
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        assistant_only_loss=args.assistant_only_loss,
        logging_steps=args.logging_steps,
        save_strategy=args.save_strategy,
        eval_strategy=args.eval_strategy if eval_dataset is not None else "no",
        report_to=args.report_to,
        seed=args.seed,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        eval_accumulation_steps=args.eval_accumulation_steps,
    )

    callbacks = []
    merge_callback = None
    if args.use_lora and args.lora_merge_and_save:
        # Must come before EvalOnSaveCallback so each checkpoint is fully
        # merged by the time eval queues it.
        merge_callback = MergeLoraOnSaveCallback(base_model_name=args.model_name)
        callbacks.append(merge_callback)

    if args.eval_after_save:
        callbacks.append(
            EvalOnSaveCallback(
                eval_script=args.eval_script,
                vllm_gpus=args.eval_vllm_gpus,
                launch_gpus=args.eval_launch_gpus,
                tiers=args.eval_tiers,
                trials=args.eval_trials,
            )
        )

    # --- Trainer ---
    trainer = SFTTrainer(
        model=args.model_name,
        args=sft_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        callbacks=callbacks,
        peft_config=peft_config,
    )

    if merge_callback is not None:
        merge_callback.trainer = trainer  # set now that trainer exists

    if args.use_lora and use_fp16:
        for name, param in trainer.model.named_parameters():
            if param.requires_grad:
                param.data = param.data.to(torch.float32)
        print("Cast trainable LoRA parameters to fp32", flush=True)

    trainer.train()

    if not args.use_lora:
        # Full fine-tune: save the final model + tokenizer to output_dir (checkpoint-* dirs also
        # carry optimizer states, ~4x the model size; this is the clean one to serve with vLLM).
        trainer.save_model(args.output_dir)
        trainer.processing_class.save_pretrained(args.output_dir)
        print(f"Saved final model to {args.output_dir}", flush=True)

    if args.use_lora:
        print("Saving LoRA adapter for final merge...")

        unwrapped = trainer.accelerator.unwrap_model(trainer.model)
        unwrapped.save_pretrained(args.output_dir)  # writes adapter_config.json + adapter weights
        trainer.processing_class.save_pretrained(args.output_dir)

        print("Merging LoRA adapter into base weights for final save...")

        base_model = AutoModelForCausalLM.from_pretrained(
            args.model_name, torch_dtype=torch.float16
        )
        peft_model = PeftModel.from_pretrained(base_model, args.output_dir)
        merged_model = peft_model.merge_and_unload()
        merged_model = merged_model.to(torch.float16)

        merged_model.save_pretrained(args.output_dir)  # overwrite adapter-format save with merged model
        del base_model, peft_model, merged_model

        # Verify the merge actually applied
        safetensors_path = os.path.join(args.output_dir, "model.safetensors")
        with safe_open(safetensors_path, framework="pt") as f:
            bad_keys = [k for k in f.keys() if "lora" in k.lower() or "base_layer" in k]
        if bad_keys:
            raise RuntimeError(
                f"Final merge did not actually apply! "
                f"{len(bad_keys)} unmerged keys remain, e.g. {bad_keys[:5]}"
            )

        for fname in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin"):
            fpath = os.path.join(args.output_dir, fname)
            if os.path.exists(fpath):
                os.remove(fpath)

        print(f"Final merged model saved to {args.output_dir}")

    else:
        trainer.save_model(args.output_dir)
        print(f"Model saved to {args.output_dir}")


if __name__ == "__main__":
    main()
