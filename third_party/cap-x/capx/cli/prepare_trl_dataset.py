"""Build a TRL-compatible GRPO dataset from a CaP-X code-exec environment.

This is the TRL port of `capx.cli.prepare_verl_dataset`. The env-sampling
logic (spin up an env, pull the seeded prompt, grab the oracle program) is
unchanged. What changes is the output schema:

verl expects a nested layout:
    {"data_source": ..., "prompt": [...], "reward_model": {"style": ...,
     "ground_truth": {...}}, "extra_info": {"seed": ..., ...}}

TRL's GRPOTrainer instead just wants a flat `datasets.Dataset` with a
"prompt" column (chat-format is fine) plus whatever other columns your
reward function needs — TRL passes every extra column through to the
reward function as a keyword argument, batched as a list. So we flatten
straight to: data_source, prompt, ground_truth, seed, split, index.
"""

from __future__ import annotations

import functools
import json
import os
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import tyro
from tqdm import tqdm

os.environ.setdefault("MUJOCO_GL", "egl")

from capx.envs.tasks import get_config, get_exec_env
from capx.utils.parallel_eval import run_parallel_batches


def _generate_rows(
    indices: list[int],
    *,
    split: str,
    data_source: str,
    seed_base: int,
) -> list[dict]:
    env = get_exec_env(data_source)(get_config(data_source))
    rows: list[dict] = []
    try:
        for idx in tqdm(indices):
            env_seed = seed_base + idx
            env.reset(seed=env_seed)
            obs = env._get_observation()

            prompt = []
            for msg in obs["full_prompt"]:
                new_msg = msg.copy()
                # Same flattening as the verl script: keep content as a
                # plain string so tokenizer.apply_chat_template works for
                # text-only models.
                if isinstance(new_msg["content"], list):
                    parts = [p["text"] for p in new_msg["content"] if p.get("type") == "text"]
                    new_msg["content"] = "\n".join(parts)
                prompt.append(new_msg)

            rows.append(
                {
                    "data_source": data_source,
                    "prompt": prompt,
                    # Flat instead of nested under reward_model/extra_info.
                    "ground_truth": env.oracle_code if env.oracle_code is not None else "",
                    "seed": env_seed,
                    "split": split,
                    "index": idx,
                }
            )
    finally:
        env.close()
    return rows


def _sample_rows(
    *,
    split: str,
    size: int,
    data_source: str,
    seed_base: int,
    num_workers: int,
) -> list[dict]:
    if size <= 0:
        return []
    print("starting row sampling")
    trial_ids = list(range(size))
    batch_fn = functools.partial(
        _generate_rows,
        split=split,
        data_source=data_source,
        seed_base=seed_base,
    )
    rows = run_parallel_batches(trial_ids, num_workers=max(1, num_workers), batch_fn=batch_fn)
    rows.sort(key=lambda row: row["index"])
    return rows


@dataclass
class Args:
    """Create a TRL GRPO dataset seeded from a CaP-X code-exec environment."""

    output_dir: Path
    train_size: int = 512
    val_size: int = 128
    data_source: str = "franka_pick_place_code_env"
    seed: int = 0
    num_workers: int = 1


def main(args: Args) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("starting data generation")

    train_rows = _sample_rows(
        split="train",
        size=args.train_size,
        data_source=args.data_source,
        seed_base=args.seed,
        num_workers=args.num_workers,
    )
    val_rows = _sample_rows(
        split="val",
        size=args.val_size,
        data_source=args.data_source,
        seed_base=args.seed + 10000,
        num_workers=args.num_workers,
    )

    pq.write_table(pa.Table.from_pylist(train_rows), args.output_dir / "train.parquet")
    pq.write_table(pa.Table.from_pylist(val_rows), args.output_dir / "test.parquet")

    manifest = {
        "train": len(train_rows),
        "val": len(val_rows),
        "data_source": args.data_source,
        "seed": args.seed,
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Wrote TRL dataset to {args.output_dir} ({len(train_rows)} train / {len(val_rows)} val)")


if __name__ == "__main__":
    main(tyro.cli(Args))
