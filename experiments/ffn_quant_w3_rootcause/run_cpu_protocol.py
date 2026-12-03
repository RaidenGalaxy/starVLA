from __future__ import annotations

import argparse
import fcntl
import json
import os
import time
import traceback
from pathlib import Path

import torch

from experiments.ffn_quant_causal.budget import WallclockBudget, WallclockBudgetExhausted
from experiments.infinitevl_quant.progress import atomic_json

from .data import prepare
from .design import Config
from .measurement import identity
from .protocol import run
from .report import publish


def execute(config, stage, resume):
    root = config.output_dir
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".writer.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another root-cause experiment writer is active") from error
        if stage == "prepare":
            splits, metadata = prepare(config)
            print(json.dumps({"samples": {k: len(v) for k, v in splits.items()}, "datasets": metadata["counts"]}))
            return 0

        if (root / "budget/wallclock_budget.json").exists() and not resume:
            raise RuntimeError("use --resume to continue the original experiment and its deadline")
        guard = WallclockBudget.open_or_create(
            root / "budget", wallclock_hours=config.total_hours, config_digest=config.digest(), create=True
        )

        def status(state, **more):
            file = root / "status.json"
            previous = json.loads(file.read_text()) if file.exists() else {}
            atomic_json(
                file,
                {
                    **previous,
                    "status": state,
                    "requested_stage": stage,
                    "pid": os.getpid(),
                    "started_unix": guard.started_unix,
                    "deadline_unix": guard.deadline_unix,
                    "updated_unix": time.time(),
                    **more,
                },
            )

        torch.set_num_threads(config.threads)
        torch.set_num_interop_threads(1)
        latest = {}

        def checkpoint(results):
            nonlocal latest
            latest = dict(results)
            publish(config, latest, "running")
            status("running", completed_sections=list(latest))

        try:
            status("running", stage="prepare", error=None)
            guard.check(stage="prepare", boundary="before_data")
            data, metadata = prepare(config)
            status("running", stage="identity", prepared_samples={k: len(v) for k, v in data.items()})
            audit = identity(config, metadata)
            status("running", stage="replay")
            latest = run(config, audit, guard, data, metadata["samples"], stage, checkpoint)
            state = "complete" if stage == "all" else "stage_complete"
            publish(config, latest, state)
            status(state, stage=stage, completed_sections=list(latest), gate=latest.get("gate"))
            return 0
        except WallclockBudgetExhausted as error:
            if latest:
                publish(config, latest, "budget_exhausted")
            status("budget_exhausted", error=str(error), completed_sections=list(latest))
            return 2
        except Exception as error:
            if latest:
                publish(config, latest, "partial")
            status("failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
            raise


def main():
    defaults = Config()
    parser = argparse.ArgumentParser(description="Independent Qwen W3 RTN reversal and conditional causal follow-up")
    parser.add_argument("--stage", choices=("prepare", "audit", "replicate", "all"), default="all")
    parser.add_argument("--output-dir", type=Path, default=defaults.output_dir)
    parser.add_argument("--threads", type=int, default=defaults.threads)
    parser.add_argument("--total-hours", type=float, default=defaults.total_hours)
    parser.add_argument("--comparison-model", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = Config(
        output_dir=args.output_dir.resolve(),
        threads=args.threads,
        total_hours=args.total_hours,
        comparison_model=args.comparison_model,
    )
    return execute(config, args.stage, args.resume)


if __name__ == "__main__":
    raise SystemExit(main())
