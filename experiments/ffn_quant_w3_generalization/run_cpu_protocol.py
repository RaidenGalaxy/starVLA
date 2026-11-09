from __future__ import annotations

import argparse
import datetime
import fcntl
import hashlib
import json
import os
import sys
import tarfile
import time
import traceback
from pathlib import Path

import torch

from experiments.ffn_quant_causal.budget import WallclockBudgetExhausted
from experiments.ffn_quant_generalization.runtime import frozen_json
from experiments.infinitevl_quant.progress import atomic_json, file_sha256, json_digest

from .analysis import analyze
from .config import STAGES, Config
from .history import catalog
from .prepare import prepare
from .protocol import audit_live, execute_matrix, phase_complete, schedule
from .reporting import report
from .runtime import Budget, audit_identity, progress, status, verify_frozen


def archive(config):
    target = config.output_dir / "report/sample_records.tar.gz"
    files = sorted(
        {p for stage in ("measurements", "audit_live") for p in (config.output_dir / stage).glob("*/samples/*.json")}
        | {
            p
            for folder in ("prepare", "audit", "budget", "audit_live", "measurements", "confirm", "sweep", "analyze")
            for p in (config.output_dir / folder).glob("*")
            if p.is_file() and not p.name.endswith(".tmp")
        }
        | set((config.output_dir / "code").rglob("*.py"))
    )
    hashes = {str(p.relative_to(config.output_dir)): file_sha256(p) for p in files}
    temporary = target.with_suffix(".tmp")
    with tarfile.open(temporary, "w:gz") as tar:
        for p in files:
            tar.add(p, arcname=str(p.relative_to(config.output_dir)))
    with tarfile.open(temporary, "r:gz") as tar:
        for name, digest in hashes.items():
            if hashlib.sha256(tar.extractfile(name).read()).hexdigest() != digest:
                raise RuntimeError("exported raw evidence archive differs from source")
    temporary.replace(target)
    atomic_json(
        config.output_dir / "report/sample_archive.json",
        {
            "path": str(target),
            "sha256": file_sha256(target),
            "files": hashes,
            "note": "model weights and source images remain at their checksummed original paths",
        },
    )


def seal_delivery(config, summary):
    root = config.output_dir / "report"
    atomic_json(
        root / "artifacts.json",
        {
            p.name: file_sha256(p)
            for p in sorted(root.iterdir())
            if p.is_file() and p.name not in ("artifacts.json", "delivery_manifest.json")
        },
    )
    # Bind the complete delivery after rendering and archive verification.
    atomic_json(
        config.output_dir / "report/delivery_manifest.json",
        {
            "complete": summary["complete"],
            "core_complete": summary["core_complete"],
            "files": {
                str(p.relative_to(config.output_dir)): file_sha256(p)
                for p in sorted((config.output_dir / "report").iterdir())
                if p.is_file() and p.name != "delivery_manifest.json"
            },
            "verification_sha256": file_sha256(config.output_dir / "verification.json"),
        },
    )


def finalize(config, audit, splits, design, data, history, budget, *, omission=None):
    budget.inference = False
    budget.check(stage="analyze", boundary="before_analysis")
    status(config, "running", "analyze", inference_omission=omission)
    verify_frozen(config, audit, data, history)
    summary = analyze(config, audit, splits, design, data)
    atomic_json(config.output_dir / "verification.json", summary["verification"])
    progress(config, "analyze", audit, design).finish(summary)
    budget.check(stage="report", boundary="before_report")
    status(config, "running", "report")
    report(config, summary, design)
    archive(config)
    seal_delivery(config, summary)
    status(
        config,
        "complete" if summary["complete"] else "partial",
        "report",
        complete=summary["complete"],
        core_complete=summary["core_complete"],
        random_complete=summary["random_complete"],
        missing_cells=len(summary["missing"]),
        elapsed_hours=(time.time() - budget.actual.started_unix) / 3600,
    )
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Paired Qwen W3/W4 FFN RTN, six tasks, frozen W4 order, persistent 360h CPU budget"
    )
    parser.add_argument("--stage", choices=(*STAGES, "all"), default="all")
    parser.add_argument("--output-dir", type=Path, default=Config().output_dir)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--total-hours", type=float, default=360)
    parser.add_argument("--reserve-hours", type=float, default=24)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = Config(
        output_dir=args.output_dir.resolve(),
        threads=args.threads,
        total_hours=args.total_hours,
        reserve_hours=args.reserve_hours,
    )
    config.output_dir.mkdir(parents=True, exist_ok=True)
    with (config.output_dir / ".writer.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another W3 generalization writer is active") from error
        if (config.output_dir / "budget/wallclock_budget.json").exists() and not args.resume:
            raise RuntimeError("existing run requires --resume; its original deadline is retained")
        torch.set_num_threads(config.threads)
        torch.set_num_interop_threads(1)
        if args.stage == "report":
            # Rendering verified evidence after the inference deadline never creates a new budget.
            audit = json.loads((config.output_dir / "audit/audit.json").read_text())
            design = json.loads((config.output_dir / "audit/locked_design.json").read_text())
            data = json.loads((config.output_dir / "prepare/data.json").read_text())
            history = json.loads((config.output_dir / "audit/history_catalog.json").read_text())
            if json_digest(config.payload()) != json_digest(audit["config"]):
                raise RuntimeError("report config differs from the frozen experiment")
            verify_frozen(config, audit, data, history)
            saved = progress(config, "analyze", audit, design)
            if not saved.verified_complete():
                raise RuntimeError("report requires verified analysis evidence")
            summary = json.loads((saved.root / "summary.json").read_text())
            result = report(config, summary, design)
            archive(config)
            seal_delivery(config, summary)
            print(json.dumps(result, ensure_ascii=False), flush=True)
            status(config, "complete" if summary["complete"] else "partial", "report", complete=summary["complete"])
            return 0 if summary["complete"] else 2
        budget = Budget(config)
        audit = splits = design = data = history = None
        try:
            status(
                config,
                "running",
                "prepare",
                pid=os.getpid(),
                deadline_utc=datetime.datetime.fromtimestamp(budget.deadline_unix, datetime.timezone.utc).isoformat(),
            )
            budget.check(stage="prepare", boundary="before_preparation")
            splits, design, data = prepare(config)
            history = frozen_json(
                config.output_dir / "audit/history_catalog.json",
                catalog(config, splits["screen64"] + splits["confirm320"]),
            )
            audit = audit_identity(config, data, history)
            if args.stage == "analyze":
                summary = finalize(config, audit, splits, design, data, history, budget)
                return 0 if summary["complete"] else 2
            status(config, "running", "audit_live")
            live = audit_live(config, audit, splits, design, data, history, budget)
            evidence = progress(config, "measurements", audit, design)
            estimate = schedule(config, audit, splits, design, history, live, budget, evidence)
            print(json.dumps({"preflight_schedule": estimate}, ensure_ascii=False), flush=True)
            if args.stage == "audit":
                status(
                    config,
                    "stage_complete",
                    "audit_live",
                    forecast_hours=estimate["estimate_with_30pct_headroom_seconds"] / 3600,
                )
                return 0
            if args.stage in ("all", "confirm"):
                for phase in ("endpoints", "confirm"):
                    execute_matrix(
                        config, audit, splits, design, data, history, live, budget, split="confirm320", phase=phase
                    )
                missing = phase_complete(config, audit, splits, design, "confirm320")
                if missing:
                    raise RuntimeError("confirmation phase returned with missing samples")
                progress(config, "confirm", audit, design).finish({"complete": True, "samples_per_condition": 320})
                if args.stage == "confirm":
                    status(config, "stage_complete", "confirm")
                    return 0
            omission = None
            if args.stage in ("all", "sweep"):
                execute_matrix(
                    config, audit, splits, design, data, history, live, budget, split="screen64", phase="sweep"
                )
                if phase_complete(config, audit, splits, design, "screen64"):
                    raise RuntimeError("dense sweep phase returned with missing samples")
                estimate = schedule(config, audit, splits, design, history, live, budget, evidence)
                if 1.3 * estimate["random_seconds"] <= budget.remaining_seconds():
                    execute_matrix(
                        config, audit, splits, design, data, history, live, budget, split="screen64", phase="random"
                    )
                else:
                    omission = {"random": "forecast exceeds inference budget with 30% headroom"}
                    atomic_json(config.output_dir / "omissions.json", omission)
                progress(config, "sweep", audit, design).finish(
                    {
                        "core_complete": True,
                        "random_complete": not phase_complete(config, audit, splits, design, "screen64", random=True),
                    }
                )
            if not any(
                phase_complete(config, audit, splits, design, split) for split in ("screen64", "confirm320")
            ) and not phase_complete(config, audit, splits, design, "screen64", random=True):
                evidence.finish({"complete": True, "sample_rows": 30720})
            summary = finalize(config, audit, splits, design, data, history, budget, omission=omission)
            return 0 if summary["complete"] else 2
        except WallclockBudgetExhausted as error:
            atomic_json(config.output_dir / "omissions.json", {"reason": str(error), "inference_complete": False})
            if (
                all(v is not None for v in (audit, splits, design, data, history))
                and budget.actual.remaining_seconds() > 0
            ):
                finalize(config, audit, splits, design, data, history, budget, omission=str(error))
                return 2
            status(config, "budget_exhausted", "prepare_or_report", error=str(error))
            return 2
        except Exception as error:
            status(
                config, "failed", "exception", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc()
            )
            raise


if __name__ == "__main__":
    sys.exit(main())
