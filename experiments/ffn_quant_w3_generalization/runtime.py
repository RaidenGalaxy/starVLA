from __future__ import annotations

import datetime
import importlib.metadata
import json
import math
import platform
import time
from pathlib import Path

import torch

from experiments.ffn_quant_causal.budget import WallclockBudget, WallclockBudgetExhausted
from experiments.ffn_quant_generalization.runtime import engine_for as engine_for
from experiments.ffn_quant_generalization.runtime import frozen_json, model_identity
from experiments.ffn_quant_rootcause.evidence import EvidenceProgress, implementation_identity
from experiments.ffn_quant_rootcause.interventions import Intervention
from experiments.infinitevl_quant.progress import atomic_json, file_sha256, json_digest

from .config import COMPUTE, MODELS, ROOT
from .history import history_key, spec_digest, validate_token_metrics


class Budget:
    def __init__(self, config, *, create=True):
        self.config = config
        self.actual = WallclockBudget.open_or_create(
            config.output_dir / "budget",
            wallclock_hours=config.total_hours,
            config_digest=config.digest(),
            create=create,
        )
        self.deadline_unix = self.actual.deadline_unix
        self.inference = True

    def remaining_seconds(self):
        return self.actual.remaining_seconds() - (self.config.reserve_hours * 3600 if self.inference else 0)

    def check(self, **kwargs):
        self.actual.check(**kwargs)
        if self.remaining_seconds() <= 0:
            raise WallclockBudgetExhausted("inference stopped to preserve the 24-hour analysis reserve")


def progress(config, stage, audit, design):
    return EvidenceProgress(
        config.output_dir,
        stage,
        config_digest=config.digest(),
        inputs={"audit": json_digest(audit), "design": json_digest(design)},
    )


def runtime_identity():
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "mkldnn_enabled": torch.backends.mkldnn.enabled,
        "packages": {
            n: importlib.metadata.version(n)
            for n in (
                "transformers",
                "numpy",
                "Pillow",
                "tokenizers",
                "safetensors",
                "qwen-vl-utils",
                "scipy",
                "pyarrow",
                "huggingface-hub",
                "matplotlib",
            )
        },
    }


def audit_identity(config, data, history):
    historical = json.loads((config.history_dir / "audit/audit.json").read_text())
    models = {kind: model_identity(kind, Path(historical["models"][kind]["path"])) for kind in MODELS}
    for kind in MODELS:
        if models[kind] != historical["models"][kind]:
            raise RuntimeError(f"checkpoint/tokenizer identity changed: {kind}")
    runtime = runtime_identity()
    if runtime != historical["runtime"]:
        raise RuntimeError("runtime differs from historical W4; comparable historical import is disabled")
    implementation = implementation_identity()
    if implementation != historical["implementation"]:
        raise RuntimeError("inherited numerical implementation changed")
    driver = {
        str(p.relative_to(ROOT)): file_sha256(p)
        for package in ("ffn_quant_w3_generalization", "ffn_quant_generalization", "ffn_quant_compression")
        for p in sorted((ROOT / "experiments" / package).glob("*.py"))
    }
    for name, digest in historical["driver_files"].items():
        if file_sha256(ROOT / name) != digest:
            raise RuntimeError("historical generalization source changed")
    for name, digest in {**implementation["files"], **driver}.items():
        snapshot = config.output_dir / "code" / name
        if snapshot.exists():
            if file_sha256(snapshot) != digest:
                raise RuntimeError("frozen source snapshot changed")
        else:
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            temporary = snapshot.with_suffix(".tmp")
            temporary.write_bytes((ROOT / name).read_bytes())
            temporary.replace(snapshot)
    return frozen_json(
        config.output_dir / "audit/audit.json",
        {
            "config": config.payload(),
            "models": models,
            "runtime": runtime,
            "driver_files": driver,
            "implementation": implementation,
            "data_identity": json_digest(data),
            "history_identity": json_digest(history),
            "compute": COMPUTE,
        },
    )


def verify_frozen(config, audit, data, history):
    if runtime_identity() != audit["runtime"] or implementation_identity() != audit["implementation"]:
        raise RuntimeError("runtime or numerical implementation changed during execution")
    for name, digest in audit["driver_files"].items():
        if file_sha256(ROOT / name) != digest:
            raise RuntimeError("driver source changed during execution")
    for name, digest in {**audit["implementation"]["files"], **audit["driver_files"]}.items():
        if file_sha256(config.output_dir / "code" / name) != digest:
            raise RuntimeError("frozen source snapshot changed during execution")
    for mapping in (data["files"], data["source_files"], history["frozen_files"]):
        for name, digest in mapping.items():
            if file_sha256(Path(name)) != digest:
                raise RuntimeError(f"frozen source changed: {name}")
    for item in (*history["reusable"].values(), *history["legacy"].values()):
        if file_sha256(Path(item["path"])) != item["sha256"]:
            raise RuntimeError("historical source row changed during execution")
    for model in audit["models"].values():
        for name, digest in model["files"].items():
            if file_sha256(Path(model["path"]) / name) != digest:
                raise RuntimeError("checkpoint changed during execution")
    if json.loads((config.output_dir / "prepare/data.json").read_text()) != data:
        raise RuntimeError("frozen data metadata changed")
    if json.loads((config.output_dir / "audit/history_catalog.json").read_text()) != history:
        raise RuntimeError("historical catalog changed")


def unit_for(audit, kind, condition, digest):
    return {
        "operation": "teacher",
        "condition": condition,
        "spec": Intervention.from_payload(condition["spec"]).payload(),
        "input_digest": digest,
        "model": audit["models"][kind]["content_sha256"],
        "audit": json_digest(audit),
        "compute": COMPUTE,
    }


def variant(kind, split, label):
    return f"{kind}__{split}__{label}"


def evaluate(engine, sample, split, rec, audit, data, history, *, allow_import=True):
    kind, evidence = engine.bundle.kind, engine.progress
    _, teacher, _, positions, digest = engine.inputs(sample)
    name = variant(kind, split, rec["id"])
    unit = unit_for(audit, kind, rec, digest)
    prior = evidence.completed(name, sample.id, unit)
    if prior is not None:
        validate_token_metrics(prior["target_text"])
        return prior
    engine.budget.check(stage=evidence.root.name, boundary="before_teacher", variant=name, sample_id=sample.id)
    spec = Intervention.from_payload(rec["spec"])
    key = history_key(kind, sample.id, rec["spec"])
    source = history["reusable"].get(key) if allow_import else None
    imported = None
    started = time.perf_counter()
    if source:
        path = Path(source["path"])
        if file_sha256(path) != source["sha256"]:
            raise RuntimeError("historical source row changed before import")
        old = json.loads(path.read_text())
        if old["input_digest"] != digest or spec_digest(old["intervention"]) != spec_digest(rec["spec"]):
            raise RuntimeError("historical intervention/input mismatch")
        if old["compute"] != COMPUTE or old["model_content_sha256"] != audit["models"][kind]["content_sha256"]:
            raise RuntimeError("historical backend/checkpoint mismatch")
        metrics = old["target_text"]
        imported = {**source, "verified": True, "source_row_sha256": old["row_sha256"]}
    else:
        _, metrics = engine.forward(sample, spec)
    validate_token_metrics(metrics)
    if metrics["positions"] != list(positions):
        raise RuntimeError("imported target-token mask differs from current processor")
    labels = engine.inputs(sample)[2]
    if metrics["token_ids"] != labels[0, positions].tolist():
        raise RuntimeError("target token identity mismatch")
    legacy = history["legacy"].get(key)
    if legacy:
        if file_sha256(Path(legacy["path"])) != legacy["sha256"]:
            raise RuntimeError("historical scalar oracle changed")
        if (
            legacy["input_digest"] not in (None, digest)
            or legacy["tokens"] != metrics["tokens"]
            or abs(legacy["nll"] - metrics["nll"]) > 1e-6
        ):
            raise ArithmeticError("remeasured loss differs from historical scalar evidence")
    row = {
        "dataset": sample.dataset,
        "model_kind": kind,
        "split": split,
        "intervention": spec.payload(),
        "condition": rec,
        "input_digest": digest,
        "target_text": metrics,
        "target": sample.target,
        "score": math.nan,
        "sequence_tokens": int(teacher["input_ids"].shape[-1]),
        "teacher_seconds": 0.0 if source else time.perf_counter() - started,
        "model_content_sha256": audit["models"][kind]["content_sha256"],
        "compute": COMPUTE,
        "image_cluster": data["image_clusters"][sample.id],
        "source_cohort": data["source_cohort"][sample.id],
        "historical_import": imported,
        "scalar_oracle": legacy,
    }
    evidence.commit(name, sample.id, unit, row)
    print(
        f"[{evidence.root.name}/{name}] {sample.id} NLL={metrics['nll']:.6f} "
        f"seconds={row['teacher_seconds']:.1f} imported={source is not None}",
        flush=True,
    )
    engine.budget.check(stage=evidence.root.name, boundary="after_teacher", variant=name, sample_id=sample.id)
    return evidence.completed(name, sample.id, unit)


def status(config, state, stage, **extra):
    path = config.output_dir / "status.json"
    previous = json.loads(path.read_text()) if path.exists() else {}
    atomic_json(
        path,
        {
            **previous,
            "status": state,
            "stage": stage,
            "updated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            **extra,
        },
    )
