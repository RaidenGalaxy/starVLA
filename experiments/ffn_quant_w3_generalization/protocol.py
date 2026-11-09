from __future__ import annotations

import contextlib
import json
import statistics
from pathlib import Path

import torch

from experiments.ffn_quant_rootcause.interventions import Intervention
from experiments.ffn_quant_rootcause.numerics import scalar_quantize
from experiments.infinitevl_quant.progress import atomic_json, file_sha256

from .config import BITS, DATASETS, MODELS
from .design import condition, labels_for
from .history import history_key
from .runtime import engine_for, evaluate, progress, status, unit_for, variant


@contextlib.contextmanager
def direct_weights(engine, chosen, bits):
    originals = []
    try:
        for i in chosen:
            for projection in ("gate", "up", "down"):
                parameter = getattr(engine.layers[i].mlp, projection + "_proj").weight
                originals.append((parameter, parameter.data))
                parameter.data = engine.bank.weight(i, projection, bits)
        yield
    finally:
        for parameter, value in originals:
            parameter.data = value


def audit_live(config, audit, splits, design, data, history, budget):
    evidence = progress(config, "audit_live", audit, design)
    if evidence.verified_complete():
        return json.loads((evidence.root / "summary.json").read_text())
    summary = {"models": {}, "historical_reuse_verified": True}
    for kind, (size, _, _) in MODELS.items():
        saved = evidence.root / f"{kind}_checks.json"
        if saved.exists():
            digest = json.loads(saved.with_suffix(".sha256.json").read_text())
            if digest != file_sha256(saved):
                raise RuntimeError("saved live audit checksum mismatch")
            summary["models"][kind] = json.loads(saved.read_text())
            continue
        with engine_for(config, kind, audit, evidence, budget) as engine:
            status(config, "running", "audit_live", current_model=kind, action="scalar_and_direct_parity")
            scalar, errors = [], []
            for i in (0, size // 2, size - 1):
                for projection in ("gate", "up", "down"):
                    raw = getattr(engine.layers[i].mlp, projection + "_proj").weight.detach()[:3, :256]
                    for bits in BITS:
                        expected, _ = scalar_quantize(raw, bits=bits, group_size=128)
                        from experiments.infinitevl_quant.quantization import quantize_weight

                        actual = quantize_weight(raw, bits=bits, group_size=128, zero_point=True).dequantized
                        delta = float((actual - expected).abs().max())
                        if delta > 1e-7:
                            raise ArithmeticError("independent scalar RTN mismatch")
                        scalar.append({"layer": i, "projection": projection, "bits": bits, "max_abs": delta})
            sample = splits["pilot12"][0]
            budget.check(stage="audit_live", boundary="before_direct_parity", variant=kind)
            native, _ = engine.forward(sample, Intervention(bits=None), native=True)
            controlled, _ = engine.forward(sample, Intervention(bits=None))
            errors.append({"condition": "B", "max_abs": float((native - controlled).abs().max())})
            for bits, chosen in (
                (4, list(range(size))),
                (3, list(range(size))),
                (3, design["models"][kind]["sensitivity_order"][: size // 2]),
            ):
                rec = condition(kind, chosen, bits)
                controlled, _ = engine.forward(sample, Intervention.from_payload(rec["spec"]))
                with direct_weights(engine, chosen, bits):
                    direct, _ = engine.forward(sample, Intervention(bits=None), native=True)
                errors.append({"condition": rec["id"], "max_abs": float((direct - controlled).abs().max())})
            restored, _ = engine.forward(sample, Intervention(bits=None), native=True)
            errors.append({"condition": "restored", "max_abs": float((native - restored).abs().max())})
            if max(v["max_abs"] for v in errors) > 1e-5:
                raise ArithmeticError(f"direct RTN/reference restoration mismatch: {errors}")
            pilots, sentinels = [], []
            status(config, "running", "audit_live", current_model=kind, action="six_task_pilot")
            for bits, chosen in ((4, []), (4, range(size)), (3, range(size))):
                rec = condition(kind, chosen, bits)
                for sample in splits["pilot12"]:
                    row = evaluate(engine, sample, "pilot12", rec, audit, data, history, allow_import=False)
                    pilots.append(row)
                    source = history["reusable"].get(history_key(kind, sample.id, rec["spec"]))
                    if source:
                        old = json.loads(Path(source["path"]).read_text())
                        same = (
                            old["input_digest"] == row["input_digest"]
                            and old["target_text"]["token_ids"] == row["target_text"]["token_ids"]
                            and old["target_text"]["positions"] == row["target_text"]["positions"]
                            and abs(old["target_text"]["nll"] - row["target_text"]["nll"]) <= 1e-6
                        )
                        if not same:
                            raise ArithmeticError("live historical import sentinel failed")
                        sentinels.append({"id": sample.id, "condition": rec["id"], "source": source, "passed": True})
            quantization = []
            for i in range(size):
                if i % 8 == 0:
                    status(config, "running", "audit_live", current_model=kind, action="weight_error_audit", layer=i)
                for projection in ("gate", "up", "down"):
                    source = getattr(engine.layers[i].mlp, projection + "_proj").weight.detach()
                    power = float(source.square().mean())
                    for bits in BITS:
                        budget.check(stage="audit_live", boundary="before_weight_error", variant=kind)
                        error = engine.bank.weight(i, projection, bits) - source
                        mse = float(error.square().mean())
                        quantization.append(
                            {
                                "layer": i,
                                "projection": projection,
                                "bits": bits,
                                "elements": source.numel(),
                                "mse": mse,
                                "nmse": mse / max(power, torch.finfo(torch.float32).tiny),
                                "max_abs": float(error.abs().max()),
                            }
                        )
            result = {
                "scalar_quantizer": scalar,
                "direct_parity": errors,
                "sentinels": sentinels,
                "weight_errors": quantization,
                "teacher_by_dataset": {
                    ds: statistics.mean(r["teacher_seconds"] for r in pilots if r["dataset"] == ds) for ds in DATASETS
                },
                "pilot_samples": len(pilots),
            }
            atomic_json(saved, result)
            atomic_json(saved.with_suffix(".sha256.json"), file_sha256(saved))
            summary["models"][kind] = result
    evidence.finish(summary)
    return summary


def existing(evidence, audit, kind, split, rec, samples):
    found = {}
    for row in evidence.rows(variant(kind, split, rec["id"])):
        if row["id"] not in {s.id for s in samples}:
            raise RuntimeError("foreign sample in measurement condition")
        unit = unit_for(audit, kind, rec, row["input_digest"])
        evidence.completed(variant(kind, split, rec["id"]), row["id"], unit)
        if row["condition"] != json.loads(json.dumps(rec)):
            raise RuntimeError("saved mask differs from locked design")
        found[row["id"]] = row
    return found


def schedule(config, audit, splits, design, history, live, budget, evidence):
    result = {
        "models": {},
        "core_seconds": 0.0,
        "random_seconds": 0.0,
        "new_forwards": 0,
        "remaining_inference_seconds": budget.remaining_seconds(),
    }
    for kind in MODELS:
        model = design["models"][kind]
        tally = {"core": 0, "random": 0, "importable": 0, "complete": 0}
        for split in ("confirm320", "screen64"):
            for random in (False, True) if split == "screen64" else (False,):
                for label in labels_for(model, split, random=random):
                    rec = model["conditions"][label]
                    found = existing(evidence, audit, kind, split, rec, splits[split])
                    tally["complete"] += len(found)
                    for sample in splits[split]:
                        if sample.id in found:
                            continue
                        if history_key(kind, sample.id, rec["spec"]) in history["reusable"]:
                            tally["importable"] += 1
                            continue
                        key = "random" if random else "core"
                        tally[key] += 1
                        result[key + "_seconds"] += live["models"][kind]["teacher_by_dataset"][sample.dataset]
        result["models"][kind] = tally
        result["new_forwards"] += tally["core"] + tally["random"]
    result["estimate_with_30pct_headroom_seconds"] = 1.3 * (result["core_seconds"] + result["random_seconds"])
    atomic_json(config.output_dir / "schedule.json", result)
    return result


def execute_matrix(config, audit, splits, design, data, history, live, budget, *, split, phase):
    evidence = progress(config, "measurements", audit, design)
    status(config, "running", phase, current_phase=phase, cohort=split)
    for kind in MODELS:
        model = design["models"][kind]
        labels = ["B", "w4__W", "w3__W"] if phase == "endpoints" else labels_for(model, split, random=phase == "random")
        pending = [
            label
            for label in labels
            if len(existing(evidence, audit, kind, split, model["conditions"][label], splits[split]))
            < len(splits[split])
        ]
        if not pending:
            continue
        with engine_for(config, kind, audit, evidence, budget) as engine:
            for label in pending:
                rec = model["conditions"][label]
                # A full task cell completes before the next task, including during partial runs.
                for ds in DATASETS:
                    for sample in splits[split]:
                        if sample.dataset == ds:
                            evaluate(engine, sample, split, rec, audit, data, history)
                schedule(config, audit, splits, design, history, live, budget, evidence)
    return evidence


def phase_complete(config, audit, splits, design, split, random=False):
    evidence = progress(config, "measurements", audit, design)
    missing = []
    for kind in MODELS:
        model = design["models"][kind]
        for label in labels_for(model, split, random=random):
            found = existing(evidence, audit, kind, split, model["conditions"][label], splits[split])
            if len(found) != len(splits[split]):
                missing.append(
                    {
                        "model": kind,
                        "condition": label,
                        "split": split,
                        "expected": len(splits[split]),
                        "completed": len(found),
                    }
                )
    return missing
