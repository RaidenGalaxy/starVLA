from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import time
from collections import defaultdict

import numpy as np
import torch
from scipy.optimize import minimize_scalar

from experiments.ffn_quant_generalization.runtime import frozen_json
from experiments.ffn_quant_rootcause.interventions import Intervention
from experiments.infinitevl_quant.progress import atomic_json
from experiments.vlm_quant_benchmark.data import load_manifest

from . import analysis
from .design import (
    CONFIRMATION,
    EXTERNAL,
    GQA,
    LARGE,
    PREVIOUS,
    PRIMARY,
    SIZES,
    SMALL,
    TEXT,
    factorial,
    layer_scan,
    masks,
    random_masks,
    strongest_swap,
)
from .measurement import evidence_for, external_identity, generate, historical_audit, open_engine, teacher


def subgroup(samples, dataset):
    return [sample for sample in samples if sample.dataset == dataset]


def collect(evidence, kind, samples, rec):
    if not samples or len({s.split for s in samples}) != 1:
        raise ValueError("collection requires a nonempty cohort with one split")
    variant = f"{kind}__{samples[0].split}__{rec['id']}"
    rows = {}
    for sample in samples:
        row = evidence.completed_sample(variant, sample.id)
        if row is None or row["condition"]["id"] != rec["id"] or row["dataset"] != sample.dataset:
            raise RuntimeError(f"missing or foreign measurement: {variant}/{sample.id}")
        rows[sample.id] = row
    return rows


def stable_subset(samples, n, salt):
    return sorted(samples, key=lambda sample: hashlib.sha256(f"{salt}:{sample.id}".encode()).digest())[:n]


def check_history(config, audit, guard):
    evidence = evidence_for(config, "replay", audit)
    if evidence.verified_complete():
        return json.loads((evidence.root / "summary.json").read_text())
    old = load_manifest(PREVIOUS / "prepare/confirm320.jsonl")
    results = {}
    for kind, datasets in ((LARGE, PRIMARY), (SMALL, (GQA,))):
        with open_engine(config, kind, audit, evidence, guard) as engine:
            samples = [min(subgroup(old, dataset), key=lambda sample: sample.id) for dataset in datasets]
            results[kind] = historical_audit(engine, samples, audit["old_orders"][kind])
    result = {"live_replay_passed": True, "checks": results}
    evidence.finish(result)
    return result


def fit_temperature(logits, labels):
    logits = logits.to(dtype=torch.float64)
    selected = logits.gather(1, labels[:, None]).flatten()

    def objective(log_temp):
        scale = math.exp(-log_temp)
        return float((torch.logsumexp(logits * scale, dim=1) - selected * scale).mean())

    result = minimize_scalar(objective, method="bounded", bounds=(-2.0, 2.0), options={"xatol": 1e-4})
    if not result.success or not math.isfinite(result.fun):
        raise ArithmeticError("temperature fit failed")
    return {"value": math.exp(result.x), "calibration_nll": float(result.fun), "unscaled_nll": objective(0.0)}


def temperatures(config, engine, data, design):
    file = config.output_dir / "temperature.json"
    if file.exists():
        return json.loads(file.read_text())
    fitted = {}
    for dataset in PRIMARY:
        fitted[dataset] = {}
        for name in ("w3_protect", "w3_first"):
            outputs, labels = [], []
            spec = Intervention.from_payload(design[name]["spec"])
            for sample in subgroup(data, dataset):
                engine.budget.check(stage="temperature", boundary="before_teacher", sample_id=sample.id, variant=name)
                logits, metrics = engine.forward(sample, spec)
                outputs.append(logits)
                labels.extend(metrics["token_ids"])
                print(f"[temperature] {dataset} {name} {sample.id}", flush=True)
            fitted[dataset][name] = fit_temperature(torch.cat(outputs), torch.tensor(labels))
    return frozen_json(file, fitted)


def pilot_schedule(config, engine, evidence, design, samples, metadata, generation):
    kind = engine.bundle.kind
    results = {}
    for dataset in CONFIRMATION:
        pilot = stable_subset(subgroup(samples, dataset), 2, "timing")
        durations, greedy = [], []
        for sample in pilot:
            for name in ("reference", "w4_full", "w3_full"):
                record = teacher(engine, evidence, sample, design[name])
                durations.append(record["seconds"])
                if kind == LARGE and dataset in PRIMARY and name in ("reference", "w3_full"):
                    generated = generate(
                        engine, generation, sample, design[name], record, metadata[sample.id]["references"]
                    )
                    greedy.append(generated["seconds"])
        results[dataset] = {
            "teacher_seconds_median": float(np.median(durations)),
            "teacher_seconds_max": max(durations),
            "greedy_seconds_median": float(np.median(greedy)) if greedy else None,
        }
    path = config.output_dir / "schedule.json"
    schedule = json.loads(path.read_text())["models"] if path.exists() else {}
    schedule[kind] = results
    expected = sum(
        7 * CONFIRMATION[dataset] * row["teacher_seconds_median"] / 3600
        for item in schedule.values()
        for dataset, row in item.items()
    )
    greedy_hours = sum(
        4 * CONFIRMATION[dataset] * row["greedy_seconds_median"] / 3600
        for item in schedule.values()
        for dataset, row in item.items()
        if row["greedy_seconds_median"] is not None
    )
    atomic_json(
        path,
        {"models": schedule, "teacher_hours_for_measured_models": expected, "greedy_hours_for_7b": greedy_hours},
    )


def replication(config, audit, guard, data, metadata):
    design = {kind: masks(kind, order) for kind, order in audit["old_orders"].items()}
    frozen_json(config.output_dir / "replication_design.json", design)
    records = evidence_for(config, "replication", audit, design)
    generations = evidence_for(config, "generations", audit, design)
    names_qa = ("reference", "w3_full", "w3_protect", "w3_first")
    records_done, generations_done = records.verified_complete(), generations.verified_complete()
    if not records_done or not generations_done:
        for kind in (LARGE, SMALL):
            if records_done and kind == SMALL:
                continue
            with open_engine(config, kind, audit, records, guard) as engine:
                fitted = temperatures(config, engine, data["discovery"], design[kind]) if kind == LARGE else {}
                pilot_schedule(config, engine, records, design[kind], data["confirmation"], metadata, generations)
                for sample in data["confirmation"]:
                    for name, rec in design[kind].items():
                        temp = fitted.get(sample.dataset, {}).get(name, {}).get("value")
                        row = teacher(engine, records, sample, rec, temperature=temp)
                        if kind == LARGE and name in names_qa and sample.dataset in PRIMARY:
                            generate(engine, generations, sample, rec, row, metadata[sample.id]["references"])
        records.finish({"samples": len(data["confirmation"]), "models": list(design), "conditions_per_model": 7})
        generations.finish(
            {"model": LARGE, "samples": sum(CONFIRMATION[ds] for ds in PRIMARY), "conditions": list(names_qa)}
        )

    matrix, qa = {}, {}
    for kind, conditions in design.items():
        matrix[kind] = {}
        for dataset in CONFIRMATION:
            samples = subgroup(data["confirmation"], dataset)
            matrix[kind][dataset] = {name: collect(records, kind, samples, rec) for name, rec in conditions.items()}
            if kind == LARGE and dataset in PRIMARY:
                qa[dataset] = {name: collect(generations, kind, samples, conditions[name]) for name in names_qa}
    result = analysis.primary_results(matrix)
    result["endpoints"][f"{SMALL}/{GQA}"]["full_w3_minus_reference"] = (
        result["endpoints"][f"{SMALL}/{GQA}"]["w3_full"] - result["endpoints"][f"{SMALL}/{GQA}"]["reference"]
    )
    result["metric_diagnostics"] = {
        dataset: analysis.score_metrics(
            matrix[LARGE][dataset]["w3_protect"], matrix[LARGE][dataset]["w3_first"], qa[dataset]
        )
        for dataset in PRIMARY
    }
    result["gqa_strata"] = analysis.strata(matrix[LARGE][GQA], metadata)
    result["gqa_textvqa_matched"] = analysis.matched_dataset(matrix[LARGE][GQA], matrix[LARGE][TEXT])
    atomic_json(config.output_dir / "replication_results.json", result)
    return result, matrix


def scan(engine, evidence, samples, *, bits_values=(3, 4), modes=("isolated", "restore")):
    kind = engine.bundle.kind
    results, ranks = {}, {}
    for mode in modes:
        results[mode] = {}
        agreement = {}
        for bits in bits_values:
            baseline, single = layer_scan(kind, bits, mode)
            task_rows = {}
            for dataset in PRIMARY:
                examples = subgroup(samples, dataset)
                base = {sample.id: teacher(engine, evidence, sample, baseline) for sample in examples}
                layers = [{sample.id: teacher(engine, evidence, sample, mask) for sample in examples} for mask in single]
                task_rows[dataset] = base, layers
            pooled, reference = analysis.sensitivity(task_rows, restore=mode == "restore")
            results[mode][str(bits)] = {
                "pooled_equal_task": pooled,
                "tasks": {
                    ds: analysis.sensitivity({ds: pair}, restore=mode == "restore")[0] for ds, pair in task_rows.items()
                },
            }
            ranks[mode, bits] = pooled["order"]
            agreement[bits] = reference
        if len(agreement) == 2:
            results[mode]["w3_w4_agreement"] = analysis.rank_agreement(agreement[3], agreement[4])
    return results, ranks


def rank_layers(config, audit, guard, discovery):
    evidence = evidence_for(config, "layer_scan", audit)
    if evidence.verified_complete():
        results = json.loads((evidence.root / "summary.json").read_text())
    else:
        with open_engine(config, LARGE, audit, evidence, guard) as engine:
            results, _ = scan(engine, evidence, discovery)
        evidence.finish(results)
    return results


def rank_confirmation(config, audit, guard, data, primary, rank, matrix):
    orders = {b: rank["restore"][str(b)]["pooled_equal_task"]["order"] for b in (3, 4)}
    rank_design = {
        "old": masks(LARGE, audit["old_orders"][LARGE])["w3_protect"],
        "new_w3": masks(LARGE, orders[3])["w3_protect"],
        "new_w4": masks(LARGE, orders[4])["w3_protect"],
        "random": random_masks(LARGE, SIZES[LARGE] // 2),
    }
    frozen_json(config.output_dir / "rank_confirmation_design.json", rank_design)
    evidence = evidence_for(config, "rank_confirmation", audit, rank_design)
    if evidence.verified_complete():
        return json.loads((evidence.root / "summary.json").read_text())
    result = {}
    with open_engine(config, LARGE, audit, evidence, guard) as engine:
        for dataset in PRIMARY:
            samples = subgroup(data, dataset)
            original = matrix[LARGE][dataset]["w3_protect"]
            cached = {next(iter(rows.values()))["condition"]["id"]: rows for rows in matrix[LARGE][dataset].values()}

            def evaluate(rec, samples=samples, cached=cached):
                if rec["id"] in cached:
                    return cached[rec["id"]]
                return {sample.id: teacher(engine, evidence, sample, rec) for sample in samples}

            result[dataset] = analysis.ranked_allocation(
                original,
                evaluate(rank_design["new_w3"]),
                evaluate(rank_design["new_w4"]),
                {seed: evaluate(rec) for seed, rec in rank_design["random"].items()},
                primary["primary"][dataset]["difference"],
            )
    evidence.finish(result)
    return result


def followup_coverages(config, audit, guard, data, reproduced):
    designs = {str(q): masks(LARGE, audit["old_orders"][LARGE], q=q) for q in (SIZES[LARGE] // 4, 3 * SIZES[LARGE] // 4)}
    evidence = evidence_for(config, "secondary_coverage", audit, {"designs": designs, "datasets": reproduced})
    if evidence.verified_complete():
        return json.loads((evidence.root / "summary.json").read_text())
    result = {}
    with open_engine(config, LARGE, audit, evidence, guard) as engine:
        for dataset in reproduced:
            samples = subgroup(data, dataset)
            result[dataset] = {}
            for q, design in designs.items():
                rows = {
                    name: {sample.id: teacher(engine, evidence, sample, design[name]) for sample in samples}
                    for name in ("w3_protect", "w3_first", "w4_protect", "w4_first")
                }
                result[dataset][q] = {
                    f"w{bits}": analysis.loss_contrast(rows[f"w{bits}_protect"], rows[f"w{bits}_first"])[0]
                    for bits in (3, 4)
                }
    evidence.finish(result)
    return result


def layer_mechanism(config, audit, guard, data, rank):
    old = masks(LARGE, audit["old_orders"][LARGE])["w3_protect"]
    orders = {b: rank["restore"][str(b)]["pooled_equal_task"]["order"] for b in (3, 4)}
    i, j = strongest_swap(orders[4], orders[3], set(old["quantized_layers"]))
    cells = factorial(LARGE, old["quantized_layers"], i, j)
    design = frozen_json(
        config.output_dir / "factorial_design.json",
        {
            "layers": [i, j],
            "backgrounds": cells,
            "selection": "maximum directional W3-versus-W4 rank movements from discovery",
            "samples": {
                ds: [sample.id for sample in stable_subset(subgroup(data, ds), 48, "factorial")] for ds in PRIMARY
            },
        },
    )
    evidence = evidence_for(config, "factorial", audit, design)
    if evidence.verified_complete():
        return json.loads((evidence.root / "summary.json").read_text())
    result = {"layers": [i, j], "datasets": {}}
    with open_engine(config, LARGE, audit, evidence, guard) as engine:
        for dataset, ids in design["samples"].items():
            cohort = [sample for sample in subgroup(data, dataset) if sample.id in ids]
            evaluated = {
                background: {
                    name: {sample.id: teacher(engine, evidence, sample, rec) for sample in cohort}
                    for name, rec in conditions.items()
                }
                for background, conditions in cells.items()
            }
            result["datasets"][dataset] = analysis.factorial_effects(evaluated)
    evidence.finish(result)
    return result


def projection_mechanism(config, audit, guard, data, factorial_result):
    selected = []
    for dataset, result in factorial_result["datasets"].items():
        terms = [
            result["protect"]["additivity_residual"],
            result["first"]["additivity_residual"],
            result["swap_by_background"],
        ]
        if any(term["ci95"][0] > 0 or term["ci95"][1] < 0 for term in terms):
            selected.append(dataset)
    if not selected:
        return {"eligible": False, "reason": "no supported factorial interaction"}
    i, j = factorial_result["layers"]
    base = masks(LARGE, audit["old_orders"][LARGE])
    frozen = json.loads((config.output_dir / "factorial_design.json").read_text())
    choice = {"reference": base["reference"]}
    for stage, name in (("protect", "i"), ("first", "j")):
        original = frozen["backgrounds"][stage][name]
        layer = i if stage == "protect" else j
        choice[stage] = original
        for projection in ("gate", "up", "down"):
            choice[f"{stage}_restore_{projection}"] = {
                **original,
                "id": f"{original['id']}_restore_{layer}_{projection}",
                "spec": {**original["spec"], "projection_bits": {f"{layer}.{projection}": None}},
                "projection_restored": {"layer": layer, "projection": projection},
                "bf16_saving_percent": original["bf16_saving_percent"] - 100 * 13 / (16 * 3 * SIZES[LARGE]),
            }
    design = frozen_json(config.output_dir / "projection_design.json", {"conditions": choice, "tasks": selected})
    evidence = evidence_for(config, "projection_trace", audit, design)
    if evidence.verified_complete():
        return json.loads((evidence.root / "summary.json").read_text())
    result = {"eligible": True, "datasets": {}}
    with open_engine(config, LARGE, audit, evidence, guard) as engine:
        for dataset in selected:
            # Use a separate, fixed set of images from the factorial validation.
            eligible = [s for s in subgroup(data, dataset) if s.id not in frozen["samples"][dataset]]
            cohort = stable_subset(eligible, 24, "projection")
            rows = {
                label: {sample.id: teacher(engine, evidence, sample, rec, trace=(i, j)) for sample in cohort}
                for label, rec in choice.items()
            }
            result["datasets"][dataset] = {
                "n": len(cohort),
                "trace": analysis.trace_summary(rows["reference"], {k: v for k, v in rows.items() if k != "reference"}),
                "projection_recovery": {
                    label: analysis.loss_contrast(rows[label.split("_")[0]], evaluated)[0]
                    for label, evaluated in rows.items()
                    if "_restore_" in label
                },
            }
    evidence.finish(result)
    return result


def image_pairs(samples, reference):
    buckets = defaultdict(list)
    for sample in stable_subset(samples, len(samples), "image-swap"):
        buckets[reference[sample.id]["vision_tokens"]].append(sample)
    pairs = []
    for group in buckets.values():
        while group:
            sample, *group = group
            opponent = next((s for s in group if sample.target.casefold() != s.target.casefold()), None)
            if opponent is not None:
                group.remove(opponent)
                pairs.append((sample, opponent))
    return pairs[:32]


def swap_images(config, audit, guard, data, gqa):
    pairs = image_pairs(subgroup(data, GQA), gqa["reference"])
    if len(pairs) < 8:
        return {"eligible": False, "available_pairs": len(pairs), "reason": "too few exact vision-token matches"}
    design = frozen_json(
        config.output_dir / "image_swap_design.json",
        {"pairs": [[a.id, b.id] for a, b in pairs], "matching": "exact vision-token count and different answers"},
    )
    conditions = masks(LARGE, audit["old_orders"][LARGE])
    evidence = evidence_for(config, "image_swap", audit, design)
    if evidence.verified_complete():
        return json.loads((evidence.root / "summary.json").read_text())
    switched, groups = [], {}
    for a, b in pairs:
        for sample, donor in ((a, b), (b, a)):
            switched.append(
                dataclasses.replace(sample, split="swapped", image=donor.image, image_sha256=donor.image_sha256)
            )
            groups[sample.id] = a.id
    with open_engine(config, LARGE, audit, evidence, guard) as engine:
        result = analysis.image_contrast(
            gqa,
            {
                name: {sample.id: teacher(engine, evidence, sample, conditions[name]) for sample in switched}
                for name in ("w3_protect", "w3_first")
            },
            groups,
        )
    evidence.finish({"eligible": True, **result})
    return {"eligible": True, **result}


def checkpoint_comparison(config, audit, guard, data, rank):
    external_audit = {**audit, "models": {**audit["models"], EXTERNAL: external_identity(config, guard)}}
    internal_order = rank["restore"]["4"]["pooled_equal_task"]["order"]
    internal_masks = masks(LARGE, internal_order)
    evidence = evidence_for(config, "external_checkpoint", external_audit, internal_masks)
    if evidence.verified_complete():
        return json.loads((evidence.root / "summary.json").read_text())
    internal = {}
    with open_engine(config, LARGE, external_audit, evidence, guard) as engine:
        for dataset in PRIMARY:
            samples = subgroup(data["confirmation"], dataset)
            internal[dataset] = {
                name: {sample.id: teacher(engine, evidence, sample, internal_masks[name]) for sample in samples}
                for name in ("w3_protect", "w3_first", "w4_protect", "w4_first")
            }
    with open_engine(config, EXTERNAL, external_audit, evidence, guard) as engine:
        rank, orders = scan(engine, evidence, data["discovery"], bits_values=(4,), modes=("restore",))
        conditions = frozen_json(config.output_dir / "comparison_design.json", masks(EXTERNAL, orders["restore", 4]))
        output = {"checkpoint": external_audit["models"][EXTERNAL], "rank": rank, "datasets": {}}
        for dataset in PRIMARY:
            samples = subgroup(data["confirmation"], dataset)
            rows = {
                name: {sample.id: teacher(engine, evidence, sample, rec) for sample in samples}
                for name, rec in conditions.items()
            }
            verify = analysis.verify_pairs
            verify(*rows.values())
            result = {}
            for bits in (3, 4):
                result[f"w{bits}"] = analysis.loss_contrast(rows[f"w{bits}_protect"], rows[f"w{bits}_first"])[0]
            endpoints = {
                name: float(analysis.losses(rows[name]).sum() / analysis.tokens(rows[name]).sum())
                for name in ("reference", "w3_full", "w4_full")
            }
            other = internal[dataset]
            result["qwen25vl_7b_fresh_w4_order"] = {
                f"w{bits}": analysis.loss_contrast(other[f"w{bits}_protect"], other[f"w{bits}_first"])[0]
                for bits in (3, 4)
            }
            pairs = analysis.Paired(sorted(rows["reference"]))
            a = pairs.distribution(
                analysis.losses(other["w3_protect"]) - analysis.losses(other["w3_first"]),
                analysis.tokens(other["w3_protect"]),
            )
            b = pairs.distribution(
                analysis.losses(rows["w3_protect"]) - analysis.losses(rows["w3_first"]),
                analysis.tokens(rows["reference"]),
            )
            result["qwen25vl_7b_minus_qwen2vl_7b"] = analysis.report_interaction(a[0] - b[0], a[1] - b[1])
            output["datasets"][dataset] = {"allocation": result, "endpoints": endpoints}
    evidence.finish(output)
    return output


def run(config, audit, guard, data, metadata, stage, publish):
    results = {"audit": check_history(config, audit, guard)}
    publish(results)
    if stage == "audit":
        return results
    primary, matrix = replication(config, audit, guard, data, metadata)
    results["replication"] = primary
    reproduced = [dataset for dataset in PRIMARY if primary["primary"][dataset]["replicated"]]
    results["gate"] = {"replicated_tasks": reproduced, "follow_up": bool(reproduced)}
    publish(results)
    if not reproduced or stage == "replicate":
        return results

    steps = (
        ("ranking", lambda: rank_layers(config, audit, guard, data["discovery"])),
        (
            "rank_confirmation",
            lambda: rank_confirmation(config, audit, guard, data["confirmation"], primary, results["ranking"], matrix),
        ),
        ("factorial", lambda: layer_mechanism(config, audit, guard, data["confirmation"], results["ranking"])),
        ("projections", lambda: projection_mechanism(config, audit, guard, data["confirmation"], results["factorial"])),
        ("image_swap", lambda: swap_images(config, audit, guard, data["confirmation"], matrix[LARGE][GQA])),
        ("secondary_coverage", lambda: followup_coverages(config, audit, guard, data["confirmation"], reproduced)),
    )
    for name, action in steps:
        guard.check(stage=name, boundary="before_stage")
        started = time.perf_counter()
        results[name] = action()
        print(f"[stage] {name} completed in {time.perf_counter() - started:.1f}s", flush=True)
        publish(results)
    if set(reproduced) == set(PRIMARY):
        results["external"] = checkpoint_comparison(config, audit, guard, data, results["ranking"])
        publish(results)
    else:
        results["external"] = {
            "eligible": False,
            "reason": "effect did not independently replicate across both primary tasks",
        }
    return results
