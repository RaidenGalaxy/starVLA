from __future__ import annotations

import json
import math

import numpy as np

from experiments.infinitevl_quant.progress import json_digest

from .config import BITS, COMPUTE, DATASETS, MODELS, POLICIES, QUOTAS, SEEDS
from .design import labels_for
from .history import spec_digest, validate_token_metrics
from .runtime import progress, unit_for, variant
from .statistics import ClusterBootstrap, adjust_family, correlation, interval


def primary_keys():
    return [
        f"{kind}:{ds}:{contrast}"
        for kind in MODELS
        for ds in DATASETS
        for contrast in ("W3_minus_reference", "W3_minus_W4")
    ]


def allocation_keys(design):
    return [f"{kind}:{ds}:q{q}" for kind in MODELS for ds in DATASETS for q in design["models"][kind]["confirm_q"][1:-1]]


def validate_row(row, sample, rec, kind, split, evidence, audit, data):
    if (
        row["dataset"] != sample.dataset
        or row["target"] != sample.target
        or row["split"] != split
        or row["model_kind"] != kind
    ):
        raise RuntimeError("measurement sample/cohort identity mismatch")
    if row["compute"] != COMPUTE or row["model_content_sha256"] != audit["models"][kind]["content_sha256"]:
        raise RuntimeError("measurement compute/checkpoint identity mismatch")
    if row["condition"] != json.loads(json.dumps(rec)) or spec_digest(row["intervention"]) != spec_digest(rec["spec"]):
        raise RuntimeError("measurement belongs to another bit width or layer mask")
    if (
        row["image_cluster"] != data["image_clusters"][sample.id]
        or row["source_cohort"] != data["source_cohort"][sample.id]
    ):
        raise RuntimeError("measurement image cluster/source cohort mismatch")
    expected_unit = unit_for(audit, kind, rec, row["input_digest"])
    if row["provenance"] != {
        "stage_identity": evidence.identity_digest,
        "unit": json_digest(expected_unit),
        "variant": variant(kind, split, rec["id"]),
    }:
        raise RuntimeError("measurement intervention/input provenance mismatch")
    if row["row_sha256"] != json_digest({k: v for k, v in row.items() if k != "row_sha256"}):
        raise RuntimeError("measurement checksum mismatch")
    validate_token_metrics(row["target_text"])


def analyze(config, audit, splits, design, data):
    evidence = progress(config, "measurements", audit, design)
    out = {
        "format_version": 1,
        "core_complete": True,
        "random_complete": True,
        "complete": False,
        "confirmation": "historically_reused_paired_confirmation",
        "compute": COMPUTE,
        "bootstrap_samples": config.bootstrap_samples,
        "primary_family_size": 24,
        "allocation_family_size": 48,
        "curve_points": [],
        "bit_comparisons": [],
        "correlations": [],
        "correlation_differences": [],
        "marginal_points": [],
        "random_controls": [],
        "primary_tests": {},
        "allocation_tests": {},
        "missing": [],
        "verification": {
            "passed": True,
            "checked_rows": 0,
            "nll_points": 0,
            "correlations": 0,
            "max_token_sum_difference": 0.0,
            "independent_bootstrap_oracle": True,
            "independent_sign_flip_oracle": True,
            "independent_spearman_oracle": True,
        },
    }
    for kind, (size, _, _) in MODELS.items():
        model = design["models"][kind]
        for split in ("screen64", "confirm320"):
            expected = {s.id: s for s in splits[split]}
            main = labels_for(model, split)
            random = labels_for(model, split, random=True) if split == "screen64" else []
            all_labels = list(dict.fromkeys([*main, *random]))
            rows = {}
            for label in all_labels:
                rec = model["conditions"][label]
                values = evidence.rows(variant(kind, split, label))
                if len({r["id"] for r in values}) != len(values):
                    raise RuntimeError("duplicate measurement sample")
                for row in values:
                    if row["id"] not in expected:
                        raise RuntimeError("foreign sample in measurement condition")
                    validate_row(row, expected[row["id"]], rec, kind, split, evidence, audit, data)
                    metrics = row["target_text"]
                    diff = abs(math.fsum(metrics["token_losses"]) - metrics["total_nll"])
                    out["verification"]["max_token_sum_difference"] = max(
                        out["verification"]["max_token_sum_difference"], diff
                    )
                    out["verification"]["checked_rows"] += 1
                rows[label] = values
                for ds in DATASETS:
                    n = sum(r["dataset"] == ds for r in values)
                    if n != QUOTAS[split][ds]:
                        out["missing"].append(
                            {
                                "model": kind,
                                "split": split,
                                "dataset": ds,
                                "condition": label,
                                "expected": QUOTAS[split][ds],
                                "completed": n,
                                "random": label in random,
                            }
                        )
                        out["random_complete" if label in random else "core_complete"] = False
            qs = list(range(size + 1)) if split == "screen64" else model["confirm_q"]
            for scope in (*DATASETS, "overall_token_weighted", "overall_task_macro"):
                aggregate = scope.startswith("overall_")
                selected_ids = {s.id for s in splits[split] if aggregate or s.dataset == scope}
                chosen = {label: [r for r in values if r["id"] in selected_ids] for label, values in rows.items()}
                chosen = {label: values for label, values in chosen.items() if len(values) == len(selected_ids)}
                if "B" not in chosen:
                    continue
                bootstrap = ClusterBootstrap(chosen["B"], config.bootstrap_samples, macro=scope == "overall_task_macro")
                point, draws = {}, {}
                for label, values in chosen.items():
                    point[label], draws[label] = bootstrap.summarize(values)
                    out["verification"]["nll_points"] += 1
                base = point["B"]["nll"]
                rho = {}
                for bits in BITS:
                    aliases = model["aliases"][str(bits)]
                    for policy in POLICIES:
                        labels = [aliases[policy][str(q)] for q in qs]
                        common = {
                            "model": kind,
                            "split": split,
                            "dataset": scope,
                            "weight_bits": bits,
                            "strategy": policy,
                        }
                        for q, label in zip(qs, labels, strict=True):
                            if label not in point:
                                continue
                            rec, p = model["conditions"][label], point[label]
                            out["curve_points"].append(
                                {
                                    **common,
                                    "q": q,
                                    "mask_id": rec["mask_id"],
                                    "condition": label,
                                    "coverage_percent": rec["coverage_percent"],
                                    "bf16_saving_percent": rec["bf16_saving_percent"],
                                    "compression_factor": rec["compression_factor"],
                                    **p,
                                    "delta_nll": p["nll"] - base,
                                    "delta_nll_ci95": interval(draws[label] - draws["B"]),
                                    "relative_nll_percent": 100 * (p["nll"] / base - 1) if base else None,
                                }
                            )
                        if all(label in point for label in labels):
                            result, distribution = correlation(
                                [point[label]["nll"] for label in labels],
                                np.stack([draws[label] for label in labels], axis=1),
                            )
                            rho[bits, policy] = result, distribution
                            out["correlations"].append({**common, "curve_points": len(qs), **result})
                            out["verification"]["correlations"] += 1
                        if split == "screen64":
                            for q in range(1, size + 1):
                                left, right = aliases[policy][str(q - 1)], aliases[policy][str(q)]
                                if left in point and right in point:
                                    layer = model["sensitivity_order"][q - 1 if policy == POLICIES[0] else size - q]
                                    out["marginal_points"].append(
                                        {
                                            **common,
                                            "q": q,
                                            "coverage_percent": 100 * q / size,
                                            "newly_quantized_layer": layer,
                                            "delta": point[right]["nll"] - point[left]["nll"],
                                            "ci95": interval(draws[right] - draws[left]),
                                        }
                                    )
                    if split == "screen64":
                        for q in model["confirm_q"][1:4]:
                            labels = [aliases[f"random_{seed}"][str(q)] for seed in SEEDS]
                            if all(label in point for label in labels):
                                values = [point[label]["nll"] for label in labels]
                                out["random_controls"].append(
                                    {
                                        "model": kind,
                                        "dataset": scope,
                                        "weight_bits": bits,
                                        "q": q,
                                        "coverage_percent": 100 * q / size,
                                        "seeds": list(SEEDS),
                                        "values": values,
                                        "mean": float(np.mean(values)),
                                        "seed_range": [min(values), max(values)],
                                        "sample_mean_ci95": interval(
                                            np.mean([draws[label] for label in labels], axis=0)
                                        ),
                                    }
                                )
                for policy in POLICIES:
                    common = {"model": kind, "split": split, "dataset": scope, "strategy": policy}
                    for q in qs:
                        a, b = [model["aliases"][str(bits)][policy][str(q)] for bits in BITS]
                        if a in point and b in point:
                            out["bit_comparisons"].append(
                                {
                                    **common,
                                    "q": q,
                                    "coverage_percent": 100 * q / size,
                                    "difference": point[a]["nll"] - point[b]["nll"],
                                    "ci95": interval(draws[a] - draws[b]),
                                }
                            )
                    if all((bits, policy) in rho for bits in BITS):
                        a, ad = rho[3, policy]
                        b, bd = rho[4, policy]
                        out["correlation_differences"].append(
                            {
                                **common,
                                "rho_W3_minus_W4": a["rho"] - b["rho"]
                                if a["rho"] is not None and b["rho"] is not None
                                else None,
                                "ci95": interval(ad - bd),
                                "undefined_replicates": int((~np.isfinite(ad - bd)).sum()),
                            }
                        )
                if split == "confirm320" and not aggregate:
                    if all(label in chosen for label in ("B", "w3__W", "w4__W")):
                        for label, contrast in (("B", "W3_minus_reference"), ("w4__W", "W3_minus_W4")):
                            out["primary_tests"][f"{kind}:{scope}:{contrast}"] = {
                                "model": kind,
                                "dataset": scope,
                                "contrast": contrast,
                                **bootstrap.contrast(chosen["w3__W"], chosen[label], draws["w3__W"], draws[label]),
                            }
                    for q in model["confirm_q"][1:-1]:
                        a, b = [model["aliases"]["3"][p][str(q)] for p in POLICIES]
                        if a in chosen and b in chosen:
                            out["allocation_tests"][f"{kind}:{scope}:q{q}"] = {
                                "model": kind,
                                "dataset": scope,
                                "q": q,
                                "coverage_percent": 100 * q / size,
                                "contrast": "sensitive_first_minus_protected",
                                **bootstrap.contrast(chosen[a], chosen[b], draws[a], draws[b]),
                            }
    adjust_family(out["primary_tests"], primary_keys())
    adjust_family(out["allocation_tests"], allocation_keys(design))
    out["complete"] = out["core_complete"] and out["random_complete"]
    out["verification"]["primary_tests"] = len(out["primary_tests"])
    out["verification"]["allocation_tests"] = len(out["allocation_tests"])
    if out["core_complete"] and (len(out["primary_tests"]), len(out["allocation_tests"])) != (24, 48):
        raise ArithmeticError("complete matrix is missing registered confirmation tests")
    return out
