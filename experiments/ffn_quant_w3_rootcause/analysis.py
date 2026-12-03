from __future__ import annotations

import hashlib
import math

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata

from experiments.ffn_quant_compression.statistics import adjust_holm, interval

from .design import DOC, DRAWS, GQA, LARGE, NLL_THRESHOLD, PRIMARY, QA_EQUIVALENCE_POINTS, SEED, SMALL, TEXT


def vector(rows, getter):
    return np.array([getter(rows[k]) for k in sorted(rows)], dtype=float)


def losses(rows):
    return vector(rows, lambda row: row["target_text"]["total_nll"])


def tokens(rows):
    return vector(rows, lambda row: row["target_text"]["tokens"])


def first_losses(rows):
    return vector(rows, lambda row: row["target_text"]["token_losses"][0])


def verify_pairs(*conditions, same_image=True, same_model=True):
    baseline = conditions[0]
    if not baseline:
        raise ValueError("empty paired condition")
    for rows in conditions[1:]:
        if baseline.keys() != rows.keys():
            raise ValueError("conditions have different sample IDs")
        for key in baseline:
            a, b = baseline[key], rows[key]
            if a["dataset"] != b["dataset"]:
                raise ValueError("paired datasets differ")
            fields = {
                "model_content_sha256": same_model,
                "image_cluster": same_image,
                "image_file_sha256": same_image,
                "input_digest": same_image and same_model,
            }
            for field, requires_match in fields.items():
                if requires_match and a[field] != b[field]:
                    raise ValueError(f"paired rows differ in {field}")
            if same_model:
                if a["target_text"]["token_ids"] != b["target_text"]["token_ids"]:
                    raise ValueError("paired answer tokens differ")
            if same_image and same_model and a["target_text"]["positions"] != b["target_text"]["positions"]:
                raise ValueError("paired answer positions differ")


class Paired:
    def __init__(self, group, count=DRAWS):
        if not group:
            raise ValueError("empty resampling population")
        pieces = {}
        for i, name in enumerate(group):
            pieces.setdefault(name, []).append(i)
        self.members = [np.asarray(indices) for indices in pieces.values()]
        key = ":".join(sorted(map(str, pieces)))
        seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little") ^ SEED
        rng = np.random.default_rng(seed)
        self.draw = rng.integers(0, len(self.members), (count, len(self.members)))
        self.sign = rng.choice((-1, 1), (count, len(self.members)))
        self.count = count

    def distribution(self, numerator, denominator):
        if not np.isfinite(numerator).all() or not np.isfinite(denominator).all() or (denominator <= 0).any():
            raise ValueError("invalid resampling values or denominator")
        parts = np.array([math.fsum(numerator[index]) for index in self.members])
        base = np.array([math.fsum(denominator[index]) for index in self.members])
        draws = parts[self.draw].sum(axis=1) / base[self.draw].sum(axis=1)
        point = math.fsum(parts) / math.fsum(base)
        return point, draws, parts / math.fsum(base)

    def contrast(self, numerator, denominator):
        point, draws, parts = self.distribution(numerator, denominator)
        permuted = (self.sign * parts).sum(axis=1)
        bound = abs(point) - 1e-12 * max(1, abs(point))
        p_value = (1 + int((np.abs(permuted) >= bound).sum())) / (1 + self.count)
        return {
            "difference": point,
            "ci95": interval(draws),
            "p_two_sided": p_value,
            "image_clusters": len(self.members),
            "samples": len(numerator),
        }, draws


def loss_contrast(positive, negative):
    verify_pairs(positive, negative)
    sampling = Paired(sorted(positive))
    return sampling.contrast(losses(positive) - losses(negative), tokens(positive))


def report_interaction(point, distribution):
    return {"difference": float(point), "ci95": interval(distribution)}


def score_metrics(positive, negative, generations):
    verify_pairs(positive, negative)
    p, f = positive, negative
    sample = Paired(sorted(p))
    count = tokens(p)
    full = losses(p) - losses(f)
    first_delta = first_losses(p) - first_losses(f)
    one = np.ones_like(count)
    results = {
        "token_weighted_nll": sample.contrast(full, count)[0],
        "question_equal_nll": sample.contrast(full / count, one)[0],
        "first_token_contribution": sample.contrast(first_delta, count)[0],
        "remaining_token_contribution": sample.contrast(full - first_delta, count)[0],
    }
    for name in ("rank", "margin", "target_logit", "log_normalizer"):
        delta = vector(p, lambda r, key=name: r["first_token"][key]) - vector(
            f, lambda r, key=name: r["first_token"][key]
        )
        results[f"first_token_{name}"] = sample.contrast(delta, one)[0]
    results["first_token_argmax_agreement"] = float(
        np.mean([p[k]["first_token"]["argmax"] == f[k]["first_token"]["argmax"] for k in p])
    )
    if all(row["temperature_scaled"] is not None for rows in (p, f) for row in rows.values()):

        def temperature_nll(rows):
            return vector(rows, lambda r: r["temperature_scaled"]["total_nll"])

        scaled_gap = temperature_nll(p) - temperature_nll(f)
        results["temperature_scaled_nll"] = sample.contrast(scaled_gap, count)[0]
        results["temperature_difference_explained"] = sample.contrast(full - scaled_gap, count)[0]

    if generations:
        left, right = generations["w3_protect"], generations["w3_first"]
        if left.keys() != p.keys() or right.keys() != p.keys():
            raise ValueError("generated and teacher-forced sample sets differ")
        for key in p:
            if left[key]["teacher_row_sha256"] != p[key]["row_sha256"]:
                raise ValueError("generation record differs from protection teacher row")
            if right[key]["teacher_row_sha256"] != f[key]["row_sha256"]:
                raise ValueError("generation record differs from first-quantization teacher row")
        delta = 100 * (vector(left, lambda r: r["score"]) - vector(right, lambda r: r["score"]))
        qa, draws = sample.contrast(delta, one)
        qa["ci90"] = np.quantile(draws, [0.05, 0.95]).tolist()
        qa["equivalent_within_five_points"] = (
            -QA_EQUIVALENCE_POINTS < qa["ci90"][0] and qa["ci90"][1] < QA_EQUIVALENCE_POINTS
        )
        results["qa_points"] = qa
        results["qa_by_condition"] = {
            name: 100 * float(vector(rows, lambda r: r["score"]).mean()) for name, rows in generations.items()
        }
        results["exact_transitions_from_first_to_protect"] = {
            f"{int(a)}_to_{int(b)}": sum(right[k]["exact"] == a and left[k]["exact"] == b for k in left)
            for a in (False, True)
            for b in (False, True)
        }
    return results


def primary_results(matrix):
    tests, distributions, points = {}, {}, {}
    for kind, tasks in matrix.items():
        for dataset, rows in tasks.items():
            verify_pairs(*rows.values())
            sampling = Paired(sorted(rows["reference"]))
            denominator = tokens(rows["reference"])
            for bits in (3, 4):
                key = (kind, dataset, bits)
                raw = losses(rows[f"w{bits}_protect"]) - losses(rows[f"w{bits}_first"])
                points[key], distributions[key] = sampling.contrast(raw, denominator)
                if kind == LARGE and dataset in PRIMARY and bits == 3:
                    tests[dataset] = dict(points[key])
    multiplicity = adjust_holm({dataset: tests[dataset]["p_two_sided"] for dataset in PRIMARY})
    for dataset, result in tests.items():
        result["p_holm"] = multiplicity[dataset]
        result["replicated"] = result["difference"] >= NLL_THRESHOLD and multiplicity[dataset] < 0.05

    def difference(a, b):
        return report_interaction(points[a]["difference"] - points[b]["difference"], distributions[a] - distributions[b])

    interactions = {}
    for dataset in matrix[LARGE]:
        verify_pairs(matrix[LARGE][dataset]["reference"], matrix[SMALL][dataset]["reference"], same_model=False)
        a, b, c = (LARGE, dataset, 3), (LARGE, dataset, 4), (SMALL, dataset, 3)
        # Draw indices match for different models on the same frozen images.
        interactions[dataset] = {"width_w3_minus_w4": difference(a, b), "model_7b_minus_3b": difference(a, c)}
    return {
        "primary": tests,
        "allocations": {f"{kind}/{dataset}/w{bits}": result for (kind, dataset, bits), result in points.items()},
        "interactions": interactions,
        "dataset_gqa_minus_comparison": {
            dataset: difference((LARGE, GQA, 3), (LARGE, dataset, 3)) for dataset in (DOC, TEXT)
        },
        "endpoints": {
            f"{kind}/{dataset}": {
                name: float(losses(rows[name]).sum() / tokens(rows[name]).sum())
                for name in ("reference", "w3_full", "w4_full")
            }
            for kind, tasks in matrix.items()
            for dataset, rows in tasks.items()
        },
    }


def sensitivity(tasks, *, restore):
    points, draws = [], []
    for base, layers in tasks.values():
        verify_pairs(base, *layers)
        sampling = Paired(sorted(base))
        denominator = tokens(base)
        values = [losses(layer) - losses(base) for layer in layers]
        effect = -1 if restore else 1
        distributions = [sampling.distribution(effect * value, denominator)[:2] for value in values]
        points.append([value for value, _ in distributions])
        draws.append(np.column_stack([distribution for _, distribution in distributions]))
    point = np.asarray(points).mean(axis=0)
    boot = np.mean(draws, axis=0)
    layers = np.argsort(-point, kind="stable").tolist()
    top = np.argsort(-boot, axis=1, kind="stable")[:, :7]
    payload = {
        "order": layers,
        "layers": [
            {
                "layer": i,
                "effect": float(point[i]),
                "ci95": interval(boot[:, i]),
                "top7_selection_rate": float((top == i).any(axis=1).mean()),
            }
            for i in range(len(point))
        ],
    }
    return payload, (point, boot, top)


def rank_agreement(left, right):
    def rho(a, b):
        a, b = rankdata(a, axis=-1), rankdata(b, axis=-1)
        a, b = a - a.mean(axis=-1, keepdims=True), b - b.mean(axis=-1, keepdims=True)
        divisor = np.sqrt((a * a).sum(axis=-1) * (b * b).sum(axis=-1))
        return np.divide((a * b).sum(axis=-1), divisor, out=np.full(divisor.shape, np.nan), where=divisor != 0)

    point = float(rho(left[0], right[0]))
    top_draw = (left[2][:, :, None] == right[2][:, None, :]).sum(axis=(1, 2))
    left_top = set(np.argsort(-left[0], kind="stable")[:7])
    right_top = set(np.argsort(-right[0], kind="stable")[:7])
    return {
        "spearman": point if math.isfinite(point) else None,
        "spearman_ci95": interval(rho(left[1], right[1])),
        "top7_overlap": len(left_top & right_top),
        "top7_overlap_ci95": interval(top_draw),
    }


def ranked_allocation(original, rank3, rank4, random, gap):
    verify_pairs(original, rank3, rank4, *random.values())
    pairs = Paired(sorted(original))
    improvement = losses(original) - losses(rank3)
    result = {
        "new_w3_vs_old_w4_recovery": pairs.contrast(improvement, tokens(original))[0],
        "new_w4_vs_old_w4_recovery": loss_contrast(original, rank4)[0],
        "new_w3_vs_new_w4_recovery": loss_contrast(rank4, rank3)[0],
        "random_minus_new_w3": {seed: loss_contrast(rows, rank3)[0] for seed, rows in random.items()},
    }
    gain = result["new_w3_vs_old_w4_recovery"]
    result["fraction_recovered"] = gain["difference"] / gap if gap > 0 else None
    result["material_rank_contribution"] = gap > 0 and gain["difference"] >= 0.5 * gap and gain["ci95"][0] > 0
    return result


def factorial_effects(backgrounds):
    out = {}
    recovery = {}
    for key, c in backgrounds.items():
        verify_pairs(*c.values())
        sampling = Paired(sorted(c["neither"]))
        count = tokens(c["neither"])
        by_cell = {name: losses(rows) for name, rows in c.items()}
        interaction = by_cell["both"] - by_cell["i"] - by_cell["j"] + by_cell["neither"]
        result, draws = sampling.contrast(by_cell["i"] - by_cell["j"], count)
        recovery[key] = (result["difference"], draws)
        out[key] = {
            "quantize_i_minus_quantize_j": result,
            "additivity_residual": sampling.contrast(interaction, count)[0],
            "dose_i": sampling.contrast(by_cell["i"] - by_cell["neither"], count)[0],
            "dose_j": sampling.contrast(by_cell["j"] - by_cell["neither"], count)[0],
        }
    a, b = recovery["protect"], recovery["first"]
    out["swap_by_background"] = report_interaction(a[0] - b[0], a[1] - b[1])
    out["swap_direction_reverses"] = a[0] * b[0] < 0
    return out


def strata(rows, fields):
    result = {}
    p, f = rows["w3_protect"], rows["w3_first"]
    groups = {
        "binary": lambda x: "yes_no" if x["binary"] else "open",
        "semantic": lambda x: {
            "rel": "relation",
            "attr": "attribute",
            "relation": "relation",
            "attribute": "attribute",
        }.get(x["semantic"], "other"),
        "program_steps": lambda x: (
            "1_to_3" if 1 <= x["program_steps"] <= 3 else "4_plus" if x["program_steps"] >= 4 else "missing"
        ),
    }
    for name, classify in groups.items():
        bins = {}
        for key in p:
            bins.setdefault(classify(fields[key]), []).append(key)
        result[name] = {
            value: loss_contrast({k: p[k] for k in ids}, {k: f[k] for k in ids})[0]
            for value, ids in bins.items()
            if len(ids) >= 8
        }
    return result


def matched_dataset(gqa, text):
    def features(rows):
        ref = rows["reference"]
        return np.column_stack(
            (tokens(ref), losses(ref) / tokens(ref), np.log(vector(ref, lambda r: r["vision_tokens"])))
        )

    a, b = features(gqa), features(text)
    delta = np.abs(a[:, None] - b[None, :])
    allowed = (delta[:, :, 0] == 0) & (delta[:, :, 1] <= 0.5) & (delta[:, :, 2] <= math.log(1.25))
    cost = delta[:, :, 1] / 0.5 + delta[:, :, 2] / math.log(1.25)
    i, j = linear_sum_assignment(np.where(allowed, cost, 1e6))
    match = allowed[i, j]
    i, j = i[match], j[match]
    g_ids, t_ids = sorted(gqa["reference"]), sorted(text["reference"])
    pairs = [[g_ids[g], t_ids[t]] for g, t in zip(i, j, strict=True)]
    if len(i) < 8:
        return {"pairs": pairs, "result": None, "reason": "fewer than eight common-support pairs"}
    g = losses(gqa["w3_protect"]) - losses(gqa["w3_first"])
    t = losses(text["w3_protect"]) - losses(text["w3_first"])
    result = Paired([p[0] for p in pairs]).contrast(g[i] - t[j], a[i, 0])[0]
    return {"pairs": pairs, "result": result, "mean_absolute_feature_difference": delta[i, j].mean(axis=0).tolist()}


def image_contrast(original, swapped, pair_ids):
    ids = sorted(pair_ids)
    group = Paired([pair_ids[i] for i in ids])
    one = np.ones(len(ids))
    value = {}
    for condition in ("w3_protect", "w3_first"):
        left, right = {k: original[condition][k] for k in ids}, swapped[condition]
        verify_pairs(left, right, same_image=False)
        if any(left[k]["vision_tokens"] != right[k]["vision_tokens"] for k in ids):
            raise ValueError("swap changed the count of vision tokens")
        value[condition] = first_losses(right) - first_losses(left)
    return {
        "image_pairs": len(set(pair_ids.values())),
        "visual_contribution_by_mask": {k: group.contrast(v, one)[0] for k, v in value.items()},
        "image_contribution_first_minus_protect": group.contrast(value["w3_first"] - value["w3_protect"], one)[0],
    }


def trace_summary(reference, candidates):
    verify_pairs(reference, *candidates.values())
    out = {}
    for name, rows in candidates.items():
        merged, local = [], {}
        for key in reference:
            a, b = reference[key]["trace"], rows[key]["trace"]
            x = np.array([a["merged"][i] for i in sorted(a["merged"], key=int)])
            y = np.array([b["merged"][i] for i in sorted(b["merged"], key=int)])
            merged.append(np.sqrt(np.mean(np.square(y - x), axis=1)))
            for layer, details in b["local"].items():
                local.setdefault(layer, []).append(details["same_input_error_rms"])
        out[name] = {
            "residual_rms_error_by_layer": np.mean(merged, axis=0).tolist(),
            "same_input_ffn_error_rms": {layer: float(np.mean(values)) for layer, values in local.items()},
            "first_token_margin_change": float(
                (
                    vector(rows, lambda row: row["first_token"]["margin"])
                    - vector(reference, lambda row: row["first_token"]["margin"])
                ).mean()
            ),
        }
    return out
