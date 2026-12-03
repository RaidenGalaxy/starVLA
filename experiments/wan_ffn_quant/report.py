# ruff: noqa: RUF001
from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import numpy as np

from experiments.ffn_quant_compression.statistics import adjust_holm, interval
from experiments.infinitevl_quant.progress import atomic_json, atomic_text, file_sha256, json_digest

from .design import BOOTSTRAP_DRAWS, ENDPOINTS, FAMILIES, RANDOM_SEEDS, SIGMAS, scan_conditions


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def condition_rows(root: Path, split: str, name: str, mask_digest: str) -> dict[str, dict]:
    folder = root / "measurements" / split / name
    marker = folder / ".complete.json"
    if not marker.is_file():
        return {}
    metadata = read(marker)
    registered = read(root / "registration.json")
    expected = {f"{scene['id']}.json" for scene in registered["scenes"][split]}
    if set(metadata["files"]) != expected or metadata["run_sha256"] != json_digest(registered):
        raise ValueError(f"incomplete or stale marker {marker}")
    if metadata["condition"]["mask_sha256"] != mask_digest:
        raise ValueError(f"completed marker changed the registered mask: {marker}")
    model_digest = json_digest(read(root / "model.json"))
    rows = {}
    for file_name, checksum in metadata["files"].items():
        path = folder / file_name
        if file_sha256(path) != checksum:
            raise ValueError(f"row changed after completion: {path}")
        row = read(path)
        identity = read(root / "inputs" / file_name)
        if (row["id"] != path.stem or row["split"] != split or row["condition"] != name
                or row["input_sha256"] != identity["input_sha256"] or row["model_sha256"] != model_digest
                or row["mask_sha256"] != metadata["condition"]["mask_sha256"]
                or row["run_sha256"] != metadata["run_sha256"]):
            raise ValueError(f"measurement identity mismatch: {path}")
        rows[row["id"]] = row
    return rows


def differences(left: dict, right: dict, metric: str = "flow_mse") -> np.ndarray:
    if not left or left.keys() != right.keys():
        raise ValueError("paired comparison requires matching, nonempty scene sets")
    result = []
    for key in sorted(left):
        if any(left[key][field] != right[key][field] for field in ("input_sha256", "model_sha256", "family")):
            raise ValueError(f"paired scene identity differs for {key}")
        result.append(np.asarray(left[key][metric], dtype=float) - np.asarray(right[key][metric], dtype=float))
    array = np.stack(result)
    if array.shape != (len(left), len(SIGMAS)) or not np.isfinite(array).all():
        raise ValueError("invalid metric array")
    return array


def rank_layers(root: Path, layers: tuple[int, ...]) -> dict:
    ranked = {}
    masks = {c.name: c.mask_digest for c in (*ENDPOINTS, *scan_conditions(layers))}
    reference = condition_rows(root, "discovery", "reference", masks["reference"])
    for bit in (3, 4):
        name = f"w{bit}_all"
        full = condition_rows(root, "discovery", name, masks[name])
        families = np.asarray([reference[key]["family"] for key in sorted(reference)])
        for kind in ("isolated", "restore"):
            scores = {}
            for layer in layers:
                name = f"w{bit}_{kind}_{layer:02d}"
                rows = condition_rows(root, "discovery", name, masks[name])
                scores[layer] = differences(rows, reference) if kind == "isolated" else differences(full, rows)
            mean = {i: values.mean(axis=0).tolist() for i, values in scores.items()}
            ranked[f"w{bit}_{kind}"] = {
                "pooled": sorted(layers, key=lambda i: (-float(scores[i].mean()), i)),
                "by_sigma": [sorted(layers, key=lambda i: (-mean[i][j], i)) for j in range(len(SIGMAS))],
                "by_family": {family: sorted(layers, key=lambda i: (-float(scores[i][families == family].mean()), i))
                              for family in FAMILIES},
                "flow_mse_delta_by_layer": mean,
            }
    return ranked


def paired_statistics(per_scene: np.ndarray, groups: list[str], *, draws: int = BOOTSTRAP_DRAWS) -> dict:
    values = np.asarray(per_scene, dtype=float)
    if len(values) != len(groups) or not len(values) or not np.isfinite(values).all():
        raise ValueError("statistics require finite paired scene effects")
    rng = np.random.default_rng(42)
    family_indices = [np.flatnonzero(np.asarray(groups) == family) for family in sorted(set(groups))]
    sample = np.concatenate([rng.choice(indices, size=(draws, len(indices))) for indices in family_indices], axis=1)
    estimate = float(values.mean())
    flips = rng.choice((-1, 1), size=(draws, len(values))) @ values / len(values)
    tolerance = 1e-12 * max(1.0, abs(estimate))
    p = (1 + int((abs(flips) >= abs(estimate) - tolerance).sum())) / (draws + 1)
    return {"difference": estimate, "ci95": interval(values[sample].mean(1)), "p_two_sided": p,
            "scenes": len(values), "draws": draws}


def order_agreement(left: list[int], right: list[int]) -> dict:
    if len(left) < 2 or len(left) != len(right) or set(left) != set(right) or len(set(left)) != len(left):
        raise ValueError("rankings must cover the same layers")
    layers = tuple(sorted(left))
    position_left = {layer: index for index, layer in enumerate(left)}
    position_right = {layer: index for index, layer in enumerate(right)}
    rho = np.corrcoef([position_left[i] for i in layers], [position_right[i] for i in layers])[0, 1]
    top = min(7, max(1, len(layers) // 4))
    return {"spearman": float(rho), "top_k": top, "overlap": len(set(left[:top]) & set(right[:top]))}


def describe_agreement(ranks: dict) -> dict:
    result = {}
    for kind in ("isolated", "restore"):
        if f"w3_{kind}" not in ranks:
            continue
        w3, w4 = (ranks[f"w{bit}_{kind}"] for bit in (3, 4))
        result[kind] = {
            "pooled_w3_vs_w4": order_agreement(w3["pooled"], w4["pooled"]),
            "by_sigma_w3_vs_w4": [order_agreement(a, b) for a, b in zip(w3["by_sigma"], w4["by_sigma"], strict=True)],
            "low_vs_high_w3": order_agreement(w3["by_sigma"][0], w3["by_sigma"][-1]),
            "low_vs_high_w4": order_agreement(w4["by_sigma"][0], w4["by_sigma"][-1]),
            "layout_vs_occlusion_w3": order_agreement(w3["by_family"]["layout"], w3["by_family"]["occlusion"]),
            "layout_vs_occlusion_w4": order_agreement(w4["by_family"]["layout"], w4["by_family"]["occlusion"]),
        }
    return result


def summarize(tables: dict, registered_tests: list[str]) -> tuple[dict, dict]:
    if "reference" not in tables:
        return {}, {}
    reference = tables["reference"]
    groups = [reference[key]["family"] for key in sorted(reference)]
    baseline = np.asarray([reference[key]["flow_mse"] for key in sorted(reference)])
    aggregates = {}
    for name, rows in tables.items():
        delta = differences(rows, reference)
        teacher = ([value for value in column if value is not None]
                   for column in zip(*(row["reference_nmse"] for row in rows.values()), strict=True))
        aggregates[name] = {
            "scenes": len(rows), "flow_mse_mean": (baseline + delta).mean(axis=0).tolist(),
            "flow_mse_delta": delta.mean(axis=0).tolist(),
            "flow_mse_delta_by_family": {family: delta[np.asarray(groups) == family].mean(axis=0).tolist()
                                         for family in FAMILIES if family in groups},
            "reference_nmse": [float(np.mean(values)) if values else None for values in teacher],
        }
    tests = {}

    def test(name: str, left: str, right: list[str]) -> None:
        if left not in tables or not all(other in tables for other in right):
            return
        delta = np.mean([differences(tables[left], tables[other]) for other in right], axis=0)
        tests[name] = paired_statistics(delta.mean(axis=1), groups) | {"left": left, "right": right,
                                                                    "by_sigma": delta.mean(axis=0).tolist()}

    test("w3_vs_w4", "w3_all", ["w4_all"])
    for count in (1, 3):
        test(f"restore_top{count}_vs_random", f"restore_w3_top{count}",
             [f"restore_w3_random{seed}_n{count}" for seed in RANDOM_SEEDS])
    test("mix15_w3_vs_w4", "mix15_w3", ["mix15_w4"])
    test("mix15_w3_vs_random", "mix15_w3", [f"mix15_random{seed}" for seed in RANDOM_SEEDS])
    corrected = adjust_holm({name: tests.get(name, {}).get("p_two_sided", 1.0) for name in registered_tests})
    for name, result in tests.items():
        result["p_holm"] = corrected[name]
    if "w3_all" in aggregates:
        full_delta = float(np.mean(aggregates["w3_all"]["flow_mse_delta"]))
        if full_delta > 0:
            for count in (1, 3):
                for kind in ("restore", "isolated"):
                    name = f"{kind}_w3_top{count}"
                    if name in aggregates:
                        ratio = float(np.mean(aggregates[name]["flow_mse_delta"])) / full_delta
                        aggregates[name]["fraction_of_full_w3_error"] = 1 - ratio if kind == "restore" else ratio
    return aggregates, tests


def export_rows(root: Path) -> tuple[str, str, int]:
    stream = io.StringIO()
    trace_stream = io.StringIO()
    fields = ("id", "split", "family", "condition", "sigma_index", "sigma", "flow_mse", "reference_mse",
              "reference_nmse", "elapsed_seconds", "input_sha256", "mask_sha256", "model_sha256")
    writer = csv.DictWriter(stream, fields, extrasaction="ignore")
    writer.writeheader()
    trace_fields = ("id", "family", "condition", "layer", "sigma_index", "sigma", "metric", "value")
    traces = csv.DictWriter(trace_stream, trace_fields, extrasaction="ignore")
    traces.writeheader()
    n_rows = 0
    schedule = read(root / "schedule.json")["noise"] if (root / "schedule.json").is_file() else []
    for path in sorted((root / "measurements").glob("*/*/*.json")):
        if path.name.startswith("."):
            continue
        row = read(path)
        for index, item in enumerate(schedule):
            writer.writerow(row | {"sigma_index": index, "sigma": item["sigma"]} |
                            {metric: row[metric][index] for metric in ("flow_mse", "reference_mse", "reference_nmse")})
            for layer, metrics in (row["trace"] or {}).items():
                for key, values in metrics.items():
                    traces.writerow(row | {"layer": layer, "sigma_index": index, "sigma": item["sigma"],
                                           "metric": key, "value": values[index]})
            n_rows += 1
    return stream.getvalue(), trace_stream.getvalue(), n_rows


def make_figures(destination: Path, summary: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    endpoints = summary["confirm_conditions"]
    if all(c.name in endpoints for c in ENDPOINTS):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
        for axis, bit in zip(axes, (4, 3), strict=True):
            axis.axhline(0, color="#999999", linewidth=0.8)
            for scope in ("all", "input", "output"):
                delta = endpoints[f"w{bit}_{scope}"]["flow_mse_delta"]
                axis.plot(SIGMAS, delta, marker="o", label=scope)
            axis.set(title=f"W{bit}A16 · FFN weight-only", xlabel="Registered noise level σ (target)", xticks=SIGMAS)
            axis.legend(title="Quantized projections", frameon=False)
        axes[0].set_ylabel("Flow MSE − original precision")
        fig.savefig(destination / "endpoint_projections.svg")
        plt.close(fig)
    ranks = summary["ranks"]
    if ranks:
        fig, axes = plt.subplots(2, 2, figsize=(11, 6.8), sharex=True, layout="constrained")
        for row, kind in zip(axes, ("isolated", "restore"), strict=True):
            for axis, bit in zip(row, (4, 3), strict=True):
                scores = ranks[f"w{bit}_{kind}"]["flow_mse_delta_by_layer"]
                layers = sorted(scores, key=int)
                for idx, sigma in enumerate(SIGMAS):
                    axis.plot([int(i) for i in layers], [scores[i][idx] for i in layers], marker=".", label=f"σ≈{sigma}")
                axis.axhline(0, color="#999999", linewidth=0.8)
                label = "Flow MSE damage" if kind == "isolated" else "Flow MSE recovery"
                axis.set(title=f"W{bit} · {kind}", ylabel=label)
        for axis in axes[-1]:
            axis.set_xlabel("Wan DiT block (zero-based)")
        axes[0][1].legend(frameon=False)
        fig.savefig(destination / "layer_interventions.svg")
        plt.close(fig)
    mixes = [(name, entry) for name, entry in endpoints.items() if name.startswith("mix15_")]
    if len(mixes) == 5:
        fig, axis = plt.subplots(figsize=(8, 4), layout="constrained")
        axis.bar([name.removeprefix("mix15_") for name, _ in mixes],
                 [np.mean(entry["flow_mse_delta"]) for _, entry in mixes])
        axis.set(title="Identical budget: 15 of 30 FFN blocks at W3", ylabel="Flow MSE − original precision",
                 xlabel="Ordering used to choose blocks to protect")
        fig.savefig(destination / "equal_budget.svg")
        plt.close(fig)


def publish(root: Path) -> dict:
    registration = read(root / "registration.json")
    status_path = root / "status.json"
    status = read(status_path) if status_path.is_file() else {}
    lock_path = root / "confirmation_lock.json"
    lock = read(lock_path) if lock_path.is_file() else {}
    if lock and lock["run_sha256"] != json_digest(registration):
        raise ValueError("confirmation lock belongs to another experiment")
    masks = {c.name: c.mask_digest for c in ENDPOINTS}
    masks.update({c["name"]: c["mask_sha256"] for kind in ("confirmation", "coverage") for c in lock.get(kind, [])})
    endpoint_tables = {name: rows for name, digest in masks.items()
                       if (rows := condition_rows(root, "confirm", name, digest))}
    aggregates, tests = summarize(endpoint_tables, registration["primary_tests"])
    pilot_tables = {name: rows for name, digest in masks.items()
                    if (rows := condition_rows(root, "pilot", name, digest))}
    pilot_summary, _ = summarize(pilot_tables, registration["primary_tests"])
    ranks = lock.get("ranks", {})
    trajectory = [read(p) for p in sorted((root / "trajectory").glob("*.json"))]
    if any(record["identity"]["run_sha256"] != json_digest(registration) for record in trajectory):
        raise ValueError("trajectory evidence belongs to another experiment")
    trajectory_summary = {name: np.asarray([row["future_latent_mse"][name] for row in trajectory]).mean(0).tolist()
                          for name in ("w4_all", "w3_all")} if trajectory else {}
    samples_csv, traces_csv, n_rows = export_rows(root)
    plan_path = root / "work_plan.json"
    plan = read(plan_path) if plan_path.is_file() else None
    result = {"state": status.get("state", "unverified"), "model": registration["model"],
              "revision": registration["revision"], "scheme": registration["quantizer"],
              "work_plan": plan, "locked_tier": lock.get("tier"),
              "scope": "DiT FFN matrices; future latents; CPU FP32", "exported_sigma_rows": n_rows,
              "confirm_conditions": aggregates, "pilot_conditions": pilot_summary,
              "primary_tests": tests, "registered_tests": registration["primary_tests"], "ranks": ranks,
              "rank_agreement": describe_agreement(ranks),
              "missing_confirm_conditions": sorted(set(masks) - aggregates.keys()),
              "trajectory": {"scenes": len(trajectory), "mean_mse_by_step": trajectory_summary},
              "omission": status.get("omission")}
    destination = root / "report"
    destination.mkdir(parents=True, exist_ok=True)
    atomic_json(destination / "results.json", result)
    atomic_text(destination / "scene_metrics.csv", samples_csv)
    atomic_text(destination / "layer_traces.csv", traces_csv)
    lines = ["# Wan2.2-TI2V-5B FFN 量化实验", "", f"状态 `{result['state']}`。",
             f"冻结权重 `{result['revision']}`，CPU FP32，非对称 RTN g128。共导出 {n_rows} 条场景—噪声记录。", ""]
    if result["omission"]:
        lines.extend([f"预算或运行说明：{result['omission']}", ""])
    if plan:
        lines.extend([f"预算锁定的扫描范围为 `{plan['tier']}`，覆盖 {len(plan['layers'])} 层。", ""])
    if lock and lock["tier"] != plan["tier"]:
        lines.extend([f"为保留独立确认时段，实际锁定的发现扫描范围为 `{lock['tier']}`。", ""])
    if pilot_summary:
        lines.extend(["## 测速样本", "", "下表为各条件相对原精度的 flow MSE 变化，按低、中、高噪声排列。", ""])
        for name, entry in pilot_summary.items():
            lines.append(f"- `{name}` · {', '.join(f'{value:+.6g}' for value in entry['flow_mse_delta'])}")
        lines.append("")
    lines.extend(["## 独立确认", "", "| 比较 | 差值 | 95% CI | Holm p | 场景 |", "|---|---:|---:|---:|---:|"])
    for name, test in tests.items():
        ci = ", ".join(f"{value:+.6g}" for value in test["ci95"])
        lines.append(f"| `{name}` | {test['difference']:+.6g} | [{ci}] | {test['p_holm']:.4g} | {test['scenes']} |")
    if not tests:
        lines.append("| 独立确认尚无完整比较 | — | — | — | — |")
    lines.extend(["", "主检验以场景为配对单位，三种噪声取等权平均。比较方向为左侧减右侧，较小的 flow MSE 更好。", ""])
    w3_w4 = tests.get("w3_vs_w4")
    if w3_w4 and w3_w4["p_holm"] < 0.05 and w3_w4["ci95"][0] > 0:
        lines.append("- 在独立场景上，全 FFN W3 的 flow MSE 高于全 FFN W4。")
    elif w3_w4 and w3_w4["p_holm"] < 0.05 and w3_w4["ci95"][1] < 0:
        lines.append("- 在独立场景上，全 FFN W3 的 flow MSE 低于全 FFN W4。")
    elif w3_w4:
        lines.append("- 独立场景的 W3/W4 主比较未达到预设显著标准，尚不能判断二者等效。")
    for name, item in result["rank_agreement"].items():
        agree = item["pooled_w3_vs_w4"]
        lines.append(f"- `{name}` 的 W3/W4 排序 Spearman 为 {agree['spearman']:+.3f}，"
                     f"Top-{agree['top_k']} 重合 {agree['overlap']} 层。")
    for count in (1, 3):
        fractions = [aggregates.get(f"{kind}_w3_top{count}", {}).get("fraction_of_full_w3_error")
                     for kind in ("isolated", "restore")]
        if all(value is not None for value in fractions):
            isolated, restored = fractions
            lines.append(f"- 排名前 {count} 层单独量化重现 {isolated:.1%} 的全 W3 额外误差，"
                         f"在全 W3 中恢复这些层挽回 {restored:.1%}。比例保留原值。")
    if trajectory_summary:
        lines.extend(["", "## 三步潜变量轨迹", "", f"已记录 {len(trajectory)} 个预定确认场景。", ""])
        for name, values in trajectory_summary.items():
            formatted = ", ".join(f"{value:.6g}" for value in values)
            lines.append(f"- `{name}` 相对原精度轨迹的未来潜变量 MSE · {formatted}")
    if result["missing_confirm_conditions"]:
        names_text = ", ".join(f"`{name}`" for name in result["missing_confirm_conditions"])
        lines.extend(["", f"独立集尚未完整的条件包括 {names_text}。"])
    lines.extend(["", "结果限于受控合成片段、潜变量预测及 CPU fake quant。三步轨迹属于辅助诊断。", ""])
    atomic_text(destination / "report_zh.md", "\n".join(lines))
    make_figures(destination, result)
    atomic_json(destination / "manifest.json", {
        "registration_sha256": file_sha256(root / "registration.json"),
        "files": {p.name: file_sha256(p) for p in sorted(destination.iterdir())
                  if p.is_file() and p.name != "manifest.json"},
    })
    return result
