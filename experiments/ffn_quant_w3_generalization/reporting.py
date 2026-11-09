from __future__ import annotations

# ruff: noqa: RUF001
import csv
import io
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.infinitevl_quant.progress import atomic_json, atomic_text, file_sha256

from .config import BITS, DATASETS, MODELS, POLICIES

NAMES = {"qwen25vl_3b": "Qwen2.5-VL-3B", "qwen25vl_7b": "Qwen2.5-VL-7B"}
COLORS = {3: "#bd3034", 4: "#286da8"}
STYLES = {"sensitive_first": "-", "sensitive_protected": "--"}


def csv_text(rows):
    output = io.StringIO()
    if rows:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            {k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in row.items()}
            for row in rows
        )
    return output.getvalue()


def save(fig, root, name):
    for extension in ("svg", "png"):
        fig.savefig(root / f"{name}.{extension}", dpi=170, bbox_inches="tight")
    plt.close(fig)


def figure(summary, design, datasets, view, split):
    fig, axes = plt.subplots(2, len(datasets), figsize=(6 * len(datasets), 8), squeeze=False)
    for i, kind in enumerate(MODELS):
        model = design["models"][kind]
        qs = list(range(MODELS[kind][0] + 1)) if split == "screen64" else model["confirm_q"]
        for j, ds in enumerate(datasets):
            ax = axes[i, j]
            if view in ("difference", "marginal"):
                source = summary["bit_comparisons" if view == "difference" else "marginal_points"]
                for bits in (None,) if view == "difference" else BITS:
                    for policy in POLICIES:
                        rows = [
                            r
                            for r in source
                            if r["model"] == kind
                            and r["dataset"] == ds
                            and r["split"] == split
                            and r["strategy"] == policy
                            and (bits is None or r["weight_bits"] == bits)
                        ]
                        key = "difference" if view == "difference" else "delta"
                        points = {r["q"]: r for r in rows}
                        grid = qs if view == "difference" else qs[1:]
                        color = "#773887" if bits is None else COLORS[bits]
                        ax.plot(
                            [100 * q / MODELS[kind][0] for q in grid],
                            [points[q][key] if q in points else np.nan for q in grid],
                            color=color,
                            ls=STYLES[policy],
                            lw=1.2,
                            label=f"{'W3-W4' if bits is None else f'W{bits}'} {policy}",
                        )
                        for r in rows:
                            if r["ci95"]:
                                ax.vlines(r["coverage_percent"], *r["ci95"], color=color, lw=0.6, alpha=0.25)
                ax.axhline(0, color="black", lw=0.7)
                ylabel = "W3 - W4 NLL (nats/token)" if view == "difference" else "NLL(q) - NLL(q-1)"
            else:
                selected_bits = (4,) if view == "w4_detail" else BITS
                for bits in selected_bits:
                    for policy in POLICIES:
                        rows = [
                            r
                            for r in summary["curve_points"]
                            if r["model"] == kind
                            and r["dataset"] == ds
                            and r["split"] == split
                            and r["strategy"] == policy
                            and r["weight_bits"] == bits
                        ]
                        points = {r["q"]: r for r in rows}
                        x = [(100 * (16 - bits) / 16 if view == "saving" else 100) * q / MODELS[kind][0] for q in qs]
                        value = "delta_nll" if view == "delta" else "nll"
                        ci = "delta_nll_ci95" if view == "delta" else "nll_ci95"
                        ax.plot(
                            x,
                            [points[q][value] if q in points else np.nan for q in qs],
                            color=COLORS[bits],
                            ls=STYLES[policy],
                            lw=1.3,
                            marker="o",
                            ms=2.1,
                            label=f"W{bits} {policy}",
                        )
                        for q, xpos in zip(qs, x, strict=True):
                            if q in points and points[q][ci]:
                                ax.vlines(xpos, *points[q][ci], color=COLORS[bits], alpha=0.22, lw=0.6)
                baseline = next(
                    (
                        r["nll"]
                        for r in summary["curve_points"]
                        if r["model"] == kind and r["dataset"] == ds and r["split"] == split and r["q"] == 0
                    ),
                    None,
                )
                if baseline is not None:
                    ax.axhline(0 if view == "delta" else baseline, color="black", ls=":", lw=0.8, label="Reference")
                if split == "screen64" and view in ("coverage", "saving", "w4_detail"):
                    for r in summary["random_controls"]:
                        if r["model"] == kind and r["dataset"] == ds and r["weight_bits"] in selected_bits:
                            xpos = r["coverage_percent"] * ((16 - r["weight_bits"]) / 16 if view == "saving" else 1)
                            ax.plot(xpos, r["mean"], marker="s", ms=4, color=COLORS[r["weight_bits"]])
                            ax.vlines(xpos, *r["seed_range"], lw=2, color=COLORS[r["weight_bits"]], alpha=0.5)
                ylabel = "NLL - reference (nats/token)" if view == "delta" else "Target NLL (nats/token)"
            ax.set(
                title=f"{NAMES[kind]} | {ds}",
                ylabel=ylabel,
                xlabel="Theoretical FFN weight saving (%)" if view == "saving" else "FFN quantization coverage (%)",
                xlim=(-1, 83 if view == "saving" else 101),
            )
            ax.grid(alpha=0.2)
            if i == j == 0:
                ax.legend(fontsize=7)
    missing = " | PARTIAL: missing cells left blank" if not summary["complete"] else ""
    fig.suptitle(
        f"{view} | {split} | frozen W4 layer order{missing}\n"
        "95% pointwise paired image-cluster bootstrap CI; random bars: 3-seed range",
        fontsize=12,
    )
    fig.text(
        0.5,
        0.005,
        "Asymmetric RTN g128 | BF16 checkpoint values / CPU FP32 fake quant | historical paired cohorts",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.025, 1, 0.92))
    return fig


def report(config, summary, design):
    root = config.output_dir / "report"
    root.mkdir(parents=True, exist_ok=True)
    atomic_json(root / "analysis.json", summary)
    tables = {
        k: summary[k]
        for k in (
            "curve_points",
            "bit_comparisons",
            "correlations",
            "correlation_differences",
            "marginal_points",
            "random_controls",
            "missing",
        )
    }
    tables.update(
        primary_tests=list(summary["primary_tests"].values()),
        allocation_tests=list(summary["allocation_tests"].values()),
    )
    for name, rows in tables.items():
        atomic_text(root / f"{name}.csv", csv_text(rows))
    live_path = config.output_dir / "audit_live/summary.json"
    if live_path.exists():
        live = json.loads(live_path.read_text())
        atomic_text(
            root / "weight_errors.csv",
            csv_text(
                [{"model": kind, **row} for kind, result in live["models"].items() for row in result["weight_errors"]]
            ),
        )
    for label, datasets in (("focus", DATASETS[:2]), ("all_tasks", DATASETS)):
        for view, split, filename in (
            ("coverage", "screen64", "nll_vs_coverage"),
            ("saving", "screen64", "nll_vs_saving"),
            ("delta", "screen64", "delta_nll"),
            ("difference", "screen64", "w3_minus_w4"),
            ("marginal", "screen64", "marginal_layer_damage"),
            ("w4_detail", "screen64", "w4_detail"),
            ("coverage", "confirm320", "historical_paired_confirmation"),
        ):
            save(figure(summary, design, datasets, view, split), root, f"{filename}_{label}")
    lines = [
        "# Qwen W3/W4 RTN 六任务 NLL 实验",
        "",
        f"实验状态：{'完整' if summary['complete'] else '部分完成'}；"
        f"主矩阵完整：{summary['core_complete']}；随机对照完整：{summary['random_complete']}。",
        "",
        "固定原W4层排序，比较相同模型、样本和掩码的W3/W4；确认样本全部为历史复用。",
        "",
        "| 模型 | 任务 | 参考NLL | 全W4 | 全W3 | W3−W4及95%区间 | Holm p |",
        "|---|---|---:|---:|---:|---|---:|",
    ]
    findings = []
    for kind in MODELS:
        for ds in DATASETS:

            def endpoint(bits, q, *, kind=kind, ds=ds):
                return next(
                    (
                        r["nll"]
                        for r in summary["curve_points"]
                        if r["model"] == kind
                        and r["dataset"] == ds
                        and r["split"] == "confirm320"
                        and r["weight_bits"] == bits
                        and r["q"] == q
                    ),
                    None,
                )

            base, w4, w3 = endpoint(3, 0), endpoint(4, MODELS[kind][0]), endpoint(3, MODELS[kind][0])
            test = summary["primary_tests"].get(f"{kind}:{ds}:W3_minus_W4")

            def fmt(value):
                return f"{value:.6f}" if value is not None else "未完成"

            diff = f"{test['difference']:.6f} {test['ci95']}" if test else "未完成"
            p = f"{test['p_holm']:.6g}" if test else "—"
            lines.append(f"| {NAMES[kind]} | {ds} | {fmt(base)} | {fmt(w4)} | {fmt(w3)} | {diff} | {p} |")
            if test:
                reference = summary["primary_tests"].get(f"{kind}:{ds}:W3_minus_reference")
                direction = (
                    "W3较W4的NLL显著增加"
                    if test["difference"] > 0 and test["p_holm"] < 0.05
                    else "尚未检出W3较W4的显著NLL增加"
                )
                findings.append(
                    f"- {NAMES[kind]} / {ds}：{direction}；W3−W4={test['difference']:.6f}，"
                    f"95%区间{test['ci95']}，Holm p={test['p_holm']:.6g}。"
                )
                if reference and reference["difference"] <= 0:
                    findings.append("  该任务全W3端点未高于参考；结合整条曲线判断任务差异。")
    lines += [
        "",
        "## 曲线相关性",
        "",
        "| 模型 | 任务 | 队列 | 位宽 | 策略 | Spearman | 95%区间 |",
        "|---|---|---|---|---|---:|---|",
    ]
    for row in summary["correlations"]:
        if row["dataset"] in DATASETS:
            lines.append(
                f"| {NAMES[row['model']]} | {row['dataset']} | {row['split']} | W{row['weight_bits']} | "
                f"{row['strategy']} | {row['rho']} | {row['ci95']} |"
            )
    lines += [
        "",
        "## 判读边界",
        "",
        "端点退化与覆盖率趋势分别报告；只有端点升高时，结论限定于位宽效应。相关性和局部突变属于探索性描述。",
        "未显著不代表等效。冻结W4排序的结果不代表W3最优排序。两个检查点的差异不解释为纯参数规模因果效应。",
        "横轴覆盖率0–100%；理论FFN权重节省率W3=0.8125×覆盖率、W4=0.75×覆盖率；排除元数据。",
        "计算采用CPU FP32 fake quant，激活不量化；本轮只评估目标答案NLL。",
        "NLL按token加权；overall_task_macro为六任务等权NLL，overall_token_weighted为全部token加权，二者分别导出。",
        "10,000次按图像簇配对bootstrap；同图多题一起重采样；汇总按任务分层。随机种子范围与样本置信区间分别标注。",
        "主检验24项统一Holm校正；W3分配比较48项作为独立次要检验族。缺失检验仍保留预注册族大小。",
        "旧四任务screen含原排序样本；确认集为历史配对确认。ChartQA训练图像曾用于历史校准。",
        "",
        f"独立复核：{json.dumps(summary['verification'], ensure_ascii=False)}",
        "",
        f"缺失数据单元：{len(summary['missing'])}；详见missing.csv。",
    ]
    atomic_text(root / "report_zh.md", "\n".join(lines) + "\n")
    atomic_text(
        root / "findings_zh.md",
        "# 关键结果\n\n"
        + ("\n".join(findings) or "尚无完整配对端点。")
        + "\n\n端点变化不能单独证明覆盖率趋势；完整曲线、确认曲线和相关区间分别见报告。\n",
    )
    artifacts = {p.name: file_sha256(p) for p in sorted(root.iterdir()) if p.is_file() and p.name != "artifacts.json"}
    atomic_json(root / "artifacts.json", artifacts)
    return {"report": str(root / "report_zh.md"), "complete": summary["complete"], "artifacts": len(artifacts)}
