from __future__ import annotations

import csv
import io
import json

from experiments.infinitevl_quant.progress import atomic_json, atomic_text, file_sha256

from .design import DOC

# Chinese report text uses fullwidth punctuation intentionally.
# ruff: noqa: RUF001


def named_contrasts(value, path=()):
    if not isinstance(value, dict):
        return
    if "difference" in value and "ci95" in value:
        low, high = value["ci95"]
        yield {
            "contrast": "/".join(path),
            "difference": value["difference"],
            "ci95_lower": low,
            "ci95_upper": high,
            "p_two_sided": value.get("p_two_sided"),
            "p_holm": value.get("p_holm"),
            "images": value.get("image_clusters"),
        }
    for name, child in value.items():
        if isinstance(child, dict):
            yield from named_contrasts(child, (*path, name))


def format_effect(row):
    low, high = row["ci95"]
    return f"{row['difference']:+.3f} [{low:+.3f}, {high:+.3f}]"


def render(results, state):
    sections = [
        "# Qwen2.5-VL-7B W3 RTN 敏感层保护反转",
        "",
        f"运行状态 `{state}`。",
        "",
    ]
    if "audit" in results:
        count = sum(len(rows) for rows in results["audit"]["checks"].values())
        sections.extend([f"历史实时回放通过 {count} 项。逐 token 损失、实际掩码及权重恢复均通过核对。", ""])
    replication = results.get("replication")
    if replication is None:
        return "\n".join(sections)
    sections.extend(
        [
            "## 独立确认",
            "",
            "| 数据集 | 保护减先量化 NLL [95% 区间] | Holm p | 复现 |",
            "|---|---:|---:|---|",
        ]
    )
    for dataset, row in replication["primary"].items():
        passed = "是" if row["replicated"] else "未通过预注册门槛"
        sections.append(f"| {dataset} | {format_effect(row)} | {row['p_holm']:.4g} | {passed} |")
    sections.extend(
        [
            "",
            "## NLL 与生成",
            "",
            "| 数据集 | 首 token 对 NLL 差的贡献 | 温度缩放后的 NLL 差 | 生成评分差，评分点 | QA 等效 |",
            "|---|---:|---:|---:|---|",
        ]
    )
    for dataset, row in replication["metric_diagnostics"].items():
        qa = row["qa_points"]
        equivalent = "通过" if qa["equivalent_within_five_points"] else "未建立"
        sections.append(
            f"| {dataset} | {format_effect(row['first_token_contribution'])} | "
            f"{format_effect(row['temperature_scaled_nll'])} | {format_effect(qa)} | {equivalent} |"
        )
    for dataset, row in replication["metric_diagnostics"].items():
        scaled = row["temperature_scaled_nll"]["difference"]
        raw = row["token_weighted_nll"]["difference"]
        rank_stable = row["first_token_argmax_agreement"] >= 0.95
        qa = row["qa_points"]
        if raw > 0 and abs(scaled) <= raw * 0.5 and rank_stable and qa["equivalent_within_five_points"]:
            note = "温度缩放消除了至少一半的 NLL 差，且首 token 预测稳定、生成评分通过等效检验，支持置信度变化。"
        elif qa["ci95"][1] < 0 and row["first_token_margin"]["ci95"][1] < 0:
            note = "保护策略降低了正确答案首 token 的 margin 和生成评分，支持实际答题退化。"
        else:
            note = "生成评分、首 token margin 与温度结果仍不足以确认差异的来源。"
        sections.extend(["", f"**{dataset}**　{note}"])
    sections.extend(
        [
            "",
            "## 跨任务与模型",
            "",
            "| 数据集 | W3 减 W4 的策略差值 | 7B 减 3B 的策略差值 |",
            "|---|---:|---:|",
        ]
    )
    for dataset, row in replication["interactions"].items():
        sections.append(
            f"| {dataset} | {format_effect(row['width_w3_minus_w4'])} | {format_effect(row['model_7b_minus_3b'])} |"
        )
    matched = replication["gqa_textvqa_matched"]
    if matched["result"] is not None:
        sections.extend(["", f"匹配后的 GQA 减 TextVQA 策略差值为 {format_effect(matched['result'])}。"])
    sections.extend(
        [
            "",
            f"GQA 减 DocVQA 的未匹配差值为 {format_effect(replication['dataset_gqa_minus_comparison'][DOC])}。",
            "模型交互限定在实测检查点。3B 的全 W3 端点与混合精度结果分别记录。",
        ]
    )
    if results.get("ranking"):
        sections.extend(["", "## 层排序和干预", ""])
        for mode in ("isolated", "restore"):
            agree = results["ranking"][mode]["w3_w4_agreement"]
            rho = f"{agree['spearman']:.3f}" if agree["spearman"] is not None else "未定义"
            sections.append(f"- {mode} 的 W3/W4 Spearman 为 {rho}，Top-7 重合 {agree['top7_overlap']}/7。")
    if results.get("rank_confirmation"):
        for dataset, row in results["rank_confirmation"].items():
            verdict = "达到预注册的实质挽回门槛" if row["material_rank_contribution"] else "未达到实质挽回门槛"
            effect = format_effect(row["new_w3_vs_old_w4_recovery"])
            sections.append(f"- {dataset} 的同预算 W3 重排改善为 {effect}，{verdict}。")
    if results.get("factorial"):
        i, j = results["factorial"]["layers"]
        sections.extend(["", f"两层等预算换层使用零起始第 {i} 层和第 {j} 层。"])
        for dataset, row in results["factorial"]["datasets"].items():
            sections.append(f"- {dataset} 的换层收益背景交互为 {format_effect(row['swap_by_background'])}。")
    if results.get("image_swap", {}).get("eligible"):
        row = results["image_swap"]["image_contribution_first_minus_protect"]
        sections.extend(["", f"GQA 匹配换图的掩码交互为 {format_effect(row)}，衡量原图对答案首 token 的贡献。"])
    if "external" in results:
        external = results["external"]
        if external.get("eligible") is False:
            sections.extend(["", "同量级检查点复验条件未触发。"])
        else:
            for dataset, row in external["datasets"].items():
                effect = row["allocation"]["qwen25vl_7b_minus_qwen2vl_7b"]
                sections.extend(["", f"{dataset} 的 Qwen2.5-VL-7B 减 Qwen2-VL-7B 策略差值为 {format_effect(effect)}。"])
    sections.extend(
        [
            "",
            "完整数值在 results.json 和 contrasts.csv。逐题损失、掩码和生成答案保存在各阶段的 samples 目录。",
            "",
        ]
    )
    return "\n".join(sections)


def publish(config, results, state):
    root = config.output_dir / "report"
    atomic_json(root / "results.json", results)
    table = io.StringIO()
    columns = ("contrast", "difference", "ci95_lower", "ci95_upper", "p_two_sided", "p_holm", "images")
    writer = csv.DictWriter(table, fieldnames=columns)
    writer.writeheader()
    writer.writerows(named_contrasts(results))
    atomic_text(root / "contrasts.csv", table.getvalue())
    atomic_text(root / "report_zh.md", render(results, state))
    stage_hashes = {
        str(file.relative_to(config.output_dir)): file_sha256(file)
        for file in sorted(config.output_dir.glob("*/summary.sha256.json"))
    }
    deliverables = {
        str(file.relative_to(config.output_dir)): file_sha256(file)
        for file in (root / "results.json", root / "contrasts.csv", root / "report_zh.md")
    }
    if (config.output_dir / "prepare/metadata.json").exists():
        data = json.loads((config.output_dir / "prepare/metadata.json").read_text())
        deliverables.update({f"prepare/{file.rsplit('/', 1)[-1]}": digest for file, digest in data["manifests"].items()})
    atomic_json(root / "manifest.json", {"state": state, "files": deliverables, "stage_evidence": stage_hashes})
