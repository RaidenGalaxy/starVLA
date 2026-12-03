import base64
import csv
import io

import numpy as np
import pytest
import torch
from PIL import Image

from experiments.ffn_quant_w3_rootcause import analysis, protocol
from experiments.ffn_quant_w3_rootcause.data import candidate_image, tsv_candidates
from experiments.ffn_quant_w3_rootcause.design import DOC, GQA, LARGE, SMALL, TEXT, factorial, layer_scan, masks
from experiments.ffn_quant_w3_rootcause.measurement import first_token
from experiments.ffn_quant_w3_rootcause.report import render


def condition_rows(dataset=GQA, *, model=LARGE, loss=2.0, count=2, size=16, seed=0):
    rng = np.random.default_rng(seed)
    rows = {}
    for i in range(size):
        key = f"{dataset}:{i}"
        per_token = [float(x) for x in loss + rng.random(count)]
        rows[key] = {
            "id": key,
            "dataset": dataset,
            "image_cluster": key,
            "image_file_sha256": f"image-{key}",
            "model_content_sha256": model,
            "input_digest": f"input-{model}-{key}",
            "target_text": {
                "total_nll": sum(per_token),
                "token_losses": per_token,
                "tokens": count,
                "token_ids": list(range(count)),
                "positions": list(range(1, 1 + count)),
            },
        }
    return rows


def test_equal_budget_and_factorial_recovery():
    order = list(range(28))
    records = masks(LARGE, order)
    protect = records["w3_protect"]
    assert protect["bf16_saving_percent"] == 40.625
    cells = factorial(LARGE, protect["quantized_layers"], 18, 5)
    assert cells["protect"]["i"] == protect
    assert cells["first"]["j"] == records["w3_first"]
    for group in cells.values():
        assert [group[k]["q"] for k in ("neither", "i", "j", "both")] == [13, 14, 14, 15]
    effects = analysis.factorial_effects(
        {
            "protect": {
                "neither": condition_rows(loss=1.0),
                "i": condition_rows(loss=1.3),
                "j": condition_rows(loss=1.1),
                "both": condition_rows(loss=1.7),
            },
            "first": {
                "neither": condition_rows(loss=1.0),
                "i": condition_rows(loss=1.1),
                "j": condition_rows(loss=1.3),
                "both": condition_rows(loss=1.4),
            },
        }
    )
    assert effects["protect"]["additivity_residual"]["difference"] == pytest.approx(0.3)
    assert effects["swap_direction_reverses"]
    assert effects["swap_by_background"]["difference"] == pytest.approx(0.4)


def test_replication_holm_and_model_interaction_use_paired_images():
    matrix = {}
    for model in (LARGE, SMALL):
        matrix[model] = {}
        for dataset in (GQA, DOC, TEXT):
            base = condition_rows(dataset, model=model, count=1 if model == LARGE else 2)
            gap = 0.2 if model == LARGE and dataset == DOC else 0.0
            bad = condition_rows(dataset, model=model, count=1 if model == LARGE else 2, loss=2 + gap)
            matrix[model][dataset] = {
                "reference": base,
                "w3_full": base,
                "w4_full": base,
                "w4_first": base,
                "w4_protect": base,
                "w3_first": base,
                "w3_protect": bad,
            }
    report = analysis.primary_results(matrix)
    assert report["primary"][DOC]["replicated"]
    assert not report["primary"][GQA]["replicated"]
    assert report["interactions"][DOC]["model_7b_minus_3b"]["difference"] == pytest.approx(0.2)
    key = next(iter(matrix[LARGE][DOC]["w3_protect"]))
    matrix[LARGE][DOC]["w3_protect"][key]["image_file_sha256"] = "other"
    with pytest.raises(ValueError, match="image_file_sha256"):
        analysis.primary_results(matrix)


def test_layer_scores_have_correct_directions():
    baseline, restore = layer_scan(LARGE, 3, "restore")
    assert baseline["q"] == 28
    assert restore[5]["quantized_layers"] == sorted(set(range(28)) - {5})
    base = condition_rows(loss=2.0)
    layers = [condition_rows(loss=2 - k / 20) for k in range(8)]
    ranks, state = analysis.sensitivity({GQA: (base, layers)}, restore=True)
    assert ranks["order"] == list(reversed(range(8)))
    assert analysis.rank_agreement(state, state)["top7_overlap"] == 7


def test_temperature_and_first_token_decomposition():
    logits = torch.tensor([[2.0, 1.0, 0.0], [2.0, 3.2, 1.0]])
    labels = torch.tensor([0, 0])
    result = protocol.fit_temperature(logits, labels)
    assert result["calibration_nll"] < result["unscaled_nll"]
    metrics = first_token(logits[1], 0)
    assert metrics["rank"] == 2
    assert metrics["margin"] == pytest.approx(-1.2)
    assert metrics["log_normalizer"] - metrics["target_logit"] == pytest.approx(
        torch.nn.functional.cross_entropy(logits[1:], labels[1:]).item()
    )


def test_first_token_decomposition_is_stable_under_large_logit_offsets():
    labels = torch.tensor([0])
    logits = torch.tensor([1024.0, 1023.0, 1022.0])
    cross_entropy = torch.nn.functional.cross_entropy(logits.unsqueeze(0), labels).item()
    fp32_decomposition = (logits.logsumexp(dim=0) - logits[0]).item()
    assert abs(fp32_decomposition - cross_entropy) > 1e-5

    metrics = first_token(logits, 0)
    assert metrics["log_normalizer"] - metrics["target_logit"] == pytest.approx(cross_entropy, abs=1e-6)
    assert metrics["argmax_probability"] == pytest.approx(torch.softmax(logits, dim=0)[0].item(), abs=1e-6)


def test_tsv_image_references_decode_to_same_rgb(tmp_path):
    buf = io.BytesIO()
    Image.new("RGB", (8, 7), (10, 20, 30)).save(buf, format="PNG")
    contents = base64.b64encode(buf.getvalue()).decode()
    path = tmp_path / "validation.tsv"
    with path.open("w") as handle:
        table = csv.writer(handle, delimiter="\t")
        table.writerow(("question", "image", "answer", "index"))
        table.writerow(("Question one", contents, repr(["primary", "alternate"]), "12"))
        table.writerow(("Question two", "12", "short", "13"))
    rows = {row[0]: row for row in tsv_candidates(path)}
    assert rows["12"][2] == ["primary", "alternate"]
    assert rows["13"][3] == "12"
    assert candidate_image(rows["13"][4])[1] == candidate_image(rows["12"][4])[1]


def test_gate_stops_without_independent_replication(monkeypatch):
    class GateGuard:
        def check(self, **_):
            raise AssertionError("conditional work started")

    calls = []
    monkeypatch.setattr(protocol, "check_history", lambda *_: {"checks": {}})
    monkeypatch.setattr(
        protocol,
        "replication",
        lambda *_: ({"primary": {GQA: {"replicated": False}, DOC: {"replicated": False}}}, {}),
    )
    result = protocol.run(None, None, GateGuard(), {}, {}, "all", calls.append)
    assert result["gate"] == {"replicated_tasks": [], "follow_up": False}
    assert "ranking" not in result
    assert "运行状态" in render({"audit": {"checks": {}}}, "complete")
