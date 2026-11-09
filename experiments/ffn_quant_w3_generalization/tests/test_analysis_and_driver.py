from __future__ import annotations

import copy
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.ffn_quant_causal.budget import WallclockBudgetExhausted
from experiments.ffn_quant_rootcause.interventions import Intervention
from experiments.ffn_quant_w3_generalization import analysis
from experiments.ffn_quant_w3_generalization import run_cpu_protocol as driver
from experiments.ffn_quant_w3_generalization.config import DATASETS, MODELS, Config
from experiments.ffn_quant_w3_generalization.design import build_design
from experiments.ffn_quant_w3_generalization.history import validate_token_metrics
from experiments.ffn_quant_w3_generalization.runtime import Budget, evaluate, progress, unit_for, variant
from experiments.infinitevl_quant.progress import atomic_json, json_digest


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    config = SimpleNamespace(output_dir=tmp_path, bootstrap_samples=64)
    design = json.loads(json.dumps(build_design({k: list(range(v[0])) for k, v in MODELS.items()})))
    audit = {"models": {k: {"content_sha256": k} for k in MODELS}}
    splits = {
        split: [
            SimpleNamespace(id=f"{split}:{ds}:{i}", dataset=ds, target="answer") for ds in DATASETS for i in range(2)
        ]
        for split in ("screen64", "confirm320")
    }
    data = {
        "image_clusters": {s.id: s.id for values in splits.values() for s in values},
        "source_cohort": {s.id: "synthetic" for values in splits.values() for s in values},
    }
    monkeypatch.setattr(analysis, "QUOTAS", {k: dict.fromkeys(DATASETS, 2) for k in splits})

    class Evidence:
        identity_digest = "stage"
        omit = None
        corrupt = None

        def __init__(self):
            self.cache = {}

        def rows(self, name):
            if name not in self.cache:
                parts = name.split("__")
                kind, split, label = parts[0], parts[1], "__".join(parts[2:])
                rec = design["models"][kind]["conditions"][label]
                result = []
                for i, sample in enumerate(splits[split]):
                    loss = 1 + 0.1 * (i % 2) + rec["q"] / rec["layers"] * (2 if rec["weight_bits"] == 3 else 0.2)
                    metrics = {
                        "tokens": 2,
                        "total_nll": 2 * loss,
                        "nll": loss,
                        "token_losses": [loss, loss],
                        "token_ids": [3, 4],
                        "positions": [2, 3],
                    }
                    row = {
                        "id": sample.id,
                        "dataset": sample.dataset,
                        "target": sample.target,
                        "split": split,
                        "model_kind": kind,
                        "model_content_sha256": kind,
                        "compute": "bf16_value_float32_cpu_fake_quant",
                        "input_digest": sample.id,
                        "image_cluster": sample.id,
                        "source_cohort": "synthetic",
                        "condition": rec,
                        "intervention": rec["spec"],
                        "target_text": metrics,
                    }
                    row["provenance"] = {
                        "stage_identity": self.identity_digest,
                        "variant": name,
                        "unit": json_digest(unit_for(audit, kind, rec, sample.id)),
                    }
                    row["row_sha256"] = json_digest(row)
                    result.append(row)
                self.cache[name] = result
            result = copy.deepcopy(self.cache[name])
            if self.omit and self.omit(name):
                result = [r for r in result if r["dataset"] != DATASETS[1]]
            if self.corrupt and self.corrupt(name):
                result[0]["condition"]["weight_bits"] = 8
            return result

    evidence = Evidence()
    monkeypatch.setattr(analysis, "progress", lambda *args: evidence)
    return config, audit, splits, design, data, evidence


def test_complete_analysis_registered_tests_and_paired_effects(synthetic):
    config, audit, splits, design, data, _ = synthetic
    summary = analysis.analyze(config, audit, splits, design, data)
    assert summary["complete"]
    assert summary["verification"]["checked_rows"] == 3936
    assert len(summary["primary_tests"]) == 24
    assert len(summary["allocation_tests"]) == 48
    assert summary["missing"] == []
    for test in summary["primary_tests"].values():
        assert test["difference"] == pytest.approx(2 if test["contrast"] == "W3_minus_reference" else 1.8)
        assert test["registered_family_size"] == 24
    assert all(p["delta_nll"] == 0 for p in summary["curve_points"] if p["q"] == 0)


def test_partial_curve_omits_cells_and_never_connects_missing_points(synthetic):
    config, audit, splits, design, data, evidence = synthetic
    label = design["models"]["qwen25vl_3b"]["aliases"]["3"]["sensitive_first"]["1"]
    evidence.omit = lambda name: name == variant("qwen25vl_3b", "screen64", label)
    summary = analysis.analyze(config, audit, splits, design, data)
    assert not summary["core_complete"]
    points = [
        p
        for p in summary["curve_points"]
        if p["model"] == "qwen25vl_3b"
        and p["split"] == "screen64"
        and p["dataset"] == DATASETS[1]
        and p["weight_bits"] == 3
        and p["strategy"] == "sensitive_first"
    ]
    assert 1 not in {p["q"] for p in points}
    import matplotlib.pyplot as plt

    from experiments.ffn_quant_w3_generalization.reporting import figure

    fig = figure(summary, design, DATASETS[:2], "coverage", "screen64")
    assert np.isnan(fig.axes[1].lines[0].get_ydata()[1])
    plt.close(fig)


def test_partial_random_keeps_core_and_registered_tests(synthetic):
    config, audit, splits, design, data, evidence = synthetic
    label = design["models"]["qwen25vl_3b"]["random"]["3"][0]
    evidence.omit = lambda name: name == variant("qwen25vl_3b", "screen64", label)
    summary = analysis.analyze(config, audit, splits, design, data)
    assert summary["core_complete"] and not summary["random_complete"] and not summary["complete"]
    assert len(summary["primary_tests"]) == 24


def test_analysis_rejects_wrong_precision_before_statistics(synthetic):
    config, audit, splits, design, data, evidence = synthetic
    evidence.corrupt = lambda name: name.endswith("w3__W")
    with pytest.raises(RuntimeError, match=r"bit width|mask"):
        analysis.analyze(config, audit, splits, design, data)


def test_report_exports_real_figures_csv_and_verified_archive(synthetic):
    config, audit, splits, design, data, _ = synthetic
    import csv

    from experiments.ffn_quant_w3_generalization.reporting import report
    from experiments.infinitevl_quant.progress import file_sha256

    summary = analysis.analyze(config, audit, splits, design, data)
    report(config, summary, design)
    assert len(list((config.output_dir / "report").glob("*.svg"))) == 14
    assert len(list((config.output_dir / "report").glob("*.png"))) == 14
    with (config.output_dir / "report/primary_tests.csv").open() as handle:
        assert len(list(csv.DictReader(handle))) == 24
    atomic_json(config.output_dir / "measurements/test/samples/one.json", {"raw_loss": [1.0, 2.0]})
    atomic_json(config.output_dir / "measurements/identity.json", {"stage": "measurements"})
    atomic_json(config.output_dir / "verification.json", summary["verification"])
    driver.archive(config)
    driver.seal_delivery(config, summary)
    manifest = json.loads((config.output_dir / "report/delivery_manifest.json").read_text())
    for name, digest in manifest["files"].items():
        assert file_sha256(config.output_dir / name) == digest
    import tarfile

    with tarfile.open(config.output_dir / "report/sample_records.tar.gz") as tar:
        assert "measurements/test/samples/one.json" in tar.getnames()
        assert "measurements/identity.json" in tar.getnames()


def test_budget_resume_preserves_deadline_and_reserve(tmp_path, monkeypatch):
    from experiments.ffn_quant_causal import budget as budget_module

    config = Config(output_dir=tmp_path / "run")
    monkeypatch.setattr(budget_module.time, "time", lambda: 1000.0)
    initial = Budget(config)
    monkeypatch.setattr(budget_module.time, "time", lambda: 1000.0 + 335 * 3600)
    resumed = Budget(config)
    assert resumed.deadline_unix == initial.deadline_unix == 1000.0 + 360 * 3600
    assert resumed.remaining_seconds() == 3600
    monkeypatch.setattr(budget_module.time, "time", lambda: 1000.0 + 337 * 3600)
    with pytest.raises(WallclockBudgetExhausted, match="reserve"):
        resumed.check(stage="test", boundary="inference")
    resumed.inference = False
    resumed.check(stage="test", boundary="analysis")


def test_cached_record_rejects_changed_bits_or_input(tmp_path):
    config = Config(output_dir=tmp_path / "run")
    audit = {"models": {"qwen25vl_3b": {"content_sha256": "model"}}}
    from experiments.ffn_quant_w3_generalization.design import condition

    rec = condition("qwen25vl_3b", [1, 2], 3)
    evidence = progress(config, "measurements", audit, {})
    unit = unit_for(audit, "qwen25vl_3b", rec, "input")
    evidence.commit("variant", "sample", unit, {"test": 1})
    for changed in (
        unit_for(audit, "qwen25vl_3b", rec, "other"),
        unit_for(audit, "qwen25vl_3b", condition("qwen25vl_3b", [1, 2], 4), "input"),
    ):
        with pytest.raises(RuntimeError, match="intervention/input"):
            evidence.completed("variant", "sample", changed)


def test_driver_phase_order_and_budget_exhaustion_still_finalizes(tmp_path, monkeypatch):
    events = []
    monkeypatch.setattr(sys, "argv", ["run_cpu_protocol", "--output-dir", str(tmp_path / "run"), "--resume"])
    monkeypatch.setattr(driver.torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(driver.torch, "set_num_interop_threads", lambda n: None)
    monkeypatch.setattr(driver, "prepare", lambda c: ({"screen64": [], "confirm320": []}, {}, {}))
    monkeypatch.setattr(driver, "catalog", lambda *args: {})
    monkeypatch.setattr(driver, "audit_identity", lambda *args: {})
    monkeypatch.setattr(driver, "audit_live", lambda *args: events.append("audit") or {})
    monkeypatch.setattr(
        driver, "schedule", lambda *args: {"estimate_with_30pct_headroom_seconds": 10, "random_seconds": 1}
    )
    monkeypatch.setattr(driver, "phase_complete", lambda *args, **kwargs: [])

    def execute(*args, split, phase):
        events.append(phase)
        if phase == "sweep":
            raise WallclockBudgetExhausted("reserve")

    def finalize(*args, **kwargs):
        events.append("finalize")
        assert kwargs["omission"] == "reserve"
        return {"complete": False}

    monkeypatch.setattr(driver, "execute_matrix", execute)
    monkeypatch.setattr(driver, "finalize", finalize)
    assert driver.main() == 2
    assert events == ["audit", "endpoints", "confirm", "sweep", "finalize"]


def test_import_checks_live_target_positions_and_scalar_oracle(tmp_path):
    config = Config(output_dir=tmp_path / "run")
    from experiments.ffn_quant_w3_generalization.design import condition
    from experiments.ffn_quant_w3_generalization.history import history_key
    from experiments.infinitevl_quant.progress import file_sha256

    audit = {"models": {"qwen25vl_3b": {"content_sha256": "model"}}}
    evidence = progress(config, "measurements", audit, {})
    rec = condition("qwen25vl_3b", [], 4)
    sample = SimpleNamespace(id="s", dataset=DATASETS[0], target="answer")
    labels = torch.tensor([[-100, -100, 3, 4]])
    engine = SimpleNamespace(
        bundle=SimpleNamespace(kind="qwen25vl_3b"),
        progress=evidence,
        inputs=lambda s: (None, {"input_ids": labels}, labels, [2, 3], "digest"),
        budget=SimpleNamespace(check=lambda **kwargs: None),
    )
    metrics = {
        "tokens": 2,
        "token_ids": [3, 4],
        "positions": [2, 3],
        "token_losses": [1.0, 2.0],
        "total_nll": 3.0,
        "nll": 1.5,
    }
    source = tmp_path / "source.json"
    atomic_json(
        source,
        {
            "input_digest": "digest",
            "intervention": Intervention(bits=None).payload(),
            "compute": "bf16_value_float32_cpu_fake_quant",
            "model_content_sha256": "model",
            "target_text": metrics,
            "row_sha256": "historical",
        },
    )
    history = {
        "reusable": {history_key("qwen25vl_3b", "s", rec["spec"]): {"path": str(source), "sha256": file_sha256(source)}},
        "legacy": {},
    }
    data = {"image_clusters": {"s": "cluster"}, "source_cohort": {"s": "new_screen"}}
    row = evaluate(engine, sample, "screen64", rec, audit, data, history)
    assert row["historical_import"]["verified"] and row["teacher_seconds"] == 0
    validate_token_metrics(row["target_text"])
    labels[0, 2] = 99
    # A changed processor digest invalidates the cached unit and the import.
    engine.inputs = lambda s: (None, {"input_ids": labels}, labels, [2, 3], "changed_digest")
    with pytest.raises(RuntimeError, match="intervention/input"):
        evaluate(engine, sample, "screen64", rec, audit, data, history)
