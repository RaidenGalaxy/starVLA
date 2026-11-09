from __future__ import annotations

from types import SimpleNamespace

import pytest

from experiments.ffn_quant_rootcause.evidence import EvidenceProgress
from experiments.ffn_quant_rootcause.interventions import Intervention
from experiments.ffn_quant_w3_generalization.history import catalog, history_key
from experiments.infinitevl_quant.progress import atomic_json, json_digest


def test_catalog_accepts_scalar_only_legacy_w3_and_missing_target(tmp_path):
    config = SimpleNamespace(
        history_dir=tmp_path / "history", compression_dir=tmp_path / "compression", causal_dir=tmp_path / "causal"
    )
    audit, design = {}, {}
    atomic_json(config.history_dir / "audit/audit.json", audit)
    atomic_json(config.history_dir / "audit/locked_design.json", design)
    for stage in ("sweep", "confirm", "bridge", "old_supplement"):
        evidence = EvidenceProgress(
            config.history_dir,
            stage,
            config_digest="test",
            inputs={"audit": json_digest(audit), "design": json_digest(design)},
        )
        evidence.finish({})
    for path in (
        config.compression_dir / "audit/audit.json",
        config.causal_dir / "audit/models.json",
        config.causal_dir / "rtn/identity.json",
        config.causal_dir / "rtn/.complete",
        config.causal_dir / "rtn/summary.json",
    ):
        atomic_json(path, {})
    sample = SimpleNamespace(id="sample", dataset="DocVQA_VAL", target="answer")
    metrics = {"tokens": 2, "total_nll": 20.0, "nll": 10.0}
    atomic_json(
        config.causal_dir / "rtn/qwen__screen32__rtn_w3a16_ffn/samples/sample.json",
        {"id": sample.id, "dataset": sample.dataset, "target": sample.target, "target_text": metrics},
    )
    atomic_json(
        config.compression_dir / "sweep/qwen__screen32__W/samples/sample.json",
        {
            "id": sample.id,
            "dataset": sample.dataset,
            "input_digest": "input",
            "intervention": Intervention(bits=4).payload(),
            "target_text": metrics,
        },
    )
    result = catalog(config, [sample])
    assert result["reusable"] == {}
    assert len(result["legacy"]) == 2
    old_w3 = result["legacy"][history_key("qwen25vl_3b", sample.id, Intervention(bits=3).payload())]
    assert old_w3["input_digest"] is None and old_w3["nll"] == 10
    sample.target = "different"
    with pytest.raises(RuntimeError, match="target/sample"):
        catalog(config, [sample])
