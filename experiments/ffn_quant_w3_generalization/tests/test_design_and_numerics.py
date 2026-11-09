from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from experiments.ffn_quant_rootcause.interventions import Intervention, QuantBank
from experiments.ffn_quant_rootcause.numerics import scalar_quantize
from experiments.ffn_quant_w3_generalization.config import BITS, MODELS, POLICIES
from experiments.ffn_quant_w3_generalization.design import build_design, condition, labels_for
from experiments.ffn_quant_w3_generalization.history import validate_token_metrics
from experiments.ffn_quant_w3_generalization.prepare import image_clusters
from experiments.ffn_quant_w3_generalization.protocol import direct_weights
from experiments.infinitevl_quant.quantization import quantize_weight


def test_frozen_matrix_counts_masks_and_compression():
    design = build_design({k: list(reversed(range(v[0]))) for k, v in MODELS.items()})
    main = random = confirm = shared = 0
    for kind, (size, _, _) in MODELS.items():
        model = design["models"][kind]
        assert len(labels_for(model, "screen64")) == 4 * size - 1
        assert len(labels_for(model, "confirm320")) == 19
        for bits in BITS:
            assert len(model["main"][str(bits)]) == 2 * size
            assert len(model["confirm"][str(bits)]) == 10
            for policy in POLICIES:
                prev = set()
                for q in range(size + 1):
                    rec = model["conditions"][model["aliases"][str(bits)][policy][str(q)]]
                    assert set(rec["quantized_layers"]) >= prev
                    assert len(rec["quantized_layers"]) == q
                    assert rec["coverage_percent"] == pytest.approx(100 * q / size)
                    assert rec["bf16_saving_percent"] == pytest.approx(100 * (16 - bits) / 16 * q / size)
                    parsed = Intervention.from_payload(json.loads(json.dumps(rec["spec"])))
                    assert parsed.bits == bits if q == size else parsed.bits is None
                    prev = set(rec["quantized_layers"])
        assert model["aliases"]["3"][POLICIES[0]]["0"] == model["aliases"]["4"][POLICIES[1]]["0"] == "B"
        assert condition(kind, range(size), 3)["compression_factor"] == pytest.approx(16 / 3)
        main += len(model["main"]["3"]) * 64
        random += len(model["random"]["3"]) * 64
        confirm += len(model["confirm"]["3"]) * 320
        shared += 64 + 320
    assert (main, random, confirm, shared) == (8192, 1152, 6400, 768)


@pytest.mark.parametrize("chosen,bits", [([-1], 3), ([36], 4), ([1, 1], 3), ([0], 2)])
def test_invalid_masks(chosen, bits):
    with pytest.raises(ValueError):
        condition("qwen25vl_3b", chosen, bits)


@pytest.mark.parametrize("bits", [3, 4])
def test_scalar_quantizer_tail_constant_and_signed_groups(bits):
    torch.manual_seed(42)
    weight = torch.randn(4, 259)
    weight[0, :128] = 0.37
    weight[1, 256:] = torch.tensor([1.0, 2.0, 3.0])
    weight[2, 256:] = torch.tensor([-3.0, -2.0, -1.0])
    expected, _ = scalar_quantize(weight, bits=bits, group_size=128)
    actual = quantize_weight(weight, bits=bits, group_size=128, zero_point=True).dequantized
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-7)


def test_direct_weight_restoration_after_exception():
    layers = [
        SimpleNamespace(mlp=SimpleNamespace(**{f"{p}_proj": torch.nn.Linear(8, 8) for p in ("gate", "up", "down")}))
        for _ in range(3)
    ]
    bank = QuantBank(layers, 128)
    engine = SimpleNamespace(layers=layers, bank=bank)
    original = {
        (i, p): getattr(layer.mlp, f"{p}_proj").weight.detach().clone()
        for i, layer in enumerate(layers)
        for p in ("gate", "up", "down")
    }
    with pytest.raises(RuntimeError, match="injected"):
        with direct_weights(engine, [0, 2], 3):
            assert not torch.equal(layers[0].mlp.gate_proj.weight, original[0, "gate"])
            assert torch.equal(layers[1].mlp.gate_proj.weight, original[1, "gate"])
            raise RuntimeError("injected")
    for (i, p), weight in original.items():
        assert torch.equal(getattr(layers[i].mlp, f"{p}_proj").weight, weight)


def test_image_cluster_transitivity_and_dataset_strata():
    samples = [SimpleNamespace(id=k, dataset="A" if k != "d" else "B") for k in "abcd"]
    clusters = image_clusters(samples, {"a": ["x"], "b": ["x", "y"], "c": ["y"], "d": ["x"]})
    assert clusters["a"] == clusters["b"] == clusters["c"]
    assert clusters["a"] != clusters["d"]


@pytest.mark.parametrize("field,value", [("token_ids", [1]), ("positions", [0, 2]), ("total_nll", 100.0), ("nll", 2.0)])
def test_token_evidence_rejects_corruption(field, value):
    metrics = {
        "tokens": 2,
        "token_ids": [1, 2],
        "positions": [2, 3],
        "token_losses": [0.5, 1.5],
        "total_nll": 2.0,
        "nll": 1.0,
    }
    metrics[field] = value
    with pytest.raises(ValueError):
        validate_token_metrics(metrics)
