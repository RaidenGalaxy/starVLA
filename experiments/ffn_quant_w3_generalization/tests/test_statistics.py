from __future__ import annotations

import copy

import numpy as np
import pytest

from experiments.ffn_quant_w3_generalization.statistics import ClusterBootstrap, adjust_family, correlation


def sample(identifier, ds, cluster, tokens, loss):
    return {
        "id": identifier,
        "dataset": ds,
        "image_cluster": cluster,
        "input_digest": identifier,
        "model_content_sha256": "model",
        "target_text": {
            "tokens": tokens,
            "token_ids": list(range(tokens)),
            "positions": list(range(1, tokens + 1)),
            "total_nll": loss,
            "token_losses": [loss / tokens] * tokens,
            "nll": loss / tokens,
        },
    }


def test_unequal_cluster_sizes_stay_together_and_macro_differs():
    rows = [
        sample("a", "X", "shared", 1, 1),
        sample("b", "X", "shared", 2, 4),
        sample("c", "X", "single", 1, 3),
        sample("d", "Y", "other", 10, 40),
    ]
    bootstrap = ClusterBootstrap(rows, 1000)
    assert np.array_equal(bootstrap.weights[:, 0], bootstrap.weights[:, 1])
    assert len(bootstrap.clusters) == 3
    point, draws = bootstrap.summarize(rows)
    assert point["nll"] == pytest.approx(48 / 14)
    assert len(draws) == 1000
    macro, _ = ClusterBootstrap(rows, 1000, macro=True).summarize(rows)
    assert macro["nll"] == pytest.approx((8 / 4 + 40 / 10) / 2)


@pytest.mark.parametrize(
    "field,value", [("input_digest", "bad"), ("image_cluster", "bad"), ("model_content_sha256", "other")]
)
def test_pairing_rejects_changed_identities(field, value):
    rows = [sample("a", "X", "a", 1, 1), sample("b", "X", "b", 1, 2)]
    bootstrap = ClusterBootstrap(rows, 100)
    changed = copy.deepcopy(rows)
    changed[0][field] = value
    with pytest.raises(ValueError):
        bootstrap.summarize(changed)


def test_pairing_rejects_changed_target_tokens():
    rows = [sample("a", "X", "a", 1, 1)]
    bootstrap = ClusterBootstrap(rows, 100)
    changed = copy.deepcopy(rows)
    changed[0]["target_text"]["token_ids"] = [99]
    with pytest.raises(ValueError):
        bootstrap.summarize(changed)


def test_sign_flip_and_paired_difference_are_cluster_based():
    rows = [sample(str(i), "X", str(i // 2), 1, 1.0) for i in range(16)]
    changed = copy.deepcopy(rows)
    for row in changed:
        row["target_text"]["total_nll"] += 2
    bootstrap = ClusterBootstrap(rows, 10000)
    _, base_draw = bootstrap.summarize(rows)
    _, changed_draw = bootstrap.summarize(changed)
    test = bootstrap.contrast(changed, rows, changed_draw, base_draw)
    assert test["difference"] == 2
    assert test["ci95"] == [2.0, 2.0]
    assert test["image_clusters"] == 8
    assert 0.004 < test["p_two_sided"] < 0.02


def test_partial_holm_retains_registered_family_size():
    tests = {"a": {"p_two_sided": 0.001}}
    adjust_family(tests, ["a", "b", "c", "d"])
    assert tests["a"]["p_holm"] == 0.004
    assert tests["a"]["registered_family_size"] == 4


def test_spearman_ties_constant_and_paired_bootstrap():
    point = [1.0, 1.0, 2.0, 3.0]
    result, draws = correlation(point, np.tile(point, (100, 1)))
    assert result["rho"] == pytest.approx(0.9486832980505138)
    assert np.allclose(draws, result["rho"])
    result, draws = correlation([1.0, 1.0], np.ones((100, 2)))
    assert result["rho"] is None and result["ci95"] is None
    assert result["undefined_replicates"] == 100
