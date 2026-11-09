from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata

from experiments.ffn_quant_compression.statistics import adjust_holm, interval, spearman_curves


class ClusterBootstrap:
    """Paired, dataset-stratified bootstrap/sign flips of image components."""

    def __init__(self, baseline, count=10_000, *, macro=False):
        self.baseline = {r["id"]: r for r in baseline}
        self.ids = sorted(self.baseline)
        if not self.ids or len(self.ids) != len(baseline):
            raise ValueError("empty or duplicate baseline sample")
        self.count, self.macro = count, macro
        self.groups = defaultdict(list)
        cluster_rows = defaultdict(list)
        for index, identifier in enumerate(self.ids):
            row = self.baseline[identifier]
            self.groups[row["dataset"]].append(index)
            cluster_rows[(row["dataset"], row["image_cluster"])].append(index)
        self.clusters = sorted(cluster_rows)
        self.members = [cluster_rows[k] for k in self.clusters]
        self.cluster_index = np.empty(len(self.ids), dtype=int)
        membership = np.zeros((len(self.clusters), len(self.ids)), dtype=float)
        for k, rows in enumerate(self.members):
            self.cluster_index[rows] = k
            membership[k, rows] = 1
        rng = np.random.Generator(np.random.PCG64(42))
        self.cluster_draw = np.concatenate(
            [
                rng.choice(
                    [i for i, key in enumerate(self.clusters) if key[0] == ds],
                    size=(count, sum(key[0] == ds for key in self.clusters)),
                    replace=True,
                )
                for ds in self.groups
            ],
            axis=1,
        )
        self.cluster_weights = np.stack([np.bincount(row, minlength=len(self.clusters)) for row in self.cluster_draw])
        self.weights = self.cluster_weights @ membership
        self.signs = np.random.Generator(np.random.PCG64(42)).choice((-1, 1), size=(count, len(self.clusters)))
        self.tokens = np.array([self.baseline[i]["target_text"]["tokens"] for i in self.ids], dtype=float)
        if not np.isfinite(self.tokens).all() or (self.tokens <= 0).any():
            raise ValueError("invalid baseline token counts")

    def arrays(self, rows):
        mapping = {r["id"]: r for r in rows}
        if len(mapping) != len(rows) or set(mapping) != set(self.ids):
            raise ValueError("paired sample sets differ")
        for identifier in self.ids:
            a, b = mapping[identifier], self.baseline[identifier]
            if any(a[k] != b[k] for k in ("dataset", "image_cluster", "input_digest", "model_content_sha256")):
                raise ValueError("paired input/model/image identity differs")
            if any(a["target_text"][k] != b["target_text"][k] for k in ("tokens", "token_ids", "positions")):
                raise ValueError("paired target-token identities differ")
        loss = np.array([mapping[i]["target_text"]["total_nll"] for i in self.ids], dtype=float)
        if not np.isfinite(loss).all():
            raise ValueError("nonfinite target loss")
        return loss

    def summarize(self, rows):
        loss = self.arrays(rows)
        if self.macro:
            point = float(np.mean([math.fsum(loss[g]) / math.fsum(self.tokens[g]) for g in self.groups.values()]))
            draws = np.mean(
                [(self.weights[:, g] @ loss[g]) / (self.weights[:, g] @ self.tokens[g]) for g in self.groups.values()],
                axis=0,
            )
            oracle_parts = []
            for ds in self.groups:
                keys = [k for k, cluster in enumerate(self.clusters) if cluster[0] == ds]
                selected = self.cluster_draw[:, np.isin(self.cluster_draw[0], keys)]
                # Every draw keeps dataset blocks in the same column positions.
                cluster_loss = np.array([math.fsum(loss[g]) for g in self.members])
                cluster_tokens = np.array([math.fsum(self.tokens[g]) for g in self.members])
                oracle_parts.append(cluster_loss[selected].sum(axis=1) / cluster_tokens[selected].sum(axis=1))
            if not np.allclose(draws, np.mean(oracle_parts, axis=0), atol=1e-12, rtol=1e-13):
                raise ArithmeticError("independent task-macro bootstrap distribution mismatch")
        else:
            point = math.fsum(loss) / math.fsum(self.tokens)
            draws = (self.weights @ loss) / (self.weights @ self.tokens)
            # Independent oracle aggregates clusters, then indexes the actual resampled clusters.
            cluster_loss = np.array([math.fsum(loss[g]) for g in self.members])
            cluster_tokens = np.array([math.fsum(self.tokens[g]) for g in self.members])
            oracle = cluster_loss[self.cluster_draw].sum(axis=1) / cluster_tokens[self.cluster_draw].sum(axis=1)
            if not np.allclose(draws, oracle, atol=1e-12, rtol=1e-13):
                raise ArithmeticError("independent cluster-bootstrap distribution mismatch")
        return {
            "samples": len(rows),
            "image_clusters": len(self.clusters),
            "target_tokens": int(self.tokens.sum()),
            "total_nll": math.fsum(loss),
            "nll": point,
            "nll_ci95": interval(draws),
            "aggregation": "task_equal_weight" if self.macro else "token_weighted",
        }, draws

    def contrast(self, left, right, left_draw, right_draw):
        if self.macro:
            raise ValueError("confirmatory sign flips are registered per dataset")
        difference = self.arrays(left) - self.arrays(right)
        contributions = np.array([math.fsum(difference[g]) for g in self.members]) / self.tokens.sum()
        observed = math.fsum(contributions)
        randomized = self.signs @ contributions
        tolerance = 1e-12 * max(1, abs(observed))
        p = float((1 + (np.abs(randomized) >= abs(observed) - tolerance).sum()) / (self.count + 1))
        oracle = np.einsum("ij,j->i", self.signs, contributions, optimize=False)
        oracle_p = (1 + (np.abs(oracle) >= abs(observed) - tolerance).sum()) / (self.count + 1)
        if p != oracle_p:
            raise ArithmeticError("independent cluster sign-flip mismatch")
        return {
            "difference": observed,
            "ci95": interval(left_draw - right_draw),
            "p_two_sided": p,
            "p_holm": None,
            "randomizations": self.count,
            "image_clusters": len(self.clusters),
            "test": "paired_image_cluster_two_sided_sign_flip",
        }


def correlation(point_values, bootstrap_values):
    point = float(spearman_curves(point_values)[0])
    draws = spearman_curves(bootstrap_values)
    # Independent rank implementation verifies the entire paired bootstrap distribution.
    ranks = rankdata(np.round(bootstrap_values, 12), axis=1)
    ranks -= ranks.mean(axis=1, keepdims=True)
    x = np.arange(len(point_values), dtype=float) - (len(point_values) - 1) / 2
    denominator = np.sqrt((ranks * ranks).sum(axis=1) * (x * x).sum())
    oracle = np.divide(ranks @ x, denominator, out=np.full(len(ranks), np.nan), where=denominator != 0)
    if not np.allclose(draws, oracle, atol=1e-12, rtol=0, equal_nan=True):
        raise ArithmeticError("independent Spearman bootstrap mismatch")
    point_ranks = rankdata(np.round(point_values, 12))
    expected = np.corrcoef(np.arange(len(point_values)), point_ranks)[0, 1] if np.ptp(point_ranks) else math.nan
    if not (math.isnan(point) and math.isnan(expected)) and abs(point - expected) > 1e-12:
        raise ArithmeticError("independent Spearman point mismatch")
    return {
        "rho": point if math.isfinite(point) else None,
        "ci95": interval(draws),
        "undefined_replicates": int((~np.isfinite(draws)).sum()),
    }, draws


def adjust_family(tests, expected_keys):
    """Missing tests retain their preregistered multiplicity in partial reports."""
    if set(tests) - set(expected_keys):
        raise ValueError("unregistered comparison in Holm family")
    adjusted = adjust_holm({k: tests[k]["p_two_sided"] if k in tests else 1.0 for k in expected_keys})
    for key, result in tests.items():
        result["p_holm"] = adjusted[key]
        result["registered_family_size"] = len(expected_keys)
