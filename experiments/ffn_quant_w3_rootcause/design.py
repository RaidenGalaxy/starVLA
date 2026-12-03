from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np

from experiments.ffn_quant_rootcause.interventions import Intervention
from experiments.ffn_quant_w3_generalization.design import condition
from experiments.infinitevl_quant.progress import json_digest

ROOT = Path(__file__).resolve().parents[2]
PREVIOUS = ROOT / "outputs/ffn_quant_w3_generalization_v1"
GQA = "GQA_TESTDEV_BALANCED"
DOC = "DocVQA_VAL"
TEXT = "TextVQA_VAL"
DISCOVERY = {GQA: 24, DOC: 24}
CONFIRMATION = {GQA: 192, DOC: 128, TEXT: 96}
PRIMARY = (GQA, DOC)
SMALL = "qwen25vl_3b"
LARGE = "qwen25vl_7b"
EXTERNAL = "qwen2vl_7b"
SIZES = {SMALL: 36, LARGE: 28, EXTERNAL: 28}
SEED = 20261119
DRAWS = 10_000
NLL_THRESHOLD = 0.05
QA_EQUIVALENCE_POINTS = 5
GENERATION_TOKENS = 32


@dataclasses.dataclass(frozen=True)
class Config:
    output_dir: Path = ROOT / "outputs/ffn_quant_w3_rootcause_v1"
    threads: int = 16
    total_hours: float = 260
    comparison_model: Path | None = None
    min_pixels: int = 256 * 28 * 28
    max_pixels: int = 1280 * 28 * 28

    def __post_init__(self):
        if self.threads < 1 or not math.isfinite(self.total_hours) or self.total_hours <= 0:
            raise ValueError("invalid CPU thread count or wall-clock budget")
        out = self.output_dir.resolve()
        if out in ROOT.parents or out == ROOT:
            raise ValueError("choose a dedicated experiment output directory")
        protected = [p for p in (ROOT / "outputs").glob("*") if p.resolve() != out]
        protected.extend([PREVIOUS, ROOT / "data", ROOT / "playground", ROOT / "experiments"])
        if self.comparison_model:
            protected.append(self.comparison_model)
        for path in protected:
            path = path.resolve()
            if path == out or path in out.parents or out in path.parents:
                raise ValueError(f"output overlaps protected experiment data: {path}")

    def payload(self):
        return {
            **dataclasses.asdict(self),
            "output_dir": str(self.output_dir.resolve()),
            "comparison_model": str(self.comparison_model.resolve()) if self.comparison_model else None,
            "discovery": DISCOVERY,
            "confirmation": CONFIRMATION,
            "seed": SEED,
            "draws": DRAWS,
            "nll_threshold": NLL_THRESHOLD,
            "qa_equivalence_points": QA_EQUIVALENCE_POINTS,
            "generation_tokens": GENERATION_TOKENS,
            "bits": [3, 4],
            "group_size": 128,
            "compute": "bf16_value_float32_cpu_fake_quant",
        }

    def digest(self):
        return json_digest(self.payload())


def allocation(kind, chosen, bits):
    layers = sorted(chosen)
    if kind != EXTERNAL:
        return condition(kind, layers, bits)
    q = len(layers)
    if len(set(layers)) != q or any(i not in range(SIZES[kind]) for i in layers) or bits not in (3, 4):
        raise ValueError("invalid comparison-model allocation")
    return {
        "id": "B" if not q else f"w{bits}__m{sum(1 << i for i in layers):07x}",
        "spec": Intervention(bits=None, layer_bits=dict.fromkeys(layers, bits)).payload(),
        "weight_bits": bits if q else 16,
        "quantized_layers": layers,
        "q": q,
        "bf16_saving_percent": 100 * (16 - bits) * q / (16 * SIZES[kind]),
    }


def masks(kind, order, q=None):
    if sorted(order) != list(range(SIZES[kind])):
        raise ValueError("sensitivity order must list every decoder layer once")
    q = len(order) // 2 if q is None else q
    if not 0 < q < len(order):
        raise ValueError("expected an internal allocation")
    return {
        "reference": allocation(kind, [], 3),
        **{
            f"w{bits}_{name}": allocation(kind, layers, bits)
            for bits in (3, 4)
            for name, layers in (("full", order), ("protect", order[-q:]), ("first", order[:q]))
        },
    }


def layer_scan(kind, bits, mode):
    all_layers = set(range(SIZES[kind]))
    if mode == "isolated":
        return allocation(kind, [], bits), [allocation(kind, [i], bits) for i in sorted(all_layers)]
    if mode == "restore":
        return allocation(kind, all_layers, bits), [allocation(kind, all_layers - {i}, bits) for i in sorted(all_layers)]
    raise ValueError(f"unsupported scan mode: {mode}")


def strongest_swap(order4, order3, historical_protect):
    ranks4 = {layer: k for k, layer in enumerate(order4)}
    ranks3 = {layer: k for k, layer in enumerate(order3)}
    if set(ranks3) != set(ranks4) or not historical_protect < set(ranks3):
        raise ValueError("incompatible swap rankings")
    i = max(historical_protect, key=lambda layer: (ranks4[layer] - ranks3[layer], -layer))
    j = max(ranks3.keys() - historical_protect, key=lambda layer: (ranks3[layer] - ranks4[layer], -layer))
    return i, j


def factorial(kind, historical_protect, i, j):
    protect = set(historical_protect)
    first = set(range(SIZES[kind])) - protect
    if i not in protect or j not in first or len(protect) != len(first):
        raise ValueError("swap pair must straddle equal-size 50% masks")
    return {
        name: {
            cell: allocation(kind, base | extra, 3)
            for cell, extra in (("neither", set()), ("i", {i}), ("j", {j}), ("both", {i, j}))
        }
        for name, base in (("protect", protect - {i}), ("first", first - {j}))
    }


def random_masks(kind, q):
    return {
        str(seed): allocation(kind, np.random.default_rng(seed).permutation(SIZES[kind])[:q].tolist(), 3)
        for seed in (42, 43, 44)
    }
