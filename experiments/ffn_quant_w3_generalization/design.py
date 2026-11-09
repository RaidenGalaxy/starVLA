from __future__ import annotations

import numpy as np

from experiments.ffn_quant_rootcause.interventions import Intervention
from experiments.infinitevl_quant.progress import json_digest

from .config import BITS, MODELS, POLICIES, SEEDS


def counts(size):
    return [0, size // 4, size // 2, 3 * size // 4, size - 1, size]


def condition(kind, chosen, bits):
    size, hidden, intermediate = MODELS[kind]
    chosen = tuple(sorted(chosen))
    if bits not in BITS or len(set(chosen)) != len(chosen) or any(i < 0 or i >= size for i in chosen):
        raise ValueError("invalid precision or layer mask")
    q = len(chosen)
    mask = sum(1 << i for i in chosen)
    mask_id = "B" if not q else "W" if q == size else f"m{mask:0{(size + 3) // 4}x}"
    identifier = "B" if not q else f"w{bits}__{mask_id}"
    spec = Intervention(bits=bits) if q == size else Intervention(bits=None, layer_bits={i: bits for i in chosen})
    n_layer = 3 * hidden * intermediate
    total, low = size * n_layer, q * n_layer
    mixed = 16 * (total - low) + bits * low
    return {
        "id": identifier,
        "mask_id": mask_id,
        "model": kind,
        "weight_bits": bits if q else 16,
        "q": q,
        "layers": size,
        "quantized_layers": list(chosen),
        "mask_bits": "".join("1" if i in chosen else "0" for i in range(size)),
        "ffn_parameters": total,
        "quantized_parameters": low,
        "mixed_weight_bits": mixed,
        "coverage_percent": 100 * low / total,
        "bf16_saving_percent": 100 * (1 - mixed / (16 * total)),
        "compression_factor": 16 * total / mixed,
        "metadata_bytes_included": False,
        "native_lowbit_memory_claim": False,
        "spec": spec.payload(),
    }


def build_design(orders):
    design = {
        "format_version": 1,
        "ranking": "frozen_historical_W4",
        "models": {},
        "primary_family_size": 24,
        "allocation_family_size": 48,
        "evaluation_used_for_design": False,
    }
    for kind, (size, _, _) in MODELS.items():
        order = orders[kind]
        if sorted(order) != list(range(size)):
            raise ValueError("ranking is not a full layer permutation")
        model = {
            "sensitivity_order": order,
            "ranking_sha256": json_digest(order),
            "conditions": {},
            "aliases": {},
            "main": {},
            "confirm": {},
            "random": {},
            "random_orders": {},
            "confirm_q": counts(size),
        }
        for bits in BITS:
            aliases = model["aliases"][str(bits)] = {}

            def add(policy, q, chosen, *, kind=kind, bits=bits, model=model, aliases=aliases):
                rec = condition(kind, chosen, bits)
                old = model["conditions"].setdefault(rec["id"], rec)
                if old != rec:
                    raise RuntimeError("condition identity collision")
                aliases.setdefault(policy, {})[str(q)] = rec["id"]
                return rec["id"]

            for q in range(size + 1):
                add(POLICIES[0], q, order[:q])
                add(POLICIES[1], q, order[size - q :])
            for seed in SEEDS:
                permutation = np.random.Generator(np.random.PCG64(seed)).permutation(size).tolist()
                model["random_orders"][str(seed)] = permutation
                for q in counts(size)[1:4]:
                    add(f"random_{seed}", q, permutation[:q])
            model["main"][str(bits)] = list(
                dict.fromkeys(["B", f"w{bits}__W", *[aliases[p][str(q)] for p in POLICIES for q in range(size + 1)]])
            )
            model["confirm"][str(bits)] = list(
                dict.fromkeys(["B", f"w{bits}__W", *[aliases[p][str(q)] for q in counts(size)[1:-1] for p in POLICIES]])
            )
            model["random"][str(bits)] = list(
                dict.fromkeys(aliases[f"random_{s}"][str(q)] for s in SEEDS for q in counts(size)[1:4])
            )
            if (len(model["main"][str(bits)]), len(model["confirm"][str(bits)])) != (2 * size, 10):
                raise RuntimeError("matrix size differs from frozen design")
        design["models"][kind] = model
    return design


def labels_for(model, split, *, random=False):
    key = "random" if random else "confirm" if split == "confirm320" else "main"
    return list(dict.fromkeys(label for bits in BITS for label in model[key][str(bits)]))
