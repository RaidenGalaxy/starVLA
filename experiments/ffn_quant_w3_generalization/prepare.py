from __future__ import annotations

import collections
import hashlib
import json

from PIL import Image

from experiments.ffn_quant_generalization.runtime import frozen_json
from experiments.infinitevl_quant.progress import file_sha256
from experiments.vlm_quant_benchmark.data import load_manifest, sample_manifest_digest, write_manifest

from .config import DATASETS, QUOTAS
from .design import build_design


def image_clusters(samples, image_keys):
    """Connected components: questions sharing ANY decoded image stay together."""
    parent = {s.id: s.id for s in samples}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    owners = {}
    for sample in sorted(samples, key=lambda s: s.id):
        for key in image_keys[sample.id]:
            scoped = (sample.dataset, key)
            if scoped in owners:
                a, b = find(sample.id), find(owners[scoped])
                parent[max(a, b)] = min(a, b)
            owners[scoped] = sample.id
    return {s.id: find(s.id) for s in samples}


def prepare(config):
    new = config.history_dir / "prepare"
    old = config.causal_dir / "audit/manifests"
    sources = {
        "new_screen": new / "screen32.jsonl",
        "new_confirm": new / "confirm128.jsonl",
        "old_screen": old / "screen.jsonl",
        "old_confirm": old / "confirm.jsonl",
    }
    original = {k: load_manifest(p) for k, p in sources.items()}
    splits = {
        "screen64": original["new_screen"] + original["old_screen"],
        "confirm320": original["new_confirm"] + original["old_confirm"],
    }
    all_samples = splits["screen64"] + splits["confirm320"]
    if len({s.id for s in all_samples}) != len(all_samples):
        raise ValueError("historical screen/confirmation sample IDs overlap")
    for name, samples in splits.items():
        if collections.Counter(s.dataset for s in samples) != QUOTAS[name]:
            raise ValueError(f"incorrect frozen {name} dataset quotas")
    files, decoded, sample_images = {}, {}, {}
    for s in all_samples:
        sample_images[s.id] = []
        for path in s.images:
            key = str(path.resolve())
            if key not in decoded:
                files[key] = file_sha256(path)
                with Image.open(path) as im:
                    rgb = im.convert("RGB")
                    decoded[key] = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
            sample_images[s.id].append(decoded[key])
    clusters = image_clusters(all_samples, sample_images)
    screen_images = {k for s in splits["screen64"] for k in sample_images[s.id]}
    confirm_images = {k for s in splits["confirm320"] for k in sample_images[s.id]}
    origin = {s.id: name for name, samples in original.items() for s in samples}
    splits["pilot12"] = [
        s for ds in DATASETS for s in sorted((v for v in splits["screen64"] if v.dataset == ds), key=lambda v: v.id)[:2]
    ]
    for name, samples in splits.items():
        path = config.output_dir / "prepare" / f"{name}.jsonl"
        if path.exists():
            if sample_manifest_digest(load_manifest(path)) != sample_manifest_digest(samples):
                raise RuntimeError("frozen output manifest changed")
        else:
            write_manifest(path, samples)
        files[str(path.resolve())] = file_sha256(path)
    source_design = config.history_dir / "audit/locked_design.json"
    previous = json.loads(source_design.read_text())
    design = frozen_json(
        config.output_dir / "audit/locked_design.json",
        build_design({kind: previous["models"][kind]["sensitivity_order"] for kind in ("qwen25vl_3b", "qwen25vl_7b")}),
    )
    source_files = {str(p.resolve()): file_sha256(p) for p in (*sources.values(), source_design)}
    info = frozen_json(
        config.output_dir / "prepare/data.json",
        {
            "files": files,
            "source_files": source_files,
            "source_cohort": origin,
            "image_clusters": clusters,
            "pixel_identities": sample_images,
            "screen_confirm_shared_images": sorted(screen_images & confirm_images),
            "counts": {k: dict(collections.Counter(s.dataset for s in v)) for k, v in splits.items()},
            "cluster_counts": {
                name: {ds: len({clusters[s.id] for s in samples if s.dataset == ds}) for ds in DATASETS}
                for name, samples in splits.items()
            },
            "confirmation": "historically_reused_paired_confirmation",
            "chartqa_train_previously_used_for_calibration": True,
            "ranking_uses_old_screen_subset": True,
        },
    )
    return splits, design, info
