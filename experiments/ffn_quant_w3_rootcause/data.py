from __future__ import annotations

import base64
import csv
import io
import json
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

from experiments.ffn_quant_generalization.config import SOURCES
from experiments.ffn_quant_generalization.prepare import pixels
from experiments.ffn_quant_generalization.runtime import frozen_json
from experiments.infinitevl_quant.progress import file_sha256
from experiments.vlm_quant_benchmark.data import MultimodalSample, load_manifest, write_manifest
from experiments.vlm_quant_benchmark.dataset_protocol import canonical_answers

from .design import CONFIRMATION, DISCOVERY, DOC, GQA, PREVIOUS, ROOT, SEED, TEXT

GQA_PROMPT = "Answer the question using a single word or phrase."
SHORT_PROMPT = "Please try to answer the question with short words or phrases if possible."


def source_paths():
    from huggingface_hub.constants import HF_HUB_CACHE

    repo, revision = SOURCES["gqa"]
    gqa = Path(HF_HUB_CACHE) / ("datasets--" + repo.replace("/", "--")) / "snapshots" / revision
    paths = {
        "gqa_images": next(gqa.glob("testdev_balanced_images/*.parquet")),
        "gqa_questions": next(gqa.glob("testdev_balanced_instructions/*.parquet")),
        DOC: ROOT / f"data/vlm_quant_benchmark/LMUData/{DOC}.tsv",
        TEXT: ROOT / f"data/vlm_quant_benchmark/LMUData/{TEXT}.tsv",
    }
    return paths


def prior_manifests():
    outputs = ROOT / "outputs"
    return sorted(
        {
            PREVIOUS / "prepare/screen64.jsonl",
            PREVIOUS / "prepare/confirm320.jsonl",
            *(outputs / "ffn_quant_generalization_v1/prepare").glob("*.jsonl"),
            *(outputs / "ffn_quant_causal_v3/audit/manifests").glob("*.jsonl"),
            ROOT / "data/vlm_quant_benchmark/multimodal_calibration/multimodal_calibration_4x32.jsonl",
            ROOT / "data/vlm_quant_benchmark/top4_protocol_v3/vlm_screen_4x64.jsonl",
        }
    )


def historical_identities(manifests):
    images, ids = set(), set()
    seen_paths = set()
    for manifest in manifests:
        for sample in load_manifest(manifest):
            ids.add(sample.id)
            for path in sample.images:
                resolved = path.resolve()
                if resolved not in seen_paths:
                    images.add(pixel_digest(resolved))
                    seen_paths.add(resolved)
    return images, ids


def gqa_candidates(paths):
    images = {}
    for batch in pq.ParquetFile(paths["gqa_images"]).iter_batches(batch_size=16):
        images.update((str(row["id"]), row["image"]) for row in batch.to_pylist())
    entries = pq.read_table(paths["gqa_questions"]).to_pylist()
    random.Random(SEED).shuffle(entries)
    for row in entries:
        key = str(row["imageId"])
        if key not in images or not row["isBalanced"] or not row["answer"]:
            continue
        types = row["types"] or {}
        yield (
            str(row["id"]),
            row["question"],
            [str(row["answer"])],
            key,
            images[key],
            {
                "image_id": key,
                "structural": types.get("structural"),
                "semantic": types.get("semantic"),
                "detailed": types.get("detailed"),
                "program_steps": len(row["semantic"] or []),
            },
        )


def tsv_candidates(path):
    csv.field_size_limit(sys.maxsize)
    # Shuffle row offsets rather than retaining the base64 column for the entire split.
    with path.open("rb") as stream:
        header = next(csv.reader([stream.readline().decode()], delimiter="\t"))
        index_position = header.index("index")
        if index_position not in (0, len(header) - 1):
            raise ValueError(f"unexpected index column in {path}")
        offsets = {}
        offset = stream.tell()
        while line := stream.readline():
            index = line.split(b"\t", 1)[0] if index_position == 0 else line.rsplit(b"\t", 1)[-1]
            index = index.decode().strip().strip('"')
            offsets[index] = offset
            offset = stream.tell()

        def entry(offset):
            stream.seek(offset)
            values = next(csv.reader([stream.readline().decode()], delimiter="\t"))
            if len(values) != len(header):
                raise ValueError(f"unexpected TSV record at {path}:{offset}")
            return dict(zip(header, values, strict=True))

        order = list(offsets)
        random.Random(SEED).shuffle(order)
        for index in order:
            row = entry(offsets[index])
            if not row["answer"] or not row["image"]:
                continue
            image, image_id = row["image"], index
            if len(image) <= 64:
                image_id = image.strip()
                image = entry(offsets[image_id])["image"]
                if len(image) <= 64:
                    raise ValueError(f"invalid TSV image reference {image_id} in {path}")
            yield (
                row["index"],
                row["question"],
                canonical_answers(row["answer"]),
                image_id,
                image,
                {"question_types": row.get("question_types"), "document_id": row.get("docId")},
            )


def pixel_digest(path):
    with Image.open(path) as image:
        return pixels(image)[1]


def candidate_image(blob):
    if isinstance(blob, str):
        with Image.open(io.BytesIO(base64.b64decode(blob, validate=True))) as image:
            return pixels(image)
    return pixels(blob)


def prepare(config):
    root = config.output_dir / "prepare"
    metadata_path = root / "metadata.json"
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text())
        for name, digest in (*metadata["manifests"].items(), *metadata["sources"].items()):
            if file_sha256(Path(name)) != digest:
                raise RuntimeError(f"frozen dataset input changed: {name}")
        splits = {split: load_manifest(root / f"{split}.jsonl") for split in ("discovery", "confirmation")}
        for split, samples in splits.items():
            for sample in samples:
                row = metadata["samples"][sample.id]
                if pixel_digest(sample.image) != row["pixel_sha256"] or row["split"] != split:
                    raise RuntimeError("frozen image/metadata mismatch")
        return splits, metadata

    paths = source_paths()
    old = prior_manifests()
    blocked_images, blocked_ids = historical_identities(old)
    historical_count = len(blocked_images)
    splits = {"discovery": [], "confirmation": []}
    entries, counts = {}, {}
    image_root = root / "images"
    image_root.mkdir(parents=True, exist_ok=True)
    for dataset in CONFIRMATION:
        n_discovery, n_confirm = DISCOVERY.get(dataset, 0), CONFIRMATION[dataset]
        candidates = gqa_candidates(paths) if dataset == GQA else tsv_candidates(paths[dataset])
        selected = 0
        keyed = set()
        for index, question, answers, key, blob, fields in candidates:
            identifier = f"{dataset}:{index}"
            if identifier in blocked_ids or key in keyed or not question.strip():
                continue
            rgb, digest = candidate_image(blob)
            if key is not None:
                keyed.add(key)
            if digest in blocked_images:
                continue
            blocked_ids.add(identifier)
            blocked_images.add(digest)
            local_image = image_root / f"{digest}.png"
            if not local_image.is_file():
                temporary = local_image.with_suffix(".tmp")
                rgb.save(temporary, format="PNG")
                temporary.replace(local_image)
            split = "discovery" if selected < n_discovery else "confirmation"
            instruction = GQA_PROMPT if dataset == GQA else SHORT_PROMPT
            sample = MultimodalSample(
                id=identifier,
                dataset=dataset,
                split=split,
                image=local_image,
                prompt=f"{question.strip()}\n{instruction}",
                target=answers[0],
                official_index=index,
                upstream_revision=SOURCES["gqa"][1] if dataset == GQA else "local_validation_tsv",
            )
            splits[split].append(sample)
            entries[identifier] = {
                **fields,
                "pixel_sha256": digest,
                "split": split,
                "references": answers,
                "binary": answers[0].strip().lower() in {"yes", "no"},
            }
            selected += 1
            if selected == n_discovery + n_confirm:
                break
        counts[dataset] = selected
        if counts[dataset] != n_discovery + n_confirm:
            raise RuntimeError(f"insufficient fresh RGB images for {dataset}: {counts[dataset]}")

    manifests = {}
    for split, samples in splits.items():
        manifest = root / f"{split}.jsonl"
        write_manifest(manifest, samples)
        manifests[str(manifest)] = file_sha256(manifest)
    metadata = frozen_json(
        metadata_path,
        {
            "counts": counts,
            "historical_rgb_images_excluded": historical_count,
            "manifests": manifests,
            "sources": {str(p): file_sha256(p) for p in (*paths.values(), *old)},
            "samples": entries,
        },
    )
    return splits, metadata
