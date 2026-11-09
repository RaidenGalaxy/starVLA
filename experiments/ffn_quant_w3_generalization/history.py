from __future__ import annotations

import json
from pathlib import Path

from experiments.ffn_quant_rootcause.interventions import Intervention
from experiments.infinitevl_quant.progress import file_sha256, json_digest

from .config import MODELS


def spec_digest(payload):
    return json_digest(Intervention.from_payload(payload).payload())


def validate_token_metrics(metrics):
    import math

    n = metrics["tokens"]
    if not isinstance(n, int) or n <= 0:
        raise ValueError("invalid target-token count")
    if any(len(metrics.get(k, ())) != n for k in ("token_losses", "token_ids", "positions")):
        raise ValueError("missing or misaligned per-token evidence")
    if not all(math.isfinite(v) and v >= 0 for v in metrics["token_losses"]):
        raise ValueError("invalid target-token loss")
    if any(not isinstance(v, int) or v < 0 for v in metrics["token_ids"]):
        raise ValueError("invalid target token ID")
    pos = metrics["positions"]
    if pos != sorted(set(pos)) or any(not isinstance(v, int) or v <= 0 for v in pos):
        raise ValueError("invalid causal target positions")
    total = metrics["total_nll"]
    if not math.isfinite(total) or abs(math.fsum(metrics["token_losses"]) - total) > 1e-6 * max(1, abs(total)):
        raise ValueError("per-token evidence disagrees with stored FP32 sum")
    if abs(metrics["nll"] - total / n) > 1e-12:
        raise ValueError("stored NLL differs from token-weighted loss")


def history_key(kind, sample_id, spec):
    return json_digest([kind, sample_id, spec_digest(spec)])


def stage_manifest(root):
    identity = json.loads((root / "identity.json").read_text())
    marker = json.loads((root / ".complete").read_text())
    expected = json.loads((root / "summary.sha256.json").read_text())
    if any(marker.get(k) != v for k, v in identity.items()) or marker.get("required") != [
        "summary.json",
        "summary.sha256.json",
    ]:
        raise RuntimeError(f"invalid historical completion marker: {root}")
    if expected["summary.json"] != file_sha256(root / "summary.json"):
        raise RuntimeError(f"historical summary checksum mismatch: {root}")
    return identity, expected["sample_rows"]


def catalog(config, samples):
    """Select only checksummed, completed, token-resolved historical evidence."""
    selected = {s.id: s for s in samples}
    reusable, legacy, frozen_files = {}, {}, {}
    old_audit = json.loads((config.history_dir / "audit/audit.json").read_text())
    old_design = json.loads((config.history_dir / "audit/locked_design.json").read_text())
    for stage in ("sweep", "confirm", "bridge", "old_supplement"):
        root = config.history_dir / stage
        identity, manifest = stage_manifest(root)
        if identity["input_digests"] != {"audit": json_digest(old_audit), "design": json_digest(old_design)}:
            raise RuntimeError("historical stage does not bind the final audit/design")
        for name in ("identity.json", ".complete", "summary.json", "summary.sha256.json"):
            frozen_files[str((root / name).resolve())] = file_sha256(root / name)
        for rel, expected_hash in manifest.items():
            if not rel.startswith(tuple(k + "__" for k in MODELS)):
                continue
            path = root / rel
            if file_sha256(path) != expected_hash:
                raise RuntimeError(f"historical row checksum mismatch: {path}")
            row = json.loads(path.read_text())
            if row["id"] not in selected or "intervention" not in row:
                continue
            if row["row_sha256"] != json_digest({k: v for k, v in row.items() if k != "row_sha256"}):
                raise RuntimeError("historical row payload is corrupt")
            if row["provenance"]["stage_identity"] != json_digest(identity):
                raise RuntimeError("historical row belongs to another stage identity")
            if "token_losses" not in row["target_text"]:
                continue
            validate_token_metrics(row["target_text"])
            if row["provenance"]["variant"] != Path(rel).parts[0]:
                raise RuntimeError("historical row variant differs from completion manifest")
            expected_unit = {
                "spec": Intervention.from_payload(row["intervention"]).payload(),
                "input_digest": row["input_digest"],
                "operation": "teacher",
            }
            if row["provenance"]["unit"] != json_digest(expected_unit):
                raise RuntimeError("historical intervention/input unit mismatch")
            kind = row["model_kind"]
            if row["model_content_sha256"] != old_audit["models"][kind]["content_sha256"]:
                raise RuntimeError("historical checkpoint identity mismatch")
            sample = selected[row["id"]]
            if row["dataset"] != sample.dataset or row.get("target") != sample.target:
                raise RuntimeError("historical target or dataset differs from selected sample")
            key = history_key(kind, row["id"], row["intervention"])
            item = {"path": str(path.resolve()), "sha256": expected_hash}
            if key in reusable:
                prior = json.loads(Path(reusable[key]["path"]).read_text())
                if prior["target_text"] != row["target_text"] or prior["input_digest"] != row["input_digest"]:
                    raise RuntimeError("conflicting historical evidence for identical intervention/input")
            else:
                reusable[key] = item
    # Scalar-only 3B evidence is an audit oracle, never imported as new token evidence.
    for root in (config.compression_dir / "sweep", config.causal_dir / "rtn"):
        for path in sorted(root.glob("qwen__*/samples/*.json")):
            row = json.loads(path.read_text())
            if row["id"] not in selected:
                continue
            spec = row.get("intervention")
            if spec is None:
                legacy_variant = path.parent.parent.name
                bit = {
                    "qwen__screen32__bf16": None,
                    "qwen__screen32__rtn_w4a16_ffn": 4,
                    "qwen__screen32__rtn_w3a16_ffn": 3,
                }
                if root != config.causal_dir / "rtn" or legacy_variant not in bit:
                    continue
                spec = Intervention(bits=bit[legacy_variant]).payload()
            sample = selected[row["id"]]
            if row["dataset"] != sample.dataset or row.get("target", sample.target) != sample.target:
                raise RuntimeError("legacy scalar oracle target/sample mismatch")
            key = history_key("qwen25vl_3b", row["id"], spec)
            item = {
                "path": str(path.resolve()),
                "sha256": file_sha256(path),
                "nll": row["target_text"]["nll"],
                "tokens": row["target_text"]["tokens"],
                "input_digest": row.get("input_digest"),
            }
            if key in legacy and abs(legacy[key]["nll"] - item["nll"]) > 1e-6:
                raise RuntimeError("conflicting scalar historical oracles")
            if key not in legacy or item["input_digest"] is not None:
                legacy[key] = item
    for p in (
        config.history_dir / "audit/audit.json",
        config.history_dir / "audit/locked_design.json",
        config.compression_dir / "audit/audit.json",
        config.causal_dir / "audit/models.json",
        config.causal_dir / "rtn/identity.json",
        config.causal_dir / "rtn/.complete",
        config.causal_dir / "rtn/summary.json",
    ):
        frozen_files[str(p.resolve())] = file_sha256(p)
    return {"reusable": reusable, "legacy": legacy, "frozen_files": frozen_files}
