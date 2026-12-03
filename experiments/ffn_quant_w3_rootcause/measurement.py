from __future__ import annotations

import contextlib
import gc
import json
import math
import time
from pathlib import Path

import torch

from experiments.ffn_quant_causal.adapters import ModelBundle, build_ffn_targets
from experiments.ffn_quant_generalization.runtime import Engine, frozen_json
from experiments.ffn_quant_rootcause.evidence import EvidenceProgress, implementation_identity
from experiments.ffn_quant_rootcause.interventions import Intervention, intervene
from experiments.ffn_quant_w3_generalization.protocol import direct_weights
from experiments.ffn_quant_w3_generalization.runtime import runtime_identity
from experiments.infinitevl_quant.inventory import decoder_layers
from experiments.infinitevl_quant.progress import file_sha256, json_digest
from experiments.vlm_quant_benchmark.dataset_protocol import docvqa_anls_score
from experiments.vlm_quant_benchmark.runner import load_reference

from .design import DOC, EXTERNAL, GENERATION_TOKENS, GQA, LARGE, PREVIOUS, SIZES, SMALL, masks

EXTERNAL_REPO = "Qwen/Qwen2-VL-7B-Instruct"
EXTERNAL_REVISION = "eed13092ef92e448dd6875b2a00151bd3f7db0ac"
REPLAY_ATOL = 1e-5


def identity(config, metadata):
    source_design = PREVIOUS / "audit/locked_design.json"
    source_audit = PREVIOUS / "audit/audit.json"
    previous = json.loads(source_audit.read_text())
    models = {}
    for kind in (SMALL, LARGE):
        model = previous["models"][kind]
        path = Path(model["path"])
        for name, digest in model["files"].items():
            if file_sha256(path / name) != digest:
                raise RuntimeError(f"historical checkpoint hash mismatch: {kind}/{name}")
        models[kind] = {k: model[k] for k in ("path", "content_sha256", "files")}
    root = config.output_dir
    code = Path(__file__).parent
    return frozen_json(
        root / "identity.json",
        {
            "protocol": config.payload(),
            "sources": {str(path): file_sha256(path) for path in (source_design, source_audit)},
            "data": json_digest(metadata),
            "code": {path.name: file_sha256(path) for path in sorted(code.glob("*.py"))},
            "implementation": implementation_identity()["digest"],
            "engine": file_sha256(Path(__file__).parents[1] / "ffn_quant_generalization/runtime.py"),
            "runtime": runtime_identity(),
            "models": models,
            "old_orders": {
                kind: json.loads(source_design.read_text())["models"][kind]["sensitivity_order"]
                for kind in (SMALL, LARGE)
            },
        },
    )


def external_identity(config, guard):
    from huggingface_hub import snapshot_download

    guard.check(stage="external", boundary="before_checkpoint")
    path = config.comparison_model
    if path is None:
        path = Path(
            snapshot_download(
                EXTERNAL_REPO,
                revision=EXTERNAL_REVISION,
                allow_patterns=["*.safetensors", "*.json", "*.txt", "*.model", "*.jinja"],
                max_workers=3,
            )
        )
    path = path.resolve()
    raw = json.loads((path / "config.json").read_text())
    text = raw.get("text_config", raw)
    if raw["model_type"] != "qwen2_vl" or text["num_hidden_layers"] != SIZES[EXTERNAL]:
        raise RuntimeError("comparison checkpoint is not the expected Qwen2-VL decoder")
    files = {
        file.name: file_sha256(file)
        for file in sorted(path.iterdir())
        if file.suffix in (".safetensors", ".json", ".txt", ".model", ".jinja")
    }
    if not any(name.endswith(".safetensors") for name in files):
        raise RuntimeError("comparison checkpoint has no safetensors weights")
    return frozen_json(
        config.output_dir / "comparison_checkpoint.json",
        {
            "path": str(path),
            "content_sha256": json_digest(files),
            "files": files,
            "repo": EXTERNAL_REPO,
            "revision": EXTERNAL_REVISION if config.comparison_model is None else None,
        },
    )


@contextlib.contextmanager
def open_engine(config, kind, audit, evidence, guard):
    guard.check(stage=evidence.root.name, boundary="before_model_load", variant=kind)
    path = audit["models"][kind]["path"]
    if kind == EXTERNAL:
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

        model = Qwen2VLForConditionalGeneration.from_pretrained(
            path, dtype=torch.float32, attn_implementation="eager", low_cpu_mem_usage=True
        ).eval()
        processor = AutoProcessor.from_pretrained(path, use_fast=True)
        conversion = {}
    else:
        model, processor, conversion = load_reference(path)
    targets, inventory = build_ffn_targets(model, strict=False)
    layers = decoder_layers(model)
    if len(layers) != SIZES[kind] or len(targets) != 3 * len(layers):
        raise RuntimeError("runtime decoder FFN inventory differs from the registered model")
    for layer in layers:
        gate, up, down = (getattr(layer.mlp, f"{p}_proj").weight for p in ("gate", "up", "down"))
        if gate.shape != up.shape or gate.shape[::-1] != down.shape:
            raise RuntimeError("FFN projections differ in size within a decoder block")
    if len({tuple(layer.mlp.gate_proj.weight.shape) for layer in layers}) != 1:
        raise RuntimeError("fixed layer count does not imply a fixed parameter budget for this model")
    bundle = ModelBundle(kind, model, processor, targets, conversion, inventory["decoder_prefix"])
    engine = Engine(bundle, config, evidence, guard, audit)
    try:
        yield engine
    finally:
        engine.input_cache.clear()
        engine.bank.cache.clear()
        engine.bank.sources.clear()
        engine.layers.clear()
        targets.clear()
        del bundle.model, bundle.processor, model, processor, layers, layer, gate, up, down
        gc.collect()


def evidence_for(config, stage, audit, design=None):
    return EvidenceProgress(
        config.output_dir,
        stage,
        config_digest=config.digest(),
        inputs={"audit": json_digest(audit), "stage_design": json_digest(design)},
    )


def first_token(logits, target):
    correct = logits[target]
    top, indices = torch.topk(logits, 2)
    opponent = top[1] if int(indices[0]) == target else top[0]
    argmax = int(logits.argmax())
    # Keep the normalizer precise before subtracting a potentially large target logit.
    log_normalizer = float(torch.logsumexp(logits.double(), dim=0))
    return {
        "target": target,
        "rank": int((logits > correct).sum()) + 1,
        "margin": float(correct) - float(opponent),
        "argmax": argmax,
        "argmax_probability": math.exp(float(logits[argmax]) - log_normalizer),
        "target_logit": float(correct),
        "log_normalizer": log_normalizer,
    }


def visual_tokens(engine, sample):
    _, teacher, _, _, _ = engine.inputs(sample)
    token = engine.bundle.model.config.image_token_id
    return int((teacher["input_ids"] == token).sum())


@contextlib.contextmanager
def trace_hooks(engine, position, selected):
    merged, local, hooks = {}, {}, []

    def capture_local(index, value):
        layer = engine.layers[index].mlp
        # During intervention the wrapper retains the original module and bank.
        source = engine.bank.sources[index]
        x = value[:, position, :].float()
        reference = source(x)
        gate = engine.bank.linear(index, "gate", 3, x)
        up = engine.bank.linear(index, "up", 3, x)
        candidate = engine.bank.linear(index, "down", 3, source.act_fn(gate) * up)
        error = candidate - reference
        local[index] = {
            "input_rms": float(x.square().mean().sqrt()),
            "reference_rms": float(reference.square().mean().sqrt()),
            "w3_rms": float(candidate.square().mean().sqrt()),
            "same_input_error_rms": float(error.square().mean().sqrt()),
            "active_mlp": type(layer).__name__,
        }

    def capture_merged(index, output):
        hidden = output[0] if isinstance(output, (tuple, list)) else output
        merged[index] = hidden[0, position].detach().float().clone()

    try:
        for index, layer in enumerate(engine.layers):
            hooks.append(layer.register_forward_hook(lambda _, __, out, i=index: capture_merged(i, out)))
            if index in selected:
                hooks.append(
                    layer.post_attention_layernorm.register_forward_hook(
                        lambda _, __, out, i=index: capture_local(i, out)
                    )
                )
        yield merged, local
    finally:
        for hook in hooks:
            hook.remove()


def teacher(engine, evidence, sample, rec, *, temperature=None, trace=()):
    _, _, _, positions, digest = engine.inputs(sample)
    kind = engine.bundle.kind
    variant = f"{kind}__{sample.split}__{rec['id']}"
    unit = {
        "input_digest": digest,
        "condition": rec,
        "temperature": temperature,
        "trace": list(trace),
        "operation": "teacher",
    }
    previous = evidence.completed(variant, sample.id, unit)
    if previous is not None:
        return previous
    engine.budget.check(stage=evidence.root.name, boundary="before_teacher", variant=variant, sample_id=sample.id)
    started = time.perf_counter()
    spec = Intervention.from_payload(rec["spec"])
    trace_data = None
    if trace:
        with trace_hooks(engine, positions[0] - 1, trace) as (merged, local):
            logits, metrics = engine.forward(sample, spec)
        trace_data = {"merged": {k: v.tolist() for k, v in merged.items()}, "local": local}
    else:
        logits, metrics = engine.forward(sample, spec)
    first_logits = logits[0].double()
    first_target = metrics["token_ids"][0]
    details = first_token(first_logits, first_target)
    decomposed_loss = details["log_normalizer"] - details["target_logit"]
    diagnostic_loss = float(-torch.log_softmax(first_logits, dim=0)[first_target])
    if not math.isclose(decomposed_loss, diagnostic_loss, abs_tol=1e-9):
        raise ArithmeticError(
            f"first-token logit decomposition mismatch for {sample.id}/{rec['id']}: "
            f"logit-derived loss {decomposed_loss:.12g}, negative log probability {diagnostic_loss:.12g}"
        )
    # The registered outcome uses the historical FP32 cross-entropy reduction.
    details["fp64_minus_teacher_nll"] = diagnostic_loss - metrics["token_losses"][0]
    scaled = None
    if temperature is not None:
        targets = torch.tensor(metrics["token_ids"], dtype=torch.long)
        losses = torch.nn.functional.cross_entropy(logits / temperature, targets, reduction="none").tolist()
        scaled = {"temperature": temperature, "total_nll": math.fsum(losses), "token_losses": losses}
    row = {
        "dataset": sample.dataset,
        "image_cluster": sample.id,
        "image_file_sha256": sample.image_sha256,
        "model_content_sha256": engine.audit["models"][kind]["content_sha256"],
        "input_digest": digest,
        "condition": rec,
        "target_text": metrics,
        "first_token": details,
        "temperature_scaled": scaled,
        "vision_tokens": visual_tokens(engine, sample),
        "trace": trace_data,
        "seconds": time.perf_counter() - started,
    }
    evidence.commit(variant, sample.id, unit, row)
    print(f"[{evidence.root.name}] {variant} {sample.id} NLL={metrics['nll']:.5f} {row['seconds']:.1f}s", flush=True)
    return evidence.completed(variant, sample.id, unit)


def generate(engine, evidence, sample, rec, row, references):
    prompt, _, _, _, digest = engine.inputs(sample)
    if row["input_digest"] != digest or row["id"] != sample.id:
        raise RuntimeError("generation input differs from paired teacher forcing")
    variant = f"{engine.bundle.kind}__{sample.split}__{rec['id']}"
    unit = {
        "operation": "greedy",
        "teacher_row": row["row_sha256"],
        "token_limit": GENERATION_TOKENS,
        "references": references,
    }
    previous = evidence.completed(variant, sample.id, unit)
    if previous is not None:
        return previous
    engine.budget.check(stage=evidence.root.name, boundary="before_generation", variant=variant, sample_id=sample.id)
    started = time.perf_counter()
    spec = Intervention.from_payload(rec["spec"])
    with torch.inference_mode(), intervene(engine.layers, engine.bank, spec, sample_id=sample.id):
        output = engine.bundle.model.generate(
            **prompt, do_sample=False, max_new_tokens=GENERATION_TOKENS, use_cache=True
        )
    suffix = output[0, prompt["input_ids"].shape[-1] :].tolist()
    prediction = engine.bundle.processor.decode(
        suffix, skip_special_tokens=True, clean_up_tokenization_spaces=False
    ).strip()
    exact = any(prediction.casefold() == target.strip().casefold() for target in references)
    if sample.dataset not in (GQA, DOC):
        raise ValueError("generation scorer was not registered for this dataset")
    row = {
        "dataset": sample.dataset,
        "condition": rec,
        "prediction": prediction,
        "token_ids": suffix,
        "truncated": len(suffix) == GENERATION_TOKENS,
        "exact": exact,
        "score": float(exact) if sample.dataset == GQA else docvqa_anls_score(references, prediction),
        "teacher_row_sha256": unit["teacher_row"],
        "seconds": time.perf_counter() - started,
    }
    evidence.commit(variant, sample.id, unit, row)
    print(f"[{evidence.root.name}] {variant} {sample.id} score={row['score']:.4f} {row['seconds']:.1f}s", flush=True)
    return evidence.completed(variant, sample.id, unit)


def historical_audit(engine, samples, order):
    selection = masks(engine.bundle.kind, order)
    checks = []
    for sample in samples:
        for name in ("reference", "w3_first", "w3_protect"):
            rec = selection[name]
            variant = f"{engine.bundle.kind}__confirm320__{rec['id']}"
            paths = (PREVIOUS / "measurements" / variant / "samples").glob("*.json")
            path, old = next((path, row) for path in paths if (row := json.loads(path.read_text()))["id"] == sample.id)
            if old["row_sha256"] != json_digest({k: v for k, v in old.items() if k != "row_sha256"}):
                raise RuntimeError("historical replay row checksum mismatch")
            _, _, _, _, digest = engine.inputs(sample)
            spec = Intervention.from_payload(rec["spec"])
            logits, actual = engine.forward(sample, spec)
            expected = old["target_text"]
            if (
                digest != old["input_digest"]
                or old["condition"]["quantized_layers"] != rec["quantized_layers"]
                or any(actual[k] != expected[k] for k in ("positions", "token_ids", "tokens"))
            ):
                raise RuntimeError("historical token/mask identity mismatch")
            loss_error = max(abs(a - b) for a, b in zip(actual["token_losses"], expected["token_losses"], strict=True))
            before = [engine.layers[i].mlp.gate_proj.weight.data_ptr() for i in rec["quantized_layers"]]
            with direct_weights(engine, rec["quantized_layers"], 3):
                direct, _ = engine.forward(sample, Intervention(bits=None), native=True)
            after = [engine.layers[i].mlp.gate_proj.weight.data_ptr() for i in rec["quantized_layers"]]
            logit_error = float((direct - logits).abs().max())
            check = {
                "sample": sample.id,
                "condition": name,
                "source": str(path),
                "source_sha256": file_sha256(path),
                "token_loss_error": loss_error,
                "direct_logit_error": logit_error,
                "absolute_tolerance": REPLAY_ATOL,
                "restored": before == after,
            }
            print(f"[replay] {engine.bundle.kind} {json.dumps(check, sort_keys=True)}", flush=True)
            if loss_error > REPLAY_ATOL or logit_error > REPLAY_ATOL or before != after:
                raise ArithmeticError(f"historical replay/parity mismatch: {check}")
            checks.append(check)
    return checks
