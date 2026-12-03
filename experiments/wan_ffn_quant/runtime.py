from __future__ import annotations

import hashlib
import json
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from torch.nn import functional as F

from experiments.infinitevl_quant.progress import atomic_json, file_sha256, json_digest
from experiments.infinitevl_quant.quantization import quantize_weight

from .design import (
    CONTEXT_LENGTH,
    FRAMES,
    GROUP_SIZE,
    LAYER_COUNT,
    MODEL_FILES,
    MODEL_ID,
    RESOLUTION,
    REVISION,
    SCHEDULE_STEPS,
    SIGMAS,
    Condition,
    Scene,
    render_scene,
)

TOLERANCE = 1e-5
LATENT_SHAPE = (1, 48, 3, 10, 16)
PATCH = (1, 2, 2)


def snapshot(*, offline: bool) -> Path:
    from huggingface_hub import snapshot_download

    location = snapshot_download(
        MODEL_ID, revision=REVISION, allow_patterns=MODEL_FILES,
        max_workers=6, local_files_only=offline,
    )
    return Path(location)


def inventory(snapshot_path: Path) -> dict:
    files = sorted(path for path in snapshot_path.rglob("*") if path.is_file())
    weights = [path for path in files if path.suffix == ".safetensors"]
    if len(weights) != 9:
        raise ValueError(f"expected 9 weight shards, found {len(weights)} in {snapshot_path}")
    return {
        str(path.relative_to(snapshot_path)): {"bytes": path.stat().st_size, "sha256": file_sha256(path)}
        for path in files
    }


def save_tensors(path: Path, tensors: dict[str, Tensor]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    save_file({name: value.detach().contiguous().clone() for name, value in tensors.items()}, temporary)
    temporary.replace(path)


class Encoder:
    def __init__(self, source: Path):
        from diffusers import AutoencoderKLWan
        from transformers import AutoTokenizer, UMT5EncoderModel

        self.tokenizer = AutoTokenizer.from_pretrained(source / "tokenizer", local_files_only=True)
        self.text = UMT5EncoderModel.from_pretrained(
            source / "text_encoder", torch_dtype=torch.float32, local_files_only=True,
        ).eval()
        self.vae = AutoencoderKLWan.from_pretrained(
            source / "vae", torch_dtype=torch.float32, local_files_only=True,
        ).eval()
        self.mean = torch.tensor(self.vae.config.latents_mean).view(1, -1, 1, 1, 1)
        self.std = torch.tensor(self.vae.config.latents_std).view(1, -1, 1, 1, 1)

    def _encode_video(self, video: Tensor) -> Tensor:
        return (self.vae.encode(video).latent_dist.mode() - self.mean) / self.std

    @torch.inference_mode()
    def encode(self, scene: Scene) -> tuple[dict[str, Tensor], dict]:
        frames, prompt, labels = render_scene(scene)
        video = torch.from_numpy(frames).permute(3, 0, 1, 2).unsqueeze(0).float() / 127.5 - 1
        # Diffusers I2V starts with the reference image and zero-valued future frames.
        reference_video = torch.zeros_like(video)
        reference_video[:, :, :1] = video[:, :, :1]
        latents = self._encode_video(torch.cat((video, reference_video), dim=0))
        clean, condition = latents[:1], latents[1:, :, :1]
        if clean.shape != LATENT_SHAPE:
            raise ValueError(f"unexpected latent shape {tuple(clean.shape)}")
        torch.testing.assert_close(clean[:, :, :1], condition, atol=TOLERANCE, rtol=0)

        tokens = self.tokenizer(
            prompt, max_length=CONTEXT_LENGTH, padding="max_length", truncation=True,
            add_special_tokens=True, return_attention_mask=True, return_tensors="pt",
        )
        embeddings = self.text(**tokens).last_hidden_state
        # The pinned pipeline zero-pads text embeddings beyond non-padding token positions.
        embeddings = embeddings * tokens.attention_mask.unsqueeze(-1)
        random = torch.Generator(device="cpu").manual_seed(scene.noise_seed)
        noise = torch.randn(clean.shape, generator=random)
        metadata = {"prompt": prompt, "labels": labels, "rgb_sha256": tensor_digest(torch.from_numpy(frames))}
        return {"clean": clean, "condition": condition, "noise": noise, "text": embeddings}, metadata


def tensor_digest(value: Tensor) -> str:
    content = value.detach().contiguous().numpy()
    return hashlib.sha256(content).hexdigest()


class InputCache:
    def __init__(self, root: Path, model_digest: str):
        self.root = root
        self.model_digest = model_digest

    def read(self, scene: Scene) -> tuple[dict[str, Tensor], dict]:
        path = self.root / scene.id
        record = json.loads(path.with_suffix(".json").read_text())
        data_path = path.with_suffix(".safetensors")
        expected = json_digest({"scene": scene.__dict__, "model_sha256": self.model_digest})
        if record["identity"] != expected or record["input_sha256"] != file_sha256(data_path):
            raise ValueError(f"cached tensors changed for {scene.id}")
        return load_file(data_path), record

    def prepare(self, scene: Scene, encoder: Encoder) -> dict:
        path = self.root / scene.id
        if path.with_suffix(".json").is_file():
            return self.read(scene)[1]
        data, metadata = encoder.encode(scene)
        data_path = path.with_suffix(".safetensors")
        save_tensors(data_path, data)
        record = metadata | {
            "identity": json_digest({"scene": scene.__dict__, "model_sha256": self.model_digest}),
            "input_sha256": file_sha256(data_path),
        }
        atomic_json(path.with_suffix(".json"), record)
        return record


class NoiseSchedule:
    def __init__(self, source: Path):
        from diffusers import UniPCMultistepScheduler

        self.config = UniPCMultistepScheduler.load_config(source / "scheduler")
        if self.config["prediction_type"] != "flow_prediction" or not self.config["use_flow_sigmas"]:
            raise ValueError("Wan scheduler must use the registered flow parameterization")
        scheduler = self.new()
        self.steps = tuple(int(timestep) for timestep in scheduler.timesteps)
        self.sigmas = tuple(float(sigma) for sigma in scheduler.sigmas[:-1])
        self.selected = tuple(min(range(len(self.sigmas)), key=lambda i: abs(self.sigmas[i] - s)) for s in SIGMAS)
        if len(set(self.selected)) != len(SIGMAS) or tuple(sorted(self.selected, reverse=True)) != self.selected:
            raise ValueError("noise selection is inconsistent")

    def new(self):
        from diffusers import UniPCMultistepScheduler

        scheduler = UniPCMultistepScheduler.from_config(self.config)
        scheduler.set_timesteps(SCHEDULE_STEPS, device="cpu")
        return scheduler

    def describe(self) -> list[dict]:
        return [{"index": i, "sigma": self.sigmas[i], "timestep": self.steps[i]} for i in self.selected]

    def noisy(self, sample: dict[str, Tensor], indices: tuple[int, ...]) -> Tensor:
        sigma = torch.tensor([self.sigmas[i] for i in indices]).view(-1, 1, 1, 1, 1)
        return (1 - sigma) * sample["clean"] + sigma * sample["noise"]

    def timesteps(self, sample: dict[str, Tensor], indices: tuple[int, ...]) -> Tensor:
        _, _, frame, height, width = sample["clean"].shape
        temporal, vertical, horizontal = PATCH
        token_mask = torch.ones((frame // temporal, height // vertical, width // horizontal), dtype=torch.long)
        token_mask[0].zero_()
        return torch.tensor([self.steps[i] for i in indices]).view(-1, 1) * token_mask.flatten()


def condition_input(latents: Tensor, condition: Tensor) -> Tensor:
    return torch.cat((condition.expand(latents.shape[0], -1, -1, -1, -1), latents[:, :, 1:]), dim=2)


class WeightBank:
    def __init__(self, model: nn.Module, *, expected_layers: int = LAYER_COUNT, hidden: int = 3072, inner: int = 14336):
        if len(model.blocks) != expected_layers:
            raise ValueError("unexpected Wan block count")
        self.modules: dict[tuple[int, str], nn.Linear] = {}
        for index, block in enumerate(model.blocks):
            projections = [(name, item) for name, item in block.ffn.named_modules() if isinstance(item, nn.Linear)]
            if len(projections) != 2 or [tuple(item.weight.shape) for _, item in projections] != [
                (inner, hidden), (hidden, inner),
            ]:
                raise ValueError(f"unexpected FFN projections in block {index}")
            for label, (_, item) in zip(("input", "output"), projections, strict=True):
                self.modules[index, label] = item
        self.original = {key: item.weight.detach() for key, item in self.modules.items()}
        self.quantized: dict[tuple[int, tuple[int, str]], Tensor] = {}
        self.names = {id(module): name for name, module in model.named_modules()}

    def prepare(self, bits: int) -> list[dict]:
        records = []
        for key, original in self.original.items():
            result = quantize_weight(original, bits=bits, group_size=GROUP_SIZE, zero_point=True)
            self.quantized[bits, key] = result.dequantized
            records.append({
                "name": self.names[id(self.modules[key])], "layer": key[0], "projection": key[1],
                "shape": list(original.shape), "bits": bits, "groups_per_row": result.groups,
                "nmse": result.nmse, "max_abs_error": result.max_abs_error,
            })
        return records

    @contextmanager
    def apply(self, condition: Condition):
        if not condition.layers:
            yield
            return
        keys = tuple((i, projection) for i in condition.layers for projection in condition.projections)
        replacements = [self.quantized[condition.bits, key] for key in keys]
        try:
            for key, value in zip(keys, replacements, strict=True):
                self.modules[key].weight.data = value
            yield
        finally:
            for key in keys:
                self.modules[key].weight.data = self.original[key]

    def assert_restored(self) -> None:
        for key, module in self.modules.items():
            if module.weight.data_ptr() != self.original[key].data_ptr():
                raise ArithmeticError(f"failed to restore {key}")


def squared_error(actual: Tensor, expected: Tensor) -> Tensor:
    return (actual - expected).square().flatten(1).mean(dim=1)


def normalize(error: Tensor, power: Tensor) -> list[float | None]:
    return [float(e / p) if p > 0 else None for e, p in zip(error, power, strict=True)]


class Trace:
    """Compare corresponding points on two complete forwards at fixed spatial positions."""

    def __init__(self, network: nn.Module, reference: Trace | None = None):
        self.network = network
        self.reference = reference
        self.tensors: dict[tuple[int, str], Tensor] = {}
        self.errors: dict[int, dict[str, list]] = {}

    @staticmethod
    def _patches(value: Tensor) -> Tensor:
        # Sample every fifth spatial patch independently in the three latent frames.
        spatial = (RESOLUTION[0] // 16 // PATCH[1]) * (RESOLUTION[1] // 16 // PATCH[2])
        return value.detach().reshape(value.shape[0], FRAMES // 4 + 1, spatial, -1)[:, :, ::5]

    def _compare(self, layer: int, point: str, value: Tensor, expected: Tensor) -> None:
        result = self.errors.setdefault(layer, {})
        for region, region_slice in (("condition", slice(0, 1)), ("future", slice(1, None))):
            target = expected[:, region_slice]
            error = squared_error(value[:, region_slice], target)
            result[f"{point}_{region}_mse"] = error.tolist()
            result[f"{point}_{region}_nmse"] = normalize(error, target.square().flatten(1).mean(1))

    def _observe(self, layer: int, point: str, value: Tensor) -> None:
        value = self._patches(value)
        if self.reference is None:
            self.tensors[layer, point] = value.contiguous()
            return
        self._compare(layer, point, value, self.reference.tensors[layer, point])

    def _local_ffn(self, layer: int, block: nn.Module, gate: Tensor) -> None:
        # Evaluate the quantized weights on the original input. Using F.linear
        # keeps these local operations out of the propagated forward hooks.
        feed = self.reference.tensors[layer, "ffn_input"]
        in_proj, out_proj = block.ffn.net[0].proj, block.ffn.net[-1]
        before_gelu = F.linear(feed, in_proj.weight, in_proj.bias)
        after_gelu = F.gelu(before_gelu, approximate="tanh")
        branch = F.linear(after_gelu, out_proj.weight, out_proj.bias)
        for point, value in (("projection_in", before_gelu), ("gelu", after_gelu), ("projection_out", branch),
                             ("residual_write", branch * self._patches(gate))):
            self._compare(layer, f"local_{point}", value, self.reference.tensors[layer, point])

    def _hooks(self, index: int, block: nn.Module, stack: ExitStack) -> None:
        def record(point):
            return lambda _module, _inputs, output: self._observe(index, point, output)

        state = {}

        def read_temb(_module, args):
            state["temb"] = args[2]

        def read_residual(_module, args):
            state["residual"] = args[0]

        def ffn_output(_module, _inputs, output):
            self._observe(index, "projection_out", output)
            gate = state["temb"][:, :, -1] + block.scale_shift_table[:, -1]
            state["write"] = output.float() * gate
            self._observe(index, "residual_write", state["write"])
            if self.reference is not None:
                self._local_ffn(index, block, gate)

        def block_output(_module, _inputs, output):
            torch.testing.assert_close(output, state["residual"] + state["write"], atol=TOLERANCE, rtol=0)
            self._observe(index, "residual_out", output)
            state.clear()

        handles = (
            block.register_forward_pre_hook(read_temb),
            block.norm3.register_forward_pre_hook(read_residual),
            block.ffn.net[0].proj.register_forward_hook(record("projection_in")),
            block.ffn.net[0].register_forward_hook(record("gelu")),
            block.ffn.register_forward_hook(ffn_output),
            block.register_forward_hook(block_output),
        )
        if self.reference is None:
            handles = (*handles, block.ffn.register_forward_pre_hook(
                lambda _module, args: self._observe(index, "ffn_input", args[0]),
            ))
        for handle in handles:
            stack.callback(handle.remove)

    @contextmanager
    def active(self):
        with ExitStack() as stack:
            for index, block in enumerate(self.network.blocks):
                self._hooks(index, block, stack)
            yield


class Runtime:
    def __init__(self, source: Path):
        from diffusers import WanTransformer3DModel

        self.model = WanTransformer3DModel.from_pretrained(
            source / "transformer", torch_dtype=torch.float32, local_files_only=True,
        ).eval()
        self.bank = WeightBank(self.model)
        self.schedule = NoiseSchedule(source)
        if tuple(self.model.config.patch_size) != PATCH:
            raise ValueError("transformer patch size changed")

    @torch.inference_mode()
    def _predict(self, sample: dict[str, Tensor], latents: Tensor, indices: tuple[int, ...]) -> Tensor:
        return self.model(
            hidden_states=condition_input(latents, sample["condition"]),
            timestep=self.schedule.timesteps(sample, indices),
            encoder_hidden_states=sample["text"].expand(latents.shape[0], -1, -1),
            return_dict=False,
        )[0]

    def predict(self, sample: dict[str, Tensor]) -> Tensor:
        indices = self.schedule.selected
        return self._predict(sample, self.schedule.noisy(sample, indices), indices)

    @torch.inference_mode()
    def trajectory(self, sample: dict[str, Tensor]) -> list[Tensor]:
        start = self.schedule.selected[1]
        solver = self.schedule.new()
        solver.set_begin_index(start)
        latents = self.schedule.noisy(sample, (start,))
        values = []
        for i in range(start, start + 3):
            flow = self._predict(sample, latents, (i,))
            latents = solver.step(flow, solver.timesteps[i], latents, return_dict=False)[0]
            values.append(latents[:, :, 1:].clone())
        return values
