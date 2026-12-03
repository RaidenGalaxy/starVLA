from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image, ImageDraw

from experiments.infinitevl_quant.progress import json_digest

MODEL_ID = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
REVISION = "b8fff7315c768468a5333511427288870b2e9635"
MODEL_FILES = ("model_index.json", "scheduler/*", "transformer/*", "text_encoder/*", "tokenizer/*", "vae/*")
RESOLUTION = (160, 256)
FRAMES = 9
FPS = 8
CONTEXT_LENGTH = 512
SCHEDULE_STEPS = 50
SIGMAS = (0.2, 0.5, 0.8)
GROUP_SIZE = 128
LAYER_COUNT = 30
LAYERS = tuple(range(LAYER_COUNT))
FALLBACK_LAYERS = (0, 1, 7, 14, 22, 29)
COVERAGES = (0, 8, 15, 23, 30)
RANDOM_SEEDS = (42, 43, 44)
PROJECTIONS = ("input", "output")
SPLIT_SIZES = {"pilot": 4, "discovery": 16, "confirm": 32}
FAMILIES = ("layout", "occlusion")
BOOTSTRAP_DRAWS = 10_000


@dataclass(frozen=True)
class Scene:
    id: str
    split: str
    family: str
    seed: int
    noise_seed: int


@dataclass(frozen=True)
class Condition:
    name: str
    bits: int | None = None
    layers: tuple[int, ...] = ()
    projections: tuple[str, ...] = PROJECTIONS

    def __post_init__(self) -> None:
        if self.bits not in (None, 3, 4) or (self.bits is None and self.layers):
            raise ValueError("expected reference, W3 or W4")
        if tuple(sorted(set(self.layers))) != self.layers or not all(layer in LAYERS for layer in self.layers):
            raise ValueError("layers must be unique, sorted and in range")
        if not self.projections or len(set(self.projections)) != len(self.projections):
            raise ValueError("expected unique projections")
        if not set(self.projections) <= set(PROJECTIONS):
            raise ValueError("unknown projection")

    @property
    def mask_digest(self) -> str:
        return json_digest({"bits": self.bits, "layers": self.layers, "projections": self.projections})

    def record(self) -> dict:
        return asdict(self) | {"mask_sha256": self.mask_digest}


REFERENCE = Condition("reference")
ENDPOINTS = (
    REFERENCE,
    *(
        Condition(f"w{bits}_{scope}", bits, LAYERS, projections)
        for bits in (4, 3)
        for scope, projections in (("all", PROJECTIONS), ("input", ("input",)), ("output", ("output",)))
    ),
)
PILOT_CONDITIONS = tuple(c for c in ENDPOINTS if c.name in ("reference", "w4_all", "w3_all"))


def scenes() -> dict[str, tuple[Scene, ...]]:
    return {
        split: tuple(
            Scene(
                f"{split}-{family}-{index:02d}", split, family,
                1000 * split_index + 100 * family_index + index,
                10000 + 1000 * split_index + 100 * family_index + index,
            )
            for family_index, family in enumerate(FAMILIES)
            for index in range(count // len(FAMILIES))
        )
        for split_index, (split, count) in enumerate(SPLIT_SIZES.items(), 1)
    }


def render_scene(scene: Scene) -> tuple[np.ndarray, str, dict]:
    """Render ground-truth RGB frames and retain the labels independently of Wan."""
    rng = np.random.default_rng(scene.seed)
    height, width = RESOLUTION
    background = tuple(int(x) for x in rng.integers(29, 66, size=3))
    center = int(rng.integers(117, 139))
    level = int(rng.integers(73, 91))
    radius = int(rng.integers(11, 16))
    moving_right = bool(rng.integers(0, 2))
    travel = int(rng.integers(61, 78))
    if scene.family == "layout":
        distance = int(rng.integers(44, 57))
        x = center - distance if moving_right else center + distance
        positions = [x] * FRAMES
        relation = "left" if moving_right else "right"
        prompt = f"A fixed camera shows a blue circle to the {relation} of a red square. Both objects stay still."
    else:
        positions = np.linspace(center - travel, center + travel, FRAMES).round().astype(int).tolist()
        if not moving_right:
            positions.reverse()
        relation = "right" if moving_right else "left"
        prompt = f"A fixed camera shows a blue circle moving {relation} and passing behind a stationary red square."
    frames = []
    for x in positions:
        frame = Image.new("RGB", (width, height), background)
        draw = ImageDraw.Draw(frame)
        draw.ellipse((x - radius, level - radius, x + radius, level + radius), fill=(43, 155, 242))
        draw.rectangle((center - 20, level - 27, center + 20, level + 27), fill=(231, 69, 54))
        frames.append(np.asarray(frame))
    labels = {"family": scene.family, "relation_or_direction": relation, "circle_x": positions, "square_x": center}
    return np.stack(frames), prompt, labels


def scan_conditions(layer_ids: tuple[int, ...]) -> tuple[Condition, ...]:
    return tuple(
        Condition(f"w{bits}_{kind}_{layer:02d}", bits, mask)
        for bits in (3, 4)
        for layer in layer_ids
        for kind, mask in (("isolated", (layer,)), ("restore", tuple(i for i in LAYERS if i != layer)))
    )


def random_order(seed: int, population: tuple[int, ...] = LAYERS) -> tuple[int, ...]:
    return tuple(int(layer) for layer in np.random.default_rng(seed).permutation(population))


def protect(name: str, order: tuple[int, ...], count: int) -> Condition:
    return Condition(name, 3, tuple(i for i in LAYERS if i not in order[:count]))


def confirmation_conditions(ranks: dict, tier: str) -> tuple[Condition, ...]:
    if tier == "endpoints":
        return ()
    w3 = tuple(ranks["w3_restore"]["pooled"])
    conditions = []
    for count in (1, 3):
        conditions.append(Condition(f"isolated_w3_top{count}", 3, tuple(sorted(w3[:count]))))
        conditions.append(protect(f"restore_w3_top{count}", w3, count))
        for seed in RANDOM_SEEDS:
            conditions.append(protect(f"restore_w3_random{seed}_n{count}", random_order(seed), count))
    if tier == "full":
        orders = {"w3": w3, "w4": tuple(ranks["w4_restore"]["pooled"])}
        orders.update({f"random{seed}": random_order(seed) for seed in RANDOM_SEEDS})
        conditions.extend(protect(f"mix15_{name}", order, 15) for name, order in orders.items())
    return tuple(conditions)


def coverage_conditions(ranks: dict) -> tuple[Condition, ...]:
    orders = {"w3": tuple(ranks["w3_restore"]["pooled"]), "w4": tuple(ranks["w4_restore"]["pooled"])}
    orders.update({f"random{seed}": random_order(seed) for seed in RANDOM_SEEDS})
    return tuple(
        protect(f"mix{coverage}_{name}", order, LAYER_COUNT - coverage)
        for coverage in COVERAGES if coverage not in (0, 15, LAYER_COUNT)
        for name, order in orders.items()
    )
