from __future__ import annotations

import dataclasses
from pathlib import Path

from experiments.infinitevl_quant.progress import json_digest

ROOT = Path(__file__).resolve().parents[2]
MODELS = {"qwen25vl_3b": (36, 2048, 11008), "qwen25vl_7b": (28, 3584, 18944)}
DATASETS = ("ChartQA_TEST", "GQA_TESTDEV_BALANCED", "DocVQA_VAL", "TextVQA_VAL", "ScienceQA_TEST", "MMMU_DEV_VAL")
POLICIES = ("sensitive_first", "sensitive_protected")
BITS = (3, 4)
SEEDS = (42, 43, 44)
STAGES = ("audit", "sweep", "confirm", "analyze", "report")
QUOTAS = {
    "screen64": dict(zip(DATASETS, (16, 16, 8, 8, 8, 8), strict=True)),
    "confirm320": dict(zip(DATASETS, (64, 64, 48, 48, 48, 48), strict=True)),
}
COMPUTE = "bf16_value_float32_cpu_fake_quant"


@dataclasses.dataclass(frozen=True)
class Config:
    output_dir: Path = ROOT / "outputs/ffn_quant_w3_generalization_v1"
    history_dir: Path = ROOT / "outputs/ffn_quant_generalization_v1"
    compression_dir: Path = ROOT / "outputs/ffn_quant_compression_v1"
    causal_dir: Path = ROOT / "outputs/ffn_quant_causal_v3"
    threads: int = 16
    total_hours: float = 360
    reserve_hours: float = 24
    bootstrap_samples: int = 10_000
    min_pixels: int = 256 * 28 * 28
    max_pixels: int = 1280 * 28 * 28
    group_size: int = 128

    def __post_init__(self):
        if (self.threads, self.total_hours, self.reserve_hours, self.bootstrap_samples, self.group_size) != (
            16,
            360,
            24,
            10000,
            128,
        ):
            raise ValueError("frozen protocol requires 16 threads, 360h/24h reserve, 10000 draws and g128")
        if (self.min_pixels, self.max_pixels) != (256 * 28 * 28, 1280 * 28 * 28):
            raise ValueError("pixel protocol differs from historical W4")
        out = self.output_dir.resolve()
        protected = (self.history_dir, self.compression_dir, self.causal_dir, ROOT / "playground", ROOT / "data")
        if any(out == p.resolve() or out in p.resolve().parents or p.resolve() in out.parents for p in protected):
            raise ValueError("output must be separate from checkpoints, data and historical evidence")

    def payload(self):
        return {
            **{k: str(v.resolve()) if isinstance(v, Path) else v for k, v in dataclasses.asdict(self).items()},
            "format_version": 1,
            "protocol": "ffn_quant_w3_generalization",
            "models": MODELS,
            "datasets": DATASETS,
            "primary_bits": 3,
            "comparison_bits": 4,
            "compute": COMPUTE,
            "quantizer": "asymmetric_RTN_g128_gamma1_FFN_only",
            "ranking": "frozen_historical_W4",
            "confirmation": "historically_reused_paired_confirmation",
            "activation_quantization": False,
            "generation": False,
            "primary_family_size": 24,
            "allocation_family_size": 48,
        }

    def digest(self):
        return json_digest(self.payload())
