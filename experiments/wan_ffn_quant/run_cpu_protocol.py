from __future__ import annotations

import argparse
import fcntl
import gc
import json
import math
import time
from contextlib import nullcontext
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from experiments.infinitevl_quant.progress import atomic_json, file_sha256, json_digest

from .design import (
    ENDPOINTS,
    FALLBACK_LAYERS,
    FPS,
    GROUP_SIZE,
    LAYERS,
    MODEL_ID,
    PILOT_CONDITIONS,
    REFERENCE,
    REVISION,
    SIGMAS,
    Condition,
    Scene,
    confirmation_conditions,
    coverage_conditions,
    scan_conditions,
    scenes,
)
from .report import publish, rank_layers
from .runtime import (
    TOLERANCE,
    Encoder,
    InputCache,
    Runtime,
    Trace,
    inventory,
    normalize,
    save_tensors,
    snapshot,
    squared_error,
    tensor_digest,
)

OUTPUT = Path("outputs/wan_ffn_quant_v1")
DIFFUSERS = "0.35.1"
DEFAULT_HOURS = 120.0
FORMAL_MAIN = ("w3_vs_w4", "restore_top1_vs_random", "restore_top3_vs_random", "mix15_w3_vs_w4",
               "mix15_w3_vs_random")


class BudgetExpired(Exception):
    pass


class DiscoveryWindowExpired(Exception):
    pass


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def freeze_json(path: Path, record: dict) -> dict:
    """Refuse to mix incompatible outputs while accepting tuple/list serialization."""
    if path.is_file():
        old = read_json(path)
        if json_digest(old) != json_digest(record):
            raise ValueError(f"frozen record differs: {path}")
        return old
    atomic_json(path, record)
    return read_json(path)


def select_work(remaining: float, pilot_seconds: list[float]) -> dict:
    # Plan against measured complete scene/condition time. The multiplier covers
    # trace hooks, file I/O and sequential variation that a short pilot may miss.
    seconds = float(np.quantile(pilot_seconds, 0.9)) * 1.25
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("pilot timing must be finite and positive")
    endpoints = 7 * (16 + 32)
    rows = {"full": endpoints + 120 * 16 + 15 * 32, "six": endpoints + 24 * 16 + 10 * 32,
            "endpoints": endpoints}
    tier = next((name for name, count in rows.items() if count * seconds <= remaining), "endpoints")
    slack = remaining - rows[tier] * seconds
    trajectory = slack >= 24 * seconds
    coverage = tier == "full" and slack - int(trajectory) * 24 * seconds >= 320 * seconds
    return {"tier": tier, "layers": {"full": LAYERS, "six": FALLBACK_LAYERS, "endpoints": ()}[tier],
            "seconds_per_scene_condition": seconds, "mandatory_estimate_seconds": rows[tier] * seconds,
            "trajectory": trajectory, "coverage": coverage}


class Run:
    def __init__(self, output: Path, threads: int, hours: float, *, resume: bool, offline: bool):
        self.output = output
        self.offline = offline
        self.scenes = scenes()
        registration = output / "registration.json"
        expected = {
            "format": 1, "model": MODEL_ID, "revision": REVISION, "device": "cpu", "compute": "float32",
            "threads": threads, "deadline_hours": hours, "diffusers": DIFFUSERS,
            "quantizer": {"method": "asymmetric RTN weight QDQ", "group_size": GROUP_SIZE, "activation_qdq": False},
            "scenes": {split: [asdict(s) for s in cohort] for split, cohort in self.scenes.items()},
            "fps": FPS, "sigmas": SIGMAS, "endpoints": [c.record() for c in ENDPOINTS],
            "primary_tests": FORMAL_MAIN,
            "code_sha256": {p.name: file_sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))
                            if p.name != "fetch_weights.py"},
        }
        if registration.exists():
            if not resume:
                raise ValueError("output already registered; pass --resume")
            started = read_json(registration)["started_unix"]
        else:
            started = time.time()
        self.registration = freeze_json(registration, expected | {"started_unix": started})
        self.run_digest = json_digest(self.registration)
        self.deadline = started + hours * 3600
        self.reserve = min(hours * 0.1, 12.0) * 3600
        self.source = None
        self.input_cache = None
        self.inputs = {}
        self.reference = {}
        self.runtime = None
        self.stage = "initializing"

    def progress(self, stage: str, **fields) -> None:
        self.stage = stage
        status = {"state": "running", "stage": stage, "updated_unix": time.time(),
                  "deadline_unix": self.deadline, "inference_deadline_unix": self.deadline - self.reserve}
        atomic_json(self.output / "status.json", status | fields)

    def check_time(self) -> None:
        if time.time() >= self.deadline - self.reserve:
            raise BudgetExpired(f"inference budget expired during {self.stage}")

    def setup(self) -> None:
        self.progress("weights")
        self.check_time()
        self.source = snapshot(offline=self.offline)
        path = self.output / "model.json"
        if path.is_file():
            weights = read_json(path)
            for name, expected in weights["files"].items():
                if file_sha256(self.source / name) != expected["sha256"]:
                    raise ValueError(f"model file checksum changed: {name}")
        else:
            weights = freeze_json(path, {"model": MODEL_ID, "revision": REVISION, "files": inventory(self.source)})
        self.model_digest = json_digest(weights)
        self.input_cache = InputCache(self.output / "inputs", self.model_digest)

    def prepare(self, splits: tuple[str, ...]) -> None:
        encoder = None
        for split in splits:
            for scene in self.scenes[split]:
                self.check_time()
                if not (self.input_cache.root / f"{scene.id}.json").is_file() and encoder is None:
                    self.progress("encode", scene=scene.id)
                    encoder = Encoder(self.source)
                self.input_cache.prepare(scene, encoder)
        del encoder
        gc.collect()

    def load_runtime(self) -> None:
        self.progress("load_transformer")
        self.check_time()
        self.runtime = Runtime(self.source)
        freeze_json(self.output / "schedule.json", {"noise": self.runtime.schedule.describe()})
        non_ffn = {name: parameter.data_ptr() for name, parameter in self.runtime.model.named_parameters()
                   if all(parameter.data_ptr() != value.data_ptr() for value in self.runtime.bank.original.values())}
        self.non_ffn = non_ffn
        for bits in (4, 3):
            self.progress("quantize", bits=bits)
            self.check_time()
            records = self.runtime.bank.prepare(bits)
            freeze_json(self.output / f"rtn_w{bits}.json", {"matrices": records})

    def get_input(self, scene: Scene):
        if scene.id not in self.inputs:
            self.inputs[scene.id] = self.input_cache.read(scene)
        return self.inputs[scene.id]

    def sample_path(self, scene: Scene, condition: Condition) -> Path:
        return self.output / "measurements" / scene.split / condition.name / f"{scene.id}.json"

    def row_identity(self, scene: Scene, condition: Condition) -> dict:
        return {"id": scene.id, "family": scene.family, "split": scene.split, "run_sha256": self.run_digest,
                "input_sha256": self.get_input(scene)[1]["input_sha256"], "model_sha256": self.model_digest,
                "mask_sha256": condition.mask_digest, "condition": condition.name}

    def recorded(self, scene: Scene, condition: Condition) -> dict | None:
        path = self.sample_path(scene, condition)
        if not path.is_file():
            return None
        row = read_json(path)
        identity = self.row_identity(scene, condition)
        if any(row.get(k) != value for k, value in identity.items()):
            raise ValueError(f"sample identity changed: {path}")
        return row

    def reference_prediction(self, scene: Scene) -> torch.Tensor:
        if scene.id not in self.reference:
            path = self.output / "reference" / f"{scene.id}.safetensors"
            baseline = self.recorded(scene, REFERENCE)
            if baseline is None or file_sha256(path) != baseline["prediction_sha256"]:
                raise ValueError(f"reference missing or changed for {scene.id}")
            self.reference[scene.id] = load_file(path)["flow"]
        return self.reference[scene.id]

    def measure(self, scene: Scene, condition: Condition, trace: Trace | None = None) -> dict:
        recorded = self.recorded(scene, condition)
        if recorded is not None:
            return recorded
        self.check_time()
        started = time.monotonic()
        sample, _ = self.get_input(scene)
        with self.runtime.bank.apply(condition), trace.active() if trace is not None else nullcontext():
            velocity = self.runtime.predict(sample)
        if not torch.isfinite(velocity).all():
            # Keep the raw failure explicit. An interrupted condition is still resumable.
            raise ArithmeticError(f"non-finite Wan output for {condition.name}/{scene.id}")
        velocity = velocity[:, :, 1:]
        row = self.row_identity(scene, condition)
        if condition == REFERENCE:
            path = self.output / "reference" / f"{scene.id}.safetensors"
            save_tensors(path, {"flow": velocity})
            self.reference[scene.id] = velocity
            row["prediction_sha256"] = file_sha256(path)
        reference = self.reference_prediction(scene)
        target = (sample["noise"] - sample["clean"])[:, :, 1:]
        error = squared_error(velocity, reference)
        row |= {"flow_mse": squared_error(velocity, target).tolist(),
                "reference_mse": error.tolist(),
                "reference_nmse": normalize(error, reference.square().flatten(1).mean(1)),
                "elapsed_seconds": time.monotonic() - started,
                "trace": trace.errors if trace is not None and trace.reference is not None else None}
        atomic_json(self.sample_path(scene, condition), row)
        return row

    def mark(self, split: str, condition: Condition) -> None:
        paths = [self.sample_path(scene, condition) for scene in self.scenes[split]]
        if not all(path.is_file() for path in paths):
            raise ValueError(f"incomplete measurement {split}/{condition.name}")
        freeze_json(paths[0].parent / ".complete.json", {
            "run_sha256": self.run_digest, "condition": condition.record(),
            "files": {path.name: file_sha256(path) for path in paths},
        })

    def measure_matrix(self, split: str, conditions: tuple[Condition, ...], stage: str, *, until: float | None = None):
        for index, condition in enumerate(conditions, 1):
            self.progress(stage, split=split, condition=condition.name, index=index, total=len(conditions))
            for scene in self.scenes[split]:
                if until is not None and time.time() >= until and self.recorded(scene, condition) is None:
                    raise DiscoveryWindowExpired
                self.measure(scene, condition)
            self.mark(split, condition)
            print(f"{stage} {index}/{len(conditions)} {condition.name}", flush=True)

    def preflight(self) -> list[float]:
        path = self.output / "preflight.json"
        if path.is_file():
            return read_json(path)["pilot_seconds"]
        self.progress("preflight")
        scene = self.scenes["pilot"][0]
        sample, _ = self.get_input(scene)
        reference = self.runtime.predict(sample)
        trace = Trace(self.runtime.model)
        with trace.active():
            repeated = self.runtime.predict(sample)
        torch.testing.assert_close(reference, repeated, atol=TOLERANCE, rtol=0)
        scheduler = self.runtime.schedule
        steps = scheduler.timesteps(sample, scheduler.selected)
        torch.testing.assert_close(steps[:, :40], torch.zeros_like(steps[:, :40]))
        if steps.shape != (3, 120) or steps[:, 40:].eq(0).any():
            raise ValueError("wrong layout for the I2V timestep mask")
        before = {key: tensor_digest(value) for key, value in self.runtime.bank.original.items()}
        with self.runtime.bank.apply(next(c for c in PILOT_CONDITIONS if c.bits == 3)):
            quantized = self.runtime.predict(sample)
        if torch.equal(reference, quantized):
            raise ValueError("W3 smoke did not change the prediction")
        self.runtime.bank.assert_restored()
        restored = {key: tensor_digest(value) for key, value in self.runtime.bank.original.items()}
        if restored != before:
            raise ValueError("FFN reference weights changed during smoke")
        parameters = dict(self.runtime.model.named_parameters())
        if any(parameters[name].data_ptr() != pointer for name, pointer in self.non_ffn.items()):
            raise ValueError("non-FFN parameter changed storage")
        torch.testing.assert_close(self.runtime.predict(sample), reference, atol=TOLERANCE, rtol=0)
        self.measure_matrix("pilot", PILOT_CONDITIONS, "pilot")
        pilot_seconds = [self.recorded(s, c)["elapsed_seconds"]
                         for c in PILOT_CONDITIONS for s in self.scenes["pilot"]]
        freeze_json(path, {"state": "passed", "pilot_seconds": pilot_seconds, "trace_points": len(trace.tensors),
                           "target_matrices": len(self.runtime.bank.modules),
                           "ffn_restore_sha256": json_digest(sorted(before.items())),
                           "max_repeat_error": float((reference - repeated).abs().max()),
                           "timestep_mask_shape": list(steps.shape),
                           "versions": {name: version(name) for name in ("diffusers", "torch", "transformers")}})
        return pilot_seconds

    @staticmethod
    def trace_scenes(cohort: tuple[Scene, ...]) -> tuple[Scene, ...]:
        return tuple(scene for scene in cohort if int(scene.id.rsplit("-", 1)[1]) < 4)

    def confirm_endpoints(self) -> None:
        cohort = self.scenes["confirm"]
        traced = set(self.trace_scenes(cohort))
        for index, scene in enumerate(cohort, 1):
            self.progress("confirm_endpoints", scene=scene.id, index=index, total=len(cohort))
            if all(self.recorded(scene, c) is not None for c in ENDPOINTS):
                continue
            reference_trace = Trace(self.runtime.model) if scene in traced else None
            if reference_trace is not None and self.recorded(scene, REFERENCE) is not None:
                with reference_trace.active():
                    self.runtime.predict(self.get_input(scene)[0])
            self.measure(scene, REFERENCE, reference_trace)
            for condition in ENDPOINTS[1:]:
                trace = Trace(self.runtime.model, reference_trace) if reference_trace is not None else None
                self.measure(scene, condition, trace)
            print(f"confirm_endpoints {index}/{len(cohort)} {scene.id}", flush=True)
        for condition in ENDPOINTS:
            self.mark("confirm", condition)

    def run_trajectory(self) -> None:
        cohort = self.trace_scenes(self.scenes["confirm"])
        records = self.output / "trajectory"
        for index, scene in enumerate(cohort, 1):
            self.progress("trajectory", scene=scene.id, index=index, total=len(cohort))
            path = records / f"{scene.id}.json"
            identity = self.row_identity(scene, REFERENCE)
            if path.is_file():
                if read_json(path)["identity"] != identity:
                    raise ValueError(f"trajectory identity changed: {path}")
                continue
            self.check_time()
            sample, _ = self.get_input(scene)
            reference = self.runtime.trajectory(sample)
            series = {}
            for condition in PILOT_CONDITIONS[1:]:
                with self.runtime.bank.apply(condition):
                    trajectory = self.runtime.trajectory(sample)
                series[condition.name] = [float(squared_error(value, expected)[0])
                                          for value, expected in zip(trajectory, reference, strict=True)]
            if not all(math.isfinite(point) for values in series.values() for point in values):
                raise ArithmeticError("non-finite trajectory error")
            atomic_json(path, {"identity": identity, "future_latent_mse": series})

    def execute(self, stage: str) -> None:
        self.setup()
        self.prepare(("pilot",) if stage == "preflight" else ("pilot", "discovery"))
        self.load_runtime()
        pilot = self.preflight()
        if stage == "preflight":
            return
        publish(self.output)
        self.prepare(("confirm",))
        plan_path = self.output / "work_plan.json"
        if plan_path.is_file():
            plan = read_json(plan_path)
        else:
            plan = select_work(self.deadline - self.reserve - time.time(), pilot)
            plan = freeze_json(plan_path, plan)
        lock_path = self.output / "confirmation_lock.json"
        lock = read_json(lock_path) if lock_path.is_file() else self.lock_confirmation(plan, lock_path)
        if lock["run_sha256"] != self.run_digest:
            raise ValueError("confirmation lock belongs to another experiment")
        confirm = confirmation_conditions(lock["ranks"], lock["tier"])
        extra = coverage_conditions(lock["ranks"]) if lock["coverage"] else ()
        self.confirm_endpoints()
        publish(self.output)
        self.measure_matrix("confirm", confirm, "confirm_recovery_and_allocation")
        if lock["trajectory"]:
            self.run_trajectory()
        self.measure_matrix("confirm", extra, "confirm_coverage")
        self.runtime.bank.assert_restored()

    def lock_confirmation(self, plan: dict, path: Path) -> dict:
        # Keep enough measured wall time for the nearest downstream milestone
        # even if early estimates understate runtime variation.
        per_scene = plan["seconds_per_scene_condition"]
        stop_before = self.deadline - self.reserve - per_scene * len(ENDPOINTS) * len(self.scenes["confirm"])
        layers = tuple(plan["layers"])
        tier = "endpoints"
        try:
            self.measure_matrix("discovery", ENDPOINTS, "discovery_endpoints", until=stop_before)
            if layers:
                self.measure_matrix("discovery", scan_conditions(FALLBACK_LAYERS), "six_layer_scan", until=stop_before)
                tier = "six"
            if plan["tier"] == "full":
                additional = tuple(i for i in layers if i not in FALLBACK_LAYERS)
                self.measure_matrix("discovery", scan_conditions(additional), "full_layer_scan", until=stop_before)
                tier = "full"
        except DiscoveryWindowExpired:
            print(f"reserved holdout window reached; locking {tier} discovery tier", flush=True)
        completed_layers = {"full": LAYERS, "six": FALLBACK_LAYERS, "endpoints": ()}[tier]
        ranks = rank_layers(self.output, completed_layers) if completed_layers else {}
        confirm = confirmation_conditions(ranks, tier)
        add_coverage = tier == "full" and plan["coverage"]
        extra = coverage_conditions(ranks) if add_coverage else ()
        return freeze_json(path, {
            "run_sha256": self.run_digest, "tier": tier, "ranks": ranks, "primary_tests": FORMAL_MAIN,
            "endpoints": [c.record() for c in ENDPOINTS], "confirmation": [c.record() for c in confirm],
            "coverage": [c.record() for c in extra], "trajectory": plan["trajectory"],
        })


def main() -> int:
    parser = argparse.ArgumentParser(description="Wan 5B CPU FFN weight quantization and paired confirmation")
    parser.add_argument("--stage", choices=("all", "preflight", "report"), default="all")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--deadline-hours", type=float, default=DEFAULT_HOURS)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.threads < 1 or not 0 < args.deadline_hours <= DEFAULT_HOURS:
        parser.error("threads must be positive and deadline-hours must be in (0, 120]")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".writer.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"another writer holds {output}")
        if args.stage == "report":
            publish(output)
            return 0
        if version("diffusers") != DIFFUSERS:
            parser.error(f"install diffusers=={DIFFUSERS} in the experiment environment")
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
        run = Run(output, args.threads, args.deadline_hours, resume=args.resume, offline=args.offline)
        state, omission = "preflight_passed" if args.stage == "preflight" else "complete", None
        try:
            run.execute(args.stage)
        except (BudgetExpired, KeyboardInterrupt) as error:
            state, omission = "partial", str(error) or "interrupted"
        except Exception as error:
            run.progress(run.stage, state="failed", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            del run.runtime
            gc.collect()
        run.progress("report", state=state, omission=omission)
        publish(output)
        return 0 if state != "partial" else 2


if __name__ == "__main__":
    raise SystemExit(main())
