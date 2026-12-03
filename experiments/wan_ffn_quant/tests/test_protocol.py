import numpy as np
import pytest
import torch

from experiments.infinitevl_quant.progress import atomic_json, json_digest
from experiments.infinitevl_quant.quantization import quantize_weight
from experiments.wan_ffn_quant import run_cpu_protocol
from experiments.wan_ffn_quant.design import (
    ENDPOINTS,
    FALLBACK_LAYERS,
    LAYERS,
    REFERENCE,
    SPLIT_SIZES,
    confirmation_conditions,
    render_scene,
    scan_conditions,
    scenes,
)
from experiments.wan_ffn_quant.report import differences, order_agreement, paired_statistics, publish
from experiments.wan_ffn_quant.run_cpu_protocol import Run, freeze_json, select_work
from experiments.wan_ffn_quant.runtime import (
    GROUP_SIZE,
    LATENT_SHAPE,
    Encoder,
    InputCache,
    NoiseSchedule,
    Runtime,
    Trace,
    WeightBank,
    condition_input,
    tensor_digest,
)


def test_scene_cohorts_are_balanced_disjoint_and_deterministic():
    cohorts = scenes()
    all_scenes = [s for cohort in cohorts.values() for s in cohort]
    assert len({s.id for s in all_scenes}) == sum(SPLIT_SIZES.values())
    assert len({s.noise_seed for s in all_scenes}) == len(all_scenes)
    for split, cohort in cohorts.items():
        assert len(cohort) == SPLIT_SIZES[split]
        assert sum(s.family == "layout" for s in cohort) == len(cohort) // 2
        for scene in cohort:
            frames, prompt, labels = render_scene(scene)
            assert frames.shape == (9, 160, 256, 3)
            assert np.array_equal(frames, render_scene(scene)[0])
            assert labels["relation_or_direction"] in prompt
            if scene.family == "layout":
                assert np.array_equal(frames[0], frames[-1])
            else:
                assert len(set(labels["circle_x"])) == 9


def test_scan_masks_and_equal_budget():
    conditions = scan_conditions(FALLBACK_LAYERS)
    assert len(conditions) == 24
    for isolated, restore in zip(conditions[::2], conditions[1::2], strict=True):
        assert set(isolated.layers).isdisjoint(restore.layers)
        assert set(isolated.layers) | set(restore.layers) == set(LAYERS)
    ranked = {"w3_restore": {"pooled": LAYERS}, "w4_restore": {"pooled": LAYERS[::-1]}}
    full = confirmation_conditions(ranked, "full")
    assert len(full) == 15
    assert all(len(c.layers) == 15 and c.bits == 3 for c in full if c.name.startswith("mix15"))
    assert len(confirmation_conditions(ranked, "six")) == 10


def test_frontier_uses_only_timing_and_protects_endpoints():
    assert select_work(400_000, [10.0, 11.0])["tier"] == "full"
    assert select_work(16_000, [10.0, 11.0])["tier"] == "six"
    assert select_work(100, [10.0, 11.0])["tier"] == "endpoints"
    assert not select_work(100, [10.0, 11.0])["trajectory"]
    with pytest.raises(ValueError, match="positive"):
        select_work(1000, [0.0, 0.0])


def test_first_frame_mask_noising_and_flow_target():
    scheduler = object.__new__(NoiseSchedule)
    scheduler.steps = (250, 500, 750)
    scheduler.sigmas = (0.25, 0.5, 0.75)
    clean = torch.ones(1, 48, 3, 10, 16)
    noise = torch.full_like(clean, 3)
    condition = torch.full_like(clean[:, :, :1], -1)
    sample = {"clean": clean, "noise": noise, "condition": condition}
    z = scheduler.noisy(sample, (0, 1, 2))
    t = scheduler.timesteps(sample, (0, 1, 2))
    assert t.shape == (3, 120)
    assert torch.count_nonzero(t[:, :40]) == 0
    assert t[:, 40].tolist() == [250, 500, 750]
    mixed = condition_input(z, condition)
    assert mixed[:, 0, 0, 0, 0].tolist() == [-1, -1, -1]
    assert mixed[:, 0, 1, 0, 0].tolist() == [1.5, 2.0, 2.5]


def test_tiny_wan_forward_trace_and_exact_weight_restore(tmp_path, monkeypatch):
    diffusers = pytest.importorskip("diffusers")
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = diffusers.WanTransformer3DModel(
            num_layers=2, num_attention_heads=4, attention_head_dim=36,
            in_channels=48, out_channels=48, text_dim=24, freq_dim=16, ffn_dim=256,
        ).eval()
        bank = WeightBank(model, expected_layers=2, hidden=144, inner=256)
        bank.prepare(3)
        c = next(c for c in scan_conditions((0,)) if c.name == "w3_isolated_00")
        x = torch.randn(1, 48, 3, 10, 16)
        text = torch.randn(1, 16, 24)
        times = torch.full((1, 120), 250)
        reference_trace = Trace(model)
        with torch.inference_mode(), reference_trace.active():
            reference = model(x, times, text).sample
        original = bank.original[0, "input"].clone()
        expected = quantize_weight(original, bits=3, group_size=GROUP_SIZE, zero_point=True).dequantized
        trace = Trace(model, reference_trace)
        with torch.inference_mode(), bank.apply(c), trace.active():
            assert torch.equal(bank.modules[0, "input"].weight, expected)
            changed = model(x, times, text).sample
        assert not torch.equal(reference, changed)
        assert set(trace.errors) == {0, 1}
        assert trace.errors[0]["residual_write_future_mse"][0] > 0
        assert trace.errors[0]["local_gelu_future_mse"][0] > 0
        assert trace.errors[1]["local_residual_write_future_mse"][0] < 1e-10
        bank.assert_restored()
        assert torch.equal(bank.modules[0, "input"].weight, original)
        with pytest.raises(RuntimeError, match="interrupt"), bank.apply(c):
            raise RuntimeError("interrupt")
        bank.assert_restored()

        run = Run(tmp_path, 1, 1, resume=False, offline=True)
        run.runtime = object.__new__(Runtime)
        scheduler = object.__new__(NoiseSchedule)
        scheduler.steps = (250, 500, 750)
        scheduler.sigmas = (0.25, 0.5, 0.75)
        scheduler.selected = (0, 1, 2)
        run.runtime.model = model
        run.runtime.bank = bank
        run.runtime.schedule = scheduler
        run.model_digest = "tiny checkpoint"
        ffn_pointers = {value.data_ptr() for value in bank.original.values()}
        run.non_ffn = {name: value.data_ptr() for name, value in model.named_parameters()
                       if value.data_ptr() not in ffn_pointers}
        sample = {"clean": x, "condition": x[:, :, :1], "noise": torch.randn_like(x), "text": text}
        monkeypatch.setattr(run, "get_input", lambda scene: (sample, {"input_sha256": scene.id}))
        monkeypatch.setattr(run_cpu_protocol, "PILOT_CONDITIONS", (REFERENCE, c))

        timings = run.preflight()
        summary = run_cpu_protocol.read_json(tmp_path / "preflight.json")
        assert len(timings) == 2 * len(run.scenes["pilot"])
        assert summary["state"] == "passed"
        assert summary["ffn_restore_sha256"] == json_digest([
            (key, tensor_digest(value)) for key, value in sorted(bank.original.items())
        ])
        assert run.preflight() == timings
    finally:
        torch.set_num_threads(old_threads)


def test_tiny_wan_vae_and_text_create_a_reusable_i2v_sample(tmp_path):
    diffusers = pytest.importorskip("diffusers")
    transformers = pytest.importorskip("transformers")
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        encoder = object.__new__(Encoder)
        encoder.vae = diffusers.AutoencoderKLWan(
            base_dim=8, decoder_base_dim=8, dim_mult=[1, 2, 4, 4], z_dim=48, num_res_blocks=1,
            in_channels=12, out_channels=12, patch_size=2, is_residual=True,
        ).eval()
        encoder.mean = torch.zeros(1, 48, 1, 1, 1)
        encoder.std = torch.ones(1, 48, 1, 1, 1)
        encoder.text = transformers.UMT5EncoderModel(transformers.UMT5Config(
            vocab_size=32, d_model=16, d_kv=4, d_ff=32, num_layers=1, num_heads=4,
        )).eval()

        def tokenize(*_args, **_kwargs):
            ids = torch.zeros(1, 512, dtype=torch.long)
            ids[0, :3] = torch.tensor([2, 4, 1])
            return transformers.BatchEncoding({"input_ids": ids, "attention_mask": ids.ne(0).long()})

        encoder.tokenizer = tokenize
        scene = scenes()["pilot"][0]
        cache = InputCache(tmp_path, "tiny checkpoint")
        metadata = cache.prepare(scene, encoder)
        data, checked = cache.read(scene)
        assert checked == metadata
        assert data["clean"].shape == LATENT_SHAPE
        assert torch.equal(data["clean"][:, :, :1], data["condition"])
        assert data["text"].shape == (1, 512, 16)
        assert torch.count_nonzero(data["text"][:, 3:]) == 0
        assert torch.equal(data["noise"], encoder.encode(scene)[0]["noise"])
        (tmp_path / f"{scene.id}.safetensors").write_bytes(b"changed")
        with pytest.raises(ValueError, match="cached tensors changed"):
            cache.read(scene)
    finally:
        torch.set_num_threads(old_threads)


def test_pairing_rejects_changed_input_and_statistics_use_scenes():
    base = {"a": {"input_sha256": "a", "model_sha256": "m", "family": "layout", "flow_mse": [1, 2, 3]}}
    changed = {"a": base["a"] | {"flow_mse": [2, 4, 6]}}
    assert differences(changed, base).tolist() == [[1, 2, 3]]
    stat = paired_statistics(np.ones(32), ["layout"] * 16 + ["occlusion"] * 16, draws=1000)
    assert stat["difference"] == 1 and stat["ci95"] == [1, 1] and stat["scenes"] == 32
    changed["a"]["input_sha256"] = "different"
    with pytest.raises(ValueError, match="identity"):
        differences(changed, base)
    assert order_agreement([0, 7, 2], [2, 7, 0])["spearman"] == -1


def test_resume_preserves_registration_and_can_report_without_model(tmp_path):
    run = Run(tmp_path, 1, 1, resume=False, offline=True)
    assert Run(tmp_path, 1, 1, resume=True, offline=True).deadline == run.deadline
    with pytest.raises(ValueError, match="frozen record"):
        Run(tmp_path, 2, 1, resume=True, offline=True)
    freeze_json(tmp_path / "fixture.json", {"tuple": (1, 2)})
    assert freeze_json(tmp_path / "fixture.json", {"tuple": [1, 2]}) == {"tuple": [1, 2]}
    result = publish(tmp_path)
    assert result["missing_confirm_conditions"] == sorted(c.name for c in ENDPOINTS)
    assert result["exported_sigma_rows"] == 0
    assert (tmp_path / "report" / "manifest.json").is_file()


def test_completed_endpoint_export_and_corruption_detection(tmp_path):
    run = Run(tmp_path, 1, 1, resume=False, offline=True)
    run.progress("report", state="complete")
    model = {"model": "test fixture"}
    atomic_json(tmp_path / "model.json", model)
    atomic_json(tmp_path / "schedule.json", {"noise": [{"sigma": x} for x in (0.2, 0.5, 0.8)]})
    cohort = run.scenes["confirm"]
    for scene in cohort:
        atomic_json(tmp_path / "inputs" / f"{scene.id}.json", {"input_sha256": scene.id})
    for condition in ENDPOINTS:
        for scene in cohort:
            row = {"id": scene.id, "family": scene.family, "split": scene.split, "run_sha256": run.run_digest,
                   "input_sha256": scene.id, "model_sha256": json_digest(model), "condition": condition.name,
                   "mask_sha256": condition.mask_digest, "elapsed_seconds": 1, "trace": None,
                   "flow_mse": [float(condition.bits or 0)] * 3,
                   "reference_mse": [0.1] * 3, "reference_nmse": [0.2] * 3}
            atomic_json(run.sample_path(scene, condition), row)
        run.mark("confirm", condition)
    result = publish(tmp_path)
    assert result["primary_tests"]["w3_vs_w4"]["difference"] == -1
    assert result["exported_sigma_rows"] == len(cohort) * 7 * 3
    assert result["missing_confirm_conditions"] == []
    assert (tmp_path / "report" / "endpoint_projections.svg").is_file()
    run.sample_path(cohort[0], ENDPOINTS[0]).write_text("{}")
    with pytest.raises(ValueError, match="row changed after completion"):
        publish(tmp_path)
