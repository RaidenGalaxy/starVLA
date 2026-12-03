# Qwen W3 RTN allocation reversal

Run from the repository root with the existing CPU environment.

```bash
.venv/bin/python -u -m experiments.ffn_quant_w3_rootcause.run_cpu_protocol --stage all
```

Use `--resume` with the original arguments to continue a stopped run. The
260-hour default deadline is persistent and applies at measurement boundaries.
One writer owns an output directory. `--stage prepare` validates just the
manifests, `--stage audit` runs the live historical replay, and
`--stage replicate` runs the complete independent replication through the
preregistered gate. A later `--stage all --resume` continues from those stages.

## Inputs and registration

The original W3/W4 audit pins both Qwen2.5 checkpoints and the historical W4
rankings. Each checkpoint is loaded into CPU FP32 from BF16 checkpoint values.
Replay requires exact input and mask identities. Historical per-token losses
and the direct-weight logit parity check use a 1e-5 absolute FP32 tolerance.
Only decoder FFN weights change. All unpatched low-bit paths use asymmetric
RTN g128 and whole-layer gate/up/down switches. Coverage is the fraction of
FFN parameters quantized. At 50% coverage, theoretical weight savings are
40.625% for W3 and 37.5% for W4 before metadata.

The frozen GQA Test-Dev Balanced parquet and local DocVQA/TextVQA validation
TSVs supply new images. Selection is deterministic, uses one question per
decoded RGB image, and excludes the images and question IDs in the previous
experiments' active evaluation, discovery and calibration manifests.
Discovery has 24 GQA and 24 DocVQA images. Confirmation has 192 GQA, 128 DocVQA,
and 96 TextVQA images. The first reference is the teacher target and the
full reference list is used for DocVQA generation scoring.

The primary 7B contrast is protection minus first quantization at 50% W3.
The GQA and DocVQA pair is one Holm family. A reproduced effect has a point
estimate of at least 0.05 nats/token and adjusted p below 0.05. Within-dataset
tests use 10,000 paired image bootstrap and two-sided sign-flip draws.
Cross-dataset differences resample both cohorts separately. Cross-checkpoint
differences resample the same images and use each checkpoint's token counts.
Secondary intervals are descriptive. Greedy QA uses a 32-token limit.
Its equivalence margin is ±5 scoring points and the paired interval is 90%.
Scored NLL uses the historical FP32 cross entropy. First-token logit
diagnostics cross-check normalization in FP64 and record the difference
between FP64 negative log probability and the scored FP32 loss.

## Conditional experiments

If either primary result passes the gate, the runner evaluates all 28
decoder layers at both W3 and W4 on a reference background and an all-low-bit
background. Ranking pools GQA and DocVQA with equal task weight. Allocation
uses the restoration ranking and compares legacy W4, fresh W4 and fresh W3
orders at a fixed W3 budget, with PCG64 seeds 42, 43 and 44 as controls.
Masks already measured in the replication stage reuse those rows.
A ranked allocation is materially explanatory when its
recovery interval excludes zero and its point estimate recovers at least
half of the original positive gap.

The layer factorial selects one layer on either side of the historical
50% allocation by the largest directional rank changes. On two 13-layer
backgrounds it crosses the two layers, so the central swap preserves the
14-layer budget. It uses 48 ID-hash-selected confirmation images per task.
An interaction interval excluding zero triggers gate/up/down restoration and
residual tracing on a separate set of 24 images from each eligible task.
Coverage follow-ups run at 25% and 75% for the tasks passing the primary gate.

The GQA swap diagnostic uses up to 32 reciprocal, exact vision-token-count
image pairs with different annotated answers. It blocks resampling by the
reciprocal pair. The GQA–TextVQA standardization uses one-to-one common-support
matching on exact answer length, a 0.5 nats/token reference-loss caliper, and
a 25% vision-token ratio caliper. Groups with fewer than eight images
have insufficient coverage for an effect estimate.

Replication on both primary tasks triggers a Qwen2-VL-7B-Instruct
comparison with its own fresh W4 restoration ranking. The runner downloads
the pinned official checkpoint if it is missing. A supplied
`--comparison-model /absolute/path` is fingerprinted separately.

## Outputs

The default directory is `outputs/ffn_quant_w3_rootcause_v1`.
`status.json` tracks progress and `schedule.json` holds timing estimates as
pilot rows finish. `report/report_zh.md`, `report/results.json` and
`report/contrasts.csv` update after completed stages. The checksum manifest
links to per-stage sample checksums. Manifest images, precise intervention
masks, teacher-forced losses, logits diagnostics and generated text are
available in the run directory.

```bash
.venv/bin/python -m pytest -q experiments/ffn_quant_w3_rootcause/tests
.venv/bin/ruff check experiments/ffn_quant_w3_rootcause
```
