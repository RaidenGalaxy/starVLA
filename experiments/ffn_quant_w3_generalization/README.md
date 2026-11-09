# Qwen W3/W4 RTN: six-task paired NLL curves

Run from the repository root with the existing frozen CPU environment:

```bash
.venv/bin/python -u -m experiments.ffn_quant_w3_generalization.run_cpu_protocol \
  --stage all --threads 16 --total-hours 360 --reserve-hours 24 --resume
```

The default output is `outputs/ffn_quant_w3_generalization_v1/`. Stages are
`audit`, `confirm`, `sweep`, `analyze`, `report`, and `all`. A single writer lock
protects the run. Use `--resume` for every subsequent invocation: the absolute
360-hour deadline never resets. Inference stops at cooperative boundaries to
preserve 24 hours for analysis and delivery. An in-flight forward is not hard
interrupted. Budget stops produce an explicitly partial report whenever the
original total deadline still permits analysis; an incomplete full run exits 2.

The two original Qwen2.5-VL checkpoints (3B/36 layers, 7B/28 layers), tokenizer,
processor, dependencies and pixel protocol are content-addressed against the
completed W4 generalization audit. All historical files remain read-only.
No downloads, training, activation quantization or answer generation are used.

W3 and W4 use the original asymmetric RTN implementation, group size 128,
gamma 1, switching gate/up/down together. All other weights retain checkpoint
values. BF16 checkpoint values are widened to FP32 for CPU fake-quant compute.
There is no native low-bit memory/speed claim. Every condition/cache unit binds
model, bit width, complete layer mask, input tensors, code, and compute backend.

The original **W4 sensitivity order is frozen** for both bit widths. Each model
has sensitive-first and sensitive-protected nested curves: 37 points for 3B,
29 for 7B; shared reference/full-quant endpoints yield 72/56 distinct conditions
per width. Confirmation uses q=0,L/4,L/2,3L/4,L-1,L: 10 distinct masks per width.
Random controls use PCG64 seeds 42/43/44 at 25/50/75% coverage. They are deferred
first if the observed forecast would consume the analysis reserve.

| Cohort | ChartQA | GQA | DocVQA | TextVQA | ScienceQA | MMMU | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| screen64 | 16 | 16 | 8 | 8 | 8 | 8 | 64 |
| confirm320 | 64 | 64 | 48 | 48 | 48 | 48 | 320 |

All sample IDs/prompts/targets/images are reused exactly. `pilot12` takes two
fixed screen samples per task and evaluates reference/full-W4/full-W3 on both
models. The old four-task screen includes historical ranking samples. Every
confirmation result is labeled **historically reused paired confirmation**.
ChartQA training images were used for historical calibration.

Images are compared after RGB decoding. Shared-image connected components
(including multi-image questions) form the paired resampling unit; the original
two TextVQA confirmation questions sharing an image are retained together.
Screen/confirmation overlaps and all cluster counts are recorded.

Historical imports require completed-stage manifests, per-row checksums,
checkpoint/runtime/code identities, exact live input/target-token checks and
live loss sentinels. 9,024 W4 token-resolved records are eligible in the current
repository. Scalar-only 3B records are remeasured; the old W3 endpoint is also a
scalar reproduction oracle. Expected new model forwards: 21,696 plus live audit
passes. The schedule is updated from measured six-task pilot times.

New/imported records retain target token IDs, causal positions, individual
losses and the historical FP32 per-token-then-sum reduction. Aggregation uses
high-precision sample-total sums divided by target-token counts. Six-task
token-weighted and task-equal summaries are separately labeled.

Statistics use 10,000 paired, dataset-stratified image-cluster bootstrap draws
and cluster sign flips. The 24 full-W3 vs reference/W4 endpoint comparisons
form one Holm family; the 48 W3 allocation comparisons form a separate family.
Partial reports retain the full registered family sizes. Spearman curves,
paired W3-W4 differences, local increments and random controls are exploratory.
Curve points and random seeds are not independent sample units. Constant
correlations are undefined, with invalid replicate counts reported.

Coverage c is the fraction of FFN weights quantized. Theoretical BF16 weight
saving is `(16-b)/16*c`; compression factor is `16/(16*(1-c)+b*c)`. Full W3 saves
81.25% (5.33x), full W4 75% (4x), excluding metadata and non-FFN weights.

Deliverables include focus panels for ChartQA/GQA, all-six-task SVG/PNG figures,
absolute NLL, savings, delta NLL, W3-W4 differences, confirmation, marginal
increments, W4 detail views and random ranges; CSVs, Chinese findings/report,
verification, and a checksummed sample archive. Missing task cells remain blank.
Bootstrap distributions are independently checked via cluster aggregation;
Spearman ranks and randomization tails have independent arithmetic oracles.

Monitor `status.json`, `schedule.json`, and the launch log in the output root.
The terminal state is `complete`, `partial`, `budget_exhausted`, or `failed`;
only `complete` indicates the entire registered matrix and random controls.

```bash
.venv/bin/python -m pytest -q experiments/ffn_quant_w3_generalization/tests
.venv/bin/ruff check experiments/ffn_quant_w3_generalization
```
