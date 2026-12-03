#!/usr/bin/env python3
"""Check actual streaming SimdPE commit and state on RTL and zero-delay N7 gates."""
import argparse
import csv
import itertools
import json
import random
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from pe_cost_variants import CURRENT, PE

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from build import verified_snapshot_paths
from simd_eval.technology import authenticate, digest, local_manifest
from simd_eval.reference import Format, WIDTHS, operate, pack, to_bits
from synopsys import require_stage

BENCH = ROOT / "scripts/pe_cost/stream_bench.sv"


@dataclass(frozen=True)
class Request:
    fmt: Format
    ctx: int
    clear: bool
    mask: int
    a: int
    b: int


def cases(formats):
    rng = random.Random(229507)
    rows = []
    groups = {}
    previous = {}

    def emit(group, reason, request=None, reset=False, seed=None):
        rows.append((group, reason, request, reset, seed))
        if reset:
            previous.clear()

    def make(fmt, ctx, number, clear=None):
        w = WIDTHS[fmt]
        lanes = 64 // w
        masked = (0, (1 << lanes) - 1, 1, rng.getrandbits(lanes))
        mask = masked[number % len(masked)]
        values = (-2, -1, 0, 1, 2)
        if fmt < Format.F4:
            a = rng.getrandbits(w)
            vector = [rng.getrandbits(w) for _ in range(lanes)]
        else:
            a = to_bits(rng.choice(values), fmt)
            vector = [to_bits(rng.choice(values), fmt) for _ in range(lanes)]
            if fmt in (Format.F16, Format.BF16, Format.F32) and number % 17 == 5:
                # Infinity times a masked or active zero exercises FP status.
                a = {Format.F16: 0x7c00, Format.BF16: 0x7f80, Format.F32: 0x7f800000}[fmt]
                vector[0] = 0
        return Request(fmt, ctx, previous.get(ctx) != fmt if clear is None else clear,
                       mask, a, pack(vector, w))

    def issue(group, req):
        emit(group, "issue", req)
        previous[req.ctx] = req.fmt

    for _ in range(4):
        emit("startup", "reset", reset=True)

    def run(group, offered, contexts, artificial_bubbles=False):
        groups[group] = contexts
        ready_at = [0] * 16
        for index, fmt in enumerate(offered):
            ctx = index % contexts
            if artificial_bubbles and index % 13 == 0:
                emit(group, "input_empty")
            while len(rows) < ready_at[ctx]:
                emit(group, "feedback_wait")
            issue(group, make(fmt, ctx, index))
            ready_at[ctx] = len(rows) + 3
        for _ in range(19):
            emit(group, "drain_readback")

    for fmt in formats:
        run(f"continuous_{fmt.name}", [fmt] * 96, 16)
    ordered_pairs = list(itertools.product(formats, repeat=2))
    offered = [fmt for pair in ordered_pairs for fmt in pair]
    for contexts in (1, 2, 3, 4, 16):
        run(f"rotate_{contexts}", offered * 2, contexts)
    run("random_with_input_bubbles", [rng.choice(formats) for _ in range(600)], 16, True)

    if Format.I32 in formats:
        emit("int_overflow", "seed", seed=(0, (1 << 79) - 1, 0))
        for _ in range(3):
            emit("int_overflow", "seed_settle")
        issue("int_overflow", Request(Format.I32, 0, False, 1, 1, 1))
        for _ in range(19):
            emit("int_overflow", "drain_readback")
    for phase in range(3):
        for j in range(phase + 1):
            issue("reset_inflight", make(formats[j % len(formats)], j, 93 + j, True))
        emit("reset_inflight", "reset", reset=True)
        for _ in range(20):
            emit("reset_inflight", "verify_no_commit")
    run("after_reset", [rng.choice(formats) for _ in range(128)], 4)
    return rows, groups


def write_trace(rows, latency, out):
    banks = [0] * 16
    flags = [0] * 16
    inflight = {}
    oracle = []
    stimuli = []
    for cycle, (group, reason, req, reset, seed) in enumerate(rows):
        pending_before_reset = len(inflight)
        due = inflight.pop(cycle, None)
        if reset:
            banks = [0] * 16
            flags = [0] * 16
            inflight.clear()
            due = None
        if req:
            w = WIDTHS[req.fmt]
            broadcast = pack([req.a] * (64 // w), w)
            result = operate(broadcast, req.b, 0 if req.clear else banks[req.ctx], req.fmt, mask=req.mask)
            inflight[cycle + latency] = (req, result, cycle)
            if req.clear:
                flags[req.ctx] = 0
        if due:
            retiring, (data, exception, overflow), _ = due
            banks[retiring.ctx] = data
            flags[retiring.ctx] |= exception
        if seed:
            ctx, seed_data, seed_flags = seed
            banks[ctx] = seed_data
            flags[ctx] = seed_flags
        read_ctx = due[0].ctx if due else cycle % 16
        pending = sum(1 << item[0].ctx for item in inflight.values())
        ctx, seed_data, seed_flags = seed or (0, 0, 0)
        args = (int(req.fmt), req.ctx, int(req.clear), f"{req.mask:x}", f"{req.a:x}", f"{req.b:x}") if req else (0,) * 6
        stimuli.append(" ".join(map(str, (cycle, int(reset), int(req is not None), *args,
                       read_ctx, int(seed is not None), ctx, f"{seed_data:x}", f"{seed_flags:x}"))))
        oracle.append((group, reason, req, reset, due, read_ctx, pending, banks[read_ctx],
                       flags[read_ctx], pending_before_reset if reset else 0,
                       "".join(str(int(cycle + k in inflight)) for k in range(latency, 0, -1))))
    out.write_text("\n".join(stimuli) + "\n")
    return oracle


def compile_sim(snapshot, out, mode):
    identity = json.loads((snapshot / "build_identity.json").read_text())
    inputs = verified_snapshot_paths(snapshot, identity)
    cfg = ["-full64", "-sverilog", "-timescale=1ps/1fs", "-debug_access+all", "-top", "PeCostStreamBench"]
    if identity.get("streaming_pe_pipeline", "").startswith("four_stage"):
        cfg += ["+define+PE_FOUR_STAGE"]
    if mode == "gls":
        require_stage(snapshot / "synthesis.json")
        manifest = local_manifest()
        views = manifest["standard_cells"]["views"]["vlg"]
        library = authenticate(views[manifest["profile"]["family"] + ".v"])
        sources = [snapshot / "synth.v", library]
        cfg += ["+delay_mode_zero", "+nospecify", "+notimingcheck"]
    else:
        sources = [snapshot / "inputs/fpnew_pkg.sv", *[p for p in inputs if p.name != "fpnew_pkg.sv"]]
        cfg += ["+incdir+" + str(snapshot / "inputs")]
    with (out / "compile.log").open("w") as log:
        subprocess.run(["vcs", *cfg, "-o", "simv", str(BENCH), *map(str, sources)], cwd=out,
                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1200)
    return identity


def read_sim(path):
    tables = {name: {} for name in ("PRE", "POST", "SELECT", "VALIDS")}
    for line in path.read_text().splitlines():
        fields = line.split()
        if fields and fields[0] in tables:
            table = tables[fields[0]]
            cycle = int(fields[1])
            if cycle in table:
                raise AssertionError(f"duplicate trace row {cycle}")
            table[cycle] = fields[2:]
    if "PE_COST_STREAM_COMPLETE" not in path.read_text():
        raise AssertionError("simulator failed to finish trace")
    return (tables[k] for k in ("PRE", "POST", "SELECT", "VALIDS"))


def compare(oracle, pre, post, select, valids, groups, path):
    if pre.keys() != set(range(len(oracle))) or post.keys() != pre.keys():
        raise AssertionError("trace cycle set differs from stimulus")
    if (select and select.keys() != pre.keys()) or (valids and valids.keys() != pre.keys()):
        raise AssertionError("incomplete stage trace")
    stats = {group: dict(issues=[], commits=[], feedback_wait=0, input_empty=0) for group in groups}
    records = []
    pairs = set()
    last = None
    fp_flags = overflow_events = reset_discarded = 0
    for cycle, (group, reason, req, reset, due, read_ctx, pending, data, flags, flushed, valid_pipe) in enumerate(oracle):
        v, raw_data, raw_flags, raw_overflow = pre[cycle]
        if not reset and v != str(int(due is not None)):
            raise AssertionError(f"cycle {cycle} {group}: E4 valid {v}, expected {bool(due)}")
        if valids and valids[cycle] != [valid_pipe]:
            raise AssertionError(f"cycle {cycle}: actual E1/E2/E3 valid {valids[cycle]} != {valid_pipe}")
        if due:
            ret, values, issue = due
            if select and int(select[cycle][0], 16) != 1 << ret.ctx:
                raise AssertionError(f"cycle {cycle}: expected one E4 write select for ctx {ret.ctx}")
            actual = tuple(int(v, 16) for v in (raw_data, raw_flags, raw_overflow))
            if actual != values:
                raise AssertionError(f"cycle {cycle} {group} {ret}: E4 payload {actual} != {values}")
            fp_flags += int(actual[1] != 0)
            overflow_events += int(actual[2] != 0)
            if group in stats:
                stats[group]["commits"].append(cycle)
        if tuple(int(v, 16) for v in post[cycle]) != (pending, data, flags):
            raise AssertionError(f"cycle {cycle} {group}: live context {read_ctx} {post[cycle]} "
                                 f"!= {(hex(pending), hex(data), hex(flags))}")
        if group in stats:
            if req:
                stats[group]["issues"].append(cycle)
            if reason in ("feedback_wait", "input_empty"):
                stats[group][reason] += 1
        if group == "rotate_16" and req and last and last[0] == cycle - 1:
            pairs.add((last[1], req.fmt))
        last = (cycle, req.fmt) if req and group == "rotate_16" else None
        reset_discarded += flushed
        records.append((cycle, group, reason, req.fmt.name if req else "", req.ctx if req else "",
                        due[2] if due else "", due[0].ctx if due else "", read_ctx,
                        f"{pending:04x}", f"{data:0128x}", f"{flags:02x}",
                        select[cycle][0] if select else "", valids[cycle][0] if valids else ""))
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("cycle", "group", "reason", "issue_format", "issue_ctx", "commit_issue_cycle",
                         "commit_ctx", "read_ctx", "actual_pending", "actual_read_C", "actual_read_flags",
                         "actual_write_onehot", "actual_E1_E2_E3_valid"))
        writer.writerows(records)
    for group, row in stats.items():
        cycles = row.pop("issues")
        commits = row.pop("commits")
        if len(cycles) != len(commits):
            raise AssertionError(f"{group}: drops or duplicate commits")
        gaps = sorted({v - u for u, v in itertools.pairwise(cycles)})
        if group.startswith(("rotate_", "continuous_")):
            n = groups[group]
            expected = [4] if n == 1 else [1, 5 - n] if n < 4 else [1]
            if gaps != expected:
                raise AssertionError(f"{group}: issue gaps {gaps}, expected {expected}")
        row.update(issues=len(cycles), commits=len(commits), issue_gaps=gaps,
                   commit_gaps=sorted({v - u for u, v in itertools.pairwise(commits)}),
                   cycles_between_first_and_last_commit=commits[-1] - commits[0] + 1)
    return dict(cycles=len(oracle), groups=stats, adjacent_format_pairs=len(pairs),
                tracked_resets_discarded=reset_discarded, fp_exception_vectors=fp_flags,
                integer_overflow_vectors=overflow_events,
                unexplained_retirement_bubbles=0, actual_context_readback_checked=True,
                actual_write_select_checked=bool(select), actual_stage_valids_checked=bool(valids))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=CURRENT / PE / "synth")
    parser.add_argument("--mode", choices=("rtl", "gls"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--f2", action="store_true")
    args = parser.parse_args()
    snapshot, out = args.snapshot.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    identity = compile_sim(snapshot, out, args.mode)
    formats = tuple(Format[name] for name in identity["formats"])
    latency = 2 if args.f2 else 3
    rows, groups = cases(formats)
    trace = out / "stimulus.txt"
    oracle = write_trace(rows, latency, trace)
    log = out / "simulation.log"
    with log.open("w") as file:
        subprocess.run([str(out / "simv"), f"+trace={trace}"], cwd=out,
                       stdout=file, stderr=subprocess.STDOUT, check=True, timeout=1200)
    result = compare(oracle, *read_sim(log), groups, out / "cycles.csv")
    if result["adjacent_format_pairs"] != len(formats) ** 2:
        raise AssertionError("missing adjacent format pair")
    result.update(passed=True, mode=args.mode, formats=[fmt.name for fmt in formats],
                  accept_to_commit_edges=latency, feedback_interval=4,
                  structural_stalls=0, rtl_sha256=identity["rtl_sha256"],
                  mapped_netlist_sha256=digest(snapshot / "synth.v") if args.mode == "gls" else None,
                  testbench_sha256=digest(BENCH), stimuli_sha256=digest(trace),
                  simulator_sha256=digest(out / "simv"), simulation_log_sha256=digest(log))
    (out / "throughput.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "groups"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
