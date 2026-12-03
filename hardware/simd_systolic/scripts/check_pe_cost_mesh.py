#!/usr/bin/env python3
"""Inject deliberate idle clocks at the streaming mesh boundary."""
import argparse
import json
import subprocess
from pathlib import Path

from pe_cost_variants import CURRENT, PE
from runtime import validated_build
from simd_eval.reference import Format, to_bits
from simd_eval.technology import digest


def check(build, out):
    guard, cap = validated_build(build)
    if cap["target"] != "array" or cap["streaming_pe_pipeline"] != "four_stage_norm":
        raise ValueError("Expected a four_stage_norm streaming mesh")
    pe = CURRENT / PE / "synth/inputs/SimdPE.sv"
    if digest(build / "inputs/SimdPE.sv") != digest(pe):
        raise ValueError("Array contains a different streaming PE")
    rows, cols = cap["rows"], cap["cols"]
    out.mkdir(parents=True, exist_ok=True)
    program = []
    expected = {}
    cycles = 0
    gaps = (1, 0, 2, 0, 4)
    for i in range(30):
        ctx = i % 4
        fmt = Format.I32 if ctx % 2 == 0 else Format.BF16
        a, b = (1, 2) if fmt == Format.I32 else (to_bits(1, fmt), to_bits(2, fmt))
        gap = gaps[i % len(gaps)]
        program += [f"W {gap}", f"T {i}"]
        cycles += gap
        expected[i] = cycles
        fields = [int(fmt), ctx, int(i < 4), i, 1, 1, *([0] * (cols - 1)),
                  f"{a:x}", *([0] * (rows - 1)), f"{b:x}", *([0] * (cols - 1))]
        program.append("I " + " ".join(map(str, fields)))
        cycles += 1
    program += ["D", *(f"R {ctx} 0 0 {ctx}" for ctx in range(4))]
    trace = out / "commands.txt"
    trace.write_text("\n".join(program) + "\n")
    log = out / "simulation.log"
    with log.open("w") as stream:
        subprocess.run([str(build / "sim"), str(trace)], stdout=stream, stderr=subprocess.STDOUT,
                       text=True, check=True, timeout=90)
    lines = [line.split() for line in log.read_text().splitlines()]
    observed = {int(tag): int(cycle) for _, tag, cycle, *_ in
                (line for line in lines if line[:1] == ["T"])}
    if expected != observed:
        raise AssertionError("The tested idle clocks did not reach the mesh boundary")
    for _, ctx, data, flags, _, macs, commits in (line for line in lines if line[:1] == ["R"]):
        ctx = int(ctx)
        value = 2 * len(range(ctx, len(expected), 4))
        if ctx % 2:
            value = to_bits(value, Format.F32)
        if (int(data, 16), int(flags), int(macs), int(commits)) != (value, 0, len(expected), len(expected) * cols):
            raise AssertionError("Mesh gaps lost a commit or corrupted final C")
    if sum(line[:1] == ["R"] for line in lines) != 4:
        raise AssertionError("Missing C readback")
    result = dict(passed=True, cycles_before_drain=cycles, injected_waves=len(expected),
                  input_empty_clocks=cycles - len(expected), feedback_wait_clocks=0,
                  rtl_sha256=cap["rtl_sha256"], pe_sha256=digest(pe),
                  trace_sha256=digest(trace), simulation_log_sha256=digest(log))
    (out / "mesh_throughput.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    check(args.build_dir.resolve(), args.out.resolve())
