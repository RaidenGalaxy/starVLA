#!/usr/bin/env python3
"""Separate TileSystem producer starvation and feedback waits from PE throughput."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from pe_cost_variants import CURRENT, PE, ROOT

sys.path.insert(0, str(ROOT / "python"))
from runtime import validated_build
from simd_eval.reference import Format, to_bits
from simd_eval.technology import digest


def check(build, out):
    guard, caps = validated_build(build)
    if (caps["target"], caps["rows"], caps["cols"], caps["streaming_pe_pipeline"]) != (
            "system", 2, 2, "four_stage_norm"):
        raise ValueError("Expected the 2x2 TileSystem with four_stage_norm")
    component = CURRENT / PE / "synth/inputs/SimdPE.sv"
    if digest(build / "inputs/SimdPE.sv") != digest(component):
        raise ValueError("TileSystem contains a different streaming PE body")
    out.mkdir(parents=True, exist_ok=True)
    k = 8
    result = []
    for core_ps in (1000, 16000):
        for contexts in (1, 2, 3, 4, 16):
            fmt = Format.I32 if contexts % 2 else Format.BF16
            a, b, c = ((1, 2, 2 * k) if fmt == Format.I32 else
                       (to_bits(1, fmt), to_bits(2, fmt), to_bits(2 * k, Format.F32)))
            case = out / f"core_{core_ps}_ctx_{contexts}"
            case.mkdir(exist_ok=True)
            stimuli = [f"L {bank} {i} {datum:032x}" for bank, datum in enumerate((a, b))
                       for i in range(contexts * k)]
            stimuli.extend((f"C {int(fmt)} {contexts} {k} 1 1 1 0 40", "D"))
            stimuli.extend(f"R {i} 0 0 {100+i}" for i in range(contexts))
            trace = case / "commands.txt"
            trace.write_text("\n".join(stimuli) + "\n")
            log_path = case / "simulation.log"
            with log_path.open("w") as log:
                subprocess.run([str(build / "sim"), str(trace), str(core_ps), "2000", "-",
                                str(case / "dram"), "0"], cwd=case, stdout=log,
                               stderr=subprocess.STDOUT, check=True, timeout=90)
            lines = [line.split() for line in log_path.read_text().splitlines()]
            _, tag, cycles, macs, completed_ps = next(line for line in lines if line[:1] == ["D"])
            _, vectors, feedback, source_wait = next(line for line in lines if line[:1] == ["V"])
            reads = [line[1:] for line in lines if line[:1] == ["R"]]
            if int(tag) != 40 or int(macs) != k * contexts or int(vectors) != 2 * contexts * k:
                raise AssertionError(f"Unexpected wave/counter accounting: {case}")
            if [(int(t), int(d, 16), int(f)) for t, d, f, _ in reads] != [
                    (100 + i, c, 0) for i in range(contexts)]:
                raise AssertionError(f"Incorrect final C from TileSystem: {case}")
            result.append(dict(core_period_ps=core_ps, memory_period_ps=2000, format=fmt.name,
                               contexts=contexts, k=k, counted_compute_cycles=int(cycles),
                               pe00_mac_updates=int(macs), array_all_commits=int(vectors),
                               feedback_stall_cycles=int(feedback), input_empty_cycles=int(source_wait),
                               final_pe00_vectors=len(reads), done_time_ps=int(completed_ps),
                               observed_update_per_compute_cycle=int(macs) / int(cycles),
                               final_vectors_per_compute_cycle=len(reads) / int(cycles),
                               log_sha256=digest(log_path)))
    for row in result:
        expected = (k - 1) * max(0, 4 - row["contexts"])
        if row["feedback_stall_cycles"] != expected or row["input_empty_cycles"]:
            raise AssertionError(f"Prefilled TileSystem feedback accounting differs: {row}")
    report = dict(passed=True, rtl_sha256=caps["rtl_sha256"], simulator_sha256=caps["simulator_sha256"],
                  matching_pe_sha256=digest(component), tile_prefills_wave_fifo=True, cases=result)
    (out / "tile_throughput.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    check(args.build_dir.resolve(), args.out.resolve())
