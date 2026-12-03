#!/usr/bin/env python3
"""Replay matched 8x8 GEMM traces across two RTL revisions."""
import argparse
import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from run_cases import ROOT, make_case, parse_log, sha, validated_build, write_json
from simd_eval.architecture import CORE_PS, MEMORY_PS
from simd_eval.cycle_model import mesh_drain_cycles
from simd_eval.reference import Format, WIDTHS
from simd_eval.reporting import dram_evidence, native_prefetch_evidence, sequencer_cycle_evidence


def cases():
    for shape, m, n, k in (('prefill', 16, 256, 1024), ('decode', 1, 256, 1024),
                           ('tail', 7, 19, 65)):
        for fmt in ('BF16', 'F8', 'F4', 'I8', 'I4'):
            yield dict(name=f'{shape}_{fmt.lower()}', fmt=fmt, m=m, n=n, k=k,
                       prefetch=True, cpu_reference=fmt in ('BF16', 'F8', 'F4'))
    for use_prefetch in (False, True):
        yield dict(name=f'tail_w4a8_prefetch_{int(use_prefetch)}', fmt='I8', m=7, n=19, k=65,
                   prefetch=use_prefetch, grouped=True, weight4=True)
    for shape, m, fmt in (('prefill', 16, 'BF16'), ('decode', 1, 'F8')):
        yield dict(name=f'{shape}_{fmt.lower()}_no_prefetch', fmt=fmt, m=m, n=256, k=1024,
                   prefetch=False, cpu_reference=True)


def compute_drain_delta(case, baseline, candidate):
    rows,cols=baseline['rows'],baseline['cols']
    span=cols*64//WIDTHS[Format[case['fmt']]]
    count,col=0,0
    while col<case['n']:
        col+=max(1,min(16,(case['n']-col)//span))*span
        count+=1
    k_tiles=(case['k']+7)//8
    return count*k_tiles*sum(
        mesh_drain_cycles(candidate,range(min(rows,case['m']-row)))-
        mesh_drain_cycles(baseline,range(min(rows,case['m']-row)))
        for row in range(0,case['m'],rows))


def compare(baseline, candidate, out, workers, *, unchanged_compute_formats=False, check_pe_drain=False):
    baseline_guard, old = validated_build(baseline)
    candidate_guard, new = validated_build(candidate)
    keys = ('target', 'rows', 'cols', 'architecture_sha256', 'dram_config_sha256', 'dram_library_sha256')
    if any(old[key] != new[key] for key in keys) or (new['target'], new['rows'], new['cols']) != ('gemm', 8, 8):
        raise ValueError('expected matched 8x8 GEMM builds and DRAM identity')
    removed = set() if unchanged_compute_formats else {'I64'}
    if (set(old['formats']) - set(new['formats']) != removed or 'F64' in new['formats'] or
            set(new['formats']) - set(old['formats']) or old['output_formats'] != new['output_formats']):
        raise ValueError('compute or writeback format sets differ from the requested revisions')
    config = ROOT/'configs/ddr4.ini'

    def replay(case):
        folder = out/case['name']
        data, expected = make_case(case, folder)
        trace = folder/'commands.txt'
        logs = {}
        for label, build in (('baseline', baseline), ('candidate', candidate)):
            log = folder/f'{label}.log'
            with log.open('w') as stream:
                subprocess.run([str(build/'sim'), str(trace), str(CORE_PS), str(MEMORY_PS),
                                str(config), str(folder/f'dram_{label}'), '207'],
                               stdout=stream, stderr=subprocess.STDOUT, timeout=7200, check=True)
            logs[label] = log.read_text()
        before = parse_log(logs['baseline'])
        after = parse_log(logs['candidate'])
        records, written, _ = after
        old_records, old_written, old_scratch = before
        if check_pe_drain:
            old_done,new_done=old_records['D'],records['D']
            stable=(0,1,3,4,6,8,9,11)
            if (written!=old_written or after[2]!=old_scratch or
                    any(old_done[i]!=new_done[i] for i in stable) or old_records['S'][3:6]!=records['S'][3:6]):
                raise AssertionError(f'{case["name"]}: results or logical work counters changed')
            drain_delta=compute_drain_delta(case,old,new)
            if new_done[2]-old_done[2] != drain_delta+new_done[10]-old_done[10]:
                raise AssertionError(f'{case["name"]}: compute cycles differ from independent mesh drain calendar')
        elif after != before:
            raise AssertionError(f'{case["name"]}: results or cycle counters changed')
        if written != expected:
            raise AssertionError(f'{case["name"]}: output differs from independent reference')
        d = records['D']
        _, flags, cycles, macs, overflow, memory_cycles, _, _, vectors, feedback_stalls, input_stalls, _, _ = d
        if (flags, macs, overflow) != (data['expected_flags'], case['m']*case['n']*case['k'], 0):
            raise AssertionError(f'{case["name"]}: incorrect work or status counters')
        start, posted, drained, reads, writes, _, physical_reads, physical_writes = records['S']
        jobs = {0: {'memory_cycles': memory_cycles}}
        stdout = logs['candidate']
        lanes = 64//WIDTHS[Format[case['fmt']]]
        sram_read, sram_write, aggregate_read, aggregate_write = records['H']
        dram = dram_evidence(stdout, reads, writes, physical_reads, physical_writes)
        result = dict(case=case['name'], format=case['fmt'], m=case['m'], n=case['n'], k=case['k'],
                      compute_cycles=cycles, macs=macs, mac_per_compute_cycle=macs/cycles,
                      mac_per_elapsed_core_cycle=macs*CORE_PS/(drained-start),
                      pe_utilization=vectors/(cycles*64), lane_utilization=macs/(vectors*lanes),
                      mac_utilization=macs/(cycles*64*lanes), feedback_stalls=feedback_stalls,
                      input_stalls=input_stalls, posted_ps=posted-start, drained_ps=drained-start,
                      sram_read_bytes=sram_read, sram_write_bytes=sram_write,
                      aggregate_read_bytes=aggregate_read, aggregate_write_bytes=aggregate_write,
                      dram_read_bytes=physical_reads*dram['dram_burst_bytes'],
                      dram_write_bytes=physical_writes*dram['dram_burst_bytes'],
                      **sequencer_cycle_evidence(stdout, new, jobs),
                      **native_prefetch_evidence(stdout, new, jobs))
        if check_pe_drain:
            result.update(baseline_compute_cycles=old_records['D'][2], predicted_mesh_drain_delta=drain_delta,
                          input_stall_delta=input_stalls-old_records['D'][10],
                          baseline_drained_ps=old_records['S'][2]-old_records['S'][0])
        write_json(folder/'verification.json',
                   dict(passed=True, reference_backend=data['reference_backend'], trace_sha256=sha(trace),
                        baseline_log_sha256=sha(folder/'baseline.log'),
                        candidate_log_sha256=sha(folder/'candidate.log'), metrics=result))
        print(case['name'], 'passed', flush=True)
        return result

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(replay, cases()))
    write_json(out/'workloads.json', dict(passed=True, baseline_rtl_sha256=old['rtl_sha256'],
               candidate_rtl_sha256=new['rtl_sha256'], core_period_ps=CORE_PS,
               memory_period_ps=MEMORY_PS, cases=results))
    with (out/'workloads.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--unchanged-compute-formats', action='store_true')
    parser.add_argument('--check-pe-drain', action='store_true', help='check a changed pipeline against the mesh drain calendar')
    args = parser.parse_args()
    compare(args.baseline.resolve(), args.candidate.resolve(), args.out.resolve(), args.workers,
            unchanged_compute_formats=args.unchanged_compute_formats,check_pe_drain=args.check_pe_drain)
