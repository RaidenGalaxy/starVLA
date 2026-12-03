#!/usr/bin/env python3
"""Apply the same activity to two authenticated N7 streaming PE mappings."""
import argparse
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'physical'), str(ROOT/'python')]

from pe_timing import sim
from simd_eval.reference import Format, WIDTHS, pack, to_bits
from simd_eval.technology import authenticate, digest, local_manifest
from synopsys import invoke, q, require_stage


PERIOD_PS = 1000
REQUESTS = 128
CASES = {'int8': (Format.I8, 0xff), 'bf16': (Format.BF16, 0xf), 'int8_masked': (Format.I8, 0x55)}


def stimulus(path, fmt, mask):
    rng = random.Random(207)
    width = WIDTHS[fmt]
    values = ([to_bits(v/4, fmt) for v in range(-16, 17)] if fmt == Format.BF16
              else [v & 0xff for v in range(-64, 64)])
    rows = ['1 0 0 0 0 0 0 0 0 0 0 0'] * 4
    for i in range(REQUESTS):
        ctx = i % 16
        a = rng.choice(values)
        b = pack([rng.choice(values) for _ in range(64//width)], width)
        rows.append(f'0 0 0 0 1 {int(fmt)} {ctx} {mask:x} {a:x} {b:x} {ctx} {int(i < 16)}')
    rows += [f'0 0 0 0 0 {int(fmt)} 0 0 0 0 0 0']*4
    path.write_text('\n'.join(rows)+'\n')


def report(snapshot, name, out, stimulus_paths, model, library):
    require_stage(snapshot/'synthesis.json')
    identity = json.loads((snapshot/'build_identity.json').read_text())
    netlist = snapshot/'synth.v'
    if not identity['streaming_pe'] or digest(netlist) != identity['mapped_outputs'][str(netlist)]:
        raise ValueError('invalid streaming PE snapshot')
    target = out/name
    # +baseline selects functional, zero-delay simulation of the mapped gates.
    executable = sim.build(target/'vcs', netlist, model, {}, target/'unused.sdf', 'MAXIMUM')
    reports = {}
    for mode, (_, mask) in CASES.items():
        path = target/mode
        vectors = stimulus_paths[mode]
        waveform = sim.run(executable, path, vectors, PERIOD_PS, baseline=True, power=True)
        power, coverage = path/'power.rpt', path/'activity.rpt'
        script = f'''
set_app_var power_enable_analysis true
set_app_var power_analysis_mode averaged
set_app_var link_path [list * {q(library)}]
read_verilog {q(netlist)}
if {{![link_design SimdPE]}} {{error "Could not link streaming PE"}}
set_units -time ns -capacitance pF -power W
read_sdc {q(snapshot/'design.sdc')}
set_wire_load_model -name ZeroWireload [current_design]
update_timing -full
read_vcd -zero_delay -strip_path tb/dut {q(waveform)}
update_power
redirect -file {q(coverage)} {{report_switching_activity -coverage}}
redirect -file {q(power)} {{report_power -significant_digits 8}}
'''
        invoke('pt_shell', script, path, 'power', [power, coverage])
        power_values = dict(re.findall(
            r'^\s*(Net Switching Power|Cell Internal Power|Cell Leakage Power)\s*=\s*(\S+)',
            power.read_text(), re.MULTILINE))
        dynamic = float(power_values['Net Switching Power']) + float(power_values['Cell Internal Power'])
        annotation = float(re.search(r'annotation_ratio\s*=\s*([\d.]+)%',
                                     (path/'power.log').read_text())[1])
        toggled = float(re.search(r'^SimdPE\s+([\d.]+)', coverage.read_text(), re.MULTILINE)[1])
        macs = REQUESTS*mask.bit_count()
        duration = (REQUESTS+8)*PERIOD_PS/1000
        reports[mode] = dict(power_report=str(power), activity_report=str(coverage),
                             vcd_sha256=digest(waveform), stimulus_sha256=digest(vectors),
                             issued_macs=macs, total_simulated_ns=duration,
                             dynamic_power_w=dynamic, leakage_power_w=float(power_values['Cell Leakage Power']),
                             dynamic_pj_per_issued_mac=dynamic*duration*1000/macs,
                             annotated_invariant_points_percent=annotation, toggled_nets_percent=toggled)
    return dict(netlist_sha256=digest(netlist), modes=reports)


def compare(baseline, candidate, out):
    manifest = local_manifest()
    model = authenticate(manifest['standard_cells']['views']['vlg'][manifest['profile']['family']+'.v'])
    library = authenticate(manifest['standard_cells']['corners']['tt25']['db'])
    out.mkdir(parents=True, exist_ok=True)
    paths = {name: out/f'{name}.txt' for name in CASES}
    for name, (fmt, mask) in CASES.items():
        stimulus(paths[name], fmt, mask)
    with ThreadPoolExecutor(max_workers=2) as workers:
        tasks = {name: workers.submit(report, snapshot, name, out, paths, model, library)
                 for name, snapshot in [('baseline', baseline), ('candidate', candidate)]}
        results = {name: task.result() for name, task in tasks.items()}
    (out/'comparison.json').write_text(json.dumps(dict(
        model='TT25 mapped activity, ideal clock, ZeroWireload',
        library_sha256=digest(library), **results), indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    compare(args.baseline.resolve(), args.candidate.resolve(), args.out.resolve())
