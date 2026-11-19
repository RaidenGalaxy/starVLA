#!/usr/bin/env python3
"""Run and package the N7 F2 PE module graph and measured cycle timelines."""
import argparse
import base64
import gzip
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'python'), str(ROOT / 'scripts/architecture')]

from architecture import run_cases
from pe_timeline.catalog import catalog, formats
from pe_timeline.pe_cases import FORMATS, run as run_pe
from pe_timeline.waves import collect, require
from runtime import validated_build
from simd_eval.reference import Format, WIDTHS

SOURCE = ROOT / 'scripts/pe_timeline'
ARTIFACTS = ROOT / 'artifacts/pe_timeline'
DEFAULT_ACCEPTANCE = ROOT / 'artifacts/tsmc7_migration/n7_validation_v5/vcs/acceptance.json'


def gemm_cases():
    for fmt in FORMATS:
        for group, n in [('same', 128), ('tile', 8 * (64 // WIDTHS[fmt]))]:
            if group == 'tile' and n == 128:
                continue
            yield dict(name=f'{group}_{fmt.name.lower()}', fmt=fmt.name, m=8, n=n, k=16,
                       dram=False, fp_integral=True)


def pe_cases():
    for fmt in FORMATS:
        for scenario in ('ops', 'round_robin', 'dependency'):
            yield fmt, scenario
    yield from [(Format.I8, 'backpressure'), (Format.I8, 'reset'),
                (Format.I8, 'edge'), (Format.F8, 'edge'), (Format.F16, 'edge')]


def evidence_files(directory):
    return {name: run_cases.sha(directory / name) for name in (
        'input.json', 'commands.txt', 'wave.vcd', 'on.log', 'off.log', 'baseline.log', 'verification.json')}


def verify_build_pair(observer, baseline, target, rows, locks):
    caps = []
    for folder in (observer, baseline):
        guard, cap = validated_build(folder)
        locks.enter_context(guard)
        require((cap['process'], cap['target'], cap['stages'], cap['rows'], cap['cols']) ==
                ('tsmc7', target, 2, rows, rows), f'unexpected N7 build: {folder}')
        caps.append(cap)
    traced, reference = caps
    require(traced.get('pe_timeline_instrumented') and traced['simulator_backend'] == 'verilator',
            'use a Verilator build from scripts/build.py --pe-timeline')
    require(reference['simulator_backend'] == 'vcs' and reference['rtl_sha256'] == traced['rtl_sha256'],
            'VCS must use the identical generated N7 RTL')
    return traced, reference


def source_identity(frozen_root=None):
    paths = [ROOT / 'build.sbt', ROOT / 'configs/architecture.properties', ROOT / 'configs/technology.properties']
    for group, patterns in [('src/main', ('*.scala',)), ('rtl', ('*.sv',)), ('vendor', ('*.sv', '*.svh'))]:
        for pattern in patterns:
            paths.extend((ROOT / group).rglob(pattern))
    manifest = {str(path.relative_to(ROOT)): run_cases.sha(path) for path in sorted(set(paths))}
    if frozen_root is not None:
        cohort = json.loads((frozen_root.parent / 'cohort.json').read_text())
        for relative, digest in manifest.items():
            require(cohort['source_manifest'].get(relative) == digest and
                    run_cases.sha(frozen_root / relative) == digest, f'N7 RTL source differs from cohort: {relative}')
    return manifest


def make_dataset(run, trace, verification, directory, caps, baseline_caps, sources, design):
    architecture, modules, links, precision = design
    signals = trace.pop('waveform_signals')
    duration = trace.pop('duration_cycles')
    origin = trace.pop('origin_ps')
    spans = trace.pop('spans')
    run.update(duration_cycles=duration, origin_ps=origin)
    verification['captured_transactions'] = sum(len(items) for items in trace['pe'].values())
    verification['per_pe_arithmetic_oracle'] = True
    if run['variant'] == 'streaming':
        verification.update(wavefront_and_drain_model=True, one_cycle_perturbation_rejected=True,
                            waves=len(trace['waves']), drains=trace['drains'])
        require(set(trace['pe']) == {f'{r},{c}' for r in range(8) for c in range(8)}
                and all(trace['pe'].values()), 'array capture is missing a PE')
        actual_macs = sum(tx['mask'].bit_count() for items in trace['pe'].values() for tx in items)
        require(actual_macs == run['shape'][0] * run['shape'][1] * run['shape'][2], 'observed active MAC count differs')
        verification['captured_lane_macs'] = actual_macs
    return dict(schema_version=1, architecture=architecture, modules=modules, links=links, formats=precision,
                event_phases={'offer': 'pre', 'accept': 'pre', 's1': 'post', 's2': 'post', 'visible': 'post',
                              'commit': 'pre', 'cancel': 'post'},
                run=run, events=trace, spans=spans,
                evidence=dict(rtl_sha256=caps['rtl_sha256'], architecture_sha256=caps['architecture_sha256'],
                              simulator_sha256=caps['simulator_sha256'], testbench_sha256=caps['testbench_sha256'],
                              vcs_simulator_sha256=baseline_caps['simulator_sha256'],
                              source_sha256=sources, waveform_signals=signals,
                              files=evidence_files(directory), raw_directory=str(directory),
                              verification=verification))


def load_gemm(case, args, caps, baseline_caps, sources, design):
    directory = args.raw / 'gemm' / case['name']
    proof = json.loads((directory / 'verification.json').read_text())
    require(proof['passed'] and proof['waveform_numerical_and_cycle_equivalence'] and proof['frozen_baseline_equivalent'],
            f'{case["name"]}: missing verified numeric or VCS comparison')
    require(proof['rtl_sha256'] == caps['rtl_sha256'] and proof['simulator_sha256'] == caps['simulator_sha256'] and
            proof['baseline_simulator_sha256'] == baseline_caps['simulator_sha256'], 'GEMM raw run identity mismatch')
    for name, key in [('commands.txt', 'commands_sha256'), ('input.json', 'input_sha256'),
                      ('wave.vcd', 'waveform_sha256'), ('on.log', 'log_sha256')]:
        require(run_cases.sha(directory / name) == proof[key], f'GEMM evidence changed: {directory / name}')
    logs = [run_cases.parse_log((directory / (mode + '.log')).read_text()) for mode in ('on', 'off', 'baseline')]
    require(logs[0] == logs[1] == logs[2], f'{case["name"]}: GEMM mode logs differ')
    inputs = json.loads((directory / 'input.json').read_text())
    require(all(inputs[key] == value for key, value in case.items()), 'GEMM case input differs')
    trace = collect(directory / 'wave.vcd', caps, proof['records'])
    same = case['name'].startswith('same_')
    label = '同工作量' if same else '满载 tile'
    if case['fmt'] == 'I4':
        label = '同工作量 / 满载 tile'
    run = dict(id=case['name'], scenario=label, format=case['fmt'], variant='streaming', seed=207,
               shape=[case[k] for k in ('m', 'n', 'k')], memory='外部 BFM + 原生 N7 SRAM 模型',
               macs=proof['records']['D'][3], compute_cycles=proof['records']['D'][2])
    return make_dataset(run, trace, proof, directory, caps, baseline_caps, sources, design)


def load_pe(case, args, caps, baseline_caps, sources, design):
    fmt, scenario = case
    name = f'pe_{fmt.name.lower()}_{scenario}'
    directory = args.raw / 'pe' / name
    if args.reuse_runs:
        proof = json.loads((directory / 'verification.json').read_text())
        require(proof['passed'] and proof['rtl_sha256'] == caps['rtl_sha256'] and
                proof['simulator_sha256'] == caps['simulator_sha256'] and
                proof['baseline_simulator_sha256'] == baseline_caps['simulator_sha256'], 'PE raw run identity mismatch')
        for filename, digest in proof['files'].items():
            require(run_cases.sha(directory / filename) == digest, f'PE evidence changed: {directory / filename}')
        inputs = json.loads((directory / 'input.json').read_text())
        require((inputs['format'], inputs['scenario'], inputs['seed']) == (fmt.name, scenario, 207), 'PE case input differs')
        trace = collect(directory / 'wave.vcd', caps)
    else:
        trace, proof = run_pe(fmt, scenario, directory, args.pe_build, args.pe_vcs, caps, baseline_caps)
    label = {'ops': 'MUL / ADD / MAC', 'round_robin': '16 上下文轮转', 'dependency': '同上下文依赖',
             'backpressure': '背压 / lane 屏蔽', 'reset': '复位取消', 'edge': '数值边界 / lane 屏蔽'}[scenario]
    run = dict(id=name, scenario=label, format=fmt.name, variant='standalone', seed=207)
    return make_dataset(run, trace, proof, directory, caps, baseline_caps, sources, design)


def validate(data):
    """Cross-record constraints that JSON Schema cannot express."""
    keys = {module['key'] for module in data['modules']}
    require(len(keys) == len(data['modules']), 'duplicate module ID')
    require(all(link['source'] in keys and link['target'] in keys for link in data['links']), 'unknown link endpoint')
    duration = data['run']['duration_cycles']
    require(duration > 0 and all(0 <= start < end <= duration for start, end, _ in data['spans']), 'invalid task span')
    for cell, transactions in data['events']['pe'].items():
        require(cell in data['evidence']['waveform_signals'], 'missing PE signal map')
        for index, tx in enumerate(transactions):
            e = tx['events']
            require(index == tx['id'] and 0 <= e['offer'] <= e['accept'] == e['s1'] <= duration,
                    'invalid transaction ID or input capture edge')
            require(0 <= tx['mask'] < 1 << data['formats'][tx['format']]['lanes'], 'lane mask outside format')
            require(('commit' in e) != ('cancel' in e), 'transaction must commit or cancel')
            if 's2' in e:
                require(e['s1'] < e['s2'] == e['visible'] < e.get('commit', e.get('cancel', -1)) <= duration,
                        'invalid captured result edge')
            else:
                require(e['s1'] < e.get('cancel', -1) <= duration, 'missing captured result edge')


def package(out, datasets):
    for data in datasets:
        validate(data)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'runs').mkdir(exist_ok=True)
    index, payload, reports = [], {}, {}
    for data in datasets:
        run = data['run']
        name = run['id']
        raw = json.dumps(data, ensure_ascii=False, separators=(',', ':')).encode()
        (out / 'runs' / (name + '.json')).write_bytes(raw + b'\n')
        payload[name] = base64.b64encode(gzip.compress(raw, compresslevel=6, mtime=0)).decode()
        index.append(run)
        reports[name] = data['evidence']['verification']
        print(f'{name}: {run["duration_cycles"]} cycles, {reports[name]["captured_transactions"]} PE transactions', flush=True)
    run_cases.write_json(out / 'modules.json', {key: datasets[0][key] for key in ('architecture', 'formats', 'modules', 'links')})
    (out / 'timeline.schema.json').write_bytes((SOURCE / 'timeline.schema.json').read_bytes())
    run_cases.write_json(out / 'verification.json', dict(passed=True, runs=reports, structural_references_checked=True))
    template = (SOURCE / 'viewer.html').read_text()
    html = (template.replace('/* VIEWER_STYLE */', (SOURCE / 'viewer.css').read_text())
            .replace('/* VIEWER_SCRIPT */', (SOURCE / 'viewer.js').read_text())
            .replace('/* RUN_INDEX */', json.dumps(index, ensure_ascii=False).replace('<', '\\u003c'))
            .replace('/* RUN_PAYLOAD */', json.dumps(payload, separators=(',', ':'))))
    pending = out / 'index.html.tmp'
    pending.write_text(html)
    pending.replace(out / 'index.html')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gemm-build', type=Path, default=ROOT / '.build/gemm_2_8x8_timeline_stage_pe_vcd')
    parser.add_argument('--pe-build', type=Path, default=ROOT / '.build/pe_2_1x1_timeline_pe_vcd')
    parser.add_argument('--gemm-vcs', type=Path)
    parser.add_argument('--pe-vcs', type=Path)
    parser.add_argument('--n7-acceptance', type=Path, default=DEFAULT_ACCEPTANCE)
    parser.add_argument('--raw', type=Path, default=ARTIFACTS / 'observation')
    parser.add_argument('--out', type=Path, default=ARTIFACTS / 'deliverables')
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--reuse-runs', action='store_true', help='authenticate and re-extract previously captured VCDs')
    args = parser.parse_args()
    frozen_root = None
    if not (args.gemm_vcs and args.pe_vcs):
        acceptance = json.loads(args.n7_acceptance.read_text())
        require(acceptance['functional_passed'], 'N7 VCS acceptance is incomplete')
        args.gemm_vcs = args.gemm_vcs or Path(acceptance['builds']["('gemm', 8)"])
        args.pe_vcs = args.pe_vcs or Path(acceptance['builds']["('pe', 1)"])
        frozen_root = args.gemm_vcs.resolve().parent.parent
    for name in ('gemm_build', 'pe_build', 'gemm_vcs', 'pe_vcs', 'raw', 'out'):
        setattr(args, name, getattr(args, name).resolve())
    sources = source_identity(frozen_root)
    modules, links = catalog()
    with ExitStack() as locks:
        gc, gv = verify_build_pair(args.gemm_build, args.gemm_vcs, 'gemm', 8, locks)
        pc, pv = verify_build_pair(args.pe_build, args.pe_vcs, 'pe', 1, locks)
        require(gc['architecture_sha256'] == pc['architecture_sha256'], 'PE and GEMM architecture differ')
        architecture = dict(process='tsmc7', label='TSMC N7 H240 / 8P57 / LVT', evidence_level='rtl_simulation',
                            rows=8, cols=8, stages=2, contexts=16, core_period_ps=gc['core_period_ps'],
                            memory_period_ps=gc['memory_period_ps'], frequency_status='target_only',
                            sram_macro=gc['sram_macro'])
        design = architecture, modules, links, formats()
        if not args.reuse_runs:
            run_cases.run(args.gemm_build, args.raw / 'gemm', baseline=args.gemm_vcs,
                          cases=list(gemm_cases()), case_workers=args.jobs)
        # VCD parsing and independent arithmetic are CPU-bound in Python.
        gemm = [load_gemm(case, args, gc, gv, sources, design) for case in gemm_cases()]
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            pe = list(pool.map(lambda case: load_pe(case, args, pc, pv, sources, design), pe_cases()))
        require(source_identity(frozen_root) == sources, 'design source changed during the run')
        package(args.out, gemm + pe)


if __name__ == '__main__':
    main()
