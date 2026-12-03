"""Small deterministic architecture workloads and independent numerical checks."""
import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'python')]
from runtime import validated_build
from simd_eval.reference import (Format, Op, WIDTHS, ACC_WIDTHS, gemm, to_bits,
                                signed, fp_operation, narrow32, encode)
from simd_eval.epilogue import apply, packed_row

CASES = [
    dict(name='int8_ideal', fmt='I8', m=8, n=64, k=8, dram=False),
    dict(name='int8_dram', fmt='I8', m=8, n=64, k=8),
    dict(name='fp32_ideal', fmt='F32', m=8, n=16, k=8, dram=False),
    dict(name='fp32_dram', fmt='F32', m=8, n=16, k=8),
    dict(name='prefetch_off', fmt='I8', m=8, n=256, k=16),
    dict(name='prefetch_on', fmt='I8', m=8, n=256, k=16, prefetch=True),
    dict(name='tail', fmt='I8', m=7, n=67, k=9),
    dict(name='initial_c', fmt='F32', m=8, n=16, k=8, accumulate=True),
    dict(name='group_w4a8', fmt='I8', m=8, n=64, k=16, grouped=True, weight4=True),
    dict(name='w4a16', fmt='BF16', m=8, n=32, k=16, weight4=True),
    dict(name='output_i8', fmt='F32', m=8, n=16, k=8, convert=True),
    dict(name='phase_shift', fmt='F32', m=8, n=16, k=8, memory_phase_ps=500),
    dict(name='scratch_rmw', scratch=True, dram=False),
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def make_case(case, directory):
    directory.mkdir(parents=True, exist_ok=True)
    if case.get('scratch'):
        old = int('11' * 16, 16)
        text = (f'C 0 3 1 ffff {old:032x} 1\n'
                'C 0 3 1 0003 abcd 2\nC 0 3 0 0000 0 3\n')
        (directory / 'commands.txt').write_text(text)
        data = dict(case, expected_scratch=(old & ~65535) | 0xabcd)
        write_json(directory / 'input.json', data)
        return data, {}
    fmt = Format[case['fmt']]
    m, n, k = (case[x] for x in ('m', 'n', 'k'))
    rng = random.Random(207)
    codes = [v & ((1 << WIDTHS[fmt]) - 1) if fmt < Format.F4
             else to_bits(v if case.get('fp_integral') else Fraction(v, 2), fmt)
             for v in range(-2, 3)]
    def value():
        return codes[rng.randrange(-2, 3) + 2]
    a = [[value() for _ in range(k)] for _ in range(m)]
    b = [[value() for _ in range(n)] for _ in range(k)]
    weight4 = case.get('weight4', False)
    if weight4:
        b = [[rng.randrange(-2, 3) & 15 for _ in range(n)] for _ in range(k)]
    if case.get('convert'):
        for t in range(k):
            a[0][t] = to_bits(2, fmt)
            b[t][0] = to_bits(2, fmt)
    grouped = case.get('grouped', False)
    groups = (k + 7) // 8
    sa = [[to_bits(Fraction(1, 2 if g % 2 == 0 else 4), Format.F32)
           for g in range(groups)] for _ in range(m)]
    sb = [[to_bits(Fraction(1, 4 if g % 2 == 0 else 2), Format.F32)
           for _ in range(n)] for g in range(groups)]
    flags = 0
    reference_identity = dict(reference_backend='independent_integer_exact_rational')
    initial = [[to_bits(1, Format.F32) for _ in range(n)] for _ in range(m)] if case.get('accumulate') else None
    if grouped:
        reference = [[0] * n for _ in range(m)]
        for i in range(m):
            for j in range(n):
                for g in range(groups):
                    partial = sum(signed(a[i][t], 8) * signed(b[t][j], 4)
                                  for t in range(g * 8, min(k, (g + 1) * 8)))
                    converted, f = encode(Fraction(partial), Format.F32)
                    gamma, gflags = fp_operation(sa[i][g], sb[g][j], 0, Format.F32, Op.MUL)
                    reference[i][j], h = fp_operation(converted, gamma, reference[i][j], Format.F32, Op.MAC)
                    flags |= f | gflags | h
    else:
        effective_b = b
        if weight4 and fmt in (Format.F16, Format.BF16):
            effective_b = []
            for t in range(k):
                row = []
                for j in range(n):
                    number, f = encode(Fraction(signed(b[t][j], 4)), Format.F32)
                    scaled, g = fp_operation(number, sb[t // 8][j], 0, Format.F32, Op.MUL)
                    narrowed, h = narrow32(scaled, fmt)
                    row.append(narrowed)
                    flags |= f | g | h
                effective_b.append(row)
        if case.get('cpu_reference'):
            from simd_eval.cpu_reference import gemm as cpu_gemm
            reference, element_flags, reference_identity = cpu_gemm(a, effective_b, fmt, initial)
        else:
            reference, element_flags = gemm(a, effective_b, fmt, initial, return_flags=True)
        for row in element_flags:
            for f in row:
                flags |= f
    saturations = 0
    out_width = 32 if grouped else ACC_WIDTHS[fmt]
    if case.get('convert'):
        converted = []
        for row in reference:
            dest = []
            for v in row:
                code, f, clipped = apply(v, fmt, Format.I8, to_bits(16, Format.F32), 3)
                dest.append(code)
                flags |= f
                saturations += clipped
            converted.append(dest)
        reference, out_width = converted, 8
        assert saturations > 0
    aa, bb, cc, sa_addr, sb_addr = 0x10000000, 0x30000000, 0x80000000, 0x50000000, 0x60000000
    def stride(bits, count):
        return ((bits * count + 63) // 64) * 8
    astride = stride(WIDTHS[fmt], k)
    bstride = stride(4 if weight4 else WIDTHS[fmt], n)
    cstride = stride(out_width, n)
    # Both scale tensors are group-major in external memory: sa[group][row],
    # sb[group][column]. The independent reference above keeps sa[row][group].
    sas, sbs = stride(32, m), stride(32, n)
    commands = [f'V {int(case.get("prefetch", False))}\n']
    if case.get('convert'):
        commands.append(f'O 1 1 {to_bits(16, Format.F32):x} 3\n')
    def tensor(base, row_stride, matrix, bits):
        data = bytearray(len(matrix) * row_stride)
        for i, row in enumerate(matrix):
            raw = packed_row(row, bits)
            data[i * row_stride:i * row_stride + len(raw)] = raw
        for off in range(0, len(data), 16):
            commands.append(f'L {base + off} {int.from_bytes(data[off:off + 16], "little"):032x}\n')
    tensor(aa, astride, a, WIDTHS[fmt])
    tensor(bb, bstride, b, 4 if weight4 else WIDTHS[fmt])
    if initial:
        tensor(cc, cstride, initial, ACC_WIDTHS[fmt])
    if grouped:
        tensor(sa_addr, sas, [list(values) for values in zip(*sa)], 32)
    if weight4:
        tensor(sb_addr, sbs, sb, 32)
    commands.append(f'G {int(fmt)} {m} {n} {k} {aa} {bb} {cc} {astride} {bstride} {cstride} 0 '
                    f'{int(weight4)} {int(bool(initial))} {sb_addr} {sbs} 3 '
                    f'{int(grouped)} {sa_addr} {sas}\n')
    expected = {}
    for i, row in enumerate(reference):
        for off, v in enumerate(packed_row(row, out_width)):
            expected[cc + i * cstride + off] = v
    data = dict(case, a=a, b=b, initial_c=initial, activation_scales=sa if grouped else None,
                weight_scales=sb if weight4 else None, reference=reference, expected_flags=flags,
                expected_saturations=saturations, output_bits=out_width,
                addresses=dict(a=aa, b=bb, c=cc, activation_scales=sa_addr, weight_scales=sb_addr),
                strides=dict(a=astride, b=bstride, c=cstride, activation_scales=sas, weight_scales=sbs),
                seed=207, group_size=8, activation_scale_memory_layout='group,row',
                **reference_identity)
    (directory / 'commands.txt').write_text(''.join(commands))
    write_json(directory / 'input.json', data)
    return data, expected


def parse_log(text):
    records = {}
    written = {}
    scratch = {}
    for line in text.splitlines():
        f = line.split()
        if not f:
            continue
        if f[0] == 'W':
            written[int(f[1])] = int(f[2])
        elif f[0] == 'C':
            assert int(f[2]) == 0
            scratch[int(f[1])] = int(f[3], 16)
        elif f[0] in ('D', 'Z', 'N', 'Y', 'S', 'J', 'T', 'H', 'PORTS', 'K'):
            records[f[0]] = [int(x) for x in f[1:]]
    return records, written, scratch


def run(build, out, selected=None, baseline=None, resume=False, cases=None, case_workers=1):
    guard, caps = validated_build(build)
    if not caps.get('wave_trace_instrumented'):
        raise ValueError('a --wave-trace build is required')
    if baseline:
        baseline_guard, baseline_caps = validated_build(baseline)
        if baseline_caps['rtl_sha256'] != caps['rtl_sha256']:
            raise ValueError('baseline RTL differs')
    out.mkdir(parents=True, exist_ok=True)
    selected_cases = [case for case in (CASES if cases is None else cases)
                      if not selected or case['name'] in selected]

    def run_case(case):
        directory = out / case['name']
        saved = directory / 'verification.json'
        if resume and saved.exists():
            report = json.loads(saved.read_text())
            for name, key in [('input.json', 'input_sha256'), ('commands.txt', 'commands_sha256'),
                              ('wave.vcd', 'waveform_sha256'), ('on.log', 'log_sha256')]:
                assert sha(directory / name) == report[key], 'cached evidence changed'
            records = [parse_log((directory / (mode + '.log')).read_text())
                       for mode in ['off', 'on', *(['baseline'] if baseline else [])]]
            assert all(x == records[0] for x in records)
            print(json.dumps(dict(case=case['name'], reused_verified_evidence=True)), flush=True)
            return report
        data, expected = make_case(case, directory)
        env = os.environ.copy()
        for key in ('SIMD_VCD', 'SIMD_CORE_PHASE_PS', 'SIMD_MEMORY_PHASE_PS'):
            env.pop(key, None)
        env['SIMD_MEMORY_PHASE_PS'] = str(case.get('memory_phase_ps', 0))
        config = str(ROOT / 'configs/ddr4.ini') if case.get('dram', True) else '-'
        def execute(mode):
            mode_env = env.copy()
            path = baseline if mode == 'baseline' else build
            if mode == 'on':
                mode_env['SIMD_VCD'] = str(directory / 'wave.vcd')
            else:
                mode_env.pop('SIMD_VCD', None)
            command = [str(path / 'sim'), str(directory / 'commands.txt'), '1000', '2000',
                       config, str(directory / ('dram_' + mode)), '207']
            with (directory / (mode + '.log')).open('w') as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=mode_env, check=True, timeout=1200)
            return mode, parse_log((directory / (mode + '.log')).read_text())
        modes = ['off', 'on', *(['baseline'] if baseline else [])]
        with ThreadPoolExecutor(max_workers=3) as workers:
            outputs = dict(workers.map(execute, modes))
        assert outputs['off'] == outputs['on'], 'waveform altered behavior'
        if baseline:
            assert outputs['baseline'] == outputs['on'], 'observer differs from frozen baseline'
        records, actual, scratch = outputs['on']
        if case.get('scratch'):
            assert scratch[3] == data['expected_scratch']
        else:
            assert actual == expected, f'output mismatch in {case["name"]}'
            d = records['D']
            assert d[1] == data['expected_flags'] and d[3] == case['m'] * case['n'] * case['k']
            assert not d[4]
            assert sum(records['Z'][1:]) == d[5]
            assert records['Y'][4] == data['expected_saturations']
            if case.get('dram', True):
                assert records['K'][0] == 1000
        report = dict(name=case['name'], passed=True, waveform_numerical_and_cycle_equivalence=True,
                      simulator_sha256=caps['simulator_sha256'], rtl_sha256=caps['rtl_sha256'],
                      baseline_simulator_sha256=baseline_caps['simulator_sha256'] if baseline else None,
                      frozen_baseline_equivalent=bool(baseline), exact_output_match=True,
                      records=records, output_sha256=hashlib.sha256(json.dumps(sorted(actual.items())).encode()).hexdigest(),
                      input_sha256=sha(directory / 'input.json'), commands_sha256=sha(directory / 'commands.txt'),
                      waveform_sha256=sha(directory / 'wave.vcd'), log_sha256=sha(directory / 'on.log'),
                      waveform_bytes=(directory / 'wave.vcd').stat().st_size)
        write_json(directory / 'verification.json', report)
        print(json.dumps(dict(case=case['name'], passed=True, waveform_MB=round(report['waveform_bytes'] / 1e6, 1))), flush=True)
        return report

    with ThreadPoolExecutor(max_workers=case_workers) as workers:
        reports = list(workers.map(run_case, selected_cases))
    write_json(out / 'cases.json', dict(passed=True, build=str(build), rtl_sha256=caps['rtl_sha256'],
               simulator_sha256=caps['simulator_sha256'], testbench_sha256=caps['testbench_sha256'],
               dram_library_sha256=caps['dram_library_sha256'], cases=reports))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--build', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--baseline', type=Path)
    p.add_argument('--case', action='append')
    p.add_argument('--resume', action='store_true', help='reuse unchanged, fully verified per-case evidence')
    args = p.parse_args()
    run(args.build.resolve(), args.out.resolve(), args.case, args.baseline.resolve() if args.baseline else None, args.resume)
