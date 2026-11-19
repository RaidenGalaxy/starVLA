"""Deterministic standalone PE workloads and independent architectural checks."""
import os
import random
import subprocess
from pathlib import Path

from architecture.run_cases import sha, write_json
from simd_eval.reference import ACC_WIDTHS, WIDTHS, Format, Op, operate, pack, to_bits

from .waves import collect, require


FORMATS = (Format.I4, Format.I8, Format.I16, Format.F8, Format.F16)


def packed_values(rng, fmt):
    width = WIDTHS[fmt]
    values = [rng.randrange(-2, 3) for _ in range(64 // width)]
    return pack(values if fmt < Format.F4 else [to_bits(v, fmt) for v in values], width)


def make_requests(fmt, scenario):
    rng = random.Random(207)
    width = WIDTHS[fmt]
    lanes = 64 // width
    mask = (1 << lanes) - 1
    operations = (Op.MUL, Op.ADD, Op.MAC) if scenario == 'ops' else (Op.MAC,) * {
        'round_robin': 64, 'dependency': 8, 'backpressure': 8, 'reset': 4, 'edge': 1,
    }[scenario]
    for tag, op in enumerate(operations):
        ctx = 0 if scenario == 'dependency' else tag % 16
        tx = dict(fmt=int(fmt), op=int(op), a=packed_values(rng, fmt), b=packed_values(rng, fmt),
                  mask=mask, ctx=ctx, clear=int(tag < 16 and (scenario != 'dependency' or tag == 0)), tag=tag)
        if scenario == 'ops':
            # Preload only after retirement of the previous operation. This
            # gives each request its own drain without a fabricated idle gap.
            tx.update(seed=0, clear=0)
        if scenario in ('backpressure', 'edge'):
            tx['mask'] &= 0x5555
        if scenario == 'edge' and fmt < Format.F4:
            aw = ACC_WIDTHS[fmt]
            tx.update(seed=pack([(1 << (aw - 1)) - 1] * lanes, aw), clear=0,
                      a=pack([2] * lanes, width), b=pack([3] * lanes, width))
        elif scenario == 'edge':
            # IEEE infinity times zero raises invalid. Alternate active lanes
            # also exercise a source subnormal with a finite multiplier.
            inf = 0x7c if fmt == Format.F8 else 0x7c00
            one = to_bits(1, fmt)
            tx.update(a=pack([inf] + [1] * (lanes - 1), width),
                      b=pack([0] + [one] * (lanes - 1), width))
        yield tx


def stimuli(fmt, scenario, directory):
    inputs = list(make_requests(fmt, scenario))
    state, sticky = [0] * 16, [0] * 16
    expected = []
    commands = []
    for tx in inputs:
        ctx = tx['ctx']
        if tx['clear'] or 'seed' in tx:
            state[ctx], sticky[ctx] = tx.get('seed', 0), 0
        result, flags, overflow = operate(tx['a'], tx['b'], state[ctx], fmt, tx['op'], tx['mask'])
        state[ctx], sticky[ctx] = result, sticky[ctx] | flags
        expected.append((tx['tag'], result, flags, overflow))
        command = '{fmt} {op} {a:x} {b:x} {mask:x} {ctx} {clear} {tag}'.format(**tx)
        if 'seed' in tx:
            command += f' {result:x} {sticky[ctx]} {tx["seed"]:x} 0'
        commands.append(command)
    (directory / 'commands.txt').write_text('\n'.join(commands) + '\n')
    write_json(directory / 'input.json', dict(format=fmt.name, scenario=scenario, seed=207, requests=[
        {key: hex(value) if key in ('a', 'b', 'seed') else value for key, value in tx.items()} for tx in inputs]))
    return expected, list(zip(range(16), state, sticky))


def run(fmt, scenario, directory, build, baseline, caps, baseline_caps):
    directory.mkdir(parents=True, exist_ok=True)
    expected, expected_state = stimuli(fmt, scenario, directory)
    mode = '--reset-stress' if scenario == 'reset' else None if scenario == 'backpressure' else '--no-stall'
    records = {}
    for name, simulator in [('on', build), ('off', build), ('baseline', baseline)]:
        env = {k: v for k, v in os.environ.items() if k != 'SIMD_VCD'}
        if name == 'on':
            env['SIMD_VCD'] = str(directory / 'wave.vcd')
        command = [str(simulator / 'sim'), str(directory / 'commands.txt')]
        if mode:
            command.append(mode)
        with (directory / (name + '.log')).open('w') as log:
            subprocess.run(command, cwd=directory, env=env, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=180)
        records[name] = [line.split() for line in (directory / (name + '.log')).read_text().splitlines()
                         if line.split() and line.split()[0] in ('J', 'O', 'U', 'P', 'Z')]
    require(records['on'] == records['off'] == records['baseline'], f'{directory.name}: PE trace/VCS boundary mismatch')
    output = [(int(f[1]), int(f[2], 16), int(f[3]), int(f[4])) for f in records['on'] if f[0] == 'O']
    state = [(int(f[1]), int(f[2], 16), int(f[3])) for f in records['on'] if f[0] == 'P']
    require(output == expected and state == expected_state, f'{directory.name}: PE reference mismatch')
    trace = collect(directory / 'wave.vcd', caps)
    transactions = trace['pe']['0,0']
    completed = [tx for tx in transactions if 'commit' in tx['events']]
    require([(tx['tag'], int(tx['result'], 16), tx['flags'], tx['overflow']) for tx in completed] == output,
            f'{directory.name}: PE waveform retirement differs from simulator log')
    boundaries = [(int(f[5]), int(f[6])) for f in records['on'] if f[0] == 'O']
    offset = completed[0]['events']['accept'] - boundaries[0][0]
    require([(tx['events']['accept'] - offset, tx['events']['commit'] - offset) for tx in completed] == boundaries,
            f'{directory.name}: PE waveform edge differs from the VCS/Verilator log')
    if scenario == 'round_robin':
        accepted = [tx['events']['accept'] for tx in completed]
        require(accepted == list(range(accepted[0], accepted[0] + 64)), 'independent contexts did not sustain II=1')
    if scenario in ('dependency', 'backpressure'):
        require(any(reason == scenario for tx in completed for _, _, reason in tx['wait']),
                f'{scenario}: expected waiting was not observed')
    if scenario == 'reset':
        require(len(trace['resets']) == 2 and sum('cancel' in tx['events'] for tx in transactions) == 3,
                'reset trace did not capture both cancellations')
    if scenario == 'edge':
        require(any(tx['flags'] or tx['overflow'] for tx in completed), 'numeric edge did not exercise a flag')
    report = dict(passed=True, exact_output_match=True, exact_context_match=True, matched_vcs=True,
                  trace_on_off_equal=True, transactions=len(completed),
                  rtl_sha256=caps['rtl_sha256'], simulator_sha256=caps['simulator_sha256'],
                  baseline_simulator_sha256=baseline_caps['simulator_sha256'],
                  files={name: sha(directory / name) for name in ('commands.txt', 'input.json', 'wave.vcd',
                                                                  'on.log', 'off.log', 'baseline.log')})
    write_json(directory / 'verification.json', report)
    return trace, report
