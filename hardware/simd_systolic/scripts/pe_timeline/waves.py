"""Read two-phase VCD evidence and associate real F2 captures with transactions."""
from collections import defaultdict
from pathlib import Path

from architecture.model import PHASE_ZH, STATE_PHASE
from architecture.trace import header, samples
from simd_eval.cycle_model import mesh_trace_cycles
from simd_eval.reference import Format, Op, WIDTHS, operate, pack


INPUTS = ('valid', 'bits_a', 'bits_b', 'bits_fmt', 'bits_ctx', 'bits_mask', 'bits_clear')
METADATA = ('fmt', 'ctx', 'mask')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def append_interval(spans, start, end, kind):
    if spans and spans[-1][1:] == [start, kind]:
        spans[-1][1] = end
    else:
        spans.append([start, end, kind])


class PeTrace:
    def __init__(self, scope, streaming):
        self.scope = scope
        self.streaming = streaming
        self.paths = {name: scope + '.' + signal for name, signal in {
            **{n.removeprefix('bits_'): 'io_in_' + n for n in INPUTS},
            'pending': 'io_pending', 'valid_out': 'io_out_valid',
        }.items()}
        alu = scope + '.alu.'
        self.paths.update({name: alu + signal for name, signal in {
            'v1': 'valid_0', 'v2': 'valid_1',
            'enable': '_GEN_0' if streaming else 'ce', 'acc': 'io_in_bits_acc',
            'result': 'io_out_bits_data', 'flags': 'io_out_bits_flags',
            'overflow': 'io_out_bits_overflow',
            **{'s1_' + field: 'q_r_' + field for field in METADATA},
            **{'s2_' + field: 'q_' + field for field in METADATA},
        }.items()})
        if not streaming:
            self.paths.update({name: scope + '.' + signal for name, signal in {
                'ready_in': 'io_in_ready', 'ready_out': 'io_out_ready',
                'op': 'io_in_bits_op', 'tag': 'io_in_bits_tag', 'out_tag': 'io_out_bits_tag',
            }.items()})
            self.paths.update(s1_tag=alu + 'q_r_tag', s2_tag=alu + 'q_tag')
        self.transactions = []
        self.s1 = self.s2 = self.offer = None

    def read(self, values, name):
        result = values[self.paths[name]]
        require(result is not None, f'{self.paths[name]} is unknown')
        return result

    def check_metadata(self, transaction, post, stage):
        fields = METADATA if self.streaming else (*METADATA, 'tag')
        for field in fields:
            want = transaction['format_code' if field == 'fmt' else field]
            require(self.read(post, f'{stage}_{field}') == want,
                    f'{self.scope}: {stage} {field} does not match accepted transaction')

    def edge(self, pre, post, cycle, reset, wave=None):
        get = lambda name: self.read(pre, name)
        after = lambda name: self.read(post, name)
        if reset:
            for transaction in (self.s1, self.s2):
                if transaction is not None:
                    transaction['events']['cancel'] = cycle
            self.s1 = self.s2 = self.offer = None
            require(not after('v1') and not after('v2') and not after('pending'),
                    f'{self.scope}: reset did not clear pipeline state')
            return

        valid, enabled = bool(get('valid')), bool(get('enable'))
        ready_in = self.streaming or bool(get('ready_in'))
        ready_out = self.streaming or bool(get('ready_out'))
        require((bool(get('v1')), bool(get('v2'))) == (self.s1 is not None, self.s2 is not None),
                f'{self.scope}: transaction does not agree with pre-edge pipeline at {cycle}')
        require(bool(get('valid_out')) == bool(self.s2), f'{self.scope}: inconsistent output valid')
        accept = valid and ready_in
        if self.streaming:
            require(accept == (wave is not None), f'{self.scope}: wave arrival mismatch at {cycle}')
        require(enabled == ((self.streaming or not self.s2 or ready_out) and bool(accept or self.s1 or self.s2)),
                f'{self.scope}: unexpected clock enable at {cycle}')

        pending = get('pending')
        if self.s2 is not None and ready_out:
            self.s2['events']['commit'] = cycle
            pending &= ~(1 << self.s2['ctx'])
            if not self.streaming:
                require(get('out_tag') == self.s2['tag'], f'{self.scope}: wrong retirement tag')
        if valid and self.offer is None:
            self.offer = dict(offer=cycle, wait=[])
        if valid and not ready_in:
            reason = 'dependency' if get('pending') >> get('ctx') & 1 else 'backpressure'
            append_interval(self.offer['wait'], cycle, cycle + 1, reason)
        if not valid:
            self.offer = None

        incoming = None
        if accept:
            ctx, mask, fmt_code = get('ctx'), get('mask'), get('fmt')
            fmt, op = Format(fmt_code), Op.MAC if self.streaming else Op(get('op'))
            tag = wave['tag'] if self.streaming else get('tag')
            if wave is not None:
                require((ctx, fmt_code, mask) == (wave['ctx'], wave['format_code'], wave['mask']),
                        f'{self.scope}: wave context/format/mask mismatch at {cycle}')
            require(not (get('pending') >> ctx & 1), f'{self.scope}: accepted pending context')
            pending |= 1 << ctx
            incoming = dict(id=len(self.transactions), format=fmt.name, format_code=fmt_code, op=op.name,
                            tag=tag, ctx=ctx, mask=mask, clear=bool(get('clear')),
                            a=hex(get('a')), b=hex(get('b')), acc=hex(get('acc')),
                            wave=wave['id'] if wave else None,
                            events=dict(offer=self.offer['offer'], accept=cycle, s1=cycle),
                            wait=self.offer['wait'])
            self.transactions.append(incoming)
            self.offer = None

        if enabled:
            self.s1, self.s2 = incoming, self.s1
            if self.s1 is not None:
                self.check_metadata(self.s1, post, 's1')
            if self.s2 is not None:
                self.check_metadata(self.s2, post, 's2')
                self.s2['events'].update(s2=cycle, visible=cycle)
                self.s2.update(result=hex(after('result')), flags=after('flags'), overflow=after('overflow'))
                self.check_result(self.s2)
        require((bool(after('v1')), bool(after('v2'))) == (self.s1 is not None, self.s2 is not None),
                f'{self.scope}: observed capture differs at edge {cycle}')
        require(bool(after('valid_out')) == bool(self.s2), f'{self.scope}: result visibility mismatch at {cycle}')
        require(after('pending') == pending, f'{self.scope}: pending/writeback mismatch at {cycle}')

    def check_result(self, tx):
        a, b, acc = (int(tx[field], 16) for field in ('a', 'b', 'acc'))
        fmt = Format[tx['format']]
        if self.streaming:
            bits = WIDTHS[fmt]
            a = pack([a] * (64 // bits), bits)
        want = operate(a, b, acc, fmt, Op[tx['op']], tx['mask'])
        actual = (int(tx['result'], 16), tx['flags'], tx['overflow'])
        require(actual == want, f'{self.scope}: independent arithmetic mismatch for {tx["events"]}')


def check_wave_arrivals(expected, traces, latency):
    actual = {(tx['events']['accept'], cell): tx['wave']
              for cell, transactions in traces.items() for tx in transactions}
    require(actual == expected, 'array wavefront arrival differs from the hop model')
    for transactions in traces.values():
        for tx in transactions:
            events = tx['events']
            require(events['commit'] - events['accept'] == latency,
                    'streaming PE commit differs from independent F2 latency')


def verify_array(caps, waves, traces, drains):
    rows, cols, hop = caps['rows'], caps['cols'], caps['hop_latency']
    latency = caps['arithmetic_latency'] + caps['pe_state_read_latency'] + caps['pe_commit_latency']
    expected = {(wave['cycle'] + (r + c) * hop, f'{r},{c}'): wave['id']
                for wave in waves for r in range(rows) for c in range(cols) if wave['rows'] >> r & 1}
    check_wave_arrivals(expected, traces, latency)
    # Replay each observed contiguous busy interval in the independent mesh
    # cycle model. Stimulus dates come from inject, never from PE retirements.
    remaining = iter(waves)
    wave = next(remaining, None)
    for end in drains:
        require(wave is not None and wave['cycle'] < end, 'array drain without injection')
        start = cursor = wave['cycle']
        commands = []
        while wave is not None and wave['cycle'] < end:
            gap = wave['cycle'] - cursor
            if gap:
                commands.append(f'W {gap}')
            commands.append(f'I {wave["format_code"]} {wave["ctx"]} 0 {wave["tag"]} {wave["rows"]:x}')
            cursor = wave['cycle'] + 1
            wave = next(remaining, None)
        prediction = mesh_trace_cycles({**caps, 'target': 'array'}, [*commands, 'D'])
        require(prediction['drains'] == [end - start], f'array drain differs at edge {end}')
    require(wave is None, 'array wave never drained')
    # Check that the comparison detects a one-edge offset in an actual trace.
    cell = next(iter(traces))
    first, *rest = traces[cell]
    perturbed = {**first, 'events': {**first['events'], 'accept': first['events']['accept'] - 1}}
    try:
        check_wave_arrivals(expected, {**traces, cell: [perturbed, *rest]}, latency)
    except ValueError:
        return
    raise ValueError('one-cycle perturbation was not detected')


def collect(path, caps, records=None):
    """Return normalized per-PE transactions with captured edge indices."""
    streaming = caps['target'] == 'gemm'
    root = 'TOP.GemmSystem' if streaming else 'TOP.SimdPE'
    mesh = root + '.tile.array.'
    clock = root + ('.io_coreClock' if streaming else '.clock')
    reset = root + ('.io_coreReset' if streaming else '.reset')
    pes = {f'{r},{c}': PeTrace(mesh + f'pes_{r}_{c}' if streaming else root, streaming)
           for r in range(caps['rows']) for c in range(caps['cols'])}
    required = {clock, reset, *(path for pe in pes.values() for path in pe.paths.values())}
    phase = 0
    period = caps['core_period_ps']
    if streaming:
        core, _, _, phase, _ = records['J']
        require(core == period, 'GEMM clock differs from build identity')
        start_ps, end_ps = records['T'][1], records['D'][7]
        origin = (start_ps - phase + period - 1) // period
        duration = (end_ps - phase + period - 1) // period - origin
        sequence_state = root + '.seq.state'
        required |= {sequence_state, *(mesh + s for s in ('io_inject', 'io_busy', 'io_ctx', 'io_tag', 'io_fmt', 'io_rowMask'))}
        required.update(mesh + f'io_masks_{c}' for c in range(caps['cols']))
    else:
        origin = 0
    with Path(path).open() as stream:
        names, _ = header(stream)
    require(required <= names.keys(), 'Missing waveform signals: ' + ', '.join(sorted(required - names.keys())[:12]))
    waves, drains, phases = [], [], []
    expected = defaultdict(dict)
    task_busy = False
    pre = None
    previous_reset = True
    resets = []
    last_cycle = None
    for fs, values in samples(path, required, initial=None):
        if fs % 1000 == 0 and (fs // 1000 - phase) % period == 0 and not values[clock]:
            pre = dict(values)
            pre_time = fs
            continue
        if not (fs % 1000 == 1 and values[clock] and (fs // 1000 - phase) % period == 0):
            continue
        require(pre is not None and pre_time == fs - 1, 'missing paired pre-edge VCD sample')
        cycle = (fs // 1000 - phase) // period - origin
        require(last_cycle is None or cycle == last_cycle + 1, 'core edges missing from VCD')
        last_cycle = cycle
        if pre[reset] and not previous_reset:
            resets.append(cycle)
        previous_reset = bool(pre[reset])
        if streaming and 0 <= cycle <= duration:
            if cycle < duration:
                index = STATE_PHASE.get(pre[sequence_state])
                label = PHASE_ZH[index] if index is not None else '描述符握手 / 空闲'
                if label.startswith('DRAM'):
                    label = label.replace('DRAM', '外部存储')
                append_interval(phases, cycle, cycle + 1, label)
            if task_busy and not pre[mesh + 'io_busy']:
                drains.append(cycle)
                task_busy = False
            if pre[mesh + 'io_inject']:
                wave = dict(id=len(waves), cycle=cycle, tag=pre[mesh + 'io_tag'], ctx=pre[mesh + 'io_ctx'],
                            format_code=pre[mesh + 'io_fmt'], rows=pre[mesh + 'io_rowMask'])
                waves.append(wave)
                task_busy = True
                hop = caps['hop_latency']
                lane_mask = (1 << (64 // WIDTHS[Format(wave['format_code'])])) - 1
                for r in range(caps['rows']):
                    if wave['rows'] >> r & 1:
                        for c in range(caps['cols']):
                            expected[cycle + (r + c) * hop][f'{r},{c}'] = {
                                **wave, 'mask': pre[mesh + f'io_masks_{c}'] & lane_mask}
        arrivals = expected.pop(cycle, {})
        for cell, pe in pes.items():
            pe.edge(pre, values, cycle, bool(pre[reset]), arrivals.get(cell))
        pre = None
    require(last_cycle is not None and last_cycle >= 0 and not expected, 'trace ended before the measured workload')
    require(all(pe.s1 is None and pe.s2 is None for pe in pes.values()), 'trace ended with pending work')
    traces = {cell: pe.transactions for cell, pe in pes.items()}
    if streaming:
        require(not task_busy and bool(waves), 'missing array drain or wave')
        verify_array(caps, waves, traces, drains)
    else:
        duration = last_cycle + 1
        phases = [[0, duration, '单 PE 激励与排空']]
    return dict(duration_cycles=duration, origin_ps=phase + origin * period,
                pe=traces, waves=waves, drains=drains, resets=resets, spans=phases,
                waveform_signals={cell: pe.paths for cell, pe in pes.items()})
