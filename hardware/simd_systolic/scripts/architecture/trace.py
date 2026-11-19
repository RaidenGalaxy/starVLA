"""Stream VCD pre/post-edge samples into auditable events and occupancy intervals."""
import argparse
import collections
import json
import re
from pathlib import Path
from model import PHASES, STATE_PHASE, csv_write

PREFIX = 'TOP.GemmSystem'


def header(stream):
    scopes, paths, widths = [], {}, {}
    for line in stream:
        f = line.split()
        if not f:
            continue
        if f[0] == '$scope':
            scopes.append(f[2])
        elif f[0] == '$upscope':
            scopes.pop()
        elif f[0] == '$var':
            paths['.'.join([*scopes, f[4]])] = f[3]
            widths['.'.join([*scopes, f[4]])] = int(f[2])
        elif f[0] == '$enddefinitions':
            return paths, widths
    raise ValueError('incomplete VCD header')


def samples(path, wanted, *, initial=0):
    """Yield mutable values after every complete timestamp block, including aliases."""
    with Path(path).open() as f:
        names, widths = header(f)
        absent = set(wanted) - names.keys()
        if absent:
            raise ValueError('VCD lacks required signals: ' + str(sorted(absent)[:12]))
        reverse = collections.defaultdict(list)
        for name in wanted:
            reverse[names[name]].append(name)
        values = dict.fromkeys(wanted, initial)
        timestamp = None
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line[0] == '#':
                if timestamp is not None:
                    yield timestamp, values
                following = int(line[1:])
                # Verilator omits an unchanged pre-edge dump entirely. Every
                # clock edge still produces the post-edge +1fs block, so its
                # previous held values are the missing pre-edge snapshot.
                if following % 1000 == 1 and timestamp != following - 1:
                    yield following - 1, values
                timestamp = following
            elif line[0] in '01xz':
                code = line[1:]
                if code in reverse:
                    value = int(line[0]) if line[0] in '01' else None
                    for name in reverse[code]:
                        values[name] = value
            elif line[0] in 'bB':
                bits, code = line[1:].split()
                if code in reverse:
                    value = None if 'x' in bits.lower() or 'z' in bits.lower() else int(bits, 2)
                    for name in reverse[code]:
                        values[name] = value
        if timestamp is not None:
            yield timestamp, values


def analyze(directory, build):
    proof = json.loads((directory / 'verification.json').read_text())
    case = json.loads((directory / 'input.json').read_text())
    rec = proof['records']
    t0 = rec.get('T', [0, rec['S'][0]])[1]
    core_ps, memory_ps, _, core_phase, memory_phase = rec['J']
    if case.get('scratch'):
        keys = [PREFIX + '.io_memoryClock', PREFIX + '.io_scratch_valid', PREFIX + '.io_scratch_ready']
        for fs, held in samples(directory / 'wave.vcd', keys):
            time = fs // 1000
            if (fs % 1000 == 0 and time >= t0 and (time - memory_phase) % memory_ps == 0
                    and not held[keys[0]] and held[keys[1]] and held[keys[2]]):
                t0 = time
                break
    paths = {}
    with (directory / 'wave.vcd').open() as f:
        names, widths = header(f)
    def add(short, required=True):
        key = short if short.startswith('TOP.') else PREFIX + '.' + short
        if key not in names:
            if required:
                raise ValueError('missing observable ' + key)
            return None
        paths[short] = key
        return key
    for key in ['io_coreClock', 'io_memoryClock', 'io_coreReset', 'io_memoryReset',
                'seq.state', 'seq.kb', 'seq.ctx', 'seq.mi', 'seq.nj',
                'tile.running', 'tile.drain', 'tile.state', 'tile.array.io_busy',
                'tile.array.io_inject', 'tile.array.io_ctx', 'tile.array.io_tag',
                'tile.array.io_rowMask', 'tile.array.io_fmt',
                'seq.io_tile_bits_contexts',
                'tile.writer.state', 'tile.writer.active', 'tile.writer.completed']:
        add(key)
    for c in range(8):
        add(f'tile.array.io_masks_{c}')
    top_channels = ['command', 'done', 'memoryRequest', 'memoryResponse', 'writeRequest', 'writeData', 'writeResponse', 'scratch', 'scratchResult']
    seq_channels = ['load', 'tile', 'tileDone', 'seed', 'auxiliary', 'read', 'result', 'outputStart', 'outputPush', 'outputDone']
    for pre, chans in [('', top_channels), ('seq.', seq_channels)]:
        for ch in chans:
            add(pre + 'io_' + ch + '_valid')
            add(pre + 'io_' + ch + '_ready')
    for name in ['waves', 'reads', 'results', 'dones', 'auxRequests', 'auxResults', 'seeds', 'seedAcks']:
        for k in ['wvalid', 'wready', 'rvalid', 'rready']:
            add(f'tile.{name}.{k}')
    for bank in ['a', 'b', 'c', 'aggregates']:
        for k in ['readEnable', 'readReady', 'readValid', 'writeValid', 'writeReady', 'writeDone', 'rmw', 'busy']:
            add(f'tile.{bank}.{k}')
    for k in ['io_in_valid', 'io_in_ready', 'io_out_valid', 'io_out_ready']:
        add('tile.auxiliary.' + k)
    sv = (build / 'SystolicArray.sv').read_text()
    pes = {}
    for r in range(8):
        for c in range(8):
            block = re.search(r'SimdPE pes_' + str(r) + '_' + str(c) + r'\s*\((.*?)\n  \);', sv, re.S)[1]
            valid = re.search(r'\.io_in_valid\s*\((\w+)\)', block)[1]
            ctx = re.search(r'\.io_in_bits_ctx\s*\((\w+)\)', block)[1]
            entry = dict(valid=add('tile.array.' + valid), ctx=add('tile.array.' + ctx),
                         out=add(f'tile.array._pes_{r}_{c}_io_out_valid'),
                         pending=add(f'tile.array._pes_{r}_{c}_io_pending'))
            pes[r, c] = entry
    events, intervals, stage_counts = [], [], [0] * 9
    activity = collections.defaultdict(list)
    expected_issues = {}
    pending = collections.defaultdict(collections.deque)
    all_issues, all_commits = [], []
    injection_times, tile_starts = [], []
    fifo_writes = collections.defaultdict(collections.deque)
    fifo_latencies = collections.defaultdict(list)
    auxiliary_pending = 0
    current_tile, injection_index, busy_prediction = -1, 0, None
    tile_k_base, tile_contexts = 0, 1
    observed_drains = []
    post_checks = {}
    post_output_checks = {}
    def event(time, domain, module, kind, **extra):
        period, phase = (core_ps, core_phase) if domain == 'core' else (memory_ps, memory_phase)
        zero_edge = (t0 - phase + period - 1) // period
        row = dict(time_ps=time - t0, domain=domain,
                   cycle=(time - phase) // period - zero_edge,
                   module_id=module, event=kind, descriptor_tag=0, tile_index=current_tile)
        row.update(extra)
        events.append(row)
        return row
    for fs, values in samples(directory / 'wave.vcd', set(paths.values())):
        time = fs // 1000
        if time < t0:
            continue
        def get(key):
            val = values[paths[key]]
            if val is None:
                raise ValueError('unknown signal ' + key)
            return val
        if fs % 1000 == 1:
            for entry in post_checks.pop(time, []):
                actual = values[pes[entry['row'], entry['col']]['pending']]
                assert not (actual >> entry['ctx']) & 1, 'context did not clear on commit edge'
            for cell, expected_valid in post_output_checks.pop(time, []):
                assert bool(values[pes[cell]['out']]) == expected_valid, ('post-edge F2 output visibility', time, cell)
            continue
        if fs % 1000:
            raise ValueError('unexpected VCD sampling offset')
        mr = (time - memory_phase) % memory_ps == 0 and not get('io_memoryClock') and not get('io_memoryReset')
        cr = (time - core_phase) % core_ps == 0 and not get('io_coreClock') and not get('io_coreReset')
        def fire(prefix):
            return get(prefix + '_valid') and get(prefix + '_ready')
        if mr:
            state = get('seq.state')
            if state in STATE_PHASE:
                phase = STATE_PHASE[state]
                stage_counts[phase] += 1
                intervals.append(dict(start_ps=time - t0 - memory_ps, end_ps=time - t0,
                                      module_id='M01', domain='memory', category=PHASES[phase], state=state))
            for ch in top_channels:
                if fire('io_' + ch):
                    module = 'M02' if ch in ['memoryRequest', 'memoryResponse'] else 'M08' if ch.startswith('write') else 'M11' if ch.startswith('scratch') else 'M01'
                    event(time, 'memory', module, ch)
            for ch in seq_channels:
                if fire('seq.io_' + ch):
                    if ch == 'tile':
                        current_tile += 1
                        tile_starts.append(time)
                        injection_index = 0
                        tile_k_base = get('seq.kb')
                        tile_contexts = get('seq.io_tile_bits_contexts')
                    event(time, 'memory', 'M09' if ch == 'tile' else 'M03' if ch == 'load' else 'M07' if ch == 'auxiliary' else 'M10' if ch in ['result', 'read'] else 'M08' if ch.startswith('output') else 'M06',
                          ch, ctx=get('seq.ctx'), k_index=get('seq.kb'),
                          **({'tile_index': current_tile + 1} if ch == 'load' else {}))
            fifo_active = fifo_wait = False
            for name in ['waves', 'reads', 'results', 'dones', 'auxRequests', 'auxResults', 'seeds', 'seedAcks']:
                forward = name in ['waves', 'reads', 'auxRequests', 'seeds']
                end = 'w' if forward else 'r'
                valid, ready = get(f'tile.{name}.{end}valid'), get(f'tile.{name}.{end}ready')
                fifo_active |= bool(valid)
                fifo_wait |= bool(valid and not ready)
                if valid and ready:
                    event(time, 'memory', 'M04', name + '_' + end)
                    if end == 'w':
                        fifo_writes[name].append(time)
                    else:
                        assert fifo_writes[name]
                        fifo_latencies[name].append(time - fifo_writes[name].popleft())
            sr_active = sr_wait = False
            for bank in ['a', 'b', 'c', 'aggregates']:
                rd = get(f'tile.{bank}.readEnable') and get(f'tile.{bank}.readReady')
                wr = get(f'tile.{bank}.writeValid') and get(f'tile.{bank}.writeReady')
                rmw = get(f'tile.{bank}.rmw')
                sr_active |= bool(rd or wr or rmw)
                sr_wait |= bool((get(f'tile.{bank}.readEnable') and not get(f'tile.{bank}.readReady')) or
                                (get(f'tile.{bank}.writeValid') and not get(f'tile.{bank}.writeReady')))
                for flag, kind in [(rd, 'sram_read'), (wr, 'sram_write'), (rmw, 'sram_rmw_commit'),
                                   (get(f'tile.{bank}.writeDone'), 'sram_write_done')]:
                    if flag:
                        event(time, 'memory', 'M03', kind, bank=bank)
            blocked = {8: 'seq.io_result', 11: 'io_memoryRequest', 12: 'io_memoryResponse',
                       14: 'seq.io_tile', 15: 'seq.io_tileDone', 18: 'seq.io_result',
                       19: 'seq.io_outputStart', 20: 'seq.io_outputPush', 21: 'seq.io_outputDone',
                       **{s: 'seq.io_result' for s in [26, 28, 30, 34, 36]}}
            state_wait = state in blocked and not fire(blocked[state])
            writer_state = get('tile.writer.state')
            writer_wait = (writer_state == 1 and not fire('io_writeRequest') or
                           writer_state == 2 and not fire('io_writeData') or
                           writer_state == 3 and not fire('io_writeResponse'))
            flags = {
                'M01': (state not in [0, 22], state_wait),
                'M02': (state in [11, 12], state_wait),
                'M03': (sr_active, sr_wait),
                'M04': (fifo_active, fifo_wait),
                'M08': (get('tile.writer.active') or get('tile.writer.completed') or get('tile.writer.state'),
                        writer_wait),
                'M09': (get('tile.state') != 0, get('tile.state') == 3 and not fire('seq.io_tileDone')),
                'M10': (get('seq.io_result_valid') or get('seq.io_read_valid'),
                        get('seq.io_result_valid') and not get('seq.io_result_ready')),
                'M11': (get('io_scratch_valid') or get('io_scratchResult_valid'),
                        get('io_scratchResult_valid') and not get('io_scratchResult_ready')),
                'M12': (state in [31, 32, 33, 34, 35, 36, 37], state_wait),
            }
            for module, (active, wait) in flags.items():
                if active:
                    activity[module, 'memory'].append((time - t0, bool(wait)))
        if cr:
            fifo_active = fifo_wait = False
            for name in ['waves', 'reads', 'results', 'dones', 'auxRequests', 'auxResults', 'seeds', 'seedAcks']:
                forward = name in ['waves', 'reads', 'auxRequests', 'seeds']
                end = 'r' if forward else 'w'
                valid, ready = get(f'tile.{name}.{end}valid'), get(f'tile.{name}.{end}ready')
                fifo_active |= bool(valid)
                fifo_wait |= bool(valid and not ready)
                if valid and ready:
                    event(time, 'core', 'M04', name + '_' + end)
                    if end == 'w':
                        fifo_writes[name].append(time)
                    else:
                        assert fifo_writes[name]
                        fifo_latencies[name].append(time - fifo_writes[name].popleft())
            if fifo_active:
                activity['M04', 'core'].append((time - t0, fifo_wait))
            if get('tile.array.io_inject'):
                row_mask, ctx, tag = get('tile.array.io_rowMask'), get('tile.array.io_ctx'), get('tile.array.io_tag')
                wave = event(time, 'core', 'M05', 'inject', ctx=ctx, wave_tag=tag, row_mask=row_mask,
                             k_index=tile_k_base + injection_index // tile_contexts, injection_index=injection_index)
                injection_index += 1
                injection_times.append(time)
                for r in range(8):
                    for c in range(8):
                        if row_mask >> r & 1:
                            expected_issues[time + (r + c) * core_ps, r, c] = wave
                active_rows = [r for r in range(8) if row_mask >> r & 1]
                drain = max(16, (max(active_rows) + 7 + 2 + 2 + 1) if active_rows else 0)
                busy_prediction = max(busy_prediction or 0, time + drain * core_ps)
            if busy_prediction is not None and time >= busy_prediction:
                assert not get('tile.array.io_busy'), 'array busy outlived public wave model'
                observed_drains.append(time)
                busy_prediction = None
            elif busy_prediction is not None:
                assert get('tile.array.io_busy'), 'array busy released before the independent wave model'
            pe_active = False
            for (r, c), pe in pes.items():
                expected = expected_issues.pop((time, r, c), None)
                valid = values[pe['valid']]
                assert bool(valid) == bool(expected), ('diagonal wave arrival mismatch', time, r, c)
                if valid:
                    ctx = values[pe['ctx']]
                    assert ctx == expected['ctx']
                    issue = event(time, 'core', 'M06', 'pe_issue', row=r, col=c, ctx=ctx,
                                  wave_tag=expected['wave_tag'], injection_time_ps=expected['time_ps'])
                    pending[r, c].append((time + 2 * core_ps, issue))
                    all_issues.append(issue)
                output = values[pe['out']]
                due = pending[r, c][0][0] if pending[r, c] else None
                assert bool(output) == bool(due == time), ('F2 commit mismatch', time, r, c, due)
                if output:
                    _, issue = pending[r, c].popleft()
                    commit = event(time, 'core', 'M06', 'pe_commit', row=r, col=c, ctx=issue['ctx'],
                                   wave_tag=issue['wave_tag'], issue_time_ps=issue['time_ps'])
                    all_commits.append(commit)
                    post_checks.setdefault(time, []).append(commit)
                active = bool(valid or output or values[pe['pending']])
                if active:
                    activity[f'M06[{r},{c}]', 'core'].append((time - t0, False))
                pe_active |= active
            if pe_active:
                activity['M06', 'core'].append((time - t0, False))
            post_output_checks[time] = [(cell, bool(queue and queue[0][0] == time + core_ps))
                                       for cell, queue in pending.items()]
            running = get('tile.running')
            waiting = running and (not get('tile.waves.rvalid') or not get('tile.waves.rready'))
            if running or get('tile.drain') or get('tile.array.io_busy'):
                activity['M05', 'core'].append((time - t0, bool(waiting)))
            incoming = get('tile.auxiliary.io_in_valid') and get('tile.auxiliary.io_in_ready')
            outgoing = get('tile.auxiliary.io_out_valid') and get('tile.auxiliary.io_out_ready')
            if auxiliary_pending or incoming or outgoing:
                activity['M07', 'core'].append((time - t0, bool(get('tile.auxiliary.io_out_valid') and not get('tile.auxiliary.io_out_ready'))))
            if incoming:
                event(time, 'core', 'M07', 'aux_issue')
            if outgoing:
                event(time, 'core', 'M07', 'aux_complete')
            auxiliary_pending += int(incoming) - int(outgoing)
            assert auxiliary_pending >= 0
    assert not expected_issues and not any(pending.values()) and not auxiliary_pending
    assert not post_checks
    assert not post_output_checks
    if 'Z' in rec:
        assert stage_counts == rec['Z'][1:], (stage_counts, rec['Z'])
        assert len(all_issues) == rec['D'][8]
    summaries = []
    activity_intervals = []
    for (module, domain), ticks in sorted(activity.items()):
        period = core_ps if domain == 'core' else memory_ps
        summaries.append(dict(case=case['name'], module_id=module, domain=domain,
                              start_ps=max(0, ticks[0][0] - period), end_ps=ticks[-1][0],
                              start_cycle=max(0, ticks[0][0] // period - 1), end_cycle=ticks[-1][0] // period,
                              active_cycles=len(ticks), wait_cycles=sum(x[1] for x in ticks),
                              occupied_span_cycles=(ticks[-1][0] - ticks[0][0]) // period + 1,
                              evidence='wave.vcd pre-edge occupancy; waits are a subset of active cycles'))
        for time, waiting in ticks:
            start = max(0, time - period)
            if (activity_intervals and activity_intervals[-1]['module_id'] == module
                    and activity_intervals[-1]['domain'] == domain
                    and activity_intervals[-1]['waiting'] == waiting
                    and activity_intervals[-1]['end_ps'] == start):
                activity_intervals[-1]['end_ps'] = time
            else:
                activity_intervals.append(dict(module_id=module, domain=domain, start_ps=start,
                                               end_ps=time, waiting=waiting))
    declared_modules = [(f'M{i:02}', 'core' if i in [5, 6, 7] else 'dual' if i == 14 else 'memory')
                        for i in range(1, 15)]
    declared_modules += [('M04', 'core')] + [(f'M06[{r},{c}]', 'core') for r in range(8) for c in range(8)]
    for module, domain in declared_modules:
        if not any(row['module_id'] == module and row['domain'] == domain for row in summaries):
            summaries.append(dict(case=case['name'], module_id=module, domain=domain,
                                  start_ps=None, end_ps=None, start_cycle=None, end_cycle=None,
                                  active_cycles=0, wait_cycles=0, occupied_span_cycles=0,
                                  evidence='inactive in this case; M13 disabled; reset M14 excluded from timed interval'))
    fifo_report = {name: dict(transfers=len(times), min_ps=min(times), max_ps=max(times))
                   for name, times in fifo_latencies.items() if times}
    # Reuse the existing standalone model with real injection gaps. It never
    # receives measured busy counters or measured completion times as input.
    import sys
    sys.path.insert(0, str(build.parents[1] / 'python'))
    from simd_eval.cycle_model import mesh_trace_cycles
    caps = json.loads((build / 'capabilities.json').read_text())
    wave_groups = collections.defaultdict(list)
    for entry in events:
        if entry['event'] == 'inject':
            wave_groups[entry['tile_index']].append(entry)
    model_checks = []
    assert len(wave_groups) == len(observed_drains)
    for group, actual_drain in zip(wave_groups.values(), observed_drains):
        commands = []
        previous = None
        for entry in group:
            tick = entry['time_ps'] // core_ps
            if previous is not None and tick - previous > 1:
                commands.append('W ' + str(tick - previous - 1))
            commands.append(f'I 0 0 0 0 {entry["row_mask"]:x}')
            previous = tick
        commands.append('D')
        result = mesh_trace_cycles(dict(caps, target='array'), commands)
        predicted = group[0]['time_ps'] + result['drains'][0] * core_ps
        observed = actual_drain - t0
        assert predicted == observed, ('existing mesh model disagrees', predicted, observed)
        model_checks.append(dict(tile_index=group[0]['tile_index'], predicted_drain_ps=predicted,
                                 observed_drain_ps=observed, equal=True))
    # FIFO source/destination ordering is checked, including at coincident edges.
    assert all(not q for q in fifo_writes.values()), 'undrained FIFO transfers'
    csv_write(directory / 'events.csv', events)
    csv_write(directory / 'intervals.csv', intervals)
    csv_write(directory / 'module_cycles.csv', summaries)
    csv_write(directory / 'activity.csv', activity_intervals)
    signal_rows = [dict(path=p, code=names[p], width=widths[p]) for p in sorted(set(paths.values()))]
    csv_write(directory / 'signals.csv', signal_rows)
    report = dict(passed=True, case=case['name'], t0_absolute_ps=t0, stages_from_vcd=stage_counts,
                  phase_counter_match='Z' in rec, pe_issues=len(all_issues), pe_commits=len(all_commits),
                  f2_commit_latency_cycles=2, nearest_neighbor_hop_cycles=1,
                  independent_wave_arrivals_checked=True, commit_pending_clear_checked=True,
                  post_edge_output_visibility_checked=True,
                  observed_array_drains=len(observed_drains), fifo_residency=fifo_report,
                  existing_mesh_model_checks=model_checks,
                  selected_signals=len(signal_rows), event_count=len(events), modules=summaries,
                  first_inject_ps=min((x['time_ps'] for x in events if x['event'] == 'inject'), default=None),
                  last_commit_ps=max((x['time_ps'] for x in all_commits), default=None),
                  descriptor_completion_ps=rec['S'][1] - t0 if 'D' in rec else None,
                  final_drain_ps=rec['S'][2] - t0,
                  core_period_ps=core_ps, memory_period_ps=memory_ps,
                  definition='A sampled occupancy at edge t represents [t-period,t); handshakes occur at t. Post samples use +1fs only for observation.')
    (directory / 'trace_analysis.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--build', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--case')
    args = p.parse_args()
    directories = [args.out / args.case] if args.case else sorted(x for x in args.out.iterdir() if (x / 'verification.json').exists())
    for directory in directories:
        report = analyze(directory, args.build)
        print(json.dumps({k: report[k] for k in ['case', 'passed', 'event_count', 'pe_commits']}), flush=True)
