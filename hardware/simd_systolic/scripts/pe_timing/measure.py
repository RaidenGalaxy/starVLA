"""Extract picosecond timing and gates' capture evidence from native VCD."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
from copy import deepcopy
import re

from simd_eval.reference import Format, ENCODINGS, decode, signed, to_bits

from .structure import format_group


class Wave:
    def __init__(self, path, taps):
        names = {}
        data = defaultdict(list)
        wanted = {'w_'+name:name for name in taps}
        time = 0
        units = None
        with path.open() as stream:
            head = []
            for line in stream:
                head.append(line)
                tokens = line.split()
                if tokens[:1] == ['$var'] and tokens[4] in wanted:
                    names.setdefault(tokens[3],[]).append(wanted[tokens[4]])
                if tokens[:1] == ['$enddefinitions']:
                    break
            units = re.search(r'\$timescale\s+(\d+)\s*(fs|ps|ns)\s+\$end', ''.join(head))
            if units is None:
                raise ValueError('VCD timescale missing')
            scale = int(units[1])*{'fs':1,'ps':1000,'ns':1000000}[units[2]]
            if set(taps) - {alias for aliases in names.values() for alias in aliases}:
                raise ValueError('VCD does not contain all netlist probes')
            for line in stream:
                line = line.strip()
                if not line:
                    continue
                if line.startswith('#'):
                    time = int(line[1:])*scale
                    continue
                if line[0] in 'bB':
                    value,_,code = line[1:].partition(' ')
                    code = code.strip()
                elif line[0] in '01xzXZ':
                    value,code = line[0],line[1:]
                else:
                    continue
                if code in names:
                    for name in names[code]:
                        data[name].append((time, value.lower()))
        self.data = dict(data)
        for alias in taps:
            if not self.data.get(alias):
                raise ValueError(f'Signal has no initial waveform value: {alias}')
        self.last_fs = time
        self.edges = [t for t,v in self.data['clock'] if v=='1']
        self.drives = {int(v,2):t for t,v in self.data['drive_index'] if set(v) <= {'0','1'}}

    def before(self, name, time):
        samples = self.data[name]
        i = bisect_left(samples, (time, ''))
        return samples[i-1][1] if i else 'x'

    def changes(self, name, start, stop):
        samples = self.data[name]
        lo = bisect_left(samples,(start,''))
        hi = bisect_left(samples,(stop,''))
        return samples[lo:hi]

    def rise(self, name, nominal):
        return next((t for t,v in self.changes(name,nominal-1000,nominal+1001) if v=='1'),None)


def flatten(descriptor):
    if isinstance(descriptor,str):
        return [descriptor]
    if isinstance(descriptor,dict):
        return [name for _,name in descriptor['bits']]
    if descriptor:
        return [alias for item in descriptor for alias in flatten(item)]
    return []


def transition(wave, names, start, stop):
    final = []
    for name in names:
        previous = wave.before(name,start)
        for time,value in wave.changes(name,start,stop):
            if value != previous:
                final.append((time,name,value))
                previous = value
    return sorted(final)


def intvalue(bits):
    return int(bits,2) if not {'x','z'}.intersection(bits) else None


def context_sample(wave,stage,time):
    bits = [intvalue(wave.before(f'meta{stage}_ctx_{bit}',time)) for bit in range(4)]
    return None if None in bits else sum(value<<bit for bit,value in enumerate(bits))


def ps(fs):
    return fs / 1000 if fs is not None else None


def isolated_pin_transitions(wave, gate, start, stop):
    """Pair an output edge with a single truth-table-sensitive input change."""
    tap = gate['probes']
    inputs = gate['inputs']
    pin_of = {tap[p]:p for p in inputs}
    changed = defaultdict(list)
    for time,alias,value in transition(wave,pin_of,start,stop):
        changed[time].append((pin_of[alias],value))
    times = sorted(changed)
    pairs = []
    for time, stop_at in zip(times,times[1:]+[stop]):
        if len(changed[time]) != 1:
            continue
        pin,value = changed[time][0]
        old_bits = {p:wave.before(tap[p],time) for p in inputs}
        old = gate['table'].get(''.join(old_bits[p] for p in inputs))
        old_bits[pin] = value
        new = gate['table'].get(''.join(old_bits[p] for p in inputs))
        if old is None or new is None:
            continue
        for output in gate['outputs']:
            alias = tap[output]
            if old[output] == new[output] or wave.before(alias,time) != str(old[output]):
                continue
            events = transition(wave,[alias],time,stop_at)
            if len(events) == 1 and events[0][2] == str(new[output]):
                arrival = events[0][0]
                pairs.append(dict(input_pin=pin,output_pin=output,input_ps=ps(time),output_ps=ps(arrival),
                                  delay_ps=ps(arrival-time),input_value=value,output_value=events[0][2]))
    return pairs


def sample_matches(gate, sample):
    bits = ''.join(sample[p] for p in gate['inputs'])
    # An uninitialized hold input can be a don't-care when the other inputs
    # already select the new product. Require every completion to agree.
    candidates = [values for encoding, values in gate['table'].items()
                  if all(bit not in '01' or bit == actual for bit,actual in zip(bits,encoding))]
    expected = candidates[0]
    if any(value != expected for value in candidates):
        return None
    return all(str(value) == sample[pin] for pin,value in expected.items())


def measurements(wave, fmt, tx, family, p_fs, group, reference_wave):
    l = wave.drives[tx['accept']]
    pos = bisect_right(wave.edges,l)
    origin, first_clock, second_clock, commit_clock = wave.edges[pos-1:pos+3]
    ctx = tx['ctx']
    write, pending = f'write{ctx}', f'pending{ctx}'
    if (first_clock-origin, second_clock-first_clock, commit_clock-second_clock) != (p_fs,)*3:
        raise ValueError(f'Actual clock period changed for {fmt} transaction {tx["accept"]}')
    s1 = wave.rise(family['s1_cp'], first_clock)
    s2 = wave.rise(family['s2_cp'], second_clock)
    c = wave.rise(write+'_CP', commit_clock)
    if None in (s1, s2, c):
        raise ValueError(f'Missing register capture edge for {fmt} cycle {tx["accept"]}')
    end = c+min(100000,p_fs//4)
    src = ('io_in_bits_a','io_in_bits_b','io_in_bits_fmt','io_in_bits_mask')
    accepted = wave.before('valid0_D',s1)=='1' and wave.before('reset',s1)=='0'
    interrupted = wave.before('reset',s2)=='1'
    stage_valid = wave.before('valid1_D',s2)=='1' and not interrupted
    result_valid = stage_valid and wave.before('io_out_valid',c)=='1'
    committed = result_valid and intvalue(wave.before('out_ctx',c))==ctx and wave.before('reset',c)=='0'
    trace = dict(origin_ps=ps(origin), launch_ps=ps(l), accepted_ps=ps(s1) if accepted else None,
                 first_capture_ps=ps(s1) if accepted else None, second_capture_ps=ps(s2) if stage_valid else None,
                 result_valid_ps=None, commit_ps=ps(c) if committed else None, reset_ps=ps(s2) if interrupted else None)
    if result_valid:
        out = transition(wave,['io_out_valid'],s2,c)
        trace['output_valid_continuous'] = wave.before('io_out_valid',s2)=='1'
        trace['result_valid_ps'] = ps(s2) if trace['output_valid_continuous'] else next(
            (ps(time) for time,_,value in out if value=='1'),None)
    rows = []

    def add(id, label, lane, inputs, outputs, start, stop, origin=None, kind='logic', notes='', parent=None):
        source, sink = flatten(inputs), flatten(outputs)
        first_in = transition(wave,source,start,stop)
        changes = transition(wave,sink,start,stop)
        reference = origin if origin is not None else first_in[0][0] if first_in else None
        # A propagation segment requires a launch preceding the change. Keep
        # all observed changes even when an unpaired edge cannot be attributed.
        paired = [event for event in changes if reference is not None and event[0]>=reference]
        flags = []
        if not sink:
            flags.append('unmapped')
        elif not changes:
            flags.append('no_transition')
        elif not paired:
            flags.append('unpaired_transition')
        if any('x' in x[2] or 'z' in x[2] for x in changes):
            flags.append('unknown_seen')
        if any(intvalue(wave.before(name,stop)) is None for name in sink):
            flags.append('unsettled')
            paired = []
        first = paired[0][0] if paired else None
        last = paired[-1][0] if paired else None
        if changes and reference is not None and len(changes)!=len(paired):
            flags.append('activity_before_reference')
        row=dict(id=id,label=label,lane=lane,kind=kind,parent=parent,reference_ps=ps(reference),
                 first_ps=ps(first),stable_ps=ps(last),delay_ps=ps(last-reference) if last is not None else None,
                 window_ps=[ps(start),ps(stop)],inputs=source,outputs=sink,
                 transitions=len(changes),flags=flags,notes=notes,
                 first_signal=paired[0][1] if paired else None,
                 stable_signal=paired[-1][1] if paired else None)
        if tx['isolated'] and reference_wave and kind in ('logic','rtl_window','gate_window') and stop in (s1,s2):
            # Separate capture from propagation. Attribute an overrun only in
            # the isolated replay if the known functional reference is reached
            # before any new observed input change.
            expected = [intvalue(reference_wave.before(name,stop)) for name in sink]
            actual = [intvalue(wave.before(name,stop)) for name in sink]
            horizon = stop+p_fs
            changes_in = transition(wave,source,stop,horizon)
            if changes_in:
                horizon = changes_in[0][0]
            after = transition(wave,sink,stop,horizon)
            if (first_in and after and None not in expected and actual != expected
                    and expected == [intvalue(wave.before(name,horizon)) for name in sink]
                    and after[-1][0] >= stop):
                if after[-1][0] > stop:
                    row['late_span_ps'] = [ps(first_in[0][0]),ps(after[-1][0])]
                    row['late_signal'] = after[-1][1]
                    row['flags'].append('late')
                else:
                    row['capture_coincident_ps'] = ps(stop)
                    row['flags'].append('capture_coincident')
        rows.append(row)
        return row

    def wire(id, label, lane, driver, receiver, start, stop, width=1, parent=None, offset=0):
        # Compare the same payload on each side, ignoring changes on the
        # other operands of a concatenated destination port.
        connections = []
        for name, shift in ((driver,0),(receiver,offset)):
            def payload(value):
                end = len(value)-shift
                if end <= 0:
                    return 0 if set(value) <= {'0','1'} else None
                value = value[max(0,end-width):end]
                return intvalue(value)
            previous = payload(wave.before(name,start))
            events = []
            for time,value in wave.changes(name,start,stop):
                # Preserve known low bits even if upper concatenated bits are X.
                value = payload(value)
                if value != previous and value is not None:
                    events.append((time,value))
                previous = value
            connections.append(events)
        a,b = connections
        matches = []
        cursor = 0
        for time,value in a:
            while cursor < len(b) and b[cursor][0] < time:
                cursor += 1
            if cursor < len(b) and b[cursor][1] == value:
                matches.append((time, b[cursor][0]))
                cursor += 1
        chosen = max(matches,key=lambda pair:pair[1]-pair[0]) if matches else (None,None)
        rows.append(dict(id=id,label=label,lane=lane,kind='interconnect',parent=parent,reference_ps=ps(chosen[0]),
                         first_ps=ps(chosen[1]),stable_ps=ps(chosen[1]),
                         delay_ps=ps(chosen[1]-chosen[0]) if matches else None,
                         window_ps=[ps(start),ps(stop)],inputs=[driver],outputs=[receiver],
                         transitions=len(b),flags=[] if matches else ['no_transition' if not b else 'unpaired_transition'],
                         notes='同一数值翻转的驱动与接收端时间差。零值为 ZeroWireload 模型边界。',
                         first_signal=receiver if matches else None,stable_signal=receiver if matches else None))

    stage = family
    fp = not group['signed']
    lane_active = bool(tx['mask'] & 1)
    add('input','输入 / 格式 / mask','common',None,src+('io_in_bits_ctx',),l,s1,l,'event')
    add('context','上下文 C 读取','common',('io_in_bits_ctx','io_in_bits_clear'),'context_acc',l,s1,
        notes='输出窗口包含选择器和上下文寄存器至 ALU 的观测活动。')
    add('s1_valid','S1 valid / 元数据','control',None,
        ['valid0_Q',*[f'meta0_{field}_{bit}' for field,count in [('fmt',4),('ctx',4),('mask',16)]
                      for bit in range(count) if f'meta0_{field}_{bit}' in wave.data]],
        s1,s1+100000,s1,'clock_to_q')
    add('s2_valid','S2 valid / 元数据','control',None,
        ['valid1_Q',*[f'meta1_{field}_{bit}' for field,count in [('fmt',4),('ctx',4),('mask',16)]
                      for bit in range(count) if f'meta1_{field}_{bit}' in wave.data]],
        s2,s2+100000,s2,'clock_to_q')
    wire('valid_wire','S1 Q → S2 D 连线','control','valid0_Q','valid1_D',s1,s1+100000)
    add('metadata','fmt / ctx / mask 级间窗口','control',
        [n for n in wave.data if re.fullmatch(r'meta0_(fmt|ctx|mask|tag)_\d+',n)],
        [n for n in wave.data if re.fullmatch(r'meta1_(fmt|ctx|mask|tag)_d_\d+',n)],
        s1,s2,notes='保留的元数据位从第一级 Q 到第二级 D 的活动窗口。')
    if fp:
        cast = 'fp64' if fmt=='F64' else 'fp32'
        add('expand','FP64 输入选择' if fmt=='F64' else '低精度扩展 / 选择',cast,
            src, [stage['a'],stage['b']],l,s1)
        fw = 64 if fmt=='F64' else 32
        wire('fp_input_wire','FMA A 输入连接',cast,stage['a'],stage['fma_operands'],l,s1,fw)
        wire('fp_b_input_wire','FMA B 输入连接',cast,stage['b'],stage['fma_operands'],l,s1,fw,
             parent='fp_input_wire',offset=fw)
        add('fp_c_input','C 按格式 / mask 选择',cast,('context_acc','io_in_bits_fmt','io_in_bits_mask'),
            stage['c'],l,s1)
        add('fp_class','A / B / C 分类与解包',cast,stage['classifier_a'],stage['classifier_q'],l,s1,
            notes='模块端点为 i_class_inputs；解包位切片归属同一边界。')
        add('fp_product','尾数乘法',cast,[stage['a'],stage['b']],stage['product'],l,s1,
            notes='从 FMA 操作数到可观察乘积；包含入口分类、隐含位等保留逻辑。')
        add('fp_align','C 对齐 / sticky',cast,[stage['a'],stage['b'],stage['c']],
            stage['addend_shifted'],l,s1)
        add('fp_sum','正负前缀加法',cast,[stage['positive_sum_a'],stage['positive_sum_b']],
            [stage['sum_pos'],stage['sum_neg']],l,s1,
            notes='观察正负两支活动；稳定时间为两个可见输出端的最晚变化。')
        add('fp_sum_select','累加结果选择 → S1 D',cast,[stage['sum_pos'],stage['sum_neg']],stage['s1_d'],l,s1)
        add('fp_lzc','前导零计数',cast,stage['i_lzc_in_i'],stage['i_lzc_cnt_o'],s1,s2)
        add('fp_norm','规格化 / sticky',cast,[stage['s1_q'],stage['i_lzc_cnt_o']],
            [stage['pre_round_exponent'],stage['pre_round_mantissa'],stage['round_sticky_bits']],s1,s2)
        add('fp_round','RNE 舍入',cast,[stage['i_fpnew_rounding_abs_value_i'],stage['round_sticky_bits']],
            stage['rounded_abs'],s1,s2)
        add('fp_special','特殊值判定',cast,[stage['fma_operands'],stage['classifier_q']],stage['special_d'],l,s1)
        add('fp_special_reg','特殊值 / NV 中间寄存器',cast,stage['special_select_cp'],stage['special_q'],
            s1,s1+100000,s1,'clock_to_q')
        add('fp_round_select','舍入 / 特殊值选择 → S2 D',cast,[stage['rounded_abs'],stage['special_q']],stage['s2_d'],s1,s2)
    else:
        add('int_mul','整数入口 + 有符号乘法','int',src,stage['s1_d'],l,s1,
            notes='乘法和输入隔离/寄存器输入选择在综合网表中合并，端点为乘积 D。')
        add('int_add','有符号累加 + S2 输入选择','int',[stage['s1_q'],stage['acc_q']],stage['s2_d'],s1,s2,
            notes='比较乘积和已保留的 C 低位 Q 与结果 D。')
    lane = cast if fp else 'int'
    unit_windows = [(group['nodes'], 'fp_product' if fp else 'int_mul', l, s1)]
    if not fp:
        unit_windows.append((group['accumulation']['nodes'], 'int_add', s1, s2))
    for gates, parent, start, stop in unit_windows:
        for gate in gates:
            tap = gate['probes']
            observed = add(gate['id'], gate['instance']+' '+gate['symbol'], lane,
                           [tap[p] for p in gate['inputs']], [tap[p] for p in gate['outputs']],
                           start, stop, kind='gate_window', parent=parent,
                           notes='该实例任一输入首变至最后输出翻转的窗口，可能包含多输入变化和毛刺。')
            observed['gate_sample'] = {pin:wave.before(alias,stop) for pin,alias in tap.items()}
            observed['pin_transitions'] = isolated_pin_transitions(wave,gate,start,stop) if lane_active else []
            observed['gate_match'] = sample_matches(gate, observed['gate_sample'])
        fragment = group['accumulation'] if parent=='int_add' else group
        index = {gate['id']:gate for gate in gates}
        for link in fragment['links']:
            a,b = (index[link[k]] for k in ('from_id','to_id'))
            src_pin,dst_pin = link['from_pin'],link['to_pin']
            ident = 'edge:'+a['id']+'.'+src_pin+'>'+b['id']+'.'+dst_pin
            wire(ident,a['instance']+'.'+src_pin+' → '+b['instance']+'.'+dst_pin,lane,
                 a['probes'][src_pin],b['probes'][dst_pin],start,stop,parent=parent)
    for step in group.get('rtl_steps', []):
        start, stop = (l,s1) if step['parent'] in ('fp_align','fp_sum') else (s1,s2)
        add(step['id'],step['label'],lane,step['inputs'],step['outputs'],start,stop,
            kind='rtl_window',parent=step['parent'],notes=step['description'])
    for key,edge in [('s1',s1),('s2',s2)]:
        add(key,key.upper()+' 算术寄存器', 'fp64' if fmt=='F64' else 'fp32' if fp else 'int',
            stage[key+'_cp'],stage[key+'_q'],edge,edge+100000,edge,'clock_to_q',
            notes='lane 0；PT 显示的最长路径可能落在其他 lane 或位。')
    add('result','结果 / flags / overflow','common',stage['s2_q'],('result','flags','overflow'),s2,c)
    busy = add('pending',f'ctx {ctx} pending','control',None,pending+'_Q',s1,end,s1,'activity')
    changes = transition(wave,[pending+'_Q'],s1,end)
    set_time = next((t for t,_,v in changes if v=='1'),None)
    clear_time = next((t for t,_,v in changes if v=='0' and set_time is not None and t>set_time),None)
    if set_time is not None and clear_time is not None:
        busy['residence_ps'] = [ps(set_time),ps(clear_time)]
        busy['residence_cycles'] = bisect_right(wave.edges,clear_time)-bisect_right(wave.edges,set_time)
    add('write_mux',f'ctx {ctx} 写回选择 → D','common',['result','out_ctx','io_out_valid'],write+'_D',s2,c,
        notes='观察本笔上下文写回寄存器的低位 D。')
    commit = add('commit',f'ctx {ctx} 上下文写回','common',write+'_CP',write+'_Q',c,end,c,'clock_to_q',
                 notes='本上下文的低位 Q。完整数据由上下文读回校验。')
    if not committed:
        commit['flags'].append('no_commit')
    if committed and intvalue(wave.before('io_in_bits_ctx',c))==ctx:
        changes_ctx = transition(wave,['io_in_bits_ctx','io_in_bits_clear'],c,c+400000)
        stop = changes_ctx[0][0] if changes_ctx else c+400000
        add('feedback','写回 Q → ALU 的 C','common',write+'_Q','context_acc',c,stop,
            notes='上下文保持选中时，从其已探测低位 Q 到 C 读出总线的活动窗口。')
    add('seed','上下文 seed','common',['io_seed_valid','io_seed_bits_data','io_seed_bits_ctx'],None,l,c,
        notes='种子初始化单独写入；当前行显示与本笔 MAC 的关系。')['flags'] = ['precondition']
    by_id = {r['id']:r for r in rows}
    if accepted and (stage_valid or interrupted):
        for id in ('s1','s1_valid','fp_special_reg'):
            if id in by_id:
                by_id[id].update(residence_ps=[ps(s1),ps(s2)],residence_cycles=(s2-s1)/p_fs)
    if stage_valid and committed:
        for id in ('s2','s2_valid'):
            by_id[id].update(residence_ps=[ps(s2),ps(c)],residence_cycles=(c-s2)/p_fs)
    if interrupted:
        for row in rows:
            if row['window_ps'][0]>=ps(s2) and row['id'] not in ('pending','seed'):
                row['flags'].append('interrupted')
    if fp and wave.before(stage['special_select_q'],s2)=='1':
        for row in rows:
            if row['id'] in ('fp_lzc','fp_norm','fp_round') or row.get('parent') in ('fp_lzc','fp_norm','fp_round'):
                row['flags'].append('bypassed')
    if not lane_active:
        for row in rows:
            if row['lane'] in ('int','fp32','fp64'):
                row['flags'].append('masked_lane')
    return rows,[ps(t) for t in (l,s1,s2,c)],trace


def read_hex(wave,signal,time):
    value = intvalue(wave.before(signal,time))
    return None if value is None else hex(value)


def check_product(wave, case, tx, family, group, edge):
    if tx['special']:
        return dict(status='special_bypass')
    fmt = Format[case]
    a, b = (int(tx[key],16) for key in ('a','b'))
    if group['signed']:
        width = group['operand_bits']
        expected = (signed(a,width)*signed(b,width)) & ((1<<(2*width))-1)
        if not tx['mask'] & 1:
            # Input isolation and the retained register term have separate logic.
            return dict(status='masked_lane')
        samples = {bit: intvalue(wave.before(alias,edge)) for bit,alias in family['s1_d']['bits']}
        actual = (sum(value<<bit for bit,value in samples.items())
                  if len(samples) == 2*width and None not in samples.values() else None)
    else:
        if not tx['mask'] & 1:
            return dict(status='masked_lane')
        source_e, source_m = ENCODINGS[fmt]
        dst = Format.F64 if fmt == Format.F64 else Format.F32
        exp, frac = ENCODINGS[dst]
        b &= (1<<(source_e+source_m+1))-1
        mantissas = []
        for bits in (a,b):
            v = decode(bits,fmt)
            encoded = to_bits(v.magnitude,dst)
            exponent = (encoded>>frac)&((1<<exp)-1)
            mantissas.append((encoded & ((1<<frac)-1)) | (int(exponent != 0)<<frac))
        expected = mantissas[0]*mantissas[1]
        actual = intvalue(wave.before(family['product'],edge))
    return dict(expected=hex(expected), observed=None if actual is None else hex(actual),
                status='match' if expected == actual else 'mismatch')


def verify_pin_transitions(wave, cases, groups, require_positive):
    def at_pin(gate, pin, time, value):
        t = round(time*1000)
        alias = gate['probes'][pin]
        return (t,value) in wave.changes(alias,t,t+1) and wave.before(alias,t) != value

    count = 0
    negative_control = False
    for case in cases:
        group = groups[format_group(case['format'])]
        gates = {g['id']:g for g in group['nodes'] + group.get('accumulation', {}).get('nodes', [])}
        for tx in case['transactions']:
            for row in tx['rows']:
                for pair in row.get('pin_transitions', []):
                    gate = gates[row['id']]
                    a,b = pair['input_ps'],pair['output_ps']
                    start,stop = row['window_ps']
                    edge_window = tx['edges_ps'][1:3] if row['parent']=='int_add' else tx['edges_ps'][:2]
                    if not ([start,stop] == edge_window and start <= a <= b < stop
                            and at_pin(gate,pair['input_pin'],a,pair['input_value'])
                            and at_pin(gate,pair['output_pin'],b,pair['output_value'])):
                        raise ValueError(f'Pin transition disagrees with the VCD: {pair}')
                    if a < b:
                        count += 1
                        negative_control |= not at_pin(gate,pair['output_pin'],b+1000,pair['output_value'])
    if require_positive and (not count or not negative_control):
        raise ValueError('Missing positive propagation or one-cycle timestamp negative control')
    return dict(positive_pin_pairs_checked=count, shifted_timestamp_rejected=negative_control)


def parse_violations(log):
    events = []
    current = None
    for line in log.splitlines():
        if re.search(r'Timing violation',line,re.I):
            if current:
                events.append(current)
            current = {'lines':[line],'instance':line.rsplit(' in ',1)[-1]}
        elif current:
            if not line.strip() and len(current['lines'])>1:
                events.append(current)
                current=None
            elif line.strip():
                current['lines'].append(line)
    if current:
        events.append(current)
    for event in events:
        match = re.search(r'(\$\w+)\(\s*.*?:(\d+)\s*,\s*.*?:(\d+)', '\n'.join(event['lines']))
        event.update(check=match[1] if match else None,
                     time_ps=ps(max(int(match[2]),int(match[3]))) if match else None)
    return events


def observed_activity(rows, edges, period_ps):
    blocked = {'masked_lane','interrupted','bypassed','no_commit'}
    spans = []
    for row in rows:
        if blocked.intersection(row['flags']) or row['kind'] in ('clock_to_q','event','activity'):
            continue
        span = row.get('late_span_ps',[row['reference_ps'],row['stable_ps']])
        if None not in span:
            spans.append(span)
    total = []
    for start,stop in zip(edges,edges[1:]):
        used,last = 0,start
        for a,b in sorted((max(a,start),min(b,stop)) for a,b in spans if a<stop and b>start):
            used += max(0,b-max(a,last))
            last = max(last,b)
        total.append(used/period_ps)
    return total


def analyze(wave, by_format, cases, period_ps, violations, groups, reference_wave=None, taps=None):
    period_fs=period_ps*1000
    result=[]
    for case in cases:
        family = by_format[case['format']]
        group = groups[format_group(case['format'])]
        transactions=[]
        for tx in case['transactions']:
            rows,edges,trace = measurements(wave,case['format'],tx,family,period_fs,group,reference_wave)
            product = check_product(wave,case['format'],tx,family,group,round(edges[1]*1000))
            commit = round(edges[3]*1000)
            sampled={'result':read_hex(wave,'result',commit),
                     'flags':intvalue(wave.before('flags',commit)),
                     'overflow':intvalue(wave.before('overflow',commit)),
                     'valid':intvalue(wave.before('io_out_valid',commit))}
            if tx['aborted']:
                observed = dict(reset=trace['reset_ps'] is not None, valid=sampled['valid']==0,
                                commit=trace['commit_ps'] is None)
            else:
                observed = {k:tx[k]==sampled[k] for k in ('result','flags','overflow')}
                observed['valid'] = trace['commit_ps'] is not None
            observed['accepted'] = trace['accepted_ps'] is not None
            for row in rows:
                if row['id']=='input':
                    observed['input']=all(intvalue(wave.before(signal,round(edges[1]*1000)))==desired
                                          for signal,desired in [('io_in_bits_a',int(tx['a'],16)),('io_in_bits_b',int(tx['b'],16)),
                                                                 ('io_in_bits_mask',tx['mask']),('io_in_bits_ctx',tx['ctx']),
                                                                 ('io_in_valid',1)])
            tied = [v for v in violations if v['time_ps'] is not None and edges[0] <= v['time_ps'] < edges[3]+100]
            for row in rows:
                if 'late_span_ps' in row:
                    row['late_delay_cycles'] = (row['late_span_ps'][1]-row['late_span_ps'][0])/period_ps
                row['delay_cycles'] = row['delay_ps']/period_ps if row['delay_ps'] is not None else None
                if taps and tied:
                    endpoints = {taps[p]['scope'] for p in row['inputs']+row['outputs']}
                    row['timing_checks'] = [{key:v[key] for key in ('instance','check','time_ps')}
                        for v in tied if v['instance'] in endpoints]
            trace['observed_activity_cycles'] = observed_activity(rows,[trace['origin_ps'],*edges[1:]],period_ps)
            sampled['stage0_ctx'] = context_sample(wave,0,round(edges[2]*1000))
            sampled['stage1_ctx'] = context_sample(wave,1,commit)
            sampled['out_ctx'] = intvalue(wave.before('out_ctx',commit))
            if not tx['aborted']:
                observed['stage_contexts'] = sampled['stage0_ctx']==sampled['stage1_ctx']==tx['ctx']
            if tx['continuous_pair']:
                for row in rows:
                    identity = sampled['stage0_ctx'] if row['window_ps'][1]<=edges[2] else sampled['stage1_ctx']
                    if identity != tx['ctx']:
                        row['flags'].append('transaction_mismatch')
            for row in rows:
                row.update(transaction_id=tx['transaction_id'],ctx=tx['ctx'])
            transactions.append({**tx,'edges_ps':edges,'trace':trace,'rows':rows,'sampled':sampled,'checks':observed,
                                 'product_check':product,
                                 'timing_violations':tied,
                                 'numeric_match':all(observed.values())})
        readback = {}
        for ctx,expected in case['readback'].items():
            read=wave.edges[expected['cycle']-1]-1
            state = read_hex(wave,'state',read)
            flags = intvalue(wave.before('state_flags',read))
            match = ((state,flags)==(expected['state'],expected['sticky'])
                     and intvalue(wave.before('io_readCtx',read))==ctx)
            readback[ctx] = dict(state=state,sticky=flags,match=match)
        state,flags = (readback[min(readback)][k] for k in ('state','sticky'))
        for a,b in zip(transactions,transactions[1:]):
            if a['ctx']==b['ctx'] and a['trace']['accepted_ps'] is not None and b['trace']['accepted_ps'] is not None:
                a['same_ctx_issue_cycles'] = (b['trace']['accepted_ps']-a['trace']['accepted_ps'])/period_ps
        result.append({**case,'transactions':transactions,'sampled_state':state,'sampled_sticky':flags,
                       'observed_readback':readback,'state_match':all(item['match'] for item in readback.values())})
    add_pair_evidence(result,period_ps)
    return result


def verify_pair_identity(case,period_ps):
    txs = case['transactions']
    if len(txs)!=2 or [t['ctx'] for t in txs] != [0,1]:
        raise ValueError('Dual injection must preserve the two independent contexts')
    if len({t['transaction_id'] for t in txs})!=2:
        raise ValueError('Dual injection requires two unique transaction IDs')
    a,b = (t['trace'] for t in txs)
    if (b['launch_ps']-a['launch_ps']!=period_ps
            or b['first_capture_ps']!=a['second_capture_ps']
            or b['second_capture_ps']-a['second_capture_ps']!=period_ps):
        raise ValueError('Dual injection timing is not adjacent at the arithmetic registers')
    for t in txs:
        if t['sampled']['stage0_ctx']!=t['ctx'] or t['sampled']['stage1_ctx']!=t['ctx']:
            raise ValueError('Dual injection context does not follow its pipeline captures')
        if t['trace']['commit_ps'] is not None and t['sampled']['out_ctx']!=t['ctx']:
            raise ValueError('Dual injection commits to the wrong context')
    return True


def add_pair_evidence(cases,period_ps):
    references = {(c['format'],c['scenario']):c for c in cases}
    for case in cases:
        if case['scenario']!='dual':
            continue
        verify_pair_identity(case,period_ps)
        first,second=case['transactions']
        origin=first['trace']['origin_ps']
        for i,tx in enumerate(case['transactions'],1):
            reference=references[(case['format'],f'dual_reference_t{i}')]['transactions'][0]
            if any(tx[key]!=reference[key] for key in ('ctx','a','b','accumulator','result')):
                raise ValueError('Isolated replay does not match the dual-injection operand identity')
            reference_rows={row['id']:row for row in reference['rows']}
            tx['common_origin_ps']=origin
            tx['isolated_reference_id']=reference['transaction_id']
            for row in tx['rows']:
                row['common_origin_ps']=origin
                other=reference_rows.get(row['id'])
                if other and other.get('late_span_ps'):
                    row['isolated_reference']=dict(transaction_id=reference['transaction_id'],
                        delay_cycles=other['late_delay_cycles'],late_span_ps=other['late_span_ps'])
                if row.get('first_ps') is not None and row['first_ps']<row['window_ps'][0]:
                    raise ValueError('Dual-injection row contains output activity before its launch window')
        commit_a,commit_b=(tx['trace']['commit_ps'] for tx in (first,second))
        case['pipeline']=dict(
            common_origin_ps=origin, transaction_ids=[t['transaction_id'] for t in (first,second)],
            issue_interval_cycles=(second['trace']['accepted_ps']-first['trace']['accepted_ps'])/period_ps,
            commit_interval_cycles=(commit_b-commit_a)/period_ps if None not in (commit_a,commit_b) else None,
            simultaneous_capture_ps=first['trace']['second_capture_ps'],
            overlap_ps=[max(first['trace']['first_capture_ps'],second['trace']['launch_ps']),
                        min(first['trace']['second_capture_ps'],second['trace']['first_capture_ps'])],
            output_valid_continuous=second['trace'].get('output_valid_continuous',False),
            identity_checked=True)


def verify_pair_report(cases,period_ps):
    pairs=[case for case in cases if case['scenario']=='dual']
    if {case['format'] for case in pairs}!={case['format'] for case in cases}:
        raise ValueError('Each measured precision needs one complete dual-injection case')
    for case in pairs:
        verify_pair_identity(case,period_ps)
        if any(row['transaction_id']!=tx['transaction_id'] or row['ctx']!=tx['ctx'] or
               row['common_origin_ps']!=case['pipeline']['common_origin_ps']
               for tx in case['transactions'] for row in tx['rows']):
            raise ValueError('Pair observation belongs to another transaction or origin')
        modified=deepcopy(case)
        modified['transactions'][0]['ctx'],modified['transactions'][1]['ctx']=1,0
        try:
            verify_pair_identity(modified,period_ps)
        except ValueError:
            pass
        else:
            raise ValueError('Pair context negative control was accepted')
        modified=deepcopy(case)
        modified['transactions'][1]['trace']['first_capture_ps']+=period_ps
        try:
            verify_pair_identity(modified,period_ps)
        except ValueError:
            continue
        raise ValueError('Pair one-cycle offset negative control was accepted')
    return dict(formats=len(pairs),transactions=2*len(pairs),
                numeric_matches=sum(tx['numeric_match'] for c in pairs for tx in c['transactions']),
                context_readback_matches=sum(c['state_match'] for c in pairs),
                identity_checked=True,swapped_context_rejected=True,shifted_capture_rejected=True)
