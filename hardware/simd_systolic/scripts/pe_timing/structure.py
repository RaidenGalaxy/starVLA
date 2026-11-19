"""Selected arithmetic cones from the qualified TSMC7 PE and its cell model."""
from collections import Counter
from itertools import product
import re

from simd_eval.reference import Format, WIDTHS, ACC_WIDTHS

from .probes import INTEGER_LANE0_SUFFIXES


INTEGER_RTL = 'src/main/scala/simd/Arithmetic.scala'
FP_RTL = 'rtl/SimdFpF2Core.sv'
PREFIX_RTL = 'rtl/PrefixAdd.sv'


def source(root, path, expression):
    lines = (root / path).read_text().splitlines()
    matches = [i for i, line in enumerate(lines, 1) if expression in line]
    if len(matches) != 1:
        raise ValueError(f'Expected one RTL reference for {path}: {expression}')
    return dict(path=path, line=matches[0], expression=expression)


def cell_models(path):
    models = {}
    for name, body in re.findall(r'(?ms)^module\s+(\w+)\s*\((.*?)^endmodule', path.read_text()):
        pins = {}
        for direction, declaration in re.findall(r'(?m)^\s*(input|output)\s+([^;]+);', body):
            pins.setdefault(direction, []).extend(pin.strip() for pin in declaration.split(','))
        if 'input' not in pins or 'output' not in pins:
            continue
        if set(pins['input']) & {'CP', 'CPN', 'G'}:
            continue
        logic = re.findall(r'(?m)^\s*(and|nand|or|nor|xor|xnor|buf|not)\s*\(([^;]+)\);',
                           body.split('specify', 1)[0])
        models[name] = (pins, [(op, nets.replace(' ', '').split(',')) for op, nets in logic])
    return models


def truth_table(pins, logic):
    functions = {
        'and': all, 'nand': lambda v: not all(v), 'or': any, 'nor': lambda v: not any(v),
        'xor': lambda v: sum(v) % 2, 'xnor': lambda v: 1 - sum(v) % 2,
        'buf': lambda v: v[0], 'not': lambda v: not v[0],
    }
    table = {}
    for bits in product((0, 1), repeat=len(pins['input'])):
        values = dict(zip(pins['input'], bits))
        for op, (out, *ins) in logic:
            values[out] = int(functions[op]([values[pin] for pin in ins]))
        table[''.join(map(str, bits))] = {pin: values[pin] for pin in pins['output']}
    return table


class Cone:
    def __init__(self, body, instances, models, endpoints):
        self.instances = instances
        self.models = models
        self.drivers = {}
        for name, (cell, pins) in instances.items():
            if cell in models:
                for pin in models[cell][0]['output']:
                    net = pins.get(pin)
                    if net:
                        if net in self.drivers:
                            raise ValueError(f'Multiple combinational drivers for {net}')
                        self.drivers[net] = (name, pin)
        aliases = dict(re.findall(r"(?m)^\s*assign\s+(\w+(?:\[\d+\])?)\s*=\s*(\w+(?:\[\d+\])?)\s*;", body))
        self.reached = set()
        self.cuts = set()
        pending = list(endpoints)
        seen = set()
        while pending:
            net = pending.pop()
            if net in seen:
                continue
            seen.add(net)
            if net in aliases:
                pending.append(aliases[net])
            elif net in self.drivers:
                inst, pin = self.drivers[net]
                self.reached.add((inst, pin))
                cell, pins = instances[inst]
                pending.extend(pins[p] for p in models[cell][0]['input'] if pins.get(p))
            else:
                self.cuts.add(net)

    def half_adder(self):
        count = Counter(name for name, _ in self.reached
                        if self.instances[name][0].startswith('HA1D'))
        return min((name for name in count if count[name] == 2), key=lambda n: int(n[1:]))

    def describe(self, name, group, scope):
        cell, connections = self.instances[name]
        pins, logic = self.models[cell]
        if not any(inst == name for inst, _ in self.reached):
            raise ValueError(f'{scope}.{name} is outside the verified endpoint cone')
        table = truth_table(pins, logic)
        symbol = cell.split('BWP')[0]
        if symbol.startswith(('FA1D', 'HA1D')):
            for bits, values in table.items():
                count = bits.count('1')
                if values != dict(S=count % 2, CO=count // 2):
                    raise ValueError(f'Invalid adder truth table for {cell}')
            kind = 'fa' if len(pins['input']) == 3 else 'ha'
        else:
            kind = 'gate'
        return dict(id=f'gate_{group.lower()}_{name}', instance=name, scope=scope, cell=cell,
                    symbol=symbol, kind=kind, inputs=pins['input'], outputs=pins['output'],
                    nets=connections, table=table)


def verify_links(nodes, links):
    nodes = {node['id']: node for node in nodes}
    for link in links:
        a, b = (nodes[link[key]] for key in ('from_id', 'to_id'))
        op, ip, net = (link[key] for key in ('from_pin', 'to_pin', 'net'))
        if (op not in a['outputs'] or ip not in b['inputs'] or a['scope'] != b['scope']
                or a['nets'][op] != net or b['nets'][ip] != net):
            raise ValueError(f'Invalid netlist connection: {link}')


def format_group(fmt):
    return fmt if fmt.startswith('I') else 'FP64' if fmt == 'F64' else 'FP32'


def select_gates(cone, representatives, key, scope, endpoints, end_label, taps):
    nodes = [cone.describe(name, key, scope) for name in representatives]
    links = []
    for a in nodes:
        for pin in a['outputs']:
            net = a['nets'][pin]
            a.setdefault('terminal', {}).update(
                {pin: end_label[endpoints.index(net)]} if net in endpoints else {})
            for b in nodes:
                for sink in b['inputs']:
                    if b['nets'][sink] == net:
                        links.append(dict(from_id=a['id'], from_pin=pin, to_id=b['id'],
                                          to_pin=sink, net=net))
        a['probes'] = {}
        for pin in a['inputs'] + a['outputs']:
            alias = a['id'] + '_' + pin
            if alias in taps:
                raise ValueError(f'Duplicate probe: {alias}')
            a['probes'][pin] = alias
            taps[alias] = dict(scope=scope+'.'+a['instance'], expression=pin, width=1)
    verify_links(nodes, links)
    return nodes, links


def extract(root, indexed, model, taps):
    bodies, instances = indexed
    models = cell_models(model)
    groups = {}
    specs = [
        ('I4', '', 4, ['U1670', 'U32585']), ('I8', '_16', 8, ['U19', 'U19124']),
        ('I16', '_24', 16, ['U1300', 'U4671']),
        ('I32', '_28', 32, ['U28518', 'U28519']),
        ('I64', '_30', 64, ['U28233', 'U28234']),
        ('FP32', 'fps_u', 24, ['U1852']), ('FP64', 'd', 53, ['U4944', 'U4947']),
    ]
    for key, stem, width, representatives in specs:
        integer = key.startswith('I')
        if integer:
            scope, mod = 'tb.dut.alu', 'SimdAlu'
            registers = [f'pieces_prod{stem}_reg_{bit}_' for bit in range(2*width)]
            endpoints = [instances[mod][reg][1]['D'] for reg in registers]
            end_label = [f'{reg}.D' for reg in registers]
            rtl = source(root, INTEGER_RTL, 'RegEnable(a*b,ce)')
        else:
            wrapper = instances['SimdAlu'][stem][0]
            scope, mod = f'tb.dut.alu.{stem}.core', instances[wrapper]['core'][0]
            endpoints = [f'product[{bit}]' for bit in range(2*width)]
            end_label = endpoints
            rtl = source(root, FP_RTL, 'assign product = mantissa_a * mantissa_b;')
        cone = Cone(bodies[mod], instances[mod], models, endpoints)
        if key == 'FP32':
            representatives.append(cone.half_adder())
        nodes, links = select_gates(cone, representatives, key, scope, endpoints, end_label, taps)
        if not any(n['terminal'] for n in nodes) and key != 'I8':
            raise ValueError(f'Missing expected product endpoint: {key}')
        if key != 'FP32' and len(links) != 1:
            raise ValueError(f'Missing expected representative link: {key}')
        counts = Counter(instances[mod][name][0].split('BWP')[0]
                         for name in {name for name, _ in cone.reached})
        hold_bits = [bit for bit, reg in enumerate(registers)
                     if instances[mod][reg][1]['Q'] in cone.cuts] if integer else []
        groups[key] = dict(nodes=nodes, links=links, scope=scope, module=mod, operand_bits=width,
                           product_bits=2*width, signed=integer, source=rtl,
                           hold_feedback_bits=hold_bits, topology='mapped_gate_network',
                           cone_cell_counts=dict(sorted(counts.items())), cone_cut_count=len(cone.cuts))
    for key, names in [
        ('I4',['U13841','U13842','U13844']),
        ('I8',['U14126','U4466','U14128']),
        ('I16',['U1009','U28858','U28859','U28860']),
        ('I32',['U26291','U28848','U28849','U28850']),
        ('I64',['U3857','U28853','U28854','U28855']),
    ]:
        group = groups[key]
        scope = group['scope']
        fmt = Format[key]
        suffix = INTEGER_LANE0_SUFFIXES[fmt]
        width = ACC_WIDTHS[fmt]+1
        group['lanes'] = 64//WIDTHS[fmt]
        registers = [f'pieces_reg{suffix}_reg_{bit}_' for bit in range(width)]
        targets = [instances['SimdAlu'][reg][1]['D'] for reg in registers]
        cone = Cone(bodies['SimdAlu'],instances['SimdAlu'],models,targets)
        nodes, links = select_gates(cone,names,key+'_acc',scope,targets,
                                   [f'{reg}.D' for reg in registers],taps)
        if len(links) != len(nodes)-1 or not any(n['terminal'].get(n['outputs'][0]) == registers[1]+'.D'
                                                  for n in nodes):
            raise ValueError(f'Missing verified accumulation path to result bit 1: {key}')
        group['accumulation'] = dict(
            nodes=nodes, links=links, width=width, product_bits=group['product_bits'],
            sources=[
                source(root,INTEGER_RTL,'RegEnable(a*b,ce),RegEnable(acc,ce)'),
                source(root,INTEGER_RTL,'prod.pad(aw+1)+old.pad(aw+1)'),
                source(root,INTEGER_RTL,'(result(aw)^result(aw-1))'),
            ])
    # Negative controls execute against the same inventory used by the SVG.
    fp64 = groups['FP64']
    for error in ({'from_pin': 'A'}, {'net': 'intentionally_wrong_net'}):
        try:
            verify_links(fp64['nodes'], [{**fp64['links'][0], **error}])
        except ValueError:
            continue
        raise ValueError('Connectivity validator accepted an invalid edge')
    return groups


def rtl_details(root, groups, indexed, families, taps):
    """Tie RTL-level groupings to mapped ports where the endpoints survive."""
    bodies, instances = indexed
    for key, fmt in [('FP32', 'F8'), ('FP64', 'F64')]:
        group = groups[key]
        core, scope = group['module'], group['scope']
        family = families[fmt]
        width = 3*group['operand_bits']+4
        mantissa = group['operand_bits']-1
        abs_width = 63 if key == 'FP64' else 31

        def port(alias, hierarchy, pin):
            mod = core
            for inst in hierarchy:
                mod, connections = instances[mod][inst]
            if pin not in connections:
                raise ValueError(f'Missing mapped port {hierarchy}.{pin}')
            for size in re.finditer(r'(?m)^\s*(?:input|output)\s+(?:\[(\d+):(\d+)\]\s*)?([^;]+);',
                                    bodies[mod]):
                if pin not in {p.strip() for p in size[3].split(',')}:
                    continue
                bits = int(size[1])-int(size[2])+1 if size[1] else 1
                signal = key.lower()+'_detail_'+alias+'_'+pin
                if signal in taps:
                    raise ValueError(f'Duplicate probe: {signal}')
                taps[signal] = dict(scope='.'.join([scope, *hierarchy]), expression=pin, width=bits)
                return signal
            raise ValueError(f'Missing mapped port declaration {mod}.{pin}')

        adders = {}
        for name in ('positive_sum', 'negative_sum'):
            adders[name] = {pin:port(name, [name], pin) for pin in ('a', 'b', 'cin', 'result')}
        inc = {pin:port('increment', ['i_fpnew_rounding', 'increment'], pin)
               for pin in ('a', 'cin', 'result')}
        lzc_empty = port('lzc', ['i_lzc'], 'empty_o')
        rounding_inputs = [
            family['i_fpnew_rounding_abs_value_i'],
            port('rounding', ['i_fpnew_rounding'], 'round_sticky_bits_i'),
        ]
        steps = []

        def add(id, parent, label, explanation, refs, inputs=(), outputs=()):
            steps.append(dict(
                id=f'{key.lower()}_{id}', parent=parent, label=label, description=explanation,
                sources=[source(root, *ref) for ref in refs],
                inputs=[p for p in inputs if p], outputs=[p for p in outputs if p],
            ))

        add('fp_exp_delta', 'fp_align', '指数差 / 移位量', '计算指数差并限幅右移量。',
            [(FP_RTL,'assign exponent_difference ='), (FP_RTL,'begin : addend_shift_amount')])
        add('fp_c_shift', 'fp_align', 'C 尾数右移', '移位输出总线可见，移位量端点在网表中未保留。',
            [(FP_RTL,'assign {addend_after_shift, addend_sticky_bits}')],
            outputs=[family['addend_after_shift']])
        add('fp_c_sticky', 'fp_align', '低位 OR 归约', 'C 的移出位归约后影响减法进位及最终 sticky。',
            [(FP_RTL,'assign sticky_before_add     =')])
        for name, key_id, sign, direction in [
            ('positive_sum','fp_sum_pos','正向候选','同号求和，异号求正向差，注入进位受 sticky 控制。'),
            ('negative_sum','fp_sum_neg','反向差','以对齐 C 减去乘积。异号且正向无进位时选此结果。'),
        ]:
            p = adders[name]
            add(key_id, 'fp_sum', f'{sign} {width}b 前缀加法',
                direction+'RTL 先生成 P=A⊕B、G=A·B，再跨距 '+
                ' / '.join(str(1<<i) for i in range((width-1).bit_length()))+
                ' 归并，最后形成进位及和。波形取该实例端口。',
                [(FP_RTL,f')) {name}('), (PREFIX_RTL,'assign p[0]=a^b;'),
                 (PREFIX_RTL,'assign g[s+1][i]=g[s][i]|'), (PREFIX_RTL,'assign result[i]=p[0][i]^')],
                [p['a'],p['b'],p['cin']],[p['result']])
        add('fp_lzc_tree', 'fp_lzc', f'{2*(mantissa+1)+3}b 前导零树',
            '二叉树逐级归并非零标记与优先位置，观察计数与全零端口。',
            [('rtl/lzc.sv','assign present[i]='),('rtl/lzc.sv','assign idx[i]=')],
            [family['i_lzc_in_i']], [family['i_lzc_cnt_o'], lzc_empty])
        add('fp_norm_shift', 'fp_norm', '规格化移位 / 指数修正',
            '由指数及 LZC 选择左移量，再依据最高位进行一位修正。',
            [(FP_RTL,'assign sum_shifted'), (FP_RTL,'always_comb begin : small_norm')])
        add('fp_norm_sticky', 'fp_norm', '舍入位 / sticky 归约',
            '规格化丢弃位与寄存后的 sticky 合并，形成舍入输入。',
            [(FP_RTL,'assign sticky_after_norm'), (FP_RTL,'assign round_sticky_bits  =')],
            outputs=[rounding_inputs[1]])
        add('fp_round_decide', 'fp_round', 'RNE 判定', '输入低位和 round/sticky，输出条件增量的 cin。',
            [(FP_RTL,"2'b10: round_up = abs_value_i[0];")], rounding_inputs, [inc['cin']])
        add('fp_round_increment', 'fp_round', f'{abs_width}b 条件增量',
            '零加数的并行前缀增量器，四舍六入、遇中点取偶的判定结果接 cin。',
            [(FP_RTL,'SimdPrefixAdd #(.W(AbsWidth)) increment')],
            [inc['a'], inc['cin']], [inc['result']])
        group['rtl_steps'] = steps
