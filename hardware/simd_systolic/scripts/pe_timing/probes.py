"""Resolve gate-level PE probes against the exact synthesized Verilog."""
import re

from simd_eval.reference import Format, WIDTHS, ACC_WIDTHS

INTEGER_LANE0_SUFFIXES = {
    Format.I4: '', Format.I8: '_16', Format.I16: '_24', Format.I32: '_28', Format.I64: '_30',
}
FORMATS = (*INTEGER_LANE0_SUFFIXES, Format.F4, Format.F8, Format.F16, Format.BF16, Format.F32, Format.F64)
REG = re.compile(r'(?m)^\s*(\w+)\s+(\w+)\s*\(([^;]*?)\)\s*;')
PORT = re.compile(r'\.(\w+)\s*\(([^()]*)\)')


def retimed_fp_register(name):
    return bool(re.search(r'(?:^|_)finish(?:_\w+)?_reg(?:_|$)', name))


def index(netlist):
    bodies = dict(re.findall(r'(?ms)^module\s+(\w+)\s*\((.*?)^endmodule', netlist.read_text()))
    instances = {mod: {name:(cell, {pin:net.strip() for pin,net in PORT.findall(pins)})
                       for cell,name,pins in REG.findall(body)}
                 for mod,body in bodies.items()}
    return bodies, instances


def resolve(netlist, indexed=None):
    bodies, instances = indexed if indexed is not None else index(netlist)
    taps = {}
    rows = {}

    def probe(name, scope, expression, width=1):
        if name in taps:
            raise ValueError(f'Duplicate waveform alias: {name}')
        taps[name] = dict(scope=scope, expression=expression, width=width)
        return name

    def gate(name, scope, module, inst, pin):
        if pin not in instances[module][inst][1]:
            raise ValueError(f'Missing {scope}.{inst}.{pin}')
        return probe(name, scope + '.' + inst, pin)

    def bus(name, scope, module, stem, width, pin):
        aliases = []
        for bit in range(width):
            cell = f'{stem}{bit}_'
            if cell in instances[module] and pin in instances[module][cell][1]:
                aliases.append((bit, gate(f'{name}_{bit}', scope, module, cell, pin)))
        if not aliases:
            raise ValueError(f'Missing physical bits of {scope}.{stem}')
        return dict(bits=aliases, width=width)

    def tap_signal(name, scope, module, signal):
        declaration = re.search(r'(?m)^\s*(?:wire|input|output)\s+(?:\[(\d+):(\d+)\]\s*)?' +
                                re.escape(signal) + r'\s*;', bodies[module])
        if declaration is None:
            return None
        width = int(declaration[1])-int(declaration[2])+1 if declaration[1] else 1
        return probe(name, scope, signal, width)

    for name, width in [('clock',1), ('io_in_valid',1), ('io_in_bits_a',64),
                        ('io_in_bits_b',64), ('io_in_bits_fmt',4), ('io_in_bits_mask',16),
                        ('io_in_bits_ctx',4), ('io_in_bits_clear',1), ('reset',1),
                        ('io_readCtx',4), ('io_seed_valid',1), ('io_seed_bits_ctx',4), ('io_seed_bits_data',512),
                        ('io_out_valid',1), ('io_pending',16)]:
        probe(name, 'tb.dut', name, width)
    probe('drive_index', 'tb', 'drive_index', 32)
    probe('out_ctx', 'tb.dut.alu', 'io_out_bits_ctx', 4)
    probe('result', 'tb.dut.alu', 'io_out_bits_data', 512)
    probe('flags', 'tb.dut', 'io_out_bits_flags', 5)
    probe('overflow', 'tb.dut', 'io_out_bits_overflow', 16)
    probe('state', 'tb.dut', 'io_readData', 512)
    probe('state_flags', 'tb.dut', 'io_readFlags', 5)
    probe('context_acc', 'tb.dut.alu', 'io_in_bits_acc', 512)
    for stage in range(2):
        for pin in ('CP','D','Q'):
            gate(f'valid{stage}_{pin}', 'tb.dut.alu', 'SimdAlu', f'valid_{stage}_reg', pin)
        for field, width in [('fmt',4),('ctx',4),('mask',16)]:
            stem = ('q_r_' if stage == 0 else 'q_') + f'{field}_reg_'
            for pin in ('D','Q'):
                bus(f'meta{stage}_{field}'+('_d' if pin=='D' else ''), 'tb.dut.alu','SimdAlu',stem,width,pin)
    for ctx in range(16):
        for pin in ('CP','D','Q'):
            gate(f'pending{ctx}_{pin}', 'tb.dut','SimdPE',f'pending_{ctx}_reg',pin)
            gate(f'write{ctx}_{pin}', 'tb.dut','SimdPE',f'accum_{ctx}_reg_0_',pin)

    for fmt in FORMATS:
        key = fmt.name.lower()
        family = {}
        rows[fmt.name] = family
        if fmt < Format.F4:
            suffix = INTEGER_LANE0_SUFFIXES[fmt]
            family['acc_q'] = bus(f'{key}_acc_q','tb.dut.alu','SimdAlu','pieces_old_16_reg_',32,'Q')
            for key2, stem, width in [('s1','pieces_prod',2*WIDTHS[fmt]),
                                      ('s2','pieces_reg',ACC_WIDTHS[fmt]+1)]:
                stem += suffix + '_reg_'
                family[key2+'_d'] = bus(f'{key}_{key2}_d','tb.dut.alu','SimdAlu',stem,width,'D')
                family[key2+'_q'] = bus(f'{key}_{key2}_q','tb.dut.alu','SimdAlu',stem,width,'Q')
                family[key2+'_cp'] = gate(f'{key}_{key2}_cp','tb.dut.alu','SimdAlu',stem+'0_','CP')
            continue
        unit = 'd' if fmt == Format.F64 else 'fps_u'
        family_key = 'fp64' if fmt == Format.F64 else 'fp32'
        existing = next((v for v in rows.values() if v.get('unit') == unit), None)
        if existing:
            rows[fmt.name] = existing
            continue
        mod = instances['SimdAlu'][unit][0]
        scope = f'tb.dut.alu.{unit}'
        core = instances[mod]['core'][0]
        core_scope = scope + '.core'
        fw = 64 if fmt == Format.F64 else 32
        family['unit'] = unit
        for pin in ('a','b','c'):
            family[pin] = probe(f'{family_key}_{pin}',scope,pin,fw)
        family['fma_operands'] = probe(f'{family_key}_operands',core_scope,'operands_i',3*fw)
        classifier = instances[core]['i_class_inputs'][0]
        family['classifier_a'] = tap_signal(f'{family_key}_class_in', core_scope+'.i_class_inputs', classifier, 'operands_i')
        family['classifier_q'] = tap_signal(f'{family_key}_class_out', core_scope+'.i_class_inputs', classifier, 'info_o')
        family['fma_status'] = probe(f'{family_key}_status',scope,'flags',5)
        special_cells = [name for name in instances[core] if name.startswith(
            ('mid_pipe_res_is_spec_q_reg_', 'mid_pipe_spec_res_q_reg_', 'mid_pipe_spec_stat_q_reg_'))]
        for pin in ('D','Q'):
            family['special_'+pin.lower()] = [gate(f'{family_key}_special_{k}_{pin}',
                core_scope, core, inst, pin) for k,inst in enumerate(special_cells)]
        for pin in ('D','Q','CP'):
            family['special_select_'+pin.lower()] = gate(f'{family_key}_special_select_{pin}',core_scope,
                                                        core,'mid_pipe_res_is_spec_q_reg_1_',pin)
        for signal in ('product','addend_shifted','addend_after_shift','sum_pos','sum_neg',
                       'pre_round_exponent','pre_round_mantissa','round_sticky_bits','rounded_abs'):
            family[signal] = tap_signal(f'{family_key}_{signal}',core_scope,core,signal)
        for instance, pin, width in [('positive_sum','a',3*(53 if fw==64 else 24)+4),
                                     ('positive_sum','b',3*(53 if fw==64 else 24)+4),
                                     ('i_lzc','in_i',2*(53 if fw==64 else 24)+3),
                                     ('i_lzc','cnt_o',7 if fw==64 else 6),
                                     ('i_fpnew_rounding','abs_value_i',fw-1)]:
            if pin not in instances[core][instance][1]:
                raise ValueError(f'Missing {core}.{instance}.{pin}')
            family[instance+'_'+pin] = probe(f'{family_key}_{instance}_{pin}',core_scope+'.'+instance,pin,width)
        midwidth = 3*(53 if fw==64 else 24)+4
        for stage, place, type_, stem, width in [('s1',core_scope,core,'mid_pipe_sum_q_reg_1__',midwidth),
                                                 ('s2',scope,mod,'result_reg_',fw)]:
            family[stage+'_d'] = bus(f'{family_key}_{stage}_d',place,type_,stem,width,'D')
            family[stage+'_q'] = bus(f'{family_key}_{stage}_q',place,type_,stem,width,'Q')
            bit = family[stage+'_q']['bits'][0][0]
            family[stage+'_cp'] = gate(f'{family_key}_{stage}_cp',place,type_,stem+f'{bit}_','CP')
    return taps, rows
