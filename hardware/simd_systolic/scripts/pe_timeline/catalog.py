"""Module and data-flow definitions for the actual F2 PE datapath."""
from architecture.model import source
from simd_eval.reference import ACC_WIDTHS, WIDTHS, Format

from .pe_cases import FORMATS


ARRAY = 'src/main/scala/simd/Array.scala'
ALU = 'src/main/scala/simd/Arithmetic.scala'
FMA = 'rtl/SimdFpF2Core.sv'
FP = 'rtl/SimdFpF2.sv'


def catalog():
    modules = []

    def add(key, name, family, stage, kind, pos, file, symbol, detail, **extra):
        ref = source(file, symbol)
        ref['path'] = file
        modules.append(dict(key=key, label=name, family=family, stage=stage, kind=kind,
                            lane_scoped=family in ('int', 'fp'), layout=pos, source=ref,
                            detail=detail, **extra))

    add('input', 'A / B 输入', 'common', 'io', 'offer', [22, 58, 164], ARRAY, 'raw.a:=io.in.bits.a',
        '两个 64 bit 操作数。阵列 PE 将 A 的低位标量广播到有效 lane，B 按精度拆包。')
    add('admission', '握手 / 依赖控制', 'control', 'io', 'wait', [207, 58, 170], ARRAY, 'val contextAvailable=',
        '独立 PE 等待上下文释放或下游可用。阵列调度保证 streaming MAC 只注入可接受的波前。')
    add('context_read', '读取上下文 C', 'common', 's1', 'comb', [543, 58, 178], ARRAY, 'if(cfg.stages==2)raw.acc:=Mux',
        '从 16 个 512 bit 上下文读取 C。clear 或尚未初始化时选零。读取与 S1 输入处于同一组合窗口。')
    add('int_input', '整数拆包 / mask', 'int', 's1', 'comb', [22, 158, 213], ALU, 'val active=io.in.bits.fmt===f.U',
        '精度和 mask 选择有效有符号操作数。INT4、INT8、INT16 分别对应独立的整数 lane 运算。')
    add('int_mul', '有符号乘法器', 'int', 's1', 'comb', [22, 224, 213], ALU, 'RegEnable(a*b,ce)',
        '每 lane 的乘积宽度为 2×输入位宽。RTL 使用 *，全加器及压缩结构属于映射后的组合实现。ADD 的输出路径不取乘积。',
        operations=['MUL', 'MAC'])
    add('int_product', '乘积 / 操作数寄存器', 'int', 's1', 'register', [22, 349, 213], ALU, 'RegEnable(a*b,ce)',
        'S1 捕获乘积与 C。独立 PE 同时保存 ADD/MUL/MAC 所需的操作数和操作码。')
    add('int_add', '有符号加法器', 'int', 's2', 'comb', [22, 440, 213], ALU, 'prod.pad(aw+1)+old.pad(aw+1)',
        'MAC 将乘积与 C 扩展后相加，独立 PE 的 ADD 走 A+B。RTL 表达式 + 的位级全加器没有独立时钟边界。',
        operations=['ADD', 'MAC'])
    add('int_op', '运算结果选择', 'int', 's2', 'comb', [22, 506, 213], ALU, 'switch(selectedOp)',
        '独立 PE 按操作码选择结果。MUL 将乘积送入结果寄存器，ADD 和 MAC 选择对应加法结果。',
        variants=['standalone'])
    add('int_result', '整数结果寄存器', 'int', 's2', 'register', [22, 642, 213], ALU, 'val reg=RegEnable(full.asUInt,ce)',
        'S2 捕获累加位宽外加一位的有符号结果，供提交前溢出判断。')
    add('int_overflow', '溢出 / mask', 'int', 'out', 'comb', [22, 722, 213], ALU, '(result(aw)^result(aw-1))',
        '输出溢出位取最高两位异或并受 mask 约束。屏蔽 lane 保留原累加值。')
    add('fp_expand', 'FP8 / FP16 → FP32', 'fp', 's1', 'comb', [294, 158, 182], ALU, 'a:=ExpandFloat(',
        '对 A/B 做精确扩展。FP8 为 E5M2，在 Ten-Four 论文中称为 BF8。C 已存为 FP32。')
    add('fp_class', '分类 / 异常输入', 'fp', 's1', 'comb', [518, 158, 203], FMA, 'fpnew_classifier #(',
        '识别正规数、次正规数、零、无穷和 NaN，并为特殊值结果提供元数据。')
    add('fp_mul', '尾数乘法器', 'fp', 's1', 'comb', [294, 224, 182], FMA, 'assign product = mantissa_a * mantissa_b;',
        'FP32 FMA 的两个 24 bit 尾数产生 48 bit 乘积。ADD 通过固定乘法输入 1.0 复用此数据通路。')
    add('fp_exponent', '指数差 / 移位量', 'fp', 's1', 'comb', [518, 224, 203], FMA, 'assign exponent_difference =',
        '计算乘积指数和 C 的指数差，以及对齐所需的移位量。与尾数乘法并行。')
    add('fp_sum', '正负前缀加法', 'fp', 's1', 'comb', [294, 290, 182], FMA, 'SimdPrefixAdd #(.W(3*PRECISION_BITS+4)) positive_sum',
        'positive_sum / negative_sum 是实际的组合前缀加法实例，选择对应符号结果。')
    add('fp_align', 'C 对齐 / sticky', 'fp', 's1', 'comb', [518, 290, 203], FMA, '>> addend_shamt;',
        '对齐 C 的尾数，保留移出位信息供累加和舍入。MUL 由操作选择将 C 置为带符号零。')
    add('fp_mid', 'FMA 中间寄存器', 'fp', 's1', 'register', [294, 349, 182], FMA, 'mid_pipe_sum_q[i+1]',
        'INSIDE 模式的一级寄存器捕获对齐和累加的结果，并对齐指数、符号与异常信息。')
    add('fp_lzc', '前导零检测', 'fp', 's2', 'comb', [294, 440, 182], FMA, ') i_lzc (',
        'LZC 作用于寄存后的累加尾数，为规格化选择移位量。')
    add('fp_norm', '尾数 / 指数规格化', 'fp', 's2', 'comb', [294, 506, 182], FMA, 'normalized_exponent = exponent_product_q',
        '用前导零信息和累加结果完成规格化并构造舍入输入。')
    add('fp_round', 'RNE 舍入', 'fp', 's2', 'comb', [294, 572, 182], FMA, ') i_fpnew_rounding (',
        '以最近偶数舍入得到 FP32 结果。')
    add('fp_flags', '异常标志 / 特殊值', 'fp', 's2', 'comb', [518, 572, 203], FMA, 'regular_status.OF =',
        '构造 5 bit 异常标志并选择正常或特殊结果，随 FP32 结果一起捕获。')
    add('fp_result', 'FP32 结果寄存器', 'fp', 's2', 'register', [294, 642, 182], FP, 'always_ff @(posedge clock) if(ce)',
        'S2 在流水使能时锁存 FP32 数据和 flags。')
    add('control_s1', 'S1 valid / 元数据', 'control', 's1', 'register', [518, 349, 203], ALU, 'when(ce) { valid(0):=io.in.fire',
        'valid_0 与第一级格式、mask、context 对齐，独立 PE 同时保留 tag。')
    add('control_s2', 'S2 valid / 元数据', 'control', 's2', 'register', [518, 642, 203], ALU, 'computed.valid:=valid.last',
        'valid_1 与结果同一边沿可见。背压时使能关闭，流水数据保持。')
    add('output', '结果与标志选择', 'common', 'out', 'output', [294, 722, 260], ALU, 'if(cfg.stages==2)computed.bits.data:=Mux',
        '按格式选择输出并保留屏蔽 lane 的累加值。可见和消费分别记录，输出驻留可受背压延长。')
    add('writeback', '上下文提交 / 反馈', 'common', 'out', 'commit', [294, 791, 260], ARRAY, 'when(commitFire && writeContext(i)) {accum(i):=writeBack.data}',
        '输出握手提交累加值和 sticky flags。提交边沿释放该 context 的 pending。')
    add('pending', '上下文 pending', 'control', 'out', 'pending', [22, 791, 213], ARRAY, 'val pending=RegInit',
        '从接受到提交或复位，保存该 context 的在途状态。')

    links = []

    def link(src, dst, kind='data', **extra):
        links.append(dict(source=src, target=dst, kind=kind, **extra))

    for src, dst in [('input', 'int_input'), ('input', 'fp_expand'), ('int_input', 'int_mul'),
                     ('int_mul', 'int_product'), ('int_product', 'int_add'), ('int_result', 'int_overflow'),
                     ('int_overflow', 'output'), ('fp_expand', 'fp_class'), ('fp_class', 'fp_mul'),
                     ('fp_class', 'fp_exponent'), ('fp_exponent', 'fp_align'), ('fp_mul', 'fp_sum'),
                     ('fp_align', 'fp_sum'), ('fp_sum', 'fp_mid'), ('fp_mid', 'fp_lzc'),
                     ('fp_lzc', 'fp_norm'), ('fp_norm', 'fp_round'), ('fp_round', 'fp_result'),
                     ('fp_result', 'output'), ('output', 'writeback')]:
        link(src, dst)
    link('int_add', 'int_result', variants=['streaming'])
    link('int_add', 'int_op', variants=['standalone'])
    link('int_product', 'int_op', 'bypass', variants=['standalone'], rail=13)
    link('int_op', 'int_result', variants=['standalone'])
    link('context_read', 'int_product', 'data', rail=257)
    link('context_read', 'fp_align', 'data', rail=729)
    link('fp_class', 'fp_flags', 'exception', rail=738)
    link('fp_round', 'fp_flags', 'exception')
    link('fp_flags', 'fp_result', 'exception')
    link('admission', 'control_s1', 'control', rail=504)
    link('control_s1', 'control_s2', 'control', rail=504)
    link('control_s2', 'output', 'control')
    link('admission', 'pending', 'control', rail=5)
    link('writeback', 'pending', 'control')
    link('writeback', 'context_read', 'feedback', rail=752)
    return modules, links


def formats():
    return {fmt.name: dict(label={'I4': 'INT4', 'I8': 'INT8', 'I16': 'INT16',
                                  'F8': 'FP8 E5M2', 'F16': 'FP16', 'I64': 'INT64（复位验证）'}[fmt.name],
                           family='int' if fmt < Format.F4 else 'fp', input_bits=WIDTHS[fmt],
                           accumulator_bits=ACC_WIDTHS[fmt], lanes=64 // WIDTHS[fmt])
            for fmt in (*FORMATS, Format.I64)}
