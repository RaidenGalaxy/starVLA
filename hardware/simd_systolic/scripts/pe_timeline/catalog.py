"""Module and data-flow definitions for the actual F2 PE datapath."""
from architecture.model import source
from simd_eval.reference import ACC_WIDTHS, WIDTHS, Format

from .pe_cases import FORMATS


ARRAY = 'src/main/scala/simd/Array.scala'
ALU = 'src/main/scala/simd/Arithmetic.scala'
F2 = 'src/main/scala/simd/SharedF2.scala'
SHARED = 'rtl/SharedArithmetic.sv'
FP = 'rtl/SimdSharedFp32.sv'


def catalog():
    modules = []

    def add(key, name, family, stage, kind, pos, file, symbol, detail, **extra):
        ref = source(file, symbol)
        ref['path'] = file
        modules.append(dict(key=key, label=name, family=family, stage=stage, kind=kind,
                            lane_scoped=family in ('int', 'fp', 'shared'), layout=pos, source=ref,
                            detail=detail, **extra))

    add('input', 'A / B 输入', 'common', 'io', 'offer', [22, 58, 164], ARRAY, 'raw.a:=io.in.bits.a',
        '两个 64 bit 操作数。阵列 PE 将 A 的低位标量广播到有效 lane，B 按精度拆包。')
    add('admission', '握手 / 依赖控制', 'control', 'io', 'wait', [207, 58, 170], ARRAY, 'val contextAvailable=',
        '独立 PE 等待上下文释放或下游可用。阵列调度保证 streaming MAC 只注入可接受的波前。')
    add('context_read', '读取上下文 C', 'common', 's1', 'comb', [543, 58, 178], ARRAY, 'if(cfg.stages==2)raw.acc:=Mux',
        '从 16 个 512 bit 上下文读取 C。clear 或尚未初始化时选零。读取与 S1 输入处于同一组合窗口。')
    add('int_input', '整数拆包 / mask', 'int', 's1', 'comb', [22, 158, 213], F2, 'def intOperand(',
        '把活跃 lane 的有符号操作数送入共享乘法器或 ADD/SUB 操作数选择。')
    add('fp_expand', '窄浮点精确扩展', 'fp', 's1', 'comb', [294, 158, 182], ALU, 'def ieee(',
        '按格式精确扩展 A/B。乘法器使用有效尾数，C 以 FP32 存储。')
    add('fp_class', '分类 / 异常输入', 'fp', 's1', 'comb', [518, 158, 203], FP, 'fpnew_classifier #(',
        '识别正规数、次正规数、零、无穷和 NaN，并为特殊值结果提供元数据。')
    add('shared_mul', '共享 Booth 乘法阵列', 'shared', 's1', 'comb', [22, 224, 213], SHARED, 'module SimdSharedProduct #(',
        '同一组部分积支持有符号整数和浮点尾数。每组产物送入本 lane 的压缩树。',
        integer_operations=['MUL', 'MAC'])
    add('fp_exponent', '指数差 / 移位量', 'fp', 's1', 'comb', [518, 224, 203], FP, 'assign exponent_difference =',
        '计算乘积指数和 C 的指数差，准备加数移位量。')
    add('shared_compress', '共享对齐和压缩', 'shared', 's1', 'comb', [22, 290, 213], F2, 'val rows=Seq(',
        '将乘积部分和与整数累加数或 FP 对齐加数压缩为两行。')
    add('fp_align', 'C 对齐 / sticky', 'fp', 's1', 'comb', [518, 290, 203], FP, '>> addend_shamt;',
        '对齐 C 的尾数并保留移出位信息。')
    add('shared_s1', '分块和与进位寄存器', 'shared', 's1', 'register', [22, 349, 213], SHARED, 'low0_q <=',
        '寄存局部和及块进位生成／传播。支持宽指数的浮点 lane 同时寄存规格化用的局部首位信息。')
    add('shared_carry', '共享分块前缀进位', 'shared', 's2', 'comb', [22, 440, 213], SHARED, 'assign carry_selected[k]',
        '解析跨块进位。FP 异号累加从同一组局部候选选择符号和幅值。')
    add('int_op', '运算结果选择', 'int', 's2', 'comb', [22, 506, 213], F2, 'val integerResult=if(streaming)',
        '独立 PE 按操作码选择共享算术结果或位运算旁路。', variants=['standalone'])
    add('int_result', '整数结果寄存器', 'int', 's2', 'register', [22, 642, 213], F2, 'val integerResult=if(streaming)',
        '锁存整数结果及用于溢出判断的扩展位。')
    add('int_overflow', '溢出 / mask', 'int', 'out', 'comb', [22, 722, 213], F2, '(result(aw)^result(aw-1))',
        '最高两位异或给出溢出。屏蔽 lane 保留原累加值。')
    add('fp_lzc', '前导零检测', 'fp', 's2', 'comb', [294, 440, 182], SHARED, 'assign lzc_zeroes =',
        '根据块进位选择局部候选，再合成精确的前导零计数。')
    add('fp_norm', '尾数 / 指数规格化', 'fp', 's2', 'comb', [294, 506, 182], FP, 'assign sum_shifted',
        '用前导零信息和累加结果完成规格化。')
    add('fp_round', 'RNE 舍入', 'fp', 's2', 'comb', [294, 572, 182], FP, 'assign round_sticky_bits',
        '以最近偶数舍入得到 FP32 结果。')
    add('fp_flags', '异常标志 / 特殊值', 'fp', 's2', 'comb', [518, 572, 203], FP, 'regular_status.OF =',
        '构造 5 bit 异常标志，并选择正常或特殊结果。')
    add('fp_result', 'FP32 结果寄存器', 'fp', 's2', 'register', [294, 642, 182], FP, 'result <= result_d',
        'S2 在流水使能时锁存 FP32 数据和标志。')
    add('control_s1', 'S1 valid / 元数据', 'control', 's1', 'register', [518, 349, 203], ALU, 'when(ce) { valid(0):=io.in.fire',
        'valid_0 与第一级格式、mask、context 对齐，独立 PE 同时保留 tag。')
    add('control_s2', 'S2 valid / 元数据', 'control', 's2', 'register', [518, 642, 203], ALU, 'io.out.valid:=valid.last',
        'valid_1 与结果同一边沿可见。背压时使能关闭，流水数据保持。')
    add('output', '结果与标志选择', 'common', 'out', 'output', [294, 722, 260], ALU, 'io.out.bits.data:=Mux(illegal',
        '按格式选择输出并保留屏蔽 lane 的累加值。可见和消费分别记录，输出驻留可受背压延长。')
    add('writeback', '上下文提交 / 反馈', 'common', 'out', 'commit', [294, 791, 260], ARRAY, 'when(commitFire && !writeBack.illegal && writeContext(i))',
        '输出握手提交累加值和 sticky flags。提交边沿释放该 context 的 pending。')
    add('pending', '上下文 pending', 'control', 'out', 'pending', [22, 791, 213], ARRAY, 'val pending=RegInit',
        '从接受到提交或复位，保存该 context 的在途状态。')

    links = []

    def link(src, dst, kind='data', **extra):
        links.append(dict(source=src, target=dst, kind=kind, **extra))

    for src, dst in [('input', 'int_input'), ('input', 'fp_expand'), ('int_input', 'shared_mul'),
                     ('shared_mul', 'shared_compress'), ('shared_compress', 'shared_s1'),
                     ('shared_s1', 'shared_carry'), ('int_result', 'int_overflow'),
                     ('int_overflow', 'output'), ('fp_expand', 'fp_class'), ('fp_class', 'shared_mul'),
                     ('fp_class', 'fp_exponent'), ('fp_exponent', 'fp_align'),
                     ('fp_align', 'shared_compress'), ('shared_carry', 'fp_lzc'),
                     ('fp_lzc', 'fp_norm'), ('fp_norm', 'fp_round'), ('fp_round', 'fp_result'),
                     ('fp_result', 'output'), ('output', 'writeback')]:
        link(src, dst)
    link('shared_carry', 'int_result', variants=['streaming'])
    link('shared_carry', 'int_op', variants=['standalone'])
    link('int_input', 'shared_compress', 'bypass', variants=['standalone'])
    link('int_op', 'int_result', variants=['standalone'])
    link('context_read', 'shared_compress', 'data', rail=257)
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
                                  'F8': 'FP8 E5M2', 'F16': 'FP16', 'I32': 'INT32（复位验证）'}[fmt.name],
                           family='int' if fmt < Format.F4 else 'fp', input_bits=WIDTHS[fmt],
                           accumulator_bits=ACC_WIDTHS[fmt], lanes=64 // WIDTHS[fmt])
            for fmt in (*FORMATS, Format.I32)}
