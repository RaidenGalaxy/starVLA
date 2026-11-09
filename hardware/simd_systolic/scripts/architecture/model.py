"""Documented architecture facts; all interface widths checked against emitted RTL."""
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'python'))
from simd_eval.architecture import ARCH
from simd_eval.hardware_contract import hardware_contract

PHASES = ['address_pack_control', 'initial_c_seed', 'dram_request_wait', 'dram_response_wait',
          'tile_issue_wait', 'tile_completion_wait', 'result_readback', 'auxiliary_scale_convert', 'output_write']
PHASE_ZH = ['地址／打包／控制', '初值 C／Seed', 'DRAM 请求等待', 'DRAM 返回等待', 'Tile 发射等待',
            'Tile 完成等待', '结果读回', '辅助缩放／转换', '输出写回']
STATE_PHASE = {1: 0, 5: 0, 13: 0, 16: 0, 2: 1, 3: 1, 4: 1, 11: 2, 12: 3,
               14: 4, 15: 5, 17: 6, 18: 6, 19: 8, 20: 8, 21: 8,
               **{x: 7 for x in [6, 7, 8, 9, 10, *range(23, 38)]}}


def source(file, needle):
    path = ROOT / file
    matches = [i for i, line in enumerate(path.read_text().splitlines(), 1) if needle in line]
    if not matches:
        raise ValueError((file, needle))
    return dict(path=str(path), line=matches[0], symbol=needle)


def csv_write(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                         for k, v in row.items()} for row in rows)


def ports(path):
    text = Path(path).read_text().split(');', 1)[0]
    result = {}
    pattern = r'\b(input|output)\s+(?:\[(\d+):0\]\s+)?(.*?)(?=\binput\b|\boutput\b|\Z)'
    for m in re.finditer(pattern, text, re.S):
        width = int(m[2]) + 1 if m[2] else 1
        for name in re.findall(r'\bio_\w+', m[3]):
            result[name] = width
    return result


def build_model(build, out):
    caps = json.loads((build / 'capabilities.json').read_text())
    assert caps['architecture_sha256'] == ARCH['architecture_sha256']
    modules = []
    specs = [
        ('M01', 'GemmSequencer', 'memory', '描述符、M/N/K 分块、状态机与输出调度', 'src/main/scala/simd/Gemm.scala', 'class GemmSequencer'),
        ('M02', 'Gather / cache', 'memory', 'M01 内部功能：单 64B 缓存行、一次一个在途读', 'src/main/scala/simd/Gemm.scala', 'val cache=Reg'),
        ('M03', 'SRAM banks', 'memory', 'A 16KiB / B 32KiB / C 16KiB / 汇总 64KiB', 'src/main/scala/simd/System.scala', 'val a=Module(new SramBank'),
        ('M04', 'CDC FIFOs', 'dual', '八类异步 FIFO；Gray 指针、两级同步', 'src/main/scala/simd/System.scala', 'val waves=fifo'),
        ('M05', 'SystolicArray', 'core', '8×8 PE；A 向右、B 向下；本地上下文累加', 'src/main/scala/simd/Array.scala', 'class SystolicArray'),
        ('M06', 'SimdPE / SimdAlu', 'core', '16×512bit 状态、F2 算术、掩码、异常与观察读', 'src/main/scala/simd/Array.scala', 'class SimdPE'),
        ('M07', 'Auxiliary ALU', 'core', '独立 64bit SIMD ALU；两路 FP32 缩放／汇总', 'src/main/scala/simd/System.scala', 'val auxiliary=withReset'),
        ('M08', 'WriteDma', 'memory', '结果分散写；128bit ×4 beats / 64B 事务', 'src/main/scala/simd/WriteDma.scala', 'class WriteDma'),
        ('M09', 'Wave frontend', 'memory', 'TileSystem 内部功能：同步 SRAM 读、波前组装', 'src/main/scala/simd/System.scala', 'val nwords='),
        ('M10', 'Result arbiter', 'memory', '阵列与辅助结果仲裁；输出数据暂存', 'src/main/scala/simd/System.scala', 'val arb=Module(new RRArbiter'),
        ('M11', 'Scratch adapter', 'memory', 'GemmSystem 内部功能；空闲时访问全部 SRAM', 'src/main/scala/simd/Gemm.scala', 'val allowed=seq.io.command.ready'),
        ('M12', 'Output converters', 'memory', 'M01 内两路组合转换器；缩放由 M07 执行', 'src/main/scala/simd/Gemm.scala', 'val outputCast=Seq.fill'),
        ('M13', 'ReadDma (disabled)', 'memory', '独立 TileSystem 路径支持 32 信用；本顶层关闭', 'src/main/scala/simd/Gemm.scala', 'tile.io.dmaCommand.valid:=false.B'),
        ('M14', 'Reset synchronizers', 'dual', '任一外部复位中止事务；各域两拍同步释放', 'src/main/scala/simd/System.scala', 'val epochReset='),
    ]
    for ident, name, domain, purpose, file, needle in specs:
        modules.append(dict(id=ident, name=name, domain=domain, purpose=purpose, source=source(file, needle)))
    fifo_source = source('src/main/scala/simd/System.scala', 'val waves=fifo')
    fifos = [dict(name=name, direction=direction, payload_bits=width, depth=depth, source=fifo_source)
             for name, direction, width, depth in [
                 ('waves', 'memory→core', 1202, 256), ('reads', 'memory→core', 44, 16),
                 ('results', 'core→memory', 570, 16), ('dones', 'core→memory', 480, 4),
                 ('auxRequests', 'memory→core', 699, 16), ('auxResults', 'core→memory', 570, 16),
                 ('seeds', 'memory→core', 529, 4), ('seedAcks', 'core→memory', 1, 4)]]
    emitted_tile = (build / 'TileSystem.sv').read_text()
    for fifo in fifos:
        match = re.search(r'AsyncFifo\s*#\(\s*\.ADDR\((\d+)\),\s*\.WIDTH\((\d+)\)\s*\)\s*'
                          + fifo['name'] + r'\s*\(', emitted_tile)
        assert match and (1 << int(match[1]), int(match[2])) == (fifo['depth'], fifo['payload_bits']), fifo['name']
        fifo['emitted_rtl_checked'] = True
    interfaces = []
    def interface(name, producer, consumer, domain, width, fields, file, declaration, sv, prefix, handshake='Decoupled: valid && ready', constant_bits=0, unused_bits=0):
        p = ports(build / sv)
        actual = sum(v for k, v in p.items() if k.startswith(prefix))
        assert actual + constant_bits + unused_bits == width, (name, actual, width)
        interfaces.append(dict(name=name, producer=producer, consumer=consumer, domain=domain,
                               payload_bits=width, fields=fields, handshake=handshake,
                               emitted_rtl_bits=actual, constant_bits=constant_bits, unused_bits=unused_bits, source=source(file, declaration)))
    g, s, a = 'src/main/scala/simd/Gemm.scala', 'src/main/scala/simd/System.scala', 'src/main/scala/simd/Arithmetic.scala'
    interface('command', 'host', 'M01', 'memory', 850,
              'a/b/c 64×3; strides 64×3; m/n/k 32×3; fmt4; weight4/accumulate; tag32; weightScales64; scaleStride64; groupLog2=5; grouped; activationScales64; activationScaleStride64; prefetch; outputConvert; outputFormat4; outputScale32; outputZeroPoint32',
              g, 'class GemmDescriptor', 'GemmSystem.sv', 'io_command_bits_')
    interface('done', 'M01', 'host', 'memory', 1702, 'tag32/error1/flags5 + 26×64bit counters (包含 9 个 stageCycles)',
              g, 'class GemmCompletion', 'GemmSystem.sv', 'io_done_bits_')
    for name, src, dst, width, fields, declaration, prefix in [
        ('memoryRequest', 'M02', 'DRAM', 69, 'address64 + id5', 'class MemoryReadRequest', 'io_memoryRequest_bits_'),
        ('memoryResponse', 'DRAM', 'M02', 136, 'id5 + beat2 + data128 + error1', 'class MemoryReadResponse', 'io_memoryResponse_bits_'),
        ('writeRequest', 'M08', 'DRAM', 69, 'address64 + id5', 'class MemoryReadRequest', 'io_writeRequest_bits_'),
        ('writeData', 'M08', 'DRAM', 151, 'id5 + beat2 + data128 + enable16', 'class MemoryWriteData', 'io_writeData_bits_'),
        ('writeResponse', 'DRAM', 'M08', 6, 'id5 + error1', 'class MemoryWriteResponse', 'io_writeResponse_bits_')]:
        file = 'src/main/scala/simd/WriteDma.scala' if name in ('writeData', 'writeResponse') else 'src/main/scala/simd/Dma.scala'
        interface(name, src, dst, 'memory', width, fields, file, declaration, 'GemmSystem.sv', prefix)
    interface('scratch', 'host', 'M11', 'memory', 192, 'bank2/address13/write1/data128/strobe16/tag32', g, 'class ScratchRequest', 'GemmSystem.sv', 'io_scratch_bits_')
    interface('scratchResult', 'M11', 'host', 'memory', 161, 'data128/tag32/error1', g, 'class ScratchResponse', 'GemmSystem.sv', 'io_scratchResult_bits_')
    interface('load', 'M01/M11', 'M03', 'memory', 158, 'bank2/address12/data128/strobe16', s, 'class LoadBeat', 'TileSystem.sv', 'io_load_bits_')
    interface('tile', 'M01', 'M09', 'memory', 182, 'fmt4/contexts5/k4/clear1/rowMask8/masks(8×16)/tag32', s, 'class TileCommand', 'TileSystem.sv', 'io_command_bits_')
    interface('read', 'M01', 'M04→M05', 'memory→core', 44, 'ctx4/row4/col4/tag32', s, 'class ReadCommand', 'TileSystem.sv', 'io_read_bits_')
    interface('result', 'M04→M10', 'M01', 'core→memory', 570, 'data512/flags5/overflow16/illegal1/ctx4/tag32', a, 'class Response', 'TileSystem.sv', 'io_result_bits_')
    assert '5\'h0}),' in (build / 'TileSystem.sv').read_text()
    interface('seed', 'M01', 'M04→M06', 'memory→core', 529, 'row4/col4/ctx4/data512/flags5；GEMM 的 flags 固定为 0，端口裁剪 5bit，FIFO 仍 529bit', 'src/main/scala/simd/Array.scala', 'class ArraySeed', 'TileSystem.sv', 'io_seed_bits_', constant_bits=5)
    interface('tileDone', 'M05→M04', 'M01', 'core→memory', 480, '7×64bit counters + tag32；GEMM 不消费 exceptions64，端口裁剪；FIFO 仍 480bit', s, 'class TileDone', 'TileSystem.sv', 'io_done_bits_', unused_bits=64)
    interface('auxiliary', 'M01', 'M07', 'memory→core', 725, 'Request699 + aggregate/clearAggregate/index13/useScale/scaleAddress10；本顶层 ctx4/useScale1/scaleAddress10 为常量', s, 'class AuxiliaryCommand', 'TileSystem.sv', 'io_auxiliary_bits_', constant_bits=15)
    formats = hardware_contract(caps)['formats']
    for f in formats:
        f['source'] = source(a, 'val widths=Seq')
    latency = [
        dict(module_id='M06', behavior='F2 算术有效延迟（无回压）', domain='core', cycles=2),
        dict(module_id='M06', behavior='同上下文最小反馈发射间隔', domain='core', cycles=4),
        dict(module_id='M05', behavior='相邻 PE 传播 hop', domain='core', cycles=1),
        dict(module_id='M06', behavior='本地 Seed 写入', domain='core', cycles=1),
        dict(module_id='M05', behavior='本地状态组合观察读（跨域另计）', domain='core', cycles=0),
        dict(module_id='M03', behavior='原生同步读返回', domain='memory', cycles=1),
        dict(module_id='M03', behavior='部分 64bit 宏字写提交（相对接受沿）', domain='memory', cycles=1),
        dict(module_id='M14', behavior='复位释放同步级数（各接收域）', domain='receiving', cycles=2),
    ]
    data = dict(architecture=ARCH, capabilities=caps, modules=modules, interfaces=interfaces,
                fifos=fifos, formats=formats, latency=latency, phase_names=PHASES, phase_names_zh=PHASE_ZH)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'architecture.json').write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    for name, rows in [('modules', modules), ('interfaces', interfaces), ('fifos', fifos), ('formats', formats), ('latency', latency)]:
        csv_write(out / (name + '.csv'), rows)
    return data
