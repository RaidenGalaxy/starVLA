"""Render reproducible architecture diagrams, timing figures and a Chinese guide."""
import argparse
import csv
import hashlib
import html
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from model import ROOT, PHASES, PHASE_ZH, build_model, csv_write

COLORS = ['#2563eb', '#7c3aed', '#f59e0b', '#f97316', '#0891b2', '#16a34a', '#db2777', '#9333ea', '#475569']
FONT = ROOT / '.build/architecture_fonts/NotoSansCJKsc-Regular.otf'


def dot_render(name, text, out, engine='dot'):
    sources = out / 'sources'
    sources.mkdir(parents=True, exist_ok=True)
    path = sources / (name + '.dot')
    path.write_text(text)
    config = ROOT / '.build/architecture_fonts/fonts.conf'
    config.write_text('<?xml version="1.0"?><!DOCTYPE fontconfig SYSTEM "fonts.dtd"><fontconfig>'
                      '<include>/etc/fonts/fonts.conf</include><dir>' + str(FONT.parent) + '</dir></fontconfig>')
    env = dict(os.environ, FONTCONFIG_FILE=str(config))
    for suffix in ['svg', 'png']:
        command = [engine, *(['-n2'] if engine == 'neato' else []), '-T' + suffix, str(path), '-o', str(out / (name + '.' + suffix))]
        subprocess.run(command, env=env, check=True, capture_output=True)


def architecture_graph(detailed, cycle_map=None):
    def lab(simple, detail):
        return detail if detailed else simple
    nodes = {
        'host': ('Host / testbench\n描述符与 Scratch', '#f1f5f9'),
        'dram': (lab('DRAMSim3 / 外部存储\n独立读写接口', 'DRAMSim3 / 外部存储\ntCK=1ns / DDR4 / bus64 / BL8\n逻辑事务64B = 4×128bit beats'), '#f1f5f9'),
        'seq': (lab('M01  GemmSequencer\nM/N/K 分块 · 上下文调度', 'M01  GemmSequencer\ncommand: 850bit / done:1702bit\nM/N/K:32bit; 地址/stride:64bit\nK_tile≤8 / contexts≤16 / K≤65536'), '#e0e7ff'),
        'gather': (lab('M02  Gather / cache\nM01 内部功能\n单缓存行，单在途读', 'M02  Gather / cache [M01 内部]\n数据缓存:64B；scale 两路缓存\nReadReq:address64+id5\nReadRsp:id5+beat2+data128+error\n本路径 max outstanding = 1'), '#e0e7ff'),
        'cast': (lab('M12  输出转换\nM01 内部功能', 'M12  输出转换 [M01 内部]\n2×组合 OutputConverter\nFP32 scale→RNE cast→zero-point\n缩放计算交给核心域 M07'), '#f3e8ff'),
        'scratch': (lab('M11  Scratch 适配\n系统空闲时访问 SRAM', 'M11  Scratch 适配\n请求192bit / 返回161bit\nbank2/address13/data128/strobe16\n只在 GEMM 空闲时接受'), '#e0f2fe'),
        'sram': (lab('M03  SRAM\nA 16 / B 32 / C 16KiB\n汇总区64KiB', 'M03  SRAM：128KiB / 16 宏\nA:128×1024 = 16KiB / 2宏\nB:128×2048 = 32KiB / 4宏\nC:128×1024 = 16KiB / 2宏\n汇总:64×8192 = 64KiB / 8宏\n原生读1个memory周期；部分宏字写 RMW'), '#e0f2fe'),
        'front': (lab('M09  波前前端\nSRAM 同步读 → A/B 打包', 'M09  波前前端 [TileSystem 内部]\n每wave:8×64bit A + 8×64bit B\n每轮并行读 A/B 各128bit\n8×8需4轮读取，再完成组装和入队'), '#e0f2fe'),
        'arb': (lab('M10  结果仲裁／暂存\n阵列结果 + 辅助结果', 'M10  结果仲裁／暂存\nResponse:570bit = data512\n+flags5+overflow16+illegal1+ctx4+tag32\n512bit 是容器，实际有效位宽依格式变化'), '#e0f2fe'),
        'writer': (lab('M08  WriteDma\n结果分散写与字节使能', 'M08  WriteDma\n写地址64bit / 数据128bit / enable16\n每事务64B，4个beats\n最多1个在途写；完成后仍需DRAM排空'), '#e0f2fe'),
        'dma': (lab('M13  独立 ReadDma\n本顶层命令关闭', 'M13  独立 ReadDma [本顶层关闭]\n独立 TileSystem 可用32个读信用\nGemmSystem 固定 dmaCommand.valid=0\n不能用32信用推算当前 gather 吞吐'), '#f1f5f9'),
        'waves': (lab('M04.waves\n波前 memory → core', 'M04.waves\n1202bit × 256 entries\nA512+B512+fmt4+ctx4+clear1\n+rowMask8+masks128+tag32+last1'), '#fef3c7'),
        'reads': (lab('M04.reads / results / dones\n读命令 → / 结果与完成 ←', 'M04.reads:44bit ×16  →\nM04.results:570bit ×16  ←\nM04.dones:480bit ×4  ←\n返回原生宽结果及核心统计'), '#fef3c7'),
        'aux': (lab('M04.auxRequests / auxResults\n辅助请求 → / 结果 ←', 'M04.auxRequests:699bit ×16  →\nM04.auxResults:570bit ×16  ←\n请求:a64/b64/acc512/fmt4/op3\n/mask16/ctx4/tag32'), '#fef3c7'),
        'seeds': (lab('M04.seeds / seedAcks\n初值写 → / 提交确认 ←', 'M04.seeds:529bit ×4  →\nM04.seedAcks:1bit ×4  ←\nrow4+col4+ctx4+data512+flags5\nGEMM flags=0；写入确认后才继续'), '#fef3c7'),
        'array': (lab('M05  SystolicArray 8×8\n64× M06 SimdPE\nA → · B ↓ · 结果留在 PE', 'M05  SystolicArray 8×8\n64× M06 SimdPE / 每PE 16上下文\nA:8×64bit → / B:8×64bit ↓\n相邻hop=1个core周期；F2算术=2拍\n同ctx反馈发射间隔≥4拍\n单观察读端口:512bit / 本地组合读'), '#dcfce7'),
        'alu': (lab('M07  辅助 SimdAlu\n缩放 · 转换 · 分组汇总', 'M07  辅助 SimdAlu\n独立64bit SIMD / 2路FP32\nF2=2个core周期（本地无回压）\n整数→FP32 / 反量化 / scale / FMA\n跨域与汇总SRAM提交等待另计'), '#dcfce7'),
        'reset': (lab('M14  复位同步\n任一复位中止整个事务', 'M14  复位同步\n两端共同异步置位\ncore/memory 各自两级同步释放\nSRAM 内容不会被整体清零'), '#f1f5f9'),
    }
    title = '02  接口、参数与实际启用路径' if detailed else '01  当前 SIMD 阵列顶层架构与数据通路'
    if cycle_map:
        title = '03  同一架构上的执行周期：INT8 8×64×8 / DRAMSim3'
        ids = dict(seq='M01', gather='M02', sram='M03', array='M05', alu='M07', writer='M08',
                   front='M09', arb='M10', scratch='M11', cast='M12', dma='M13', reset='M14')
        for node, ident in ids.items():
            rows_for_node = [x for x in cycle_map if x['module_id'] == ident]
            if rows_for_node:
                row = rows_for_node[0]
                domain = 'core' if row['domain'] == 'core' else 'memory' if row['domain'] == 'memory' else 'reset'
                label, color = nodes[node]
                if ident == 'M14':
                    note = '复位在计时区间外'
                else:
                    note = f'活动 {row["active_cycles"]} / 等待 {row["wait_cycles"]} 个{domain}周期'
                nodes[node] = (label + '\n' + note, color)
    text = ['digraph G {', 'graph [rankdir=LR, bgcolor="white", pad="0.45", nodesep="0.32", ranksep="1.0", compound=true, splines=polyline, fontname="Noto Sans CJK SC", fontsize=25, labelloc=t, label="' + title + '\\nASAP7 · F2 · core=1ns / memory=2ns（配置时钟）"];',
            'node [shape=box, style="rounded,filled", color="#94a3b8", fontname="Noto Sans CJK SC", fontsize=15, margin="0.18,0.13"];',
            'edge [fontname="Noto Sans CJK SC", fontsize=12, color="#2563eb", fontcolor="#1e3a8a", arrowsize=0.7, penwidth=1.5];']
    def group(name, label, color, ids):
        text.append(f'subgraph cluster_{name} {{ label="{label}"; color="{color}"; style="rounded"; fontname="Noto Sans CJK SC"; fontsize=19;')
        for ident in ids:
            label, fill = nodes[ident]
            text.append(ident + ' [label=' + json.dumps(label, ensure_ascii=False) + ', fillcolor="' + fill + '"];')
        if name in ['external', 'cdc', 'core']:
            text.append('{rank=same;' + ';'.join(ids) + ';}')
        text.append('}')
    group('external', '外部环境', '#cbd5e1', ['host', 'dram'])
    group('memory', '存储时钟域 · memoryClock = 500MHz 目标', '#7dd3fc', ['seq', 'gather', 'cast', 'scratch', 'sram', 'front', 'arb', 'writer', 'dma'])
    group('cdc', 'M04 · Gray 指针 / 两级同步\n→ memory到core / ← core到memory', '#fbbf24', ['waves', 'reads', 'aux', 'seeds'])
    group('core', '核心时钟域 · coreClock = 1GHz 目标', '#86efac', ['array', 'alu'])
    group('resets', '控制边界', '#cbd5e1', ['reset'])
    def edge(a, b, label, mode='data', constraint=True):
        attrs = {'label': label}
        if mode == 'control':
            attrs.update(color='#64748b', fontcolor='#475569', style='dashed')
        elif mode == 'status':
            attrs.update(color='#16a34a', fontcolor='#166534', style='dotted')
        if not constraint:
            attrs['constraint'] = 'false'
        text.append(a + ' -> ' + b + ' [' + ','.join(k + '=' + json.dumps(v, ensure_ascii=False) for k, v in attrs.items()) + '];')
    edge('host', 'seq', lab('GemmDescriptor', 'command / valid-ready'))
    edge('seq', 'host', 'done / flags / counters', 'status', False)
    edge('dram', 'gather', '128bit read response')
    edge('gather', 'dram', '64B read request', 'control', False)
    text.append('seq:sw -> gather:nw [label="地址与缓存访问", style=dashed, color="#64748b", fontcolor="#475569", constraint=false];')
    text.append('gather:ne -> seq:se [label="源数据 / scale", constraint=false];')
    edge('seq', 'sram', 'load / 128bit / strobe16')
    edge('sram', 'front', 'A/B 各128bit 同步读')
    edge('seq', 'front', 'TileCommand', 'control')
    edge('front', 'waves', '完整 wave 入队')
    edge('waves', 'array', '8路A + 8路B / inject')
    edge('seq', 'reads', 'read(row,col,ctx)', 'control')
    edge('reads', 'array', '观察读请求', 'control')
    edge('array', 'reads', '结果 / TileDone', 'status', False)
    edge('reads', 'arb', 'Response570', constraint=False)
    edge('reads', 'seq', 'TileDone', 'status', False)
    edge('arb', 'seq', 'result / ready-valid', constraint=False)
    edge('seq', 'aux', '辅助请求 / scale')
    edge('sram', 'aux', '汇总初值 → acc', constraint=False)
    edge('aux', 'alu', 'Request699')
    edge('alu', 'aux', 'Response570', constraint=False)
    edge('aux', 'sram', '分组汇总提交', constraint=False)
    edge('aux', 'arb', '辅助返回', constraint=False)
    edge('seq', 'seeds', '初值 C → Seed')
    edge('seeds', 'array', '上下文初值')
    edge('seeds', 'seq', 'Seed 已提交', 'status', False)
    edge('arb', 'writer', '已读回结果暂存')
    edge('seq', 'cast', '输出格式 / zero-point', 'control')
    edge('cast', 'writer', 'overrideData（可选）')
    edge('seq', 'writer', 'outputStart / outputPush', 'control')
    edge('writer', 'dram', '128bit write / enable16', constraint=False)
    edge('writer', 'seq', 'outputDone', 'status', False)
    edge('host', 'scratch', 'Scratch', constraint=False)
    edge('scratch', 'sram', '空闲时读写', constraint=False)
    edge('dma', 'sram', '独立接口；GEMM未启用', 'control', False)
    edge('reset', 'seq', 'memory reset', 'control', False)
    edge('reset', 'array', 'core reset', 'control', False)
    text.append('legend [shape=plaintext, style="", fontcolor="#475569", label="蓝实线：数据   灰虚线：控制   绿点线：状态返回\\nM02/M09/M10/M11/M12 为所属模块内的功能分块；不是新增硬件模块\\nC SRAM 在此 GEMM 顶层的内部 scale 读取被固定关闭，仍可通过 Scratch 访问", fontsize=12];')
    text.append('}')
    return '\n'.join(text)


def pe_graph():
    return r'''digraph PE {
graph [rankdir=LR, bgcolor=white, pad=0.4, nodesep=0.4, ranksep=0.8, fontname="Noto Sans CJK SC", fontsize=24, labelloc=t, label="02b  M06 · SimdPE / SimdAlu：上下文与 F2 算术边界\n局部数据通路；跨域和调度等待不计入两拍算术延迟"];
node [shape=box, style="rounded,filled", fillcolor="#dcfce7", color="#94a3b8", fontname="Noto Sans CJK SC", fontsize=16, margin=0.15];
edge [fontname="Noto Sans CJK SC", fontsize=13, color="#2563eb", arrowsize=0.7];
input [label="输入 PeRequest\na64 / b64 / fmt4 / op3\nmask16 / ctx4 / tag32 / clear\n阵列中 A 为 K 维标量，按通道广播"];
decode [label="格式／操作选择\nINT4/8/16/32/64\nFP4/8/16/BF16/32/64\nclear 或未初始化 → acc=0"];
state [label="每PE上下文状态\n16 × 512bit = 8192bit\ninitialized16 / pending16\n每上下文 flags5", fillcolor="#e0e7ff"];
subgraph cluster_f2 {label="F2 · 算术内部两级；无新增准备级或提交级"; fontname="Noto Sans CJK SC"; fontsize=18; color="#86efac";
i1 [label="整数第一级\n全精度乘积与旧累加值寄存\n每通道独立乘法", fillcolor="#dbeafe"];
i2 [label="整数第二级\n宽累加／ADD／SUB／逻辑操作\n结果与溢出位寄存", fillcolor="#bfdbfe"];
f1 [label="浮点前段／内部切分\n窄格式精确展开到FP32\n乘积、对阶等中间量寄存\nFP64 保持FP64通路", fillcolor="#f3e8ff"];
f2 [label="浮点后段／结果寄存\n融合求和、规格化与RNE舍入\n窄浮点累加到FP32\nFP64累加到FP64", fillcolor="#e9d5ff"];
i1 -> i2 [label="第一级→第二级"];
f1 -> f2 [label="内部寄存边界"];
}
out [label="Response\ndata512 / flags5 / overflow16\nillegal1 / ctx4 / tag32\n有效宽度依格式；I8为256bit"];
commit [label="响应握手即状态提交\naccum(ctx) ← result\n更新flags与initialized\n清除pending(ctx)", fillcolor="#e0e7ff"];
read [label="组合观察读\nreadCtx4 → readData512 / flags5\n阵列用row/col再选择一个PE", fillcolor="#e0f2fe"];
seed [label="本地 Seed\nctx4/data512/flags5\n1个核心周期写入", fillcolor="#fef3c7"];
input -> decode; state -> decode [label="上下文累加初值"];
decode -> i1; decode -> f1;
i2 -> out; f2 -> out;
out -> commit [label="out.valid && out.ready"];
commit -> state [label="写回", constraint=false];
seed -> state; state -> read;
commit -> input [label="同ctx反馈发射间隔≥4拍\n不同ctx无停顿可逐拍发射", style=dashed, color="#64748b", constraint=false];
note [shape=plaintext, fillcolor=white, label="阵列采用 streaming：结果ready恒为1，上游必须满足ctx间隔\n独立PE允许回压：F2提交受响应消费影响\nFP4/8/16/BF16不是先窄乘后累加；精确展开后做FP32 FMA", fontsize=13];
}'''


def special_graph():
    return r'''digraph SPECIAL {
graph [rankdir=LR, bgcolor=white, pad=0.4, nodesep=0.5, ranksep=0.6, fontname="Noto Sans CJK SC", fontsize=24, labelloc=t, label="02c  复杂数据路径：复用模块如何完成量化与输出转换"];
node [shape=box, style="rounded,filled", color="#94a3b8", fillcolor="#f3e8ff", fontname="Noto Sans CJK SC", fontsize=15, margin=0.16];
edge [fontname="Noto Sans CJK SC", fontsize=12, color="#7c3aed", arrowsize=0.7];
subgraph cluster_group {label="分组 W4A8：组内整数归约，组间 FP32 汇总"; color="#c4b5fd"; fontname="Noto Sans CJK SC";
g0 [label="M02 读取INT4权重\nM01展开为INT8并打包\nA为INT8"];
g1 [label="M03→M09→M04→M05\n每PE 8路INT8\n本组K归约 → INT32部分和"];
g2 [label="M07 两路FP32\nγ = scaleA × scaleB\nINT32部分和 → FP32\n汇总 = FMA(部分和,γ,旧汇总)"];
g3 [label="M03 汇总SRAM\n64bit字保存两个FP32\n下一组读取旧汇总\n最后一组送M08写回"];
g0 -> g1 -> g2 -> g3; g3 -> g2 [label="下一组反馈", style=dashed, constraint=false];
}
subgraph cluster_dequant {label="W4A16：先反量化，再以BF16/FP16输入阵列"; color="#7dd3fc"; fontname="Noto Sans CJK SC";
d0 [label="M02 INT4权重与FP32 scale\n有符号整数转FP32"];
d1 [label="M07 反量化\nFP32(weight × scale)\n一次FP32舍入"];
d2 [label="M01 NarrowFloat32\nFP32→BF16/FP16\n再次RNE舍入"];
d3 [label="M03→M09→M04→M05\nBF16/FP16运算\n4通道/PE，累加FP32"];
d0 -> d1 -> d2 -> d3;
}
subgraph cluster_epi {label="输出转换：结果读回后的可选 epilogue"; color="#86efac"; fontname="Noto Sans CJK SC";
e0 [label="M05→M04→M10→M01\n原生宽累加结果\n整数/FP64必要时折叠为FP32"];
e1 [label="M07 两路FP32缩放\nscaled = value × outputScale"];
e2 [label="M12 组合转换器\nRNE cast / zero-point\n饱和与异常；打包目标格式"];
e3 [label="M08 WriteDma\noverrideData送转换结果\n128bit + byte-enable16\n64B事务；最终DRAM排空"];
e0 -> e1 -> e2 -> e3;
}
note [shape=plaintext, fillcolor=white, label="M07位于core域；缩放／转换请求和返回均跨M04\n汇总SRAM写提交完成后才返回辅助结果；这些等待全部计入周期\n跨分组边界先完成当前组，保持指定归约与scale顺序", fontsize=13];
}'''


def array_graph():
    text = ['digraph Mesh { graph [layout=neato, overlap=true, splines=line, bgcolor=white, pad=0.4];',
            'node [shape=box, style="rounded,filled", fillcolor="#dcfce7", color="#86a89b", fontname="Noto Sans CJK SC", fontsize=12, width=1.0, height=0.65, fixedsize=true];',
            'edge [arrowsize=0.5, penwidth=1.2];']
    for r in range(8):
        for c in range(8):
            text.append(f'p{r}{c} [label="PE[{r},{c}]\\n16 ctx", pos="{150+c*100},{800-r*85}!"];')
            if c:
                text.append(f'p{r}{c-1} -> p{r}{c} [color="#2563eb"];')
            if r:
                text.append(f'p{r-1}{c} -> p{r}{c} [color="#16a34a"];')
        text.append(f'a{r} [shape=plaintext, fillcolor=white, label="A[{r}]\\n64bit", pos="45,{800-r*85}!"]; a{r}->p{r}0 [color="#2563eb"];')
    for c in range(8):
        text.append(f'b{c} [shape=plaintext, fillcolor=white, label="B[{c}]\\n64bit", pos="{150+c*100},880!"]; b{c}->p0{c} [color="#16a34a"];')
    text.append('title [shape=plaintext, fillcolor=white, fixedsize=false, fontsize=21, label="01b  M05 · 8×8 最近邻阵列", pos="450,960!"];')
    text.append('note [shape=plaintext, fillcolor=white, fixedsize=false, fontsize=13, label="A 向右（蓝） / B 向下（绿）；边界先按行/列错拍，进入PE时对齐\\n每跳1个core周期；PE[r,c]相对入口延迟r+c拍\\n结果保存在每PE的16个上下文中，通过单个512bit观察端口选择读回", pos="450,100!"];')
    text.append('}')
    return '\n'.join(text)


def setup_plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font_manager.fontManager.addfont(str(FONT))
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=str(FONT)).get_name(),
                         'font.size': 11, 'axes.unicode_minus': False, 'svg.fonttype': 'path',
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'savefig.facecolor': 'white', 'figure.facecolor': 'white'})
    return plt


def rows(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def segments(times, period):
    result = []
    for end in sorted(set(times)):
        start = max(0, end - period)
        if result and start == result[-1][0] + result[-1][1]:
            result[-1] = (result[-1][0], end - result[-1][0])
        else:
            result.append((start, end - start))
    return result


def savefig(fig, name, out, plt):
    for suffix in ['svg', 'png']:
        fig.savefig(out / (name + '.' + suffix), dpi=180, bbox_inches='tight')
    plt.close(fig)


def timing_figures(raw, out):
    plt = setup_plot()
    from matplotlib.patches import Patch
    table_rows, phase_rows, all_modules, analyses = [], [], [], {}
    for directory in sorted(raw.iterdir()):
        if not (directory / 'trace_analysis.json').exists():
            continue
        case = json.loads((directory / 'input.json').read_text())
        proof = json.loads((directory / 'verification.json').read_text())
        analysis = json.loads((directory / 'trace_analysis.json').read_text())
        analyses[case['name']] = analysis
        all_modules.extend(analysis['modules'])
        if 'D' not in proof['records']:
            continue
        d = proof['records']['D']
        table_rows.append(dict(case=case['name'], format=case['fmt'], m=case['m'], n=case['n'], k=case['k'],
                               dram=case.get('dram', True), core_cycles=d[2], memory_cycles=d[5],
                               macs=d[3], feedback_stalls=d[9], input_stalls=d[10],
                               descriptor_ps=analysis['descriptor_completion_ps'], final_drain_ps=analysis['final_drain_ps'],
                               prefetched_tiles=proof['records']['N'][1], overlap_sram_bytes=proof['records']['N'][4],
                               saturations=proof['records']['Y'][4], verified=True))
        phase_rows.append(dict(case=case['name'], **dict(zip(PHASES, analysis['stages_from_vcd']))))
        intervals = rows(directory / 'intervals.csv')
        events = rows(directory / 'events.csv')
        activity = rows(directory / 'activity.csv')
        fig, ax = plt.subplots(figsize=(16, 7.3))
        lanes = [('M01', 'M01 调度：九类互斥阶段'), ('M02', 'M02 gather：外部读等待'),
                 ('M03', 'M03 SRAM：读／写／RMW'), ('M09', 'M09 波前组装／等待完成'),
                 ('M04', 'M04 跨域：FIFO端口有效'), ('M05', 'M05 阵列：运行／排空'),
                 ('M06[0,0]', 'M06 PE[0,0]：发射到提交'), ('M06[7,7]', 'M06 PE[7,7]：发射到提交'),
                 ('M07', 'M07 辅助ALU'), ('M08', 'M08 WriteDma：事务活动')]
        compressed = []
        for interval in intervals:
            x, end = int(interval['start_ps']), int(interval['end_ps'])
            phase = PHASES.index(interval['category'])
            if compressed and compressed[-1][2] == phase and compressed[-1][1] == x:
                compressed[-1][1] = end
            else:
                compressed.append([x, end, phase])
        for phase, color in enumerate(COLORS):
            spans = [(x / 1000, (end - x) / 1000) for x, end, category in compressed if category == phase]
            if spans:
                ax.broken_barh(spans, (-.32, .64), facecolors=color, linewidth=0)
        for lane, (ident, _) in enumerate(lanes[1:], 1):
            if ident == 'M02':
                spans = [(int(x['start_ps']), int(x['end_ps']) - int(x['start_ps'])) for x in intervals if x['category'] in PHASES[2:4]]
            elif ident == 'M03':
                spans = [(float(e['time_ps']) - 2000, 2000) for e in events if e['event'] in ['sram_read', 'sram_write', 'sram_rmw_commit']]
            elif ident == 'M04':
                spans = [(float(e['time_ps']) - (1000 if e['domain'] == 'core' else 2000), 1000 if e['domain'] == 'core' else 2000)
                         for e in events if e['module_id'] == 'M04']
            elif ident.startswith('M06['):
                r, c = ident[4:-1].split(',')
                spans = [(float(e['time_ps']), 2000) for e in events if e['event'] == 'pe_issue' and e['row'] == r and e['col'] == c]
            else:
                spans = [(int(x['start_ps']), int(x['end_ps']) - int(x['start_ps']))
                         for x in activity if x['module_id'] == ident]
            if spans:
                ax.broken_barh([(max(0, x) / 1000, w / 1000) for x, w in spans], (lane - .30, .60),
                               facecolors='#16a34a' if ident.startswith(('M05', 'M06', 'M07')) else '#0891b2', linewidth=0)
            else:
                ax.text(.01, lane, '本例未启用', color='#94a3b8', va='center', transform=ax.get_yaxis_transform())
        final_ns = analysis['final_drain_ps'] / 1000
        done_ns = analysis['descriptor_completion_ps'] / 1000
        ax.axvline(done_ns, color='#0f172a', lw=1, ls='--')
        ax.axvline(final_ns, color='#dc2626', lw=1, ls=':')
        ax.set_yticks(range(len(lanes)), [label for _, label in lanes])
        ax.set_ylim(len(lanes) - .45, -.8)
        ax.set_xlim(0, max(final_ns * 1.035, 1))
        ax.set_xlabel('相对描述符接受的时间 / ns（本配置1ns = 1个核心周期；1个存储周期 = 2ns）')
        ax.grid(axis='x', color='#e2e8f0', lw=.6)
        ax.set_axisbelow(True)
        ax.set_title(f'03 · {case["name"]}   {case["fmt"]} / {case["m"]}×{case["n"]}×{case["k"]}\n'
                     f'核心计数 {d[2]} 拍  |  调度器 {d[5]} 个存储周期  |  描述符完成 {done_ns:g}ns  |  DRAM排空 {final_ns:g}ns', loc='left', fontsize=16, pad=20)
        fig.legend(handles=[Patch(color=color, label=name) for color, name in zip(COLORS, PHASE_ZH)],
                   loc='lower center', bbox_to_anchor=(.5, -.02), ncol=5, frameon=False, fontsize=9)
        fig.text(.02, -.055, '来源：本次 RTL VCD；保留模块活动中的空洞。等待计数见 module_cycles.csv。黑虚线=描述符完成，红点线=最终排空。', fontsize=9, color='#475569')
        fig.tight_layout(rect=(0, .08, 1, 1))
        savefig(fig, '03_' + case['name'], out, plt)
    csv_write(out / 'tables/cases.csv', table_rows)
    csv_write(out / 'tables/phases.csv', phase_rows)
    csv_write(out / 'tables/module_cycles.csv', all_modules)
    (out / 'tables/cases.json').write_text(json.dumps(table_rows, ensure_ascii=False, indent=2) + '\n')
    (out / 'tables/trace_analysis.json').write_text(json.dumps(analyses, ensure_ascii=False, indent=2) + '\n')
    fig, ax = plt.subplots(figsize=(10, 9))
    matrix = [[r + c for c in range(8)] for r in range(8)]
    ax.imshow(matrix, cmap='YlGnBu', vmin=0, vmax=14)
    for r in range(8):
        for c in range(8):
            ax.text(c, r, f'PE[{r},{c}]\n入 C{r+c}\n提交 C{r+c+2}', ha='center', va='center', fontsize=10,
                    color='white' if r + c > 8 else '#0f172a')
    ax.set_xticks(range(8), [f'B[{i}] ↓' for i in range(8)])
    ax.xaxis.tick_top()
    ax.set_yticks(range(8), [f'A[{i}] →' for i in range(8)])
    ax.set_title('03b · 第一个 wave 的64个PE到达／提交沿\n实测逐点核对：到达 = 注入 + r+c；提交 = 到达 + 2', loc='left', fontsize=16, pad=45)
    fig.text(.12, .025, '原生F2：局部状态提交后还需传播与计数收敛。完整wave的busy释放按独立模型核对，不能只取右下角提交沿。', fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, 1))
    savefig(fig, '03b_wavefront', out, plt)
    fig, ax = plt.subplots(figsize=(15, 6))
    for i, row in enumerate(table_rows):
        for phase, color in zip(PHASES, COLORS):
            value = next(p[phase] for p in phase_rows if p['case'] == row['case'])
            left = sum(next(p[x] for p in phase_rows if p['case'] == row['case']) for x in PHASES[:PHASES.index(phase)])
            ax.barh(i, value * 2, left=left * 2, color=color, height=.68)
    ax.set_yticks(range(len(table_rows)), [r['case'] for r in table_rows])
    ax.invert_yaxis()
    ax.set_xlabel('调度器九类阶段累计时间 / ns（互斥分类；不等于所有模块活动时间之和）')
    ax.set_title('03c · 基础与复杂案例的阶段构成', loc='left', fontsize=17)
    ax.grid(axis='x', color='#e2e8f0')
    ax.set_axisbelow(True)
    fig.legend(handles=[Patch(color=color, label=name) for color, name in zip(COLORS, PHASE_ZH)],
               loc='lower center', ncol=5, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, .12, 1, 1))
    savefig(fig, '03c_case_comparison', out, plt)
    scratch_events = rows(raw / 'scratch_rmw/events.csv')
    csv_write(out / 'tables/scratch_rmw.csv', scratch_events)
    fig, ax = plt.subplots(figsize=(14, 5))
    kinds = [('scratch', 'M11 Scratch 请求接受'), ('sram_write', 'M03 SRAM 写接受'),
             ('sram_rmw_commit', 'M03 RMW 合并提交'), ('sram_write_done', 'M03 writeDone 可见'),
             ('sram_read', 'M03 同步读接受'), ('scratchResult', 'M11 Scratch 返回消费')]
    for lane, (kind, label) in enumerate(kinds):
        points = [int(e['time_ps']) / 2000 for e in scratch_events if e['event'] == kind]
        ax.scatter(points, [lane] * len(points), color=COLORS[lane], s=65, zorder=3)
        for index, point in enumerate(points, 1):
            ax.annotate(str(index), (point, lane), xytext=(0, 10), textcoords='offset points', ha='center', fontsize=10)
    writes = [int(e['time_ps']) / 2000 for e in scratch_events if e['event'] == 'sram_write']
    rmw = [int(e['time_ps']) / 2000 for e in scratch_events if e['event'] == 'sram_rmw_commit']
    assert len(writes) == 2 and len(rmw) == 1 and rmw[0] - writes[1] == 1
    ax.annotate('部分宏字写：下一存储沿合并提交（+1拍）', xy=(rmw[0], 2), xytext=(rmw[0] + 2, 1),
                arrowprops=dict(arrowstyle='->', color='#7c3aed'), color='#7c3aed', fontsize=11)
    ax.set_yticks(range(len(kinds)), [label for _, label in kinds])
    ax.set_ylim(5.8, -.8)
    ax.set_xlabel('相对首个 Scratch 接受沿的存储周期（1拍=2ns）')
    ax.set_title('03d · SRAM 部分写：完整写 → strobe=0x0003 部分写 → 读回验证\n请求、物理提交与消费返回分开记录；测试桥会额外保持返回ready为低', loc='left', fontsize=16)
    ax.grid(axis='x', color='#e2e8f0')
    ax.set_axisbelow(True)
    fig.tight_layout()
    savefig(fig, '03d_sram_rmw', out, plt)
    return table_rows, analyses


def guide(model, cases, analyses, raw, out):
    def image(name, caption):
        pdf = f' · [PDF 矢量图]({name}.pdf)' if name in {'01_top', '02_interfaces', '03_cycle_architecture', '03a_pe_cycles', '03e_cycle_ledger'} else ''
        return f'![{caption}]({name}.svg)\n\n[PNG 图片]({name}.png) · [SVG 矢量图]({name}.svg){pdf}\n'
    text = ['# SIMD 阵列架构与执行周期\n',
            '本报告对应当前 ASAP7 F2 8×8 实现，按“模块连接 → 接口与数据 → 执行时间”阅读。所有案例均运行当前 RTL，并逐位核对独立整数／有理数参考结果；开启和关闭波形采集的输出及周期与冻结基线一致。\n',
            '前两幅图采用相同的手工网格和直角布线。输入、结果返回、辅助运算分层排列；同名圆端子表示一条逻辑连接的跨区续接。论文参考与绘制约定见 [绘图设计说明](DESIGN_REFERENCES.md)，布线检查见 [layout_validation.json](layout_validation.json)。\n',
            '架构周期图沿用同一模块网格，并补充任务里程碑、模块活动泳道和计算窗口放大；PE逐拍图按本地数据路径、等间距周期轴、角点实测轨迹阅读。新增周期绘图核对见 [cycle_layout_validation.json](cycle_layout_validation.json)。\n',
            '**四篇详细图解报告：** [图一：顶层与数据通路](reports/01_top_report.html) · [图二：接口与配置](reports/02_interfaces_report.html) · [图三：架构与执行周期](reports/03_cycle_architecture_report.html) · [图四：PE逐拍](reports/04_pe_cycles_report.html)。每篇独立说明模块职责、执行步骤、颜色／线型图例与证据；[报告目录](reports/index.html)同时提供Markdown源文件。\n',
            '## 1. 先看完整任务经过哪些模块\n', image('01_top', '顶层模块及数据通路'),
            '主线是：主机提交描述符 → M01 分块调度 → M02 从外部存储 gather → M03 写入 A/B SRAM → M09 组装完整波前 → M04 跨域 → M05/M06 执行并保存上下文 → 观察读经过 M04/M10 返回 → M08 写出。M07 为复杂路径提供独立算术，M12 完成可选输出转换。\n',
            '当前控制器在整个tile的wave全部写入FIFO后才切换runToggle，让核心开始执行。SRAM读出前端、核心发射和下一K块预取是三段不同的时序，不能直接从算术II推导系统供数吞吐。\n',
            '**顶层连接要点：** M02 是 M01 内部的单缓存行 gather，当前最多一个在途读。M13 独立 ReadDma 虽然支持32信用，其命令在 GemmSystem 中固定关闭。M02、M09、M10、M11、M12 是对真实模块内部功能的图示分块，不是新增模块。\n',
            image('01b_array', '8×8阵列数据传播'),
            'A 沿行向右、B 沿列向下，每跳一个核心周期；边界按行／列错拍。每个 PE 保存16个输出上下文，每上下文使用512bit容器。累加结果不会沿网格向右或向下输出，最终由 row/col/ctx 选择一个PE读回。\n',
            '## 2. 接口、格式和 PE 内部\n', image('02_interfaces', '接口与参数'), image('02b_pe', 'PE与算术内部'),
            '每个PE的64bit操作数字承载多个独立通道。阵列中的A是沿K维的标量，由PE内部广播给对应格式的各通道；B打包该PE负责的多个输出列。因此8×8不是固定只计算8×8个标量输出：INT8单上下文覆盖8×64，FP32覆盖8×16。\n',
            '| 格式 | 输入bit | 每PE通道 | 每通道累加bit | 有效结果bit / 512bit容器 |\n|---|---:|---:|---:|---:|']
    for f in model['formats']:
        text.append(f'| {f["format"]} | {f["input_bits"]} | {f["lanes"]} | {f["accumulator_bits"]} | {f["result_bits"]} |')
    text += ['\nF4为OCP FP4 E2M1，F8为E5M2。窄浮点精确展开后在FP32通路中做融合乘加；FP64使用FP64累加。整数采用完整乘积与宽累加状态。统一容器、通道掩码和实际有效位宽是不同概念。\n',
             '### SRAM 与跨域\n',
             'A/B/C分别为16/32/16KiB、128bit逻辑端口，汇总区64KiB、64bit逻辑端口。由16个1024×64bit单端口宏组成；读、写不能理解为两套可任意同时使用的物理端口。非整宏字的字节写先读旧64bit字，再合并写回，并占用下一存储周期。C SRAM 的内部 useScale 读取在当前 GEMM 顶层固定关闭，仍能通过 Scratch 访问。\n',
             'M01的store每次提供一个有效64bit字，通过strobe=0x00ff或0xff00选择128bit端口的一半；这种整64bit宏字写不触发RMW。端口位宽128bit并不表示每次load都写满16字节。\n',
             '| FIFO | 方向 | 载荷bit | 深度 |\n|---|---|---:|---:|']
    for f in model['fifos']:
        text.append(f'| {f["name"]} | {f["direction"]} | {f["payload_bits"]} | {f["depth"]} |')
    text += ['\nFIFO使用两级Gray指针同步，但端到端延迟还取决于两域相位、空满状态和消费端ready；具体驻留时间见每案例的 trace_analysis.json。Seed有独立确认通路，确认本地写入完成后才继续。\n',
             '### 逻辑载荷与实际生成端口\n',
             '表中位宽来自Bundle定义，并与当前生成RTL校验。Seed逻辑529bit，GEMM初值flags固定为0，TileSystem端口裁剪为524bit，FIFO仍529bit；TileDone逻辑480bit，其中未被GEMM消费的exceptions64被裁剪，实际端口416bit；AuxiliaryCommand逻辑725bit，其中ctx4/useScale1/scaleAddress10为常量，端口710bit。完整接口字段与源码位置见 [interfaces.csv](tables/interfaces.csv)。\n',
             image('02c_special_paths', '量化与输出特殊路径'),
             '## 3. 将架构对齐到执行周期\n',
             '图三的[详细Cycle图解](reports/03_cycle_architecture_report.html)按逐模块拍数组织：先看下方账本，再看模块在时间轴上的位置。完整任务为463+1+77+1365+1=1907个存储周期；活动、等待、非等待、跨度与空洞分别列出，逐状态、逐FIFO及64轮输出均可核对。\n',
             image('03e_cycle_ledger', '一趟完整任务的逐模块Cycle账本'),
             image('03_cycle_architecture', '同一架构上的模块活动周期'),
             '图中m表示memory_cycle，c表示core_cycle。活动／等待与起止区间来自同一份int8_dram轨迹；灰色等待已经包含在活动数中，空白为未活动。下方放大1020–1080ns计算窗口，避免核心流水被完整任务的DRAM等待压缩。描述符完成3814ns与DRAM最终排空3867ns分别标记。\n',
             '### 必须区分的时间量\n',
             '- **固定延迟：** 无停顿F2算术2拍、相邻hop1拍、Seed本地写1拍；本地组合观察读0拍，跨域与协议等待另计。\n- **发射间隔：** 同ctx至少4个核心周期；独立上下文在理想供数时可以逐拍发射。\n- **任务延迟：** 从描述符接受到完成，再到DRAM最终排空，包含存储、CDC、调度及写出。\n- **模块活动周期：** 可在不同模块间重叠；不得把各模块活动周期直接相加。等待周期是所列活动周期的子集。\n',
             image('03a_pe_cycles', 'PE逐拍流程'), image('03b_wavefront', '波前与64个PE逐点时间'),
             '### 时间沿定义与两拍含义\n',
             '请求在C0沿前valid&&ready并在C0接受；第一级在C0沿后寄存，第二级在C1沿后产生有效结果；C2沿前可观察到out.valid，并在C2消费响应、更新上下文。报告以“接受沿→响应消费／状态提交沿”的差值计为2拍，同时保留沿后的可见性。流式阵列out.ready恒为1；独立PE受回压时提交可延后。\n',
             'VCD以1fs精度保存：物理时间t的沿前快照位于t×1000，沿后位于t×1000+1；这1fs仅用于分开观察点，不改变硬件时钟。未变化的VCD快照会被工具省略，解析器以保持值补齐。原始时间以ps为单位，所有案例从首次描述符接受归零。占用统计在沿t采样，代表[t−周期,t)区间。\n',
             '### 单 wave 的传播与排空\n',
             '无屏蔽行时，PE[r,c]在注入后r+c拍接受，在r+c+2拍提交；右下角首次提交为C16。独立busy模型还跟踪完整token传播和两拍计数收敛，8×8单个完整wave在C19达到可排空边界。最后一个PE提交、阵列busy释放和TileDone跨域返回是不同事件。\n',
             '### 完整任务：同一拓扑中的模块何时工作\n', image('03_int8_dram', 'INT8完整任务周期'), image('03_fp32_dram', 'FP32完整任务周期'),
             'M01的九类阶段互斥并覆盖调度器活动区间，它们的和严格等于memoryCycles。memoryCycles排除idle和complete等待，所以不直接等于描述符接受到done握手的总时长；最终DRAM排空另外统计。core computeCycles由核心计时器独立给出，不能与memoryCycles直接相加。\n',
             'INT8基础例M05活动48c=running 29c+busy排空18c+完成入队1c；TileDone计时为47c=29+18，最后的非busy完成入队拍不计入计时器。每个PE实际活动24c，64PE的活动并集45c；这些量与单次F2算术2c延迟分别报告。\n',
             '| 案例 | M×N×K | 核心拍 | 存储活动拍 | 描述符完成ns | 最终排空ns |\n|---|---|---:|---:|---:|---:|']
    for r in cases:
        text.append(f'| [{r["case"]}](03_{r["case"]}.svg) | {r["m"]}×{r["n"]}×{r["k"]} | {r["core_cycles"]} | {r["memory_cycles"]} | {r["descriptor_ps"]/1000:g} | {r["final_drain_ps"]/1000:g} |')
    by_name = {r['case']: r for r in cases}
    off, on = by_name['prefetch_off'], by_name['prefetch_on']
    text.append(f'\n本次四上下文预取对照：关闭／开启的核心计算均为{off["core_cycles"]}拍；开启时预取{on["prefetched_tiles"]}个tile，'
                f'实际与coreActive重叠的SRAM装载为{on["overlap_sram_bytes"]}字节。描述符完成由{off["descriptor_ps"]/1000:g}ns变为'
                f'{on["descriptor_ps"]/1000:g}ns，变化{(on["descriptor_ps"]-off["descriptor_ps"])/1000:g}ns。'
                '该任务的核心窗口较短，当前gather供数与控制开销使它没有获得预取收益。\n')
    text += ['\n“ideal”只表示关闭DRAM时序模型，仍包含RTL的SRAM、CDC、状态机和测试桥回压，并非整个系统的零等待下界。phase_shift将存储时钟相位设为500ps，用于检查不同域仍按同一物理时间轴对齐。\n',
             image('03c_case_comparison', '案例九阶段构成对照'),
             '### 每个模块的具体周期\n',
             '全部案例的起止时间、起止周期、活动拍、等待拍和活动跨度见 [module_cycles.csv](tables/module_cycles.csv)，其中M06还逐个列出64个PE。start/end按区间端点解释；occupied_span可以包含空洞，active_cycles只统计满足活动条件的采样。跨域M04分别列出memory/core两行。未启用模块记0；复位同步位于计时区间外。\n',
             '| 模块 | 活动定义 | 等待定义 |\n|---|---|---|',
             '| M01 | 非idle/complete的调度状态 | 阻塞状态等待接口握手的周期 |',
             '| M02 | missRequest/missResponse | 无请求／返回握手的周期 |',
             '| M03 | 实际读、写握手或RMW提交 | 请求存在但SRAM不ready |',
             '| M04 | 接口valid，在各域分别统计 | valid且非ready |',
             '| M05 | running/drain/array.busy | running时缺wave或上下文冷却 |',
             '| M06 | 输入、输出有效或pending非零 | 本案例流式PE无消费回压 |',
             '| M07 | 辅助输入、在途流水或输出 | 输出有效但消费端不ready |',
             '| M08 | writer active/completed或非collect状态 | header/data/ack等待相应握手 |',
             '| M09 | TileSystem非idle | waitDone等待TileDone握手 |',
             '| M10 | 观察读／结果接口valid | 结果valid且非ready |',
             '| M11 | Scratch请求或返回valid | 返回被消费端阻塞 |',
             '| M12 | 输出epilogue阶段 | 等待辅助返回 |',
             '## 4. 复杂案例的额外开销\n',
             image('03d_sram_rmw', 'SRAM部分写逐拍事务'),
             '- **预取：** 当前tile全部进入waves FIFO后，下一K块才写入A/B SRAM。具体重叠由真实SRAM握手和coreActive共同确认；开启预取不保证每个小任务都加速。\n- **尾块：** 行屏蔽、列通道掩码及K尾块改变有效MAC数和数据打包，不能按完整块吞吐直接计算。\n- **初值C：** 初值从外部存储读取，逐PE/ctx Seed并等待确认。\n- **分组W4A8：** 每组整数归约后由M07做scale乘法、I2F和FP32汇总，汇总SRAM提交与跨域等待都计时。\n- **W4A16：** INT4先反量化到FP32，再RNE窄化到BF16；该例特意保留两次舍入路径。\n- **输出INT8：** outputScale=16、zeroPoint=3，包含必然饱和的定向元素；核对异常与饱和计数。\n- **SRAM部分写：** Scratch先完整写入，再以strobe=0x0003改低两字节，随后读回；核对保留字节与RMW提交轨迹。\n',
             '## 5. 验证、证据和复现\n',
             '每个案例保存输入、命令、开／关采集日志、冻结基线日志、原始VCD、信号路径表、事件CSV、阶段区间CSV和验证JSON。解析器对每次PE到达与两拍提交、pending清除、FIFO顺序、九类阶段计数以及最终排空进行检查；[validation.json](validation.json)给出总体验收。\n',
             f'原始证据目录：`{raw}`。配置、仿真器、输入、绘图源码和交付文件哈希见 [evidence.json](evidence.json)。\n',
             '前两幅图由 [publication.py](../../scripts/architecture/publication.py) 生成；架构周期图与PE逐拍图由 [publication_cycles.py](../../scripts/architecture/publication_cycles.py) 复用同一绘图组件生成。四图均提供原生SVG、2倍PNG和PDF，位置与布线路径保存在 [sources/](sources/) 的layout.json中。其他局部放大图保留Graphviz源，案例周期图由 [render.py](../../scripts/architecture/render.py) 生成，统一入口为 [build_architecture_docs.py](../../scripts/build_architecture_docs.py)。运行时需要Graphviz、既有RTL构建工具与DRAMSim3依赖。\n',
             '复现入口（在 hardware/simd_systolic 目录运行）：\n\n```bash\n# 安装绘图依赖、下载中文字体，再构建观测仿真器并生成全部产物\npython3 scripts/build_architecture_docs.py --setup --build --run\n# 已有证据时重新解析与渲染\n.build/architecture_env/bin/python scripts/build_architecture_docs.py\n# 仅重绘前两幅图（无需重新仿真）\n.build/architecture_env/bin/python scripts/architecture/publication.py\n# 仅重绘架构周期图与PE逐拍图（复用已有轨迹）\n.build/architecture_env/bin/python scripts/architecture/publication_cycles.py\n# 编辑reports/*.md后重新生成四篇HTML图解\n.build/architecture_env/bin/python scripts/architecture/reports.py\n# 定向验证解析器与输入协议\npython3 -m unittest discover -s tests -p test_architecture_docs.py -v\n```\n',
             '## 6. 配置时钟与物理状态\n',
             '核心1GHz、存储500MHz是当前配置与验收目标。本文说明RTL结构及配置时钟下的功能执行周期，不进行性能优化或物理签核。SRAM宏和完整系统的物理资格仍独立于这些功能结果；历史HF8/HF12和旧工艺数据不用于本报告。\n']
    baseline_rows = {(r['module_id'], r['domain']): r for r in analyses['int8_dram']['modules']}
    floating_rows = {(r['module_id'], r['domain']): r for r in analyses['fp32_dram']['modules']}
    module_table = ['### 基础案例的模块周期对照\n',
                    '| 模块 | 时钟域 | INT8 活动／等待拍 | FP32 活动／等待拍 | 固定延迟或限制 |',
                    '|---|---|---:|---:|---|']
    fixed = {'M01': '状态机，依任务变化', 'M02': 'DRAM／缓存等待，非固定',
             'M03': '原生读1拍；部分宏字写下一沿提交', 'M04': 'CDC与排队，非固定',
             'M05': 'hop=1拍；传播与排空另计', 'M06': '算术2拍／同ctx发射间隔4拍',
             'M07': '本地算术2拍；本例未启用', 'M08': '64B事务含4个128bit数据拍',
             'M09': '每wave先执行4轮并行A/B读', 'M10': '仲裁与返回握手',
             'M11': '本例未启用', 'M12': '本例未启用', 'M13': '顶层关闭', 'M14': '各域两级同步释放；计时区间外'}
    for module, domain in sorted(baseline_rows):
        if '[' in module:
            continue
        row, other = baseline_rows[module, domain], floating_rows[module, domain]
        module_table.append(f'| {module} | {domain} | {row["active_cycles"]}／{row["wait_cycles"]} | '
                            f'{other["active_cycles"]}／{other["wait_cycles"]} | {fixed[module]} |')
    module_table.append('\nM06这一行是“任意PE活动”的核心周期并集；64个PE的逐项数据另列CSV，不能将此行理解为各PE活动拍数的总和。\n')
    text.insert(text.index('## 4. 复杂案例的额外开销\n'), '\n'.join(module_table))
    (out / 'README.md').write_text('\n'.join(text))
    # A standalone local preview makes the deliverable usable without a Markdown viewer.
    try:
        import markdown
        body = markdown.markdown('\n'.join(text), extensions=['tables', 'fenced_code'])
        (out / 'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>SIMD架构与执行周期</title><style>body{max-width:1280px;margin:40px auto;padding:0 24px;font:16px/1.8 system-ui,sans-serif;color:#172554}'
            'img{width:100%;border:1px solid #e2e8f0;border-radius:12px;background:white}table{border-collapse:collapse;width:100%;font-size:14px}'
            'td,th{border:1px solid #cbd5e1;padding:7px;text-align:left}th{background:#eff6ff}pre{background:#f1f5f9;padding:16px;overflow:auto}'
            'a{color:#1d4ed8}h2{margin-top:56px}h3{margin-top:32px}</style><body>' + body + '</body></html>')
    except ImportError:
        pass


def render(build, raw, out):
    from publication import render_publication
    from publication_cycles import render_publication_cycles
    from reports import render_reports
    out.mkdir(parents=True, exist_ok=True)
    model = build_model(build, out / 'tables')
    render_publication(out)
    for name, text in [('02b_pe', pe_graph()), ('02c_special_paths', special_graph())]:
        dot_render(name, text, out)
    dot_render('01b_array', array_graph(), out, engine='neato')
    cases, analyses = timing_figures(raw, out)
    render_publication_cycles(out, raw)
    guide(model, cases, analyses, raw, out)
    render_reports(out)
    return cases, analyses


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--build', type=Path, required=True)
    p.add_argument('--raw', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    render(a.build.resolve(), a.raw.resolve(), a.out.resolve())
