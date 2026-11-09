"""Manually routed, shared-grid SVG schematics; no automatic graph placement.

The drawings use a primary load/compute/retire loop and named off-page
connectors for a few secondary signals. These are drawing abstractions,
not extra RTL buses, multiplexers or modules.
"""
import argparse
import html
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FONT = ROOT / '.build/architecture_fonts/NotoSansCJKsc-Regular.otf'
INK = '#172b40'
DATA = '#285f89'
RETURN = '#246f72'
AUX = '#586f85'
CONTROL = '#7b8493'
THEMES = {
    'external': ('#f5f6f8', '#e7ebef', '#778796'),
    'control': ('#f4f6fb', '#e4eaf4', '#7287a6'),
    'memory': ('#f2f8f7', '#e0eeeb', '#6f9290'),
    'cdc': ('#f7f5fb', '#eae5f2', '#9486ac'),
    'core': ('#fcf8ec', '#f2e8ca', '#ac975e'),
    'inactive': ('#fafafa', '#f0f1f3', '#aab1ba'),
}

# Both figures use these exact positions and dimensions, in SVG user units.
BOXES = {
    'host': (64, 230, 226, 150), 'dram': (64, 470, 226, 350),
    'seq': (390, 230, 980, 150),
    'gather': (390, 470, 260, 170), 'ab': (770, 470, 240, 170),
    'front': (1130, 470, 240, 170),
    'service': (1450, 250, 210, 130), 'waves': (1450, 480, 210, 140),
    'array': (1750, 250, 450, 390),
    'writer': (390, 710, 260, 110), 'cast': (770, 710, 240, 110),
    'arb': (1130, 710, 240, 110), 'results': (1450, 710, 210, 110),
    'scratch': (390, 930, 260, 160), 'aggregate': (770, 930, 240, 160),
    'auxfront': (1130, 930, 240, 160), 'auxfifo': (1450, 930, 210, 160),
    'aux': (1750, 930, 450, 160),
    'inactive': (390, 1170, 260, 115), 'reset': (770, 1170, 600, 115),
    'pefacts': (1750, 1170, 450, 115),
}

REFERENCES = [
    dict(title='Eyeriss: An Energy-Efficient Reconfigurable Accelerator for Deep Convolutional Neural Networks',
         venue='ISSCC 2016', figure='Fig. 14.5.2',
         url='https://www.rle.mit.edu/eems/wp-content/uploads/2016/02/eyeriss_isscc_2016.pdf',
         observation='明确异步接口与芯片边界；输入、阵列、输出按层级组织；规则阵列表达重复PE。'),
    dict(title='In-Datacenter Performance Analysis of a Tensor Processing Unit', venue='ISCA 2017', figure='Fig. 1',
         url='https://arxiv.org/pdf/1704.04760',
         observation='用有限配色区分存储、计算和控制；主通路突出；容量与路径宽度就近标注。'),
    dict(title='Gemmini: Enabling Systematic Deep-Learning Architecture Evaluation via Full-Stack Integration',
         venue='DAC 2021', figure='Fig. 1', url='https://arxiv.org/pdf/1911.09925',
         observation='模块按统一网格与外框排列；层级包含关系清晰；图内文字保持精简。'),
]


class Drawing:
    def __init__(self, detailed):
        from PIL import ImageFont
        self.detailed = detailed
        self.height = 2230 if detailed else 1480
        self.background, self.elements, self.connections, self.annotations = [], [], [], []
        self.routes, self.ports, self.text_bounds = [], [], []
        self.boxes = BOXES
        self.title = 'SIMD阵列接口与配置' if detailed else 'SIMD阵列顶层模块与数据通路'
        self.fonts = {size: ImageFont.truetype(str(FONT), size) for size in range(10, 37)}

    def rect(self, x, y, w, h, fill='white', stroke='#c8d0d9', radius=3, width=1.3, layer=None, dash=False):
        target = self.elements if layer is None else layer
        target.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}" stroke="{stroke}" stroke-width="{width}"'
                      + (' stroke-dasharray="5 4"' if dash else '') + '/>')

    def text(self, x, y, value, size=17, color=INK, weight=400, anchor='start', max_width=None, layer=None):
        target = self.annotations if layer is None else layer
        measured = self.fonts[size].getlength(value)
        if max_width is not None:
            assert measured <= max_width + 1, (value, measured, max_width)
        self.text_bounds.append(dict(text=value, x=x, y=y, size=size, measured_width=round(measured, 2)))
        target.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{html.escape(value)}</text>')

    def line(self, points, color=DATA, width=2.8, arrow=True, both=False, dashed=False, name='', source=None, target=None):
        assert len(points) >= 2
        for a, b in zip(points, points[1:]):
            assert a[0] == b[0] or a[1] == b[1], (name, 'diagonal segment', a, b)
        route = dict(name=name, points=points, source=source, target=target,
                     kind='control' if dashed else 'data', color=color, width=width)
        self.routes.append(route)
        # Segments may touch a module boundary, but may not cut through it.
        for a, b in zip(points, points[1:]):
            for key, (x, y, w, h) in self.boxes.items():
                if a[0] == b[0]:
                    intersects = x < a[0] < x + w and max(min(a[1], b[1]), y) < min(max(a[1], b[1]), y + h)
                else:
                    intersects = y < a[1] < y + h and max(min(a[0], b[0]), x) < min(max(a[0], b[0]), x + w)
                assert not intersects, (name, 'wire crosses module interior', key)
        d = f'M {points[0][0]} {points[0][1]}'
        for a, b in zip(points, points[1:]):
            d += f' H {b[0]}' if a[1] == b[1] else f' V {b[1]}'
        style = ' stroke-dasharray="6 5"' if dashed else ''
        marker = ' marker-end="url(#arrow-' + color[1:] + ')"' if arrow else ''
        if both:
            marker += ' marker-start="url(#back-' + color[1:] + ')"'
        self.connections.append(f'<path data-net="{html.escape(name)}" d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="miter"{style}{marker}/>')

    def label(self, x, y, text, color=DATA, size=14):
        self.text(x, y, text, size=size, color=color, anchor='middle')

    def module(self, key, ident, title, simple, detail=None, theme='memory', size=17, step=24):
        x, y, w, h = self.boxes[key]
        fill, head, border = THEMES[theme]
        self.rect(x, y, w, h, fill, border, dash=theme == 'inactive')
        self.rect(x + .7, y + .7, w - 1.4, 39, head, 'none', radius=2)
        self.text(x + 13, y + 26, ident, size=13, color=border, weight=700)
        title_size = 20 if w >= 400 else 18
        self.text(x + 59, y + 27, title, size=title_size, weight=700, max_width=w - 70)
        lines = detail if self.detailed and detail is not None else simple
        for i, text in enumerate(lines):
            self.text(x + 14, y + 66 + step * i, text, size=size, max_width=w - 28)

    def portal(self, code, key, side, position, direction='both'):
        x, y, w, h = self.boxes[key]
        if side == 'bottom':
            cx, cy = position, y + h + 22
            a, b = (cx, y + h), (cx, cy - 10)
        elif side == 'top':
            cx, cy = position, y - 22
            a, b = (cx, y), (cx, cy + 10)
        elif side == 'left':
            cx, cy = x - 30, position
            a, b = (x, cy), (cx + 10, cy)
        else:
            raise ValueError(side)
        if direction == 'in':
            a, b = b, a
        self.line([a, b], color=CONTROL, width=1.5, arrow=True,
                  both=direction == 'both', dashed=True, name=f'portal_{code}_{key}')
        self.elements.append(f'<circle cx="{cx}" cy="{cy}" r="10" fill="white" stroke="{CONTROL}" stroke-width="1.3"/>')
        self.text(cx, cy + 4.5, code, size=13, weight=700, anchor='middle', color=CONTROL)
        self.ports.append(dict(name=code, module=key, direction=direction, x=cx, y=cy))

    def junction(self, x, y, color):
        self.connections.append(f'<circle cx="{x}" cy="{y}" r="3.4" fill="{color}"/>')

    def layout(self):
        self.rect(0, 0, 2300, self.height, 'white', 'none', radius=0, layer=self.background)
        self.text(64, 47, 'SIMD SYSTOLIC ARRAY   /   ' + ('02  INTERFACES' if self.detailed else '01  ORGANIZATION'),
                  size=14, color='#697e91', weight=700)
        self.text(64, 96, '接口与配置详图' if self.detailed else '顶层模块与数据通路', size=36, weight=700)
        self.text(64, 129, 'GemmSystem → TileSystem → SystolicArray → SimdPE / SimdAlu', size=18, color='#617589')
        self.text(2220, 70, 'ASAP7  /  F2  /  8 × 8', size=22, weight=700, anchor='end')
        self.text(2220, 102, 'core 1ns   ·   memory 2ns', size=17, anchor='end', color='#617589')
        self.text(2220, 128, '128KiB SRAM   ·   16 contexts / PE', size=14, anchor='end', color='#778796')
        for x, w, label, color in [(350, 1050, 'MEMORY DOMAIN   ·   memoryClock', '#7287a6'),
                                   (1420, 270, 'CDC  /  M04', '#9486ac'),
                                   (1720, 510, 'CORE DOMAIN   ·   coreClock', '#ac975e')]:
            self.rect(x, 180, w, 1140, '#fcfdfe', '#d3dbe3', radius=5, layer=self.background)
            self.text(x + 20, 207, label, size=16, color=color, weight=700)
        self.text(64, 207, 'HOST / SYSTEM MEMORY', size=15, color='#778796', weight=700)

        self.module('host', 'EXT', 'Host / TB', ['任务描述符与完成状态', 'Scratch 调试入口'],
                    ['command850b / done1702b', 'Scratch req192b / rsp161b'], theme='external', size=14)
        self.module('seq', 'M01', 'GemmSequencer',
                    ['描述符接收与 M/N/K 分块  ·  上下文与 K tile 调度', '初值 Seed / 观察读 / 辅助计算 / 输出写回的执行顺序'],
                    ['M/N/K:32b   ·   地址与 stride:64b   ·   K_tile≤8   ·   contexts≤16   ·   K≤65536',
                     'fmt / weight4 / grouped / accumulate / prefetch / outputConvert 均由描述符控制'], theme='control', size=18, step=30)
        self.module('dram', 'EXT', 'DRAMSim3', ['外部读写存储系统', '64B 逻辑事务', '4 × 128b 数据拍', '读、写使用独立接口'],
                    ['DDR4 · tCK = 1ns', '64b physical bus / BL8', '64B = 4 × 128b beats', '读在途≤1 / 写在途≤1'], theme='external', size=16, step=44)
        self.text(177, 790, 'posted ack ≠ DRAM drain', size=14, color='#778796', anchor='middle')
        self.module('gather', 'M02', 'Gather / cache',
                    ['外存 gather 与输入打包', '单缓存行 · 单在途读', 'M01 内部功能'],
                    ['64B cache · 2 scale caches', 'Read outstanding = 1', 'M01 内部：gather / pack'], theme='control', size=16)
        self.module('ab', 'M03', 'SRAM · A/B', ['A / B 操作数缓冲', '并行读出，单端口宏', '同一128KiB存储系统'],
                    ['A 16KiB · B 32KiB', '128b logical ports', '2 / 4 × 8KiB macros', 'read: 1 memory cycle'], size=16)
        self.module('front', 'M09', 'Wave frontend', ['同步 SRAM 读取', 'A/B 操作数波前组装', '完整 tile 入 FIFO 后启动'],
                    ['A:8×64b / B:8×64b', '4 reads → packet assembly', 'K tile≤8 · contexts≤16', 'tile 捕获后才切换 runToggle'], size=15)
        self.module('service', 'M04', 'Services', ['reads / seeds →', '← dones / seedAcks'],
                    ['reads44 / seeds529 →', '← dones480 / ack1'], theme='cdc', size=14, step=37)
        self.module('waves', 'M04', 'waves', ['波前数据与随行元数据', 'memory → core'],
                    ['1202b × 256 entries', 'A/B + fmt/ctx/masks/tag'], theme='cdc', size=14, step=26)
        self.module('array', 'M05', 'SystolicArray', [], theme='core')
        self.text(1770, 324, '64 × M06 SimdPE   /   最近邻流水阵列', size=17, color='#806c39')
        for r in range(8):
            for c in range(8):
                x, y = 1840 + c * 35, 356 + r * 27
                fill = '#b39a5e' if (r, c) in [(0, 0), (7, 7)] else '#f4ebd1'
                self.rect(x, y, 29, 22, fill, '#bfad7c', radius=1, width=.8)
                if (r, c) in [(0, 0), (7, 7)]:
                    self.text(x + 14.5, y + 15, f'{r}{c}', size=10, color='white', weight=700, anchor='middle')
        # These tiny arrows describe PE-local orientation, not extra system links.
        self.connections.append(f'<path d="M 1784 462 H 1830" stroke="{DATA}" stroke-width="2" marker-end="url(#arrow-{DATA[1:]})"/>')
        self.connections.append(f'<path d="M 1977 336 V 351" stroke="{DATA}" stroke-width="2" marker-end="url(#arrow-{DATA[1:]})"/>')
        self.text(1782, 444, 'A →', size=16, color=DATA)
        self.text(1991, 347, 'B ↓', size=15, color=DATA)
        self.text(1976, 600, '每PE 16上下文；累加结果保存在本地', size=16, anchor='middle', color='#806c39')
        self.text(1976, 625, '16×512b / PE · F2=2拍 · 同ctx间隔≥4拍' if self.detailed else '选择 row / col / ctx，通过单端口读回结果',
                  size=15, anchor='middle', color='#806c39')
        self.module('writer', 'M08', 'Write DMA', ['结果分散写与字节使能', '最多一个在途写事务'],
                    ['128b + byte-enable16', '64B burst / 1 inflight'], size=16, step=23)
        self.module('cast', 'M12', 'Output cast', ['可选输出转换 / override', 'M01 内部功能'],
                    ['2× combinational cast', 'FP32 scale: M07'], theme='control', size=16, step=23)
        self.module('arb', 'M10', 'Result arbiter', ['阵列 / 辅助结果仲裁', '原生结果暂存与转交'],
                    ['data512 + metadata58', 'R:返回调度 / native旁路'], size=16, step=23)
        self.module('results', 'M04', 'results', ['核心 → 存储域', '观察读结果返回'],
                    ['570b × 16 entries', '512b payload + metadata'], theme='cdc', size=14, step=23)
        self.module('scratch', 'M11', 'Scratch', ['系统空闲时访问 SRAM', '按 bank 选择 A/B/C/汇总', 'H:主机接口 / S:A/B续接'],
                    ['req192b / response161b', 'bank2 / address13 / strobe16', 'C/AGG直连；A/B经S续接'], size=15)
        self.module('aggregate', 'M03', 'SRAM · C/AGG', ['C 与分组汇总状态', '辅助ALU读 / 改 / 写', 'C内部scale读取固定关闭'],
                    ['C 16KiB · AGG 64KiB', '128b / 64b logical ports', '2 / 8 × 8KiB macros', 'C内部scale读取固定关闭'], size=15)
        self.module('auxfront', 'AUX', '辅助命令前端', ['TileSystem 内部功能', '读取汇总初值 / 提交结果', '汇总写完成后返回仲裁器'],
                    ['AuxiliaryCommand:725b', 'aggregate64 → acc512', '汇总写完成后返回仲裁器'], size=15)
        self.module('auxfifo', 'M04', 'Auxiliary', ['auxRequests →', '← auxResults'],
                    ['699b ×16  → request', '← result 570b ×16'], theme='cdc', size=14, step=55)
        self.module('aux', 'M07', 'Auxiliary ALU', ['缩放 / 反量化 / 分组汇总', '独立于64个阵列PE的算术单元'],
                    ['64b SIMD · 2×FP32 lanes', 'F2=2 core cycles', '跨域与汇总写提交等待另计'], theme='core', size=18)
        self.module('inactive', 'M13', 'Read DMA', ['独立 TileSystem 能力保留', 'GEMM 顶层 command.valid=0'],
                    ['32 credits：独立路径能力', 'GEMM 顶层 command.valid=0'], theme='inactive', size=14, step=23)
        self.module('reset', 'M14', 'Reset synchronizers',
                    ['任一外部复位中止事务；两域共同置位、各自同步释放', '控制复位不会整体清空 SRAM 内容'],
                    ['coreReset OR memoryReset → 共同异步置位；各域两级同步释放', '控制复位不会整体清空 SRAM 内容'], theme='external', size=15, step=24)
        self.module('pefacts', 'CFG', 'PE / format summary', ['INT8:8 lanes / FP32:2 lanes', '运行时支持11种整数与浮点格式'],
                    ['16 × 512b contexts / PE', 'INT8:8 lanes · FP32:2 lanes'], theme='core', size=17, step=23)

        # A continuous clockwise primary datapath, with a separate bypass.
        main = [('read', [(290,550),(390,550)], DATA, 'dram','gather'),
                ('load', [(650,550),(770,550)], DATA, 'gather','ab'),
                ('operands', [(1010,550),(1130,550)], DATA, 'ab','front'),
                ('wave_enqueue', [(1370,550),(1450,550)], DATA, 'front','waves'),
                ('wave_inject', [(1660,550),(1750,550)], DATA, 'waves','array'),
                ('array_readback', [(1975,640),(1975,765),(1660,765)], RETURN, 'array','results'),
                ('results', [(1450,765),(1370,765)], RETURN, 'results','arb'),
                ('retired', [(1130,765),(1070,765)], RETURN, 'arb',None),
                ('cast_input', [(1070,765),(1010,765)], RETURN, None,'cast'),
                ('native_bypass', [(1070,765),(1070,675),(710,675),(710,745),(650,745)], RETURN, None,'writer'),
                ('converted_output', [(770,765),(730,765),(730,785),(650,785)], RETURN, 'cast','writer'),
                ('write', [(390,765),(290,765)], RETURN, 'writer','dram')]
        for name, points, color, src, dst in main:
            self.line(points, color=color, width=3.1, name=name, source=src, target=dst,
                      arrow=name != 'retired')
        self.junction(1070,765,RETURN)
        for x, y, a, b in [(340,532,'read','128b'), (710,532,'load','128b'),
                           (1070,532,'A/B','2×128b'),(1410,532,'wave','1202b'),
                           (1705,532,'inject','2×512b'),(1705,746,'readback','512b'),
                           (1410,746,'result','570b'),(340,746,'write','128b')]:
            self.label(x,y,b if self.detailed else a, color=RETURN if y==746 else DATA, size=13)
        self.label(890,663,'native result bypass',RETURN,14)
        self.label(710,813,'override',RETURN,13)

        # Request/status lanes are kept above all data traffic and cross CDC explicitly.
        for points, name in [([(290,300),(390,300)],'descriptor'), ([(390,340),(290,340)],'completion'),
                              ([(1370,300),(1450,300)],'read_seed_commands'), ([(1450,340),(1370,340)],'done_seed_ack'),
                              ([(1660,300),(1750,300)],'service_to_array'), ([(1750,340),(1660,340)],'service_from_array')]:
            self.line(points, color=CONTROL, width=1.6, dashed=True, name=name)
        self.label(340,289,'850b' if self.detailed else 'command',CONTROL,13)
        self.label(340,359,'1702b' if self.detailed else 'done',CONTROL,13)
        for x in [1410,1705]:
            self.label(x,289,'read/seed',CONTROL,12)
            self.label(x,359,'done/ack',CONTROL,12)
        self.line([(850,380),(850,420),(520,420),(520,470)], color=CONTROL, width=1.5, dashed=True, name='address_control')
        self.line([(850,420),(1250,420),(1250,470)], color=CONTROL, width=1.5, dashed=True, name='tile_control')
        self.junction(850,420,CONTROL)
        self.label(520,454,'地址 / 缓存访问',CONTROL,13)
        self.label(1250,454,'TileCommand',CONTROL,13)

        # The auxiliary lane remains local and does not weave through the main loop.
        for points,name,src,dst in [([(1010,980),(1130,980)],'aggregate_initial','aggregate','auxfront'),
                                   ([(1130,1040),(1010,1040)],'aggregate_commit','auxfront','aggregate'),
                                   ([(1370,980),(1450,980)],'aux_request','auxfront','auxfifo'),
                                   ([(1660,980),(1750,980)],'aux_request_core','auxfifo','aux'),
                                   ([(1750,1040),(1660,1040)],'aux_response_core','aux','auxfifo'),
                                   ([(1450,1040),(1370,1040)],'aux_response','auxfifo','auxfront'),
                                   ([(1200,930),(1200,820)],'auxiliary_result','auxfront','arb')]:
            self.line(points, color=AUX, width=2, name=name, source=src, target=dst)
        self.label(1070,968,'acc64' if self.detailed else '汇总初值',AUX,13)
        self.label(1070,1062,'write64' if self.detailed else '汇总提交',AUX,13)
        for x in [1410,1705]:
            self.label(x,968,'699b' if self.detailed else 'request',AUX,13)
            self.label(x,1062,'570b' if self.detailed else 'response',AUX,13)
        self.text(1215,879,'辅助返回',size=14,color=AUX)
        self.line([(650,1010),(770,1010)],color=AUX,width=1.8,both=True,name='scratch_c_aggregate',source='scratch',target='aggregate')
        self.label(710,997,'Scratch',AUX,13)

        for code,key,side,pos,direction in [
            ('H','host','bottom',177,'both'),('H','scratch','top',520,'both'),
            ('S','scratch','top',600,'both'),('S','ab','left',600,'both'),
            ('R','seq','bottom',1060,'in'),('R','arb','top',1250,'out'),
            ('A','seq','bottom',1180,'out'),('A','auxfront','top',1320,'in'),
            ('W','seq','bottom',430,'both'),('W','writer','top',430,'both'),
            ('F','seq','bottom',930,'out'),('F','cast','bottom',890,'in')]:
            self.portal(code,key,side,pos,direction)

        # A compact legend defines every abstraction without inventing a fabric.
        for x, color, title, dash in [(64,DATA,'输入数据通路',False),(420,RETURN,'结果 / 写回通路',False),
                                     (820,AUX,'辅助数据通路',False),(1220,CONTROL,'控制 / 状态线束',True)]:
            self.connections.append(f'<path d="M {x} 1355 H {x+55}" stroke="{color}" stroke-width="2.6"'
                                    + (' stroke-dasharray="6 5"' if dash else '') + '/>')
            self.text(x+70,1361,title,size=16,color=color)
        self.text(1650,1361,'○ 同名端子 = 同一逻辑连接的跨区续接',size=15,color=CONTROL)
        self.text(64,1400,'H 主机Scratch  ·  S A/B窥读写  ·  R 结果返回调度  ·  A 辅助命令  ·  W 输出命令/完成  ·  F 输出格式配置',size=15,color='#617589')
        self.text(64,1428,'M02/M09/M10/M11/M12及辅助前端是原模块内部功能分块；线束与端子仅作绘图抽象，不新增硬件总线。',size=15,color='#617589')
        if self.detailed:
            self.configuration()
        else:
            self.text(64,1460,'Drawing references: Eyeriss · ISSCC 2016, Fig.14.5.2  /  TPU · ISCA 2017, Fig.1  /  Gemmini · DAC 2021, Fig.1',size=13,color='#8795a3')

    def configuration(self):
        self.text(64,1480,'INTERFACE CONTRACTS & BUILD CONFIGURATION',size=16,color='#617589',weight=700)
        xs = [64,604,1144,1684]
        titles = ['Host / DMA 逻辑载荷', 'SRAM 物理组织', 'CDC FIFO 组织', 'PE / SIMD 格式']
        for x,title in zip(xs,titles):
            self.rect(x,1500,508,550,'#fbfcfd','#c9d3dd',radius=3)
            self.rect(x+.7,1500.7,506.6,47,'#edf1f5','none',radius=2)
            self.text(x+18,1531,title,size=21,weight=700)
        x=xs[0]+18
        for y,title,body in [(1582,'Descriptor / completion','command 850b  /  done 1702b'),
                             (1656,'Read interface','request69b  /  response136b'),
                             (1754,'Write interface','request69b  /  data151b  /  ack6b'),
                             (1876,'Transaction organization','64B = 4 × 128b beats')]:
            self.text(x,y,title,size=17,weight=700)
            self.text(x,y+27,body,size=17,max_width=472)
        for y,line in [(1633,'a/b/c与stride各64b；M/N/K各32b'),(1707,'addr64 + id5'),
                       (1730,'id5 + beat2 + data128 + error1'),(1805,'data128 + enable16 + beat2 + id5'),
                       (1830,'current gather id=0；独立读写各在途≤1'),
                       (1927,'SRAM load为128b端口，每次有效64b'),(1952,'strobe=0x00ff / 0xff00 不触发RMW'),
                       (2007,'所有Decoupled接口以valid&&ready完成握手')]:
            self.text(x,y,line,size=15,color='#617589',max_width=472)
        x=xs[1]+18
        for off,title in [(0,'Bank'),(105,'Capacity'),(230,'Port'),(352,'Macros')]:
            self.text(x+off,1583,title,size=16,weight=700)
        for i,(bank,capacity,port,macros) in enumerate([('A','16KiB','128b','2'),('B','32KiB','128b','4'),('C','16KiB','128b','2'),('AGG','64KiB','64b','8')]):
            yy=1620+i*39
            for off,value in zip([0,105,230,352],[bank,capacity,port,macros]):
                self.text(x+off,yy,value,size=18)
        for y,line in [(1810,'Total: 128KiB / 16 macros'),(1846,'1 macro = 1024×64b = 8KiB'),
                       (1881,'单端口；原生同步读1个存储周期'),(1916,'部分64b宏字写：下一存储沿合并提交'),
                       (1951,'C的内部useScale读取在GEMM中关闭'),(2007,'控制复位保留SRAM数据内容')]:
            self.text(x,y,line,size=16,color=INK if y==1810 else '#617589',max_width=472)
        x=xs[2]+18
        for off,title in [(0,'FIFO'),(220,'bits'),(310,'depth'),(405,'dir')]:
            self.text(x+off,1583,title,size=16,weight=700)
        data=json.loads((ROOT/'docs/architecture/tables/architecture.json').read_text())
        for i,f in enumerate(data['fifos']):
            yy=1619+i*35
            for off,value in zip([0,220,310,405],[f['name'],str(f['payload_bits']),str(f['depth']),'→' if f['direction']=='memory→core' else '←']):
                self.text(x+off,yy,value,size=17)
        for y,line in [(1925,'→ memory→core；← core→memory'),(1953,'Gray指针，两级同步；驻留时间依握手变化'),
                       (1981,'逻辑/生成端口: seed529/524b'),(2007,'tileDone480/416b；AuxCmd725/710b')]:
            self.text(x,y,line,size=14,color='#617589',max_width=472)
        x=xs[3]+18
        for off,title in [(0,'Format'),(120,'in'),(200,'lanes'),(295,'acc'),(375,'result')]:
            self.text(x+off,1583,title,size=15,weight=700)
        for i,f in enumerate(data['formats']):
            name=f['format'].replace('I','INT',1) if f['format'].startswith('I') else f['format'].replace('F','FP',1) if f['format']!='BF16' else 'BF16'
            for off,value in zip([0,120,200,295,375],[name,str(f['input_bits']),str(f['lanes']),str(f['accumulator_bits']),str(f['result_bits'])]):
                self.text(x+off,1618+i*27,value,size=16)
        for y,line in [(1952,'16×512b上下文/PE；输出容器512b'),(1980,'F2算术2拍；同ctx最小发射间隔4拍'),
                       (2007,'FP4 E2M1 / FP8 E5M2；窄浮点累加FP32')]:
            self.text(x,y,line,size=14,color='#617589',max_width=472)
        self.text(64,2091,'WavePacket 1202b = A512 + B512 + fmt4 + ctx4 + clear1 + rowMask8 + masks128 + tag32 + last1',size=17,color=DATA)
        self.text(64,2124,'Result 570b = data512 + flags5 + overflow16 + illegal1 + ctx4 + tag32；512b 是结果容器宽度，有效位数见格式表。',size=17,color=RETURN)
        self.text(64,2154,'FIFO 接口使用 valid / ready；进入阵列后为 valid-only 的 inject，反馈间隔由 TileSystem 发射控制器保证。',size=15,color='#617589')
        self.text(64,2200,'Visual references: Eyeriss (ISSCC 2016, Fig.14.5.2), TPU (ISCA 2017, Fig.1), Gemmini (DAC 2021, Fig.1). 原创重绘，不复用论文图像。',size=13,color='#8795a3')

    def svg(self):
        defs=[]
        for color in [DATA,RETURN,AUX,CONTROL]:
            defs.append(f'<marker id="arrow-{color[1:]}" viewBox="0 -4 10 8" refX="9" refY="0" markerWidth="10" markerHeight="8" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 -3.5 L9 0 L0 3.5 Z" fill="{color}"/></marker>')
            defs.append(f'<marker id="back-{color[1:]}" viewBox="0 -4 10 8" refX="1" refY="0" markerWidth="10" markerHeight="8" markerUnits="userSpaceOnUse" orient="auto"><path d="M9 -3.5 L0 0 L9 3.5 Z" fill="{color}"/></marker>')
        return ('<svg xmlns="http://www.w3.org/2000/svg" width="2300" height="'+str(self.height)+'" viewBox="0 0 2300 '+str(self.height)+'" role="img">'
                '<title>'+html.escape(self.title)+'</title><desc>手工网格布局；连接只使用水平和垂直线段；同名圆端子为同一逻辑连接的续接。</desc>'
                '<defs>'+''.join(defs)+'</defs><g font-family="Noto Sans CJK SC, sans-serif">'
                +''.join(self.background+self.elements+self.connections+self.annotations)+'</g></svg>')


def render_publication(out):
    # Cairo/fontconfig must see the project font before its first import.
    config=FONT.parent/'fonts.conf'
    config.write_text('<?xml version="1.0"?><!DOCTYPE fontconfig SYSTEM "fonts.dtd"><fontconfig>'
                      '<include>/etc/fonts/fonts.conf</include><dir>'+str(FONT.parent)+'</dir></fontconfig>')
    os.environ['FONTCONFIG_FILE']=str(config)
    import cairosvg
    out.mkdir(parents=True,exist_ok=True)
    (out/'sources').mkdir(exist_ok=True)
    checks=[]
    for name, detailed in [('01_top',False),('02_interfaces',True)]:
        drawing=Drawing(detailed)
        drawing.layout()
        value=drawing.svg()
        (out/(name+'.svg')).write_text(value)
        cairosvg.svg2png(bytestring=value.encode(),write_to=str(out/(name+'.png')),scale=2)
        cairosvg.svg2pdf(bytestring=value.encode(),write_to=str(out/(name+'.pdf')))
        layout=dict(canvas=dict(width=2300,height=drawing.height),boxes=BOXES,routes=drawing.routes,
                    continuation_ports=drawing.ports,typography=drawing.text_bounds,references=REFERENCES)
        (out/'sources'/(name+'.layout.json')).write_text(json.dumps(layout,ensure_ascii=False,indent=2)+'\n')
        old=out/'sources'/(name+'.dot')
        if old.exists():old.unlink()
        port_counts={name:sum(p['name']==name for p in drawing.ports) for name in sorted({p['name'] for p in drawing.ports})}
        assert all(v==2 for v in port_counts.values()),port_counts
        checks.append(dict(figure=name,orthogonal_segments=True,wires_cross_no_module_interior=True,
                           shared_grid=True,paired_continuation_ports=port_counts,
                           routes=len(drawing.routes),text_widths_checked=True))
    report=dict(passed=True,renderer='manual SVG shared grid',figures=checks,references=REFERENCES)
    (out/'layout_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'docs/architecture')
    a=p.parse_args()
    print(json.dumps(render_publication(a.out.resolve()),ensure_ascii=False))
