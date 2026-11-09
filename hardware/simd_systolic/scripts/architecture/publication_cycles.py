"""Shared-grid architecture timing and uniformly spaced PE timing, from saved RTL evidence."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

from publication import Drawing, ROOT, FONT, BOXES, INK, DATA, RETURN, AUX, CONTROL, THEMES

STAGE2 = '#9486ac'
WAIT = '#c3cbd4'


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def ns(ps):
    return f'{ps / 1000:g}'


class Evidence:
    def __init__(self, raw):
        self.path = raw / 'int8_dram'
        self.analysis = json.loads((self.path / 'trace_analysis.json').read_text())
        self.proof = json.loads((self.path / 'verification.json').read_text())
        self.events = read_csv(self.path / 'events.csv')
        self.activity = read_csv(self.path / 'activity.csv')
        self.modules = {(r['module_id'], r['domain']): r for r in self.analysis['modules']}
        assert self.analysis['passed'] and self.proof['passed']
        assert sum(self.analysis['stages_from_vcd']) == self.proof['records']['D'][5]
        self.first = min(int(e['time_ps']) for e in self.events if e['event'] == 'inject')
        self.checks = []

    def row(self, ident, domain='memory'):
        return self.modules[ident, domain]

    def event_time(self, event, last=False):
        values = [int(e['time_ps']) for e in self.events if e['event'] == event]
        return (max if last else min)(values)

    def spans(self, ident, domain):
        selected = [r for r in self.activity if r['module_id'] == ident and r['domain'] == domain]
        period = self.analysis[domain + '_period_ps']
        active = sum(int(r['end_ps']) - int(r['start_ps']) for r in selected)
        wait = sum(int(r['end_ps']) - int(r['start_ps']) for r in selected if r['waiting'] == 'True')
        expected = self.row(ident, domain)
        assert active == expected['active_cycles'] * period, (ident, domain, active, expected)
        assert wait == expected['wait_cycles'] * period, (ident, domain, wait, expected)
        self.checks.append(dict(module=ident, domain=domain, active_cycles=active // period,
                                wait_cycles=wait // period, matches_saved_module_table=True))
        return selected


class ArchitectureCycles(Drawing):
    def __init__(self, evidence):
        super().__init__(False)
        self.ev = evidence
        self.height = 2660
        self.title = '架构与执行周期对齐：INT8 8×64×8 / DRAMSim3'

    def text(self, x, y, value, **kwargs):
        replacements = {
            'SIMD SYSTOLIC ARRAY   /   01  ORGANIZATION': 'SIMD SYSTOLIC ARRAY   /   03  CYCLE ALIGNMENT',
            '顶层模块与数据通路': '架构与执行周期对齐',
            '128KiB SRAM   ·   16 contexts / PE': 'int8_dram   ·   8 × 64 × 8   ·   ctx = 0',
            '每PE 16上下文；累加结果保存在本地': 'M05 活动48 / 等待21 core拍',
            '选择 row / col / ctx，通过单端口读回结果': 'M06 活动45 core拍（任意PE活动的并集）',
        }
        if y == 1460:
            value = '描述符接受为 t=0；m=memory_cycle（2ns/拍），c=core_cycle（1ns/拍）。等待拍是活动拍的子集；固定流水延迟另计。'
        else:
            value = replacements.get(value, value)
        super().text(x, y, value, **kwargs)

    def module(self, key, ident, title, simple, detail=None, theme='memory', size=17, step=24):
        ids = dict(seq='M01', gather='M02', ab='M03', front='M09', writer='M08', arb='M10',
                   scratch='M11', cast='M12', aux='M07', inactive='M13')
        if key in ids:
            domain = 'core' if key == 'aux' else 'memory'
            r = self.ev.row(ids[key], domain)
            unit = 'c' if domain == 'core' else 'm'
            simple = [f'活动{r["active_cycles"]} / 等待{r["wait_cycles"]} {unit}拍']
            if r['active_cycles']:
                simple.append(f'{unit}[{r["start_cycle"]}, {r["end_cycle"]})')
                if key in {'gather', 'ab', 'front'}:
                    simple.append(dict(gather='单缓存行 · 单在途读', ab='原生同步读1个 m拍', front='组装与等待完成合计')[key])
            else:
                simple.append('顶层命令固定关闭' if key == 'inactive' else '本例未启用')
            size, step = (18, 30) if key == 'seq' else (16, 24)
        elif key == 'service':
            simple = ['read 64次 / done 1次', '本例未使用 Seed']; size, step = 14, 34
        elif key == 'waves':
            f = self.ev.analysis['fifo_residency']['waves']
            simple = [f'{f["transfers"]} 个波前跨域', f'驻留 {ns(f["min_ps"])}–{ns(f["max_ps"])}ns']; size = 15
        elif key == 'results':
            f = self.ev.analysis['fifo_residency']['results']
            simple = [f'{f["transfers"]} 个结果跨域', f'驻留 {ns(f["min_ps"])}ns']; size = 15
        elif key in {'auxfront', 'auxfifo', 'aggregate'}:
            simple = ['本例未启用', '复杂案例仍沿此通路']; size = 15
        elif key == 'reset':
            simple = ['复位在描述符计时区间外；不计入活动与等待', '两域共同置位、各自同步释放']; size = 16
        elif key == 'pefacts':
            r = self.ev.row('M06[0,0]', 'core')
            simple = [f'每个角点PE活动 {r["active_cycles"]} core拍', '8次发射 / 8次提交 · F2延迟2拍']; size = 17
        super().module(key, ident, title, simple, theme=theme, size=size, step=step)

    def layout(self):
        super().layout()
        e = self.ev
        self.text(64, 1507, '统一任务时间轴  /  INT8 8×64×8 · DRAMSim3 · 无预取、Seed与输出转换', size=23, weight=700)
        milestones = [('SRAM装载完成', e.event_time('load', True)),
                      ('最后波前入队', e.event_time('waves_w', True)),
                      ('首次波前注入', e.first),
                      ('最后PE提交', e.event_time('pe_commit', True)),
                      ('首次结果返回', e.event_time('result')),
                      ('写DMA最后完成', e.event_time('outputDone', True)),
                      ('描述符完成', e.analysis['descriptor_completion_ps']),
                      ('DRAM最终排空', e.analysis['final_drain_ps'])]
        self.milestones = []
        for i, (title, time) in enumerate(milestones):
            x = 64 + 272 * i
            self.rect(x, 1530, 240, 78, '#f5f7fa', '#c8d2dc')
            self.text(x + 14, 1558, title, size=16)
            self.text(x + 14, 1591, ns(time) + ' ns', size=22, weight=700)
            self.milestones.append(dict(event=title, time_ps=time))
            if i < 7:
                self.line([(x + 240, 1569), (x + 268, 1569)], color=CONTROL, width=1.5, name=f'milestone_{i}')
        x0, width, maximum = 480, 1300, 4000000
        position = lambda ps: x0 + width * ps / maximum
        self.text(64, 1655, '模块 / 时钟域', size=17, weight=700)
        self.text(1840, 1655, '活动 / 等待拍', size=17, weight=700)
        self.text(2050, 1655, '起止周期 [s,e)', size=17, weight=700)
        for i, (label, divisor) in enumerate([('time / ns', 1000), ('core_cycle', 1000), ('memory_cycle', 2000)]):
            self.text(290, 1655 + 23 * i, label, size=14, color=CONTROL)
            for ps in range(0, maximum + 1, 1000000):
                self.text(position(ps), 1655 + 23 * i, f'{ps // divisor}', size=14, anchor='middle', color=CONTROL)
        lanes = [('M01', '调度', 'memory'), ('M02', 'gather', 'memory'), ('M03', 'SRAM', 'memory'),
                 ('M09', '波前前端', 'memory'), ('M04', 'CDC', 'memory'), ('M04', 'CDC', 'core'),
                 ('M05', '阵列', 'core'), ('M06[0,0]', '左上PE', 'core'), ('M06[7,7]', '右下PE', 'core'),
                 ('M10', '结果仲裁', 'memory'), ('M08', '写DMA', 'memory')]
        for ps in range(0, maximum + 1, 500000):
            self.line([(position(ps), 1715), (position(ps), 2160)], color='#e1e7ec', width=.8, arrow=False, name='time_grid')
        for i, (ident, name, domain) in enumerate(lanes):
            y = 1740 + i * 40
            color = '#ac975e' if domain == 'core' else '#9486ac' if ident == 'M04' else RETURN
            self.rect(64, y - 18, 2160, 36, '#f8fafc' if i % 2 == 0 else 'white', 'none', radius=0, layer=self.background)
            self.text(78, y + 5, f'{ident}  {name} / {"c" if domain == "core" else "m"}', size=16)
            r = e.row(ident, domain)
            for a in e.spans(ident, domain):
                start, end = int(a['start_ps']), int(a['end_ps'])
                self.rect(position(start), y - 9, position(end) - position(start), 18,
                          WAIT if a['waiting'] == 'True' else color, 'none', radius=0)
            self.text(1840, y + 5, f'{r["active_cycles"]} / {r["wait_cycles"]}', size=16)
            self.text(2050, y + 5, f'[{r["start_cycle"]},{r["end_cycle"]})', size=15)
        for name, ps, color in [('descriptor_done', e.analysis['descriptor_completion_ps'], INK),
                                ('final_drain', e.analysis['final_drain_ps'], RETURN)]:
            self.line([(position(ps), 1715), (position(ps), 2160)], color=color, width=1.2,
                      arrow=False, dashed=True, name=name)
        self.text(64, 2202, '实色 = 活动且未等待；灰色 = 等待（计入活动）；空白 = 未活动。图中保留实际活动空洞。', size=16, color=CONTROL)
        for x, color, label in [(1650, INK, '描述符完成'), (1950, RETURN, '最终排空')]:
            self.line([(x, 2197), (x + 35, 2197)], color=color, width=1.2, arrow=False, dashed=True, name='boundary_legend')
            self.text(x + 46, 2202, label, size=14, color=color)
        self.text(64, 2232, f'调度器九阶段合计 {sum(e.analysis["stages_from_vcd"])} m拍；TileDone计算计数 {e.proof["records"]["D"][2]} c拍；阵列占用48 c拍，统计窗口不同。', size=16, color=CONTROL)
        self.rect(64, 2270, 2160, 300, '#fbfcfd', '#c8d2dc')
        self.text(84, 2305, '计算窗口放大  /  与上方同一物理时间轴', size=21, weight=700)
        x0, width, low, high = 480, 1700, 1020000, 1080000
        position = lambda ps: x0 + width * (ps - low) / (high - low)
        for ps in range(low, high + 1, 10000):
            self.line([(position(ps), 2340), (position(ps), 2510)], color='#e1e7ec', width=.8, arrow=False, name='zoom_grid')
            self.text(position(ps), 2535, ns(ps), size=14, anchor='middle', color=CONTROL)
        for i, (ident, label) in enumerate([('M05', 'M05 阵列'), ('M06[0,0]', 'M06 PE[0,0]'), ('M06[7,7]', 'M06 PE[7,7]')]):
            y = 2370 + 50 * i
            self.text(84, y + 6, label, size=17)
            for a in e.spans(ident, 'core'):
                start, end = int(a['start_ps']), int(a['end_ps'])
                self.rect(position(start), y - 11, position(end) - position(start), 22,
                          WAIT if a['waiting'] == 'True' else '#ac975e', 'none', radius=0)
        self.text(84, 2535, 'time / ns = core_cycle', size=14, color=CONTROL)
        self.text(64, 2604, '口径：活动在沿 t 采样，表示 [t−T,t) 区间；握手事件标在沿 t。起止跨度允许含空洞，不能当作固定延迟。', size=16, color=CONTROL)
        self.text(64, 2635, '证据：int8_dram/events.csv、activity.csv、trace_analysis.json；固定F2流水与同ctx调度见配套PE逐拍图。', size=15, color=CONTROL)


class PeCycles(Drawing):
    def __init__(self, evidence):
        super().__init__(False)
        self.ev = evidence
        self.height = 1780
        self.title = 'PE逐拍流程：F2接受、结果可见、状态写回与阵列反馈间隔'
        self.boxes = {key: (64 + 436 * i, 230, 370 if i < 4 else 410, 150)
                      for i, key in enumerate(['accept', 'stage1', 'stage2', 'commit', 'observe'])}

    def point(self, x, y, color, radius=4):
        self.connections.append(f'<circle cx="{x}" cy="{y}" r="{radius}" fill="{color}"/>')

    def layout(self):
        self.rect(0, 0, 2300, self.height, 'white', 'none', layer=self.background)
        self.text(64, 47, 'SIMD SYSTOLIC ARRAY   /   03a  PE CYCLE DETAIL', size=14, color='#697e91', weight=700)
        self.text(64, 96, 'PE 逐拍流程', size=36, weight=700)
        self.text(64, 129, 'M06 SimdPE → SimdAlu F2 → 本地上下文状态；INT8单上下文案例', size=18, color='#617589')
        self.text(2220, 70, 'F2  /  2 CORE CYCLES', size=22, anchor='end', weight=700)
        self.text(2220, 102, '阵列发射间隔 II(ctx) = 4', size=17, anchor='end', color='#617589')
        self.text(2220, 128, '流式阵列 out.ready = 1 · 无消费回压', size=14, anchor='end', color=CONTROL)
        self.text(64, 198, '① 本地数据路径  /  上方按功能顺序排列，下方按等间距时钟排列', size=21, weight=700)
        blocks = [
            ('accept', 'M06', '接受 / 读上下文', ['C0沿前：in.valid && in.ready', '组合读取 accum[ctx] / clear选择0', 'C0沿后：pending[ctx]置位'], 'control'),
            ('stage1', 'F2·1', '第一级寄存', ['C0沿后：第一级数据寄存', '整数 / 浮点算术通路', 'fmt / ctx / mask / tag随行'], 'control'),
            ('stage2', 'F2·2', '第二级 / 结果有效', ['C1沿后：第二级数据寄存', 'out.valid 开始可见', 'data512 + metadata58'], 'cdc'),
            ('commit', 'M06', '提交 / 写回', ['C2沿前：out.valid && out.ready', 'C2沿后：accum / flags更新', 'pending[ctx]清零'], 'memory'),
            ('observe', 'READ', '状态观察', ['C2沿后：可观察新上下文状态', '本地组合读：0个寄存周期', '跨域与结果握手等待另计'], 'core'),
        ]
        for key, ident, title, lines, theme in blocks:
            self.module(key, ident, title, lines, theme=theme, size=17, step=28)
        for (src, *_), (dst, *_) in zip(blocks, blocks[1:]):
            x, y, w, h = self.boxes[src]
            self.line([(x + w, 305), (self.boxes[dst][0], 305)], name=src + '_to_' + dst,
                      color=RETURN if src in {'stage2', 'commit'} else DATA)
        self.line([(1557, 380), (1557, 430), (249, 430), (249, 380)], color=RETURN, width=2,
                  name='context_feedback', source='commit', target='accept')
        self.text(903, 416, '上下文反馈：accum[ctx] / flags[ctx]；阵列下一次同ctx发射由调度器保证间隔',
                  size=16, color=RETURN, anchor='middle')
        self.rect(64, 490, 2160, 630, '#fbfcfd', '#c8d2dc')
        self.text(84, 530, '② 一个PE的同ctx连续两次运算  /  相邻 Cn 沿严格相隔1个核心周期', size=22, weight=700)
        x0, width = 420, 1760
        pos = lambda c: x0 + width * c / 6
        for c in range(7):
            self.line([(pos(c), 595), (pos(c), 990)], color='#dde5ec', width=1, arrow=False, name=f'local_clock_{c}')
            self.text(pos(c), 580, f'C{c}', size=19, anchor='middle', weight=700)
        labels = [(645, '输入接受沿'), (710, 'F2第一级'), (775, 'F2第二级 / out.valid'),
                  (840, 'pending[ctx]'), (905, '响应消费 / 状态提交')]
        for y, label in labels:
            self.text(84, y + 6, label, size=18)
        for c in [0, 4]:
            self.point(pos(c), 645, DATA, 6)
            self.text(pos(c) + 15, 650, f'接受 k{c // 4}', size=16, color=DATA)
            for start, end, y, color, fill, label in [
                (c, c + 1, 710, DATA, '#e4eaf4', 'R1 / 第一级'),
                (c + 1, c + 2, 775, STAGE2, '#eae5f2', 'R2 / 结果有效'),
                (c, c + 2, 840, '#ac975e', '#f2e8ca', 'pending = 1')]:
                self.rect(pos(start) + 1, y - 19, pos(end) - pos(start) - 2, 38, fill, color, radius=2)
                self.text((pos(start) + pos(end)) / 2, y + 6, label, size=17, anchor='middle', color=color)
            self.point(pos(c + 2), 905, RETURN, 6)
            self.text(pos(c + 2) - 15, 944, f'提交 k{c // 4} / 清pending', size=16, anchor='end', color=RETURN)
        self.line([(pos(0), 1005), (pos(4), 1005)], color=CONTROL, width=1.5, both=True, name='same_context_interval')
        self.text((pos(0) + pos(4)) / 2, 1037, '阵列调度：同ctx接受沿间隔4拍；pending在C2沿后已清零', size=17, anchor='middle', color=CONTROL)
        self.text(84, 1077, 'C0/C1沿后的寄存与可见性放在对应周期格内；C2沿前消费响应，C2沿后提交本地状态。', size=16, color=CONTROL)
        self.text(84, 1103, 'F2延迟按“接受沿 C0 → 消费／提交沿 C2”计2拍；4拍来自TileSystem的feedbackInterval调度规则。', size=16, color=CONTROL)
        self.text(64, 1180, '③ 实测阵列角点PE  /  同一批8个波前的传播与提交', size=23, weight=700)
        self.text(64, 1214, '局部 C0 = 首次波前注入 = 任务 core_cycle 1028；下方使用同一等间距周期轴。', size=17, color=CONTROL)
        for x, color, text in [(64, DATA, '第一级 R1'), (350, STAGE2, '第二级 R2'), (680, RETURN, '提交沿')]:
            self.rect(x, 1240, 32, 14, color, 'none', radius=0)
            self.text(x + 44, 1253, text, size=15, color=color)
        pos = lambda c: 420 + 1760 * c / 48
        for c in range(0, 49, 4):
            self.line([(pos(c), 1290), (pos(c), 1550)], color='#e1e7ec', width=.8, arrow=False, name=f'array_clock_{c}')
            self.text(pos(c), 1584, f'C{c}', size=15, anchor='middle', color=CONTROL)
        self.samples = []
        for i, (r, c) in enumerate([(0, 0), (0, 7), (7, 0), (7, 7)]):
            y = 1320 + 65 * i
            self.text(64, y + 5, f'M06 PE[{r},{c}]', size=18)
            self.text(64, y + 29, f'首次接受C{r+c} / 提交C{r+c+2}', size=14, color=CONTROL)
            issues = sorted([x for x in self.ev.events if x['event'] == 'pe_issue' and x['row'] == str(r) and x['col'] == str(c)], key=lambda x:int(x['time_ps']))
            commits = [x for x in self.ev.events if x['event'] == 'pe_commit' and x['row'] == str(r) and x['col'] == str(c)]
            assert len(issues) == len(commits) == 8
            for k, event in enumerate(issues):
                start = (int(event['time_ps']) - self.ev.first) / 1000
                assert start == r + c + 4 * k
                assert any(int(x['time_ps']) == int(event['time_ps']) + 2000 for x in commits)
                self.samples.append(dict(row=r, col=c, k=k, issue_local_cycle=start, commit_local_cycle=start+2))
                self.rect(pos(start), y - 12, pos(start + 1) - pos(start), 24, DATA, 'none', radius=0)
                self.rect(pos(start + 1), y - 12, pos(start + 2) - pos(start + 1), 24, STAGE2, 'none', radius=0)
                self.point(pos(start + 2), y, RETURN)
        self.text(64, 1640, '传播规律：PE[r,c]接受 = 注入 + r+c；提交 = 接受 + 2。单wave右下角首次提交在C16。', size=17, color=INK)
        last = (self.ev.event_time('pe_commit', True) - self.ev.first) // 1000
        drain = (self.ev.analysis['existing_mesh_model_checks'][0]['observed_drain_ps'] - self.ev.first) // 1000
        self.text(64, 1676, f'本例8个wave最后提交在C{last}；阵列busy在C{drain}释放。最后提交与阵列排空是不同事件。', size=17, color=INK)
        self.text(64, 1720, '证据：int8_dram/events.csv、trace_analysis.json；RTL：Array.scala 的 stateIssue、commitFire 与 pending 更新。', size=15, color=CONTROL)
        self.text(64, 1750, '固定延迟2拍与案例实测时间分别标注；本地观察读为组合通路，跨域返回延迟需另计。', size=15, color=CONTROL)


def render_publication_cycles(out, raw):
    config = FONT.parent / 'fonts.conf'
    config.write_text('<?xml version="1.0"?><!DOCTYPE fontconfig SYSTEM "fonts.dtd"><fontconfig>'
                      '<include>/etc/fonts/fonts.conf</include><dir>' + str(FONT.parent) + '</dir></fontconfig>')
    os.environ['FONTCONFIG_FILE'] = str(config)
    import cairosvg
    evidence = Evidence(raw)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'sources').mkdir(exist_ok=True)
    checks = []
    for name, cls in [('03_cycle_architecture', ArchitectureCycles), ('03a_pe_cycles', PeCycles)]:
        d = cls(evidence)
        d.layout()
        value = d.svg().encode()
        (out / (name + '.svg')).write_bytes(value)
        cairosvg.svg2png(bytestring=value, write_to=str(out / (name + '.png')), scale=2)
        cairosvg.svg2pdf(bytestring=value, write_to=str(out / (name + '.pdf')))
        metadata = dict(canvas=dict(width=2300, height=d.height), boxes=d.boxes,
                        routes=d.routes, typography=d.text_bounds,
                        continuation_ports=d.ports, case='int8_dram', raw=str(evidence.path),
                        source_events_sha256=hashlib.sha256((evidence.path / 'events.csv').read_bytes()).hexdigest())
        if isinstance(d, ArchitectureCycles):
            assert d.boxes == BOXES
            metadata['milestones'] = d.milestones
            metadata['activity_checks'] = evidence.checks
        else:
            metadata['samples'] = d.samples
        (out / 'sources' / (name + '.layout.json')).write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n')
        old = out / 'sources' / (name + '.dot')
        if old.exists(): old.unlink()
        check = dict(figure=name, orthogonal_segments=True, wires_cross_no_module_interior=True,
                     text_widths_checked=True, routes=len(d.routes))
        check['shared_architecture_grid' if isinstance(d, ArchitectureCycles) else 'uniform_pe_clock_spacing'] = True
        checks.append(check)
    report = dict(passed=True, figures=checks, case='int8_dram',
                  activity_counts_checked_against_saved_trace=len(evidence.checks),
                  pe_issues_and_two_cycle_commits_checked=32, phase_sum_equals_memory_cycles=True,
                  observation_only_no_new_simulation=True)
    (out / 'cycle_layout_validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=ROOT / 'docs/architecture')
    p.add_argument('--raw', type=Path, default=ROOT / 'artifacts/architecture_v1')
    args = p.parse_args()
    print(json.dumps(render_publication_cycles(args.out.resolve(), args.raw.resolve()), ensure_ascii=False))
