"""Render the four authored Chinese figure reports and check local navigation."""
import argparse
import hashlib
import html
import json
import re
import shutil
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
REPORTS = [
    ('01_top_report', '图一：顶层模块与数据通路', '01_top',
     '按一次GEMM的完整流程解释M01～M14、主输入／结果／辅助路径、颜色与成对端子。'),
    ('02_interfaces_report', '图二：接口、数据格式与配置', '02_interfaces',
     '展开接口字段、valid/ready、SRAM与RMW、八类FIFO、十一种格式及生成端口裁剪。'),
    ('03_cycle_architecture_report', '图三：架构与执行周期对齐', '03_cycle_architecture',
     '逐模块给出活动／等待／非等待拍数，展开五段流程、FSM、FIFO和64轮读回写出的Cycle构成。'),
    ('04_pe_cycles_report', '图四：PE逐拍流程', '03a_pe_cycles',
     '逐沿说明两级算术、结果可见与提交、pending、4拍调度及角点PE传播。'),
]

CSS = '''
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:24px}
body{margin:0;background:#f4f6f8;color:#23374a;font:16px/1.9 "Noto Sans CJK SC","Microsoft YaHei",system-ui,sans-serif}
.sheet{max-width:1240px;margin:32px auto;background:white;border:1px solid #d7dfe6;padding:40px 48px 64px}
.kicker{color:#6c8195;font-size:13px;letter-spacing:.08em;font-weight:700}
nav{display:flex;flex-wrap:wrap;gap:8px 20px;padding:12px 0;border-bottom:1px solid #dce3e9;font-size:14px}
a{color:#285f89;text-decoration:none}a:hover{text-decoration:underline}
h1{font-size:30px;line-height:1.45;color:#172b40;margin:30px 0 24px}
h2{font-size:23px;color:#172b40;margin:48px 0 18px;border-bottom:2px solid #e0eeeb;padding-bottom:10px}
h3{font-size:18px;color:#246f72;margin:30px 0 14px}p{margin:16px 0}
img{display:block;max-width:100%;height:auto;border:1px solid #d6dfe7;margin:20px auto;background:white}
table{border-collapse:collapse;width:100%;font-size:14px;line-height:1.75;display:block;overflow-x:auto;margin:20px 0}
th,td{border:1px solid #ccd6df;padding:9px 12px;vertical-align:top;min-width:70px}
th{background:#edf1f5;color:#172b40;text-align:left}tbody tr:nth-child(even){background:#fafcfd}
code{font:0.88em/1.6 ui-monospace,monospace;overflow-wrap:anywhere;background:#f1f4f7;padding:2px 4px;border-radius:3px}
pre{padding:16px;background:#f1f4f7;overflow:auto;border-left:3px solid #7287a6}pre code{padding:0;background:transparent}
blockquote{border-left:3px solid #9486ac;margin:20px 0;padding:0 18px;color:#566d81}
details{margin:24px 0;border:1px solid #d7dfe6;padding:14px 20px;background:#fbfcfd}
summary{cursor:pointer;color:#285f89;font-weight:700}.toc{font-size:14px;line-height:1.85}.toc ul{padding-left:24px}
.note{color:#617589;font-size:14px}.endnav{margin-top:48px;border-top:1px solid #dce3e9;padding-top:16px;font-size:14px}
@media(max-width:800px){.sheet{padding:24px 18px;margin:0;border:0}h1{font-size:25px}h2{font-size:21px}body{font-size:15px}}
@media print{body{background:white}.sheet{max-width:none;margin:0;border:0;padding:0}nav,details,.endnav{display:none}
 h2,h3{break-after:avoid}tr,img{break-inside:avoid}img{max-height:21cm;width:auto;max-width:100%}a{color:inherit}table{display:table}}
'''


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        data = dict(attrs)
        if 'id' in data:
            self.ids.add(data['id'])
        for field in ('href', 'src'):
            if data.get(field):
                self.links.append(data[field])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tables(content):
    return [[[cell.strip() for cell in line.strip().split('|')[1:-1]]
             for line in block.splitlines() if line.lstrip().startswith('|')]
            for block in re.findall(r'(?:^\|.*\|\s*\n)+', content, re.M)]


def check_report_facts(out):
    """Compare authored numeric tables to the saved machine-readable evidence."""
    folder = out / 'reports'
    model = json.loads((out / 'tables/architecture.json').read_text())
    analysis = json.loads((out / 'tables/trace_analysis.json').read_text())['int8_dram']
    detail = tables((folder / '02_interfaces_report.md').read_text())
    fmt = next(t for t in detail if t[0][0].startswith('格式（fmt'))
    for row, expected in zip(fmt[2:], model['formats'], strict=True):
        assert list(map(int, row[1:])) == [expected[k] for k in
                ('input_bits', 'lanes', 'accumulator_bits', 'result_bits', 'native_result_bytes_per_element')], row
    fifo = next(t for t in detail if t[0][0] == 'FIFO')
    for row, expected in zip(fifo[2:], model['fifos'], strict=True):
        assert row[:2] == [expected['name'], expected['direction']], row
        assert list(map(int, row[2:4])) == [expected['payload_bits'], expected['depth']], row
    cycle = tables((folder / '03_cycle_architecture_report.md').read_text())
    ledger = json.loads((out / 'tables/cycle_accounting.json').read_text())
    assert ledger['passed'] and all(ledger['check_results'].values())
    module = next(t for t in cycle if t[0][:2] == ['模块', '域'])
    rows = {(r['module_id'], r['domain']): r for r in analysis['modules']}
    for row in module[2:]:
        ident = row[0].replace('任意PE', '')
        domain = {'m': 'memory', 'c': 'core', '双域': 'dual'}[row[1]]
        expected = rows[ident, domain]
        assert list(map(int, row[3:5])) == [expected['active_cycles'], expected['wait_cycles']], row
        assert list(map(int, row[5:8])) == [expected['active_cycles']-expected['wait_cycles'],
                expected['occupied_span_cycles'],expected['occupied_span_cycles']-expected['active_cycles']], row
        if expected['start_cycle'] is not None:
            assert list(map(int, re.findall(r'\d+', row[2]))) == [expected['start_cycle'], expected['end_cycle']], row
    flow = next(t for t in cycle if t[0][0] == '阶段')
    for row, expected in zip(flow[2:], ledger['flow'], strict=True):
        assert row[0] == expected['id']
        assert list(map(int,row[1:4])) == [expected[k] for k in
                ['start_memory_cycle','end_memory_cycle','elapsed_memory_cycles']], row
        assert (row[4]=='是') == expected['counted_by_memoryCycles'], row
    distribution = next(t for t in cycle if t[0][:3] == ['模块','域','P1活动'])
    by_phase = {(r['module_id'],r['domain'],r['phase']):r for r in ledger['phase_modules']}
    for row in distribution[2:]:
        if row[1]=='各自域':
            assert all(int(value)==0 for value in row[2:])
            continue
        ident = row[0].replace('任意PE','').replace('每个M06 PE','M06[0,0]')
        domain = {'m':'memory','c':'core'}[row[1]]
        expected = [by_phase[ident,domain,p['id']]['active_cycles'] for p in ledger['flow']]
        assert list(map(int,row[2:])) == expected+[sum(expected)], row
    states = {(r['module_id'],r['state']):r for r in ledger['states']}
    for title,ident in [('状态','M01'),('写DMA状态','M08')]:
        table = next(t for t in cycle if t[0][0]==title)
        for row in table[2:-1]:
            expected = states[ident,row[0]]
            assert list(map(int,row[1:4])) == [expected[k] for k in
                    ['active_cycles','wait_cycles','nonwaiting_active_cycles']], row
        assert [int(v.strip('*')) for v in table[-1][1:4]] == [sum(states[ident,r[0]][k] for r in table[2:-1])
                    for k in ['active_cycles','wait_cycles','nonwaiting_active_cycles']]
    bank_table = next(t for t in cycle if t[0][0]=='SRAM bank')
    for row, expected in zip(bank_table[2:],ledger['banks'],strict=True):
        assert list(map(int,row[1:])) == [expected[k] for k in
                ['write_accept_cycles','read_accept_cycles','rmw_cycles','active_union_cycles']], row
    fifo_table = next(t for t in cycle if t[0][0]=='FIFO')
    endpoints = {(r['fifo'],r['domain']):r for r in ledger['fifos']}
    for row in fifo_table[2:]:
        expected = [endpoints[row[0],domain][k] for domain in ['memory','core']
                    for k in ['active_cycles','wait_cycles','transfers']]
        assert list(map(int,row[1:])) == expected, row
    phase = next(t for t in cycle if t[0][0] == 'M01阶段')
    assert [int(r[1]) for r in phase[2:-1]] == analysis['stages_from_vcd']
    total = sum(analysis['stages_from_vcd'])
    assert int(phase[-1][1].strip('*')) == total
    assert all(int(re.search(r'\d+', r[2])[0]) == int(r[1].strip('*')) * 2 for r in phase[2:])
    milestones = next(t for t in cycle if t[0][0] == '里程碑')
    layout = json.loads((out / 'sources/03_cycle_architecture.layout.json').read_text())
    assert [int(re.search(r'\d+', r[1])[0]) * 1000 for r in milestones[2:]] == [0] + [m['time_ps'] for m in layout['milestones']]
    pe = tables((folder / '04_pe_cycles_report.md').read_text())
    corners = next(t for t in pe if t[0][0] == 'PE')
    for row in corners[2:]:
        r, c = map(int, re.findall(r'\d+', row[0]))
        assert [int(re.search(r'\d+', cell)[0]) for cell in row[1:]] == [r+c, r+c+2, r+c+28, r+c+30], row
    return dict(formats=11, fifos=8, module_cycle_rows=len(module)-2,
                scheduler_phases=9, milestone_rows=len(milestones)-2, pe_corners=4,
                flow_cycle_phases=5,phase_module_rows=len(distribution)-2,
                scheduler_and_writer_state_rows=17,sram_bank_rows=4,fifo_endpoint_rows=16,
                output_iterations=len(ledger['outputs']),cycle_ledger_checks=ledger['check_results'])


def render_reports(out):
    import markdown
    folder = out / 'reports'
    folder.mkdir(parents=True, exist_ok=True)
    for stem, *_ in REPORTS:
        target = folder / (stem + '.md')
        if not target.exists():
            authored = ROOT / 'docs/architecture/reports' / target.name
            if authored.exists():
                shutil.copyfile(authored, target)
    from cycle_accounting import build_cycle_accounting
    build_cycle_accounting(out)
    navigation = ' · '.join(f'<a href="{stem}.html">图{i}</a>' for i, (stem, *_) in enumerate(REPORTS, 1))
    fact_checks = check_report_facts(out)
    descriptions = []
    for stem, title, figure, description in REPORTS:
        source = folder / (stem + '.md')
        if not source.exists():
            raise FileNotFoundError(f'authored report required: {source}')
        content = source.read_text()
        # All four reports are independent: legend and execution discussion are included in each.
        assert '图例' in content and '执行' in content, stem
        assert f'../{figure}.svg' in content, stem
        if stem != '04_pe_cycles_report':
            assert all(f'M{i:02}' in content for i in range(1, 15)), stem
        descriptions.append(dict(stem=stem, title=title, figure=figure, description=description,
                                 chinese_characters=len(re.findall(r'[\u3400-\u9fff]', content)),
                                 markdown_bytes=source.stat().st_size, markdown_sha256=digest(source),
                                 figure_sha256=digest(out / (figure + '.svg'))))
    index = ['# SIMD阵列：四幅图的详细图解报告\n',
             '四篇报告均可独立阅读，包含原图、颜色与线型图例、模块职责、执行流程和证据入口。建议先看结构，再看接口，再跟随完整任务和单PE的时钟流程。\n',
             '| 报告 | 内容 | 阅读版 | 可编辑文本 |\n|---|---|---|---|']
    for stem, title, _, description in REPORTS:
        index.append(f'| {title} | {description} | [HTML]({stem}.html) | [Markdown]({stem}.md) |')
    index += ['\n架构和接口以当前ASAP7 F2 8×8配置为基线。完整任务周期数字来自int8_dram，其他案例不能直接套用；PE逐拍图适用于无响应回压的当前F2流式阵列。\n',
              '图三新增[逐模块Cycle账本](../03e_cycle_ledger.svg)，包含每模块活动、等待、非等待与跨度；[完整CSV](../tables/module_cycle_budget.csv)另列全部64个PE。\n',
              '[返回总报告](../index.html) · [接口表](../tables/interfaces.csv) · [模块周期表](../tables/module_cycles.csv) · [周期核对](../cycle_layout_validation.json)\n']
    (folder / 'index.md').write_text('\n'.join(index))
    for stem, title in [(r[0], r[1]) for r in REPORTS] + [('index', 'SIMD阵列：四幅图的详细图解报告')]:
        value = (folder / (stem + '.md')).read_text()
        md = markdown.Markdown(extensions=['tables', 'fenced_code', 'toc'])
        body = md.convert(value)
        # Preserve authored Markdown sources; browser navigation opens the rendered sibling.
        if stem != 'index':
            for target, *_ in REPORTS:
                body = body.replace(f'href="{target}.md"', f'href="{target}.html"')
        body = body.replace('href="index.md"', 'href="index.html"')
        toc = '' if stem == 'index' else '<details><summary>展开本篇目录</summary>' + md.toc + '</details>'
        value = ('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
                 '<meta name="viewport" content="width=device-width,initial-scale=1">'
                 f'<title>{html.escape(title)}</title><style>{CSS}</style></head><body><div class="sheet">'
                 '<div class="kicker">SIMD SYSTOLIC ARRAY / FIGURE COMPANION REPORT</div>'
                 '<nav><a href="index.html">报告目录</a><a href="../index.html">架构与周期总览</a>' + navigation + '</nav>'
                 '<p class="note">点击原图可打开矢量版本并放大。页面可通过浏览器打印或另存为PDF。</p>'
                 + toc + '<main>' + body + '</main>'
                 '<div class="endnav"><a href="index.html">返回四篇报告目录</a> · '
                 f'<a href="{stem}.md">本篇Markdown源文件</a></div></div></body></html>')
        (folder / (stem + '.html')).write_text(value)
    checked = 0
    for page in folder.glob('*.html'):
        parser = Links()
        parser.feed(page.read_text())
        for link in parser.links:
            parts = urlsplit(link)
            if parts.scheme or parts.netloc:
                continue
            path = Path(unquote(parts.path))
            target = path if path.is_absolute() else page.parent / path
            if not parts.path:
                assert unquote(parts.fragment) in parser.ids, (page, link)
            else:
                assert target.exists(), (page, link)
            checked += 1
    manifest = dict(passed=True, reports=descriptions, rendered_pages=5,
                    numeric_tables_checked=fact_checks,
                    local_links_checked=checked, figures_changed=False, simulations_rerun=False,
                    supplementary_cycle_ledger_generated=True,
                    coverage='each report includes its own legend, module roles, execution flow and evidence')
    (out / 'reports_validation.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    return manifest


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=ROOT / 'docs/architecture')
    args = p.parse_args()
    print(json.dumps(render_reports(args.out.resolve()), ensure_ascii=False))
