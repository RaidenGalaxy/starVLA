#!/usr/bin/env python3
"""Validate the offline views and export the default and FP datapath SVGs."""
import argparse
import base64
from collections import Counter
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import Request, ProxyHandler, build_opener
from xml.etree import ElementTree
from audit_architecture import audit


def verify_cycle_data(out,index):
    by_id = {item['id']:item for item in index}
    if len(by_id) != len(index) or any(item['parent'] and item['parent'] not in by_id for item in index):
        raise ValueError('Cycle index has duplicate IDs or a missing parent')
    verification = json.loads((out/'verification.json').read_text())
    counts = Counter(obj['kind'] for obj in index)
    table = []
    late = []
    for summary in verification['runs']:
        corner=summary['corner']
        run=json.loads((out/f'{corner}.json').read_text())
        period=run['period_ps']
        for case in run['cases']:
            fmt=case['format']
            branch='int' if fmt.startswith('I') else 'fp64' if fmt=='F64' else 'fp32'
            measurements={item['measurement'] for item in index
                          if item['format'] in (None,fmt) and item['branch'] in ('common',branch)}
            for tx in case['transactions']:
                rows=tx['rows']
                if len({row['id'] for row in rows})!=len(rows) or any(r['id'] not in measurements for r in rows):
                    raise ValueError(f'{corner} {fmt} transaction has a missing or ambiguous cycle index')
                for row in rows:
                    if 'capture_coincident_ps' in row and row['capture_coincident_ps']!=row['window_ps'][1]:
                        raise ValueError('Capture-coincident event does not match its actual sampling boundary')
                    if row['delay_ps'] is not None and abs(row['delay_cycles']*period-row['delay_ps']) > 1e-6:
                        raise ValueError(f'Bad ps-to-cycle conversion: {row["id"]}')
                    if 'residence_ps' in row and row['residence_ps'][1] <= row['residence_ps'][0]:
                        raise ValueError(f'Empty register residence: {row["id"]}')
                    if 'late_span_ps' in row:
                        start,end=row['late_span_ps']
                        capture=row['window_ps'][1]
                        if not tx['isolated'] or not start < capture < end:
                            raise ValueError('Late transition lacks an isolated capture crossing')
                        late.append((corner,fmt,row['id'],(end-start)/period,end-capture))
                if tx['aborted'] and tx['trace']['commit_ps'] is not None:
                    raise ValueError('Reset-invalidated transaction shows a commit')
        table.append(f'| {corner} | {summary["delay_column"]} | {summary["numeric_matches"]}/{summary["transactions"]} | '
                     f'{summary["state_matches"]}/{len(run["cases"])} | {run["dynamic_violation_count"]} | '
                     f'{run["setup_ps"]:.3f} / {run["hold_ps"]:.3f} |')
    if not late:
        raise ValueError('Expected a known setup-corner overrun')
    report=[
        '# TSMC7 单 PE cycle 对齐与核验',
        '',
        '以同一综合网表和已认证 SDF 进行布局前 VCS 重放，使用 ZeroWireload 和 1 ns 核心周期。'
        '范围为 streaming F2 单 PE MAC，算术观测点聚焦 lane 0。'
        '所有格式覆盖上下文独立发射和反馈复用，实际 streaming 接口没有外加背压激励。',
        '',
        f'对齐索引包含 {counts["module"]} 个模块、{counts["path"]} 条 RTL 依赖和 '
        f'{counts["wire"]} 条门级连接。三库角每笔事务的观测行均有相应索引。'
        '默认视图按微架构从上到下排列模块，每个模块一行。整数位段选择与乘法共用观测窗口。'
        '展开门级证据后可查看子模块、标准单元和详细连线。',
        '',
        '| 库角 | SDF | 事务校验 | 场景读回 | VCS 违例 | 全局 setup / hold (ps) |',
        '|---|---|---:|---:|---:|---:|',
        *table,
        '',
        'BF16、FP32 已实测。复位用例校验事务取消和状态读回，特殊值用例检查 FMA 旁路。'
        '典型角与快角的全局 hold 仍为负，表中的动态违例只覆盖所回放的激励。',
        '',
        '## 时钟与延迟',
        '',
        '- cycle 0 是驱动事件前一个实际 VCD 上升沿。输入标记、valid、D/Q/CP 和上下文用于重建事务。',
        '- 实测传播窗口用 ps 除以时钟周期。驻留与 clock-to-Q 分行义项显示。阶段活动时间按并集计算。',
        '- 仅在隔离激励的可观测输入保持稳定、且输出随后收敛到功能基线时，分别记录截止前数据与晚到窗口。',
        '- RTL 层依赖、端点未保留、无翻转、mask 和旁路都有单独的显示状态。',
        '- 恰好在捕获沿发生的输出变化单独标记为“沿上变化”；它与严格跨过捕获沿的晚到区间分别记录。',
        '',
        '| 库角 | 精度 | 独立晚到窗口 | 完整窗口 (cycle) | 超过捕获沿 (ps) |',
        '|---|---|---|---:|---:|',
        *(f'| {corner} | {fmt} | {module} | {duration:.3f} | {overrun:.1f} |'
          for corner,fmt,module,duration,overrun in late),
        '',
        '## 复现',
        '',
        '在 SIMD 工程根目录运行以下命令。第二条在独立终端启动浏览器驱动。',
        '',
        '    python3 scripts/build_pe_synth_timing.py --reuse-sta',
        '    geckodriver --port 4447',
        '    python3 scripts/pe_timing/check_viewer.py artifacts/pe_synth_timing/deliverables --driver http://127.0.0.1:4447',
        '',
        '仅复用已有波形重建 JSON 和查看器时，可将第一条的 --reuse-sta 改为 --render-only。',
        '',
    ]
    (out/'cycle_alignment_report.md').write_text('\n'.join(report))
    return dict(objects=dict(counts),late_windows=len(late),all_samples_indexed=True)


def write_dual_report(out):
    """Package the measured pair cases with their original waveform identities."""
    formats=('I4','I8','I16','I32','I64','F4','F8','F16','BF16','F32','F64')
    summaries=[]
    runs=[]
    table=[]
    for corner in ('tt25','ssn40','ffn40'):
        run=json.loads((out/f'{corner}.json').read_text())
        pairs=[c for c in run['cases'] if c['scenario']=='dual']
        summary=run['dual_injection']
        if not all(summary[key] for key in ('identity_checked','swapped_context_rejected','shifted_capture_rejected')):
            raise ValueError('Dual-injection negative controls were not verified')
        if set(c['format'] for c in pairs)!=set(formats):
            raise ValueError('Missing dual-injection format')
        for case in pairs:
            txs=case['transactions']
            period=run['period_ps']
            origin=case['pipeline']['common_origin_ps']
            cycles=lambda t,key: (t['trace'][key]-origin)/period
            boundaries=[[cycles(t,k) for k in ('launch_ps','first_capture_ps','second_capture_ps','commit_ps')]
                        for t in txs]
            if boundaries!=[[0.1,1.0,2.0,3.0],[1.1,2.0,3.0,4.0]]:
                raise ValueError('Unexpected measured pair boundary sequence')
            if not case['pipeline']['output_valid_continuous']:
                raise ValueError('The continuous-valid pair was not observed')
            for tx in txs:
                reference=next(c for c in run['cases'] if c['evidence_only'] and
                               c['transactions'][0]['transaction_id']==tx['isolated_reference_id'])
                if any(tx[k]!=reference['transactions'][0][k] for k in ('a','b','ctx','accumulator','result')):
                    raise ValueError('The isolated reference has different operands or context')
            table.append(f'| {corner} | {case["format"]} | '+
                         ' / '.join('通过' if t['numeric_match'] else '失败' for t in txs)+
                         f' | {"通过" if case["state_match"] else "失败"} | '
                         f'{case["pipeline"]["issue_interval_cycles"]:.3f} / '
                         f'{case["pipeline"]["commit_interval_cycles"]:.3f} |')
        summaries.append(dict(corner=corner,**summary))
        runs.append({**{k:run[k] for k in ('corner','period_ps','process','variant','wire_model',
                    'delay_column','netlist_sha256','model_sha256','sdf_sha256','waveform',
                    'waveform_sha256','stimulus_sha256','run_log_sha256','module_paths','module_paths_sha256')},
                     'source_json':f'{corner}.json','cases':pairs})
    (out/'dual_injection.json').write_text(json.dumps(dict(schema_version=1,evidence_level='prelayout_sdf',
        physical_signoff=False,runs=runs),ensure_ascii=False,indent=2)+'\n')
    (out/'dual_injection_report.json').write_text(json.dumps(dict(passed=True,runs=summaries,
        common_origin_checked=True,continuous_valid_checked=True,isolated_operands_checked=True,
        boundaries_cycles=[[0.1,1,2,3],[1.1,2,3,4]]),ensure_ascii=False,indent=2)+'\n')
    report=[
        '# 双笔连续注入 · TSMC7 单 PE 核验', '',
        '使用原 streaming F2 单 PE 综合网表、标准单元模型和三库角 SDF 重新运行 VCS。'
        '主视图覆盖 INT8 与 FP16，离线查看器还可切换全部 11 种精度。'
        '每种精度连续注入两笔 MAC，使用 ctx 0 与 ctx 1，随后排空流水并逐上下文读回。', '',
        '## 共同时间原点与边界', '',
        '| 事务 | 输入驱动 | 第一级捕获 | 第二级捕获 | 上下文提交 |',
        '|---|---:|---:|---:|---:|',
        '| T1 · ctx 0 | 0.100c | 1.000c | 2.000c | 3.000c |',
        '| T2 · ctx 1 | 1.100c | 2.000c | 3.000c | 4.000c |', '',
        '表格中的边界来自实际 VCD 核心上升沿和驱动标记，两笔共用 T1 驱动前的时钟上升沿作为零点。'
        'T1 的第二级捕获与 T2 的第一级捕获发生在同一上升沿。'
        '1.100–2.000c 是 T1 第二级与 T2 第一级的并行执行窗口。'
        '结果寄存器捕获后还需等待上下文提交沿；该写回边界在图中单独标出。', '',
        '两笔输出 valid 连续为 1。事务归属同时使用第一级/第二级 ctx 元数据、输出 ctx、'
        '对应捕获沿和数据采样，不要求两次 valid 上升沿。'
        '故意交换 ctx 或将 T2 第一级捕获偏移一拍的负向核验均被检出。', '',
        '## 模块区间与证据', '',
        '默认视图按微架构模块从上到下排列。每个模块一行，行内分别绘制 T1 实填和 T2 斜纹。'
        '门级探针行随证据视图展开。'
        '顶部概览按驱动、捕获和提交边界划分阶段窗口，各模块传播实测值在下方逐行显示。'
        '灰条表示按捕获沿测得的寄存器驻留，彩色短条表示本激励下观测到的传播或 clock-to-Q。'
        '点击 T2 短条会同步切换到 T2 的 ctx、探针和采样详情。'
        '未翻转、端点未保留、未保持该上下文选择和时序违例分别显示。', '',
        '每笔另有相同 A/B/累加值/ctx 的隔离重放，用于检查慢角跨捕获沿的晚到。'
        '这些区间标为“隔离对照晚到”，保留单独事务 ID，不并入双笔主时间轴。'
        '流水窗口中的活动只在该事务的观测窗口内归属，避免将后一笔翻转当成前一笔的继续传播。', '',
        '## 三库角实测', '',
        '| 库角 | 精度 | T1 / T2 数值 | 两上下文读回 | 发射 / 提交间隔 (cycle) |',
        '|---|---|---|---|---:|', *table, '',
        '上述数值检查包含结果、标志和溢出，并与独立参考模型比较。'
        '典型角和快角的 22 笔双注入事务及 11 个场景读回均通过。'
        '慢角在 1 ns 下出现违例及数值失败，查看器保留失败状态。'
        '所有库角仍沿用当前全局 STA 未通过的状态；此处为 ZeroWireload 布局前证据。', '',
        '## 文件与复现', '',
        '- `dual_injection.json`：三库角双笔场景、模块行、共同原点和原始波形/输入/网表哈希。',
        '- `dual_injection_report.json`：边界、事务身份和负向核验摘要。',
        '- `pe_cycle_alignment_int8_dual.{svg,pdf,png}` 与 `pe_cycle_alignment_fp16_dual.{svg,pdf,png}`：典型角两张主图。',
        '- `index.html`：离线打开后选择“双笔连续注入”；精度、库角和详情事务可切换。', '',
        '在工程根目录运行：', '',
        '    python3 scripts/build_pe_synth_timing.py --reuse-sta',
        '    geckodriver --port 4447',
        '    python3 scripts/pe_timing/check_viewer.py artifacts/pe_synth_timing/deliverables --driver http://127.0.0.1:4447', '',
        '已有本次双笔波形时，可用 `--render-only` 重建 JSON 与查看器。', '',
    ]
    (out/'dual_injection_report.md').write_text('\n'.join(report))


def check(out, driver, firefox):
    opener = build_opener(ProxyHandler({}))

    def call(path, data=None, method=None):
        payload = None if data is None else json.dumps(data).encode()
        req = Request(driver.rstrip('/')+path, payload, {'Content-Type':'application/json'},method=method)
        with opener.open(req,timeout=120) as response:
            return json.load(response)['value']

    options={'args':['-headless']}
    if firefox:
        options['binary']=firefox
    session=call('/session',{'capabilities':{'alwaysMatch':{'browserName':'firefox','moz:firefoxOptions':options}}})
    prefix='/session/'+session['sessionId']

    def execute(script):
        script = 'return (window.wrappedJSObject || window).eval(' + json.dumps('(function(){'+script+'\n})()') + ');'
        return call(prefix+'/execute/sync',{'script':script,'args':[]})

    def check_in_browser(script):
        if execute(script) is not True:
            raise ValueError('Browser check failed: '+script)

    architectures=[]
    saved=[]

    def save(id,name):
        svg=execute(f'return new XMLSerializer().serializeToString(document.getElementById("{id}"));')
        ElementTree.fromstring(svg)
        (out/name).write_text(svg+'\n')
        saved.append(name)
        if id=='architecture':
            architectures.append(name)

    def render_pdf(name):
        svg = (out/name).read_text()
        _,_,w,h = map(float,ElementTree.fromstring(svg).get('viewBox').split())
        with TemporaryDirectory(prefix='pe-print-',dir=out) as directory:
            page = Path(directory)/'cycle.html'
            page.write_text('<!doctype html><meta charset="utf-8"><style>'
                            f'@page{{size:{w+2}px {h+2}px;margin:0}}'
                            'html,body{margin:0}svg{display:block;margin:1px}</style>'+svg)
            call(prefix+'/url',{'url':page.resolve().as_uri()})
            call(prefix+'/execute/async',{'script':'document.fonts.ready.then(()=>arguments[0](true));','args':[]})
            encoded = call(prefix+'/print',{'page':{'width':(w+2)*2.54/96,'height':(h+2)*2.54/96},
                'margin':dict(top=0,bottom=0,left=0,right=0),'background':True,'shrinkToFit':False,'scale':1})
            pdf = base64.b64decode(encoded,validate=True)
            if not pdf.startswith(b'%PDF-'):
                raise ValueError('Browser produced invalid PDF data')
            (out/Path(name).with_suffix('.pdf')).write_bytes(pdf)

    def select_dual(fmt):
        return execute('''
$("corner").value="tt25"; $("format").value='''+json.dumps(fmt)+'''; update();
$("scenario").value="dual"; $("transaction").value="0";
$("cycle-links").checked=$("cycle-inactive").checked=false;
selection=null; selectedCycle=null; update();
return true;
''')

    try:
        call(prefix+'/window/rect',{'width':2020,'height':1810})
        call(prefix+'/url',{'url':(out/'index.html').resolve().as_uri()})
        check_in_browser('return current().c.format==="I8" && current().r.corner==="tt25";')
        save('architecture','pe_microarchitecture.svg')
        save('timeline','pe_cycle_alignment.svg')
        overview_ids=execute('return [...cycleIndex.values()].filter(i=>i.overview).map(i=>i.id);')
        (out/'preview.png').write_bytes(base64.b64decode(call(prefix+'/screenshot')))
        element=call(prefix+'/element',{'using':'css selector','value':'#architecture'})
        element_id=element['element-6066-11e4-a52e-4f735466cecf']
        figure=call(prefix+f'/element/{element_id}/screenshot')
        (out/'pe_microarchitecture.png').write_bytes(base64.b64decode(figure))
        check_in_browser('''
const graph=$("architecture"), chart=$("timeline");
if (graph.dataset.architectureView!=="overview" || graph.querySelector("[data-gate-symbol],[data-net-links]")) return false;
if ([...graph.querySelectorAll("[data-branch]")].map(x=>x.dataset.branch).join()!=="int,fp32,fp64") return false;
if (graph.querySelectorAll("[data-register-boundary]").length!==2) return false;
const modules=[...graph.querySelectorAll("[data-module-id]")];
if (!modules.every(node=>cycleIndex.get(node.dataset.moduleId)?.element===node)) return false;
const ids=[...chart.querySelectorAll("[data-cycle-row]")].map(e=>e.dataset.cycleRow);
const expected=modules.map(e=>e.dataset.moduleId).concat("feedback").filter(id=>applies(cycleIndex.get(id),"I8"));
if (ids.length!==expected.length || new Set(ids).size!==ids.length || !expected.every(id=>ids.includes(id))) return false;
if (!$("cycle-links").disabled || !chart.textContent.includes("并入有符号乘法窗口")) return false;
if (ids.indexOf("int:int_mul")>=ids.indexOf("int:I8:s1") || ids.indexOf("int:I8:s1")>=ids.indexOf("int:int_add")) return false;
graph.querySelector('[data-module-id="int:int_mul"]').dispatchEvent(new KeyboardEvent("keydown",{key:"Enter",bubbles:true}));
if (chart.querySelector('[data-cycle-row="int:int_mul"]').getAttribute("aria-pressed")!=="true") return false;
$("architecture-detail").checked=true; draw();
chart.querySelector('[data-cycle-row="gate_i8_U19"]').dispatchEvent(new MouseEvent("click",{bubbles:true}));
$("architecture-detail").checked=false; draw();
if (!graph.querySelector('[data-module-id="int:int_mul"].cycle-highlight') || !$("details").textContent.includes("U19")) return false;
if (chart.querySelector('[data-cycle-row="gate_i8_U19"]') || chart.querySelector('[data-cycle-row="int:int_mul"]').getAttribute("aria-pressed")!=="true") return false;
graph.querySelector('[data-overview-integer-tile="int_add:I64"]').dispatchEvent(new KeyboardEvent("keydown",{key:"Enter",bubbles:true}));
if (current().c.format!=="I64" || chart.querySelector('[data-cycle-row="int:int_add"]').getAttribute("aria-pressed")!=="true") return false;
graph.querySelector('[data-module-id="fp64:fp_sum"]').dispatchEvent(new MouseEvent("click",{bubbles:true}));
if (current().c.format!=="F64" || chart.querySelector('[data-cycle-row="fp64:fp_sum"]').getAttribute("aria-pressed")!=="true") return false;
$("format").value="I8"; selection=null; selectedCycle=null;
$("architecture-detail").checked=true; update();
return graph.dataset.architectureView==="detail" && !!graph.querySelector("[data-gate-symbol]");
''')
        save('architecture','pe_microarchitecture_evidence.svg')
        check_in_browser('''
const arch = document.querySelector('#architecture [data-module-id="int:int_mul"]');
arch.dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',bubbles:true}));
if (document.querySelector('#timeline [data-module-id=int_mul]').getAttribute('aria-pressed') !== 'true') return false;
document.querySelector('#timeline [data-module-id=int_add]').dispatchEvent(new MouseEvent('click',{bubbles:true}));
if (document.querySelector('#architecture [data-module-id="int:int_add"]').getAttribute('aria-pressed') !== 'true') return false;
const link = document.querySelector('#architecture path[aria-label="定位 累加反馈 C"]');
link.dispatchEvent(new MouseEvent('click',{bubbles:true}));
return document.querySelector('#timeline [aria-pressed=true]').dataset.cycleRow.includes(":feedback:")
  && !!document.querySelector('#architecture path.cycle-highlight[data-cycle-target="feedback"]');
''')
        check_in_browser('''
const graph = $("architecture");
if ([...graph.querySelectorAll("[data-branch]")].map(x=>x.dataset.branch).join(",") !== "int,fp32,fp64") return false;
if (/\\bS[12]\\b/.test(graph.textContent)) return false;
if (!["mul","add","reg","mux","port"].every(shape=>graph.querySelector(`[data-shape="${shape}"]`))) return false;
graph.querySelector('[data-module-id="fp64:fp_round"]').dispatchEvent(new MouseEvent('click',{bubbles:true}));
if (current().c.format!=="F64" || document.querySelector('#timeline [data-module-id=fp_round]').getAttribute('aria-pressed') !== 'true') return false;
return document.querySelector('#architecture [data-module-id="fp32:fp_round"]').getAttribute('aria-pressed') === 'false';
''')
        check_in_browser('''
const graph = $("architecture"), chart = $("timeline");
const gate = graph.querySelector('[data-module-id="gate_fp64_U4944"]');
gate.dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',bubbles:true}));
if (chart.querySelector('[data-module-id="gate_fp64_U4944"]').getAttribute("aria-pressed")!=="true") return false;
if (document.activeElement.dataset.moduleId!=="gate_fp64_U4944") return false;
if (!$("details").textContent.includes("product[104]")) return false;
if (!graph.querySelector('[data-datapath-unit="fp64:fp_product"] path[data-net="n3445"]')) return false;
chart.querySelector('[data-module-id="gate_fp64_U4947"]').dispatchEvent(new MouseEvent('click',{bubbles:true}));
if (graph.querySelector('[data-module-id="gate_fp64_U4947"]').getAttribute("aria-pressed")!=="true") return false;
graph.querySelector('[data-module-id="fp32_fp_round_increment"]').dispatchEvent(new MouseEvent('click',{bubbles:true}));
if (current().c.format!=="F8") return false;
return chart.querySelector('[data-module-id="fp32_fp_round_increment"]').getAttribute("aria-pressed")==="true";
''')
        check_in_browser('''
const graph=$("architecture"), chart=$("timeline");
const sum=graph.querySelector('[data-datapath-unit="int:int_add"]');
const carry=sum.querySelector('[data-module-id="gate_i8_acc_U14126"]');
carry.dispatchEvent(new MouseEvent('click',{bubbles:true}));
if (current().c.format!=="I8") return false;
const tx=current().t, carryRow=tx.rows.find(r=>r.id==="gate_i8_acc_U14126");
if (carryRow?.parent!=="int_add" || carryRow.window_ps.join(",")!==tx.edges_ps.slice(1,3).join(",")) return false;
if (chart.querySelector('[data-module-id="gate_i8_acc_U14126"]').getAttribute("aria-pressed")!=="true") return false;
chart.querySelector('[data-module-id="gate_i8_acc_U14128"]').dispatchEvent(new MouseEvent('click',{bubbles:true}));
if (!graph.querySelector('[data-datapath-unit="int:int_add"] [data-module-id="gate_i8_acc_U14128"][aria-pressed="true"]')) return false;
if (!graph.querySelector('[data-datapath-unit="int:int_add"] path[data-net="n28323"]')) return false;
for (const [branch,width] of [["fp32",76],["fp64",163]]) {
  const prefix=graph.querySelector('[data-datapath-unit="'+branch+':fp_sum"]');
  if (prefix.querySelectorAll('[data-prefix-width="'+width+'"]').length!==2) return false;
  if (!prefix.textContent.includes("G′ = G高 ∨ (P高 ∧ G低)") || !prefix.textContent.includes("Sᵢ = P₀ᵢ ⊕ Cᵢ")) return false;
  if (prefix.textContent.includes("·128") !== (width===163)) return false;
}
return true;
''')
        check_in_browser('''
const graph=$("architecture");
if (graph.querySelectorAll('rect[data-register-boundary][fill="#c7c7c7"][stroke="#000000"]').length!==2) return false;
const fills={
  "int:int_mul":"#fff2cc","fp32:fp_product":"#fff2cc","fp64:fp_product":"#fff2cc",
  "fp32:fp_align":"#f8cecc","fp64:fp_align":"#f8cecc","int:int_add":"#e1d5e7"
};
return Object.entries(fills).every(([id,fill])=>
  graph.querySelector('[data-module-id="'+id+'"] rect').getAttribute("fill")===fill);
''')
        check_in_browser('''
const graph=$("architecture");
const formats=["I4","I8","I16","I32","I64"];
for (const [unit,expected] of [
  ["int_mul",["I4","I8","I16","I32 I64"]],
  ["int_add",["I4","I8","I16 I32 I64"]]
]) {
  const bank=graph.querySelector('[data-datapath-unit="int:'+unit+'"]');
  if ([...bank.querySelectorAll("[data-integer-formats]")].map(x=>x.dataset.integerFormats).join()!==expected.join())
    return false;
  for (const fmt of formats) {
    const path=arithmeticFor(fmt);
    const group=unit==="int_mul"?path:path.accumulation;
    const card=bank.querySelector('[data-integer-formats~="'+fmt+'"]');
    if (card.querySelectorAll("[data-gate-symbol]").length!==group.nodes.length) return false;
    if (!group.nodes.every(n=>card.querySelector('[data-module-id="'+n.id+'"]'))) return false;
    if (!group.links.every(l=>card.querySelector('path[data-net="'+l.net+'"],path[data-mapped-nets~="'+l.net+'"]'))) return false;
  }
}
const pick=graph.querySelector('[data-format-pick="I64"]');
if (graph.querySelectorAll("[data-format-pick]").length!==5) return false;
pick.dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',bubbles:true}));
if (current().c.format!=="I64" || document.activeElement.dataset.formatPick!=="I64") return false;
const mul=graph.querySelector('[data-datapath-unit="int:int_mul"]');
const acc=graph.querySelector('[data-datapath-unit="int:int_add"]');
return mul.textContent.includes("64 × 64 → 128 位") && acc.textContent.includes("145 位")
  && !!$("timeline").querySelector('[data-module-id="gate_i64_acc_U28855"]');
''')
        check_in_browser('''
const graph=$("architecture"), chart=$("timeline");
const other=graph.querySelector('[data-integer-formats="I4"] [data-module-id="gate_i4_U1670"]');
other.dispatchEvent(new MouseEvent('click',{bubbles:true}));
if (current().c.format!=="I4") return false;
if (!chart.querySelector('[data-module-id="gate_i4_U1670"][aria-pressed="true"]')) return false;
chart.querySelector('[data-module-id="gate_i4_U32585"]').dispatchEvent(new MouseEvent('click',{bubbles:true}));
return !!graph.querySelector('[data-integer-formats="I4"] [data-module-id="gate_i4_U32585"][aria-pressed="true"]') &&
  graph.querySelectorAll('[data-format-pick],[data-acc-format-pick]').length===10;
''')
        check_in_browser('''
const graph=$("architecture"), chart=$("timeline");
const card='[data-integer-formats="I16 I32 I64"] ';
graph.querySelector(card+'[data-module-id="gate_i64_acc_U28855"]')
  .dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',bubbles:true}));
if (current().c.format!=="I64" || document.activeElement.dataset.moduleId!=="gate_i64_acc_U28855") return false;
if (!chart.querySelector('[data-module-id="gate_i64_acc_U28855"][aria-pressed="true"]')) return false;
chart.querySelector('[data-module-id="gate_i64_acc_U3857"]').dispatchEvent(new MouseEvent('click',{bubbles:true}));
return !!graph.querySelector(card+'[data-module-id="gate_i64_acc_U3857"][aria-pressed="true"]') &&
  graph.querySelector(card+'path[data-mapped-nets~="n28337"]').textContent.includes("U3857.ZN");
''')
        for fmt in ('I4','I8','I16','I32','I64','F4','F8','F16','BF16','F32','F64'):
            check_in_browser(f'''
$("format").value="{fmt}"; $("format").dispatchEvent(new Event('change'));
const ids = id => [...$(id).querySelectorAll("[data-measurement-id]")]
  .filter(e=>e.dataset.active!=="false").map(e=>e.dataset.measurementId);
const active=ids("architecture"), chart=ids("timeline"), group=arithmeticFor("{fmt}");
const children=[...group.nodes, ...(group.rtl_steps||[])].map(x=>x.id);
const accumulation=group.accumulation?.nodes??[];
const branch=branchOf("{fmt}"), mul=branch==="int"?"int_mul":"fp_product";
const inUnit=(id,parent)=>$(\"architecture\").querySelector('[data-datapath-unit="'+branch+':'+parent+'"] [data-module-id="'+id+'"]');
return current().c.format==="{fmt}" && [...$("timeline").querySelectorAll("[data-cycle-row]")]
  .every(el=>cycleIndex.has(el.dataset.cycleRow)) &&
  children.every(id=>chart.filter(n=>n===id).length===1) &&
  group.nodes.every(n=>inUnit(n.id,mul)) && (group.rtl_steps||[]).every(s=>inUnit(s.id,s.parent)) &&
  accumulation.every(n=>inUnit(n.id,"int_add")&&chart.filter(id=>id===n.id).length===1) &&
  $("architecture").querySelectorAll("[data-branch]").length===3;
''')
            if fmt in ('I16','I32','I64','F4','F64'):
                execute('$("architecture-detail").checked=false; draw();')
                save('architecture',f'pe_microarchitecture_{fmt.lower()}.svg')
                execute('$("architecture-detail").checked=true; draw();')
        check_in_browser('''
$("corner").value="ssn40"; $("corner").dispatchEvent(new Event('change'));
for (const c of current().r.cases) {
  const i = c.transactions.findIndex(t=>t.timing_violations.length && !t.numeric_match);
  if (i===-1) continue;
  $("format").value=c.format; $("format").dispatchEvent(new Event('change'));
  $("scenario").value=c.scenario; $("scenario").dispatchEvent(new Event('change'));
  $("transaction").value=String(i); $("transaction").dispatchEvent(new Event('change'));
  return $("status").textContent.includes("有时序违例") && $("status").textContent.includes("本笔数值未通过");
}
return false;
''')
        check_in_browser('''
$("corner").value="tt25"; $("corner").dispatchEvent(new Event('change'));
$("format").value="I8"; $("format").dispatchEvent(new Event('change'));
$("scenario").value="masked"; $("scenario").dispatchEvent(new Event('change'));
$("transaction").value="1"; $("transaction").dispatchEvent(new Event('change'));
return $("timeline").textContent.includes("lane 0 已屏蔽") &&
       current().t.rows.some(row=>row.flags.includes("masked_lane"));
''')
        check_in_browser('''
$("scenario").value="reset"; $("scenario").dispatchEvent(new Event("change"));
if (current().t.trace.reset_ps===null || current().t.trace.commit_ps!==null ||
    !$("timeline").textContent.includes("复位中断")) return false;
$("format").value="F32"; $("format").dispatchEvent(new Event("change"));
$("scenario").value="special"; $("scenario").dispatchEvent(new Event("change"));
return $("timeline").textContent.includes("特殊值旁路") &&
    !!$("timeline").querySelector('[data-cycle-row="fp32:fp_special_reg"]');
''')
        check_in_browser('''
$("corner").value="ssn40"; $("corner").dispatchEvent(new Event("change"));
$("format").value="I64"; $("format").dispatchEvent(new Event("change"));
$("scenario").value="isolated"; $("scenario").dispatchEvent(new Event("change"));
return current().t.rows.some(r=>r.late_span_ps?.[1]>r.window_ps[1]) &&
   $("timeline").textContent.includes("晚到") && current().t.numeric_match===false;
''')
        check_in_browser('''
$("cycle-links").checked=$("cycle-inactive").checked=true;
draw();
const svg=$("timeline"), rows=[...svg.querySelectorAll("[data-cycle-row]")].map(e=>e.dataset.cycleRow);
const catalog=exportedCycleIndex();
if (rows.length!==catalog.length || new Set(rows).size!==rows.length ||
    !catalog.every(i=>rows.includes(i.id) && cycleIndex.get(i.id).element.dataset.cycleIds.split(" ").includes(i.id))) return false;
const wire=catalog.find(i=>i.kind==="wire" && i.format==="I64");
svg.querySelector('[data-cycle-row="'+wire.id+'"]').dispatchEvent(new MouseEvent("click",{bubbles:true}));
return cycleIndex.get(wire.id).element.classList.contains("cycle-highlight") &&
    $("details").textContent.includes(wire.net);
''')
        index=execute('return exportedCycleIndex();')
        (out/'cycle_alignment_index.json').write_text(json.dumps(
            dict(schema_version=1, objects=index, overview_module_ids=overview_ids),ensure_ascii=False,indent=2)+'\n')
        cycle=verify_cycle_data(out,index)
        execute('''
$("corner").value="tt25"; $("format").value="I8"; update();
$("scenario").value="arithmetic"; $("transaction").value="0";
selectedCycle=null; selection=null; update();
''')
        save('timeline','pe_cycle_alignment_full.svg')
        inventory=audit(out,architectures)
        execute('''
$("architecture-detail").checked=$("cycle-links").checked=$("cycle-inactive").checked=false;
$("format").value="F16"; update();
''')
        save('timeline','pe_cycle_alignment_fp16.svg')
        for fmt in ('I4','I8','I16','I32','I64','F4','F8','F16','BF16','F32','F64'):
            select_dual(fmt)
            check_in_browser('''
const {r,c}=current(), txs=c.transactions, svg=$("timeline");
if (c.scenario!=="dual" || txs.length!==2 || txs[0].ctx!==0 || txs[1].ctx!==1) return false;
if ([...$("scenario").options].some(el=>el.value.startsWith("dual_reference_"))) return false;
const pdf=$('cycle-pdf');
if (["I8","F16"].includes(c.format) && (pdf.hidden || !pdf.getAttribute("href").includes(c.format==="I8"?"int8_dual":"fp16_dual"))) return false;
const ids=[...svg.querySelectorAll("[data-cycle-row]")].map(el=>el.dataset.cycleRow);
const expected=[...$("architecture").querySelectorAll("[data-module-id]")].map(e=>e.dataset.moduleId)
  .concat("feedback").filter(id=>applies(cycleIndex.get(id),c.format));
if (ids.length!==expected.length || ids.length!==new Set(ids).size || !expected.every(id=>ids.includes(id))) return false;
for (const id of ids) {
  const tracks=svg.querySelectorAll('[data-cycle-segment="'+id+'"]');
  if (tracks.length!==2 || [...tracks].some((el,i)=>el.dataset.transactionId!==txs[i].transaction_id)) return false;
}
if (txs[0].trace.second_capture_ps!==txs[1].trace.first_capture_ps) return false;
if (c.pipeline.issue_interval_cycles!==1 || c.pipeline.commit_interval_cycles!==1) return false;
if (!txs.every(t=>t.numeric_match) || !c.state_match) return false;
const second=[...svg.querySelectorAll('[data-pipeline-event="捕获1"]')].find(el=>el.dataset.transactionId===txs[1].transaction_id);
return second.dataset.cycle==="2" && svg.querySelector('pattern#dual-hatch')!==null;
''')
            if fmt in ('I8','F16'):
                name='pe_cycle_alignment_'+('int8' if fmt=='I8' else 'fp16')+'_dual.svg'
                save('timeline',name)
        select_dual('I8')
        check_in_browser('''
const graph=$("architecture"),chart=$("timeline");
graph.querySelector('[data-module-id="int:int_mul"]').dispatchEvent(new MouseEvent("click",{bubbles:true}));
if (chart.querySelectorAll('[data-cycle-segment="int:int_mul"]').length!==2) return false;
const overviewSegment=chart.querySelector('[data-cycle-segment="int:int_mul"][data-track="T2"]');
overviewSegment.dispatchEvent(new KeyboardEvent("keydown",{key:"Enter",bubbles:true}));
if (current().t.ctx!==1 || graph.querySelector('[data-module-id="int:int_mul"]').getAttribute("aria-pressed")!=="true") return false;
$("architecture-detail").checked=true; draw();
const segment=chart.querySelector('[data-cycle-segment="gate_i8_U19"][data-track="T2"]');
segment.dispatchEvent(new KeyboardEvent("keydown",{key:"Enter",bubbles:true}));
const t=current().t;
if (t.ctx!==1 || t.transaction_label!=="T2" || !$("details").textContent.includes(t.transaction_id)) return false;
if (graph.querySelector('[data-module-id="gate_i8_U19"]').getAttribute("aria-pressed")!=="true") return false;
if (chart.querySelectorAll('[data-cycle-row="gate_i8_U19"]').length!==1) return false;
graph.querySelector('[data-module-id="int:int_add"]').dispatchEvent(new MouseEvent("click",{bubbles:true}));
return current().t.ctx===1 && chart.querySelectorAll('[data-cycle-segment="int:int_add"]').length===2;
''')
        for corner in ('ssn40','ffn40'):
            check_in_browser('''
$("corner").value='''+json.dumps(corner)+'''; update();
const {r,c}=current();
return c.scenario==="dual" && c.transactions.length===2 &&
  $("timeline").querySelectorAll('[data-pipeline-event="提交"]').length===2 &&
  c.pipeline.identity_checked;
''')
        check_in_browser('''
$("corner").value="ssn40"; $("format").value="I64"; update();
return current().c.scenario==="dual" && $("timeline").textContent.includes("数值失败") &&
  current().c.transactions.some(tx=>tx.rows.some(row=>row.isolated_reference));
''')
        write_dual_report(out)
        for name in ('pe_cycle_alignment.svg','pe_cycle_alignment_fp16.svg',
                     'pe_cycle_alignment_int8_dual.svg','pe_cycle_alignment_fp16_dual.svg'):
            render_pdf(name)
            subprocess.run(['pdftoppm','-r','96','-singlefile','-png',str(out/Path(name).with_suffix('.pdf')),
                            str(out/Path(name).with_suffix(''))],check=True,timeout=60)
        render_pdf('pe_microarchitecture.svg')
        report={'passed':True,'browser':session['capabilities']['browserVersion'],
                'format_views':11,'bidirectional_mouse_and_keyboard':True,'clickable_feedback_path':True,
                'all_branches_visible':True,'cross_branch_selection':True,'unlabeled_pipeline_boundaries':True,
                'violation_visible':True,'masked_and_no_transition_visible':True,'svg_xml_validated':len(saved),
                'gate_and_rtl_child_rows_verified':True,'physical_gate_link_visible':True,
                'fig2_palette_verified':True,'gate_and_rtl_units_nested_in_datapaths':True,
                'integer_accumulation_gate_rows_verified':True,'fp_prefix_rtl_detail_verified':True,
                'integer_precision_switch_verified':True,'all_five_integer_paths_visible_together':True,
                'matching_integer_fragments_merged_with_individual_probe_ids':True,
                'complete_cycle_index_verified':True,'cycle_objects':len(index),
                'late_reset_special_states_verified':True,
                'dual_pipeline_formats_verified':11,'dual_transaction_selection_verified':True,
                'overview_without_gates_verified':True,'overview_gate_evidence_resolves_to_parent':True,
                'overview_timeline_one_row_per_module':True,
                'cycle_alignment':cycle,
                'architecture_audit':{k:v for k,v in inventory.items() if k!='svg_files'}}
        (out/'viewer_verification.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report))
    finally:
        call(prefix,method='DELETE')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--driver',default='http://127.0.0.1:4444')
    parser.add_argument('--firefox')
    args=parser.parse_args()
    check(args.out,args.driver,args.firefox)
