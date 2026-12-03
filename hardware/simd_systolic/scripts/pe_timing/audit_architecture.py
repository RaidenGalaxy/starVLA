"""Check the evidence coverage and gate connectivity of the rendered SVG."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree


def audit(out, architectures):
    root = Path(__file__).resolve().parents[2]
    diagram = json.loads((out/'architecture_evidence.json').read_text())
    structure = json.loads((out/'arithmetic_structure.json').read_text())
    if diagram['netlist_sha256'] != structure['netlist_sha256'] or diagram['library_sha256'] != structure['model_sha256']:
        raise ValueError('Drawing evidence and arithmetic structure use different builds')
    def require_sources(refs):
        for ref in refs:
            line = (root/ref['path']).read_text().splitlines()[ref['line']-1]
            if ref['expression'] not in line:
                raise ValueError(f'Stale drawing source anchor: {ref}')
    for refs in diagram['rules'].values():
        require_sources(refs)

    instances, steps, pins, links = {}, set(), set(), {}
    for group in structure['groups'].values():
        for fragment in (group, group.get('accumulation',{})):
            for gate in fragment.get('nodes',[]):
                instances[gate['id']] = gate['symbol']
                pins.update(gate['id']+'.'+name for name in gate['inputs']+gate['outputs'])
            for link in fragment.get('links',[]):
                key = link['from_id']+'.'+link['from_pin']+'>'+link['to_id']+'.'+link['to_pin']
                links[key] = link['net']
        for step in group.get('rtl_steps',[]):
            steps.add(step['id'])
            require_sources(step['sources'])

    def exactly(values, expected, name):
        if Counter(values) != Counter(expected):
            raise ValueError(f'SVG differs from evidence inventory for {name}')

    def check(xml):
        overview = xml.get('data-architecture-view') == 'overview'
        seen_instances, seen_steps, seen_pins, seen_links = [], [], [], []
        rules_used = set()
        rtl_nodes = rtl_edges = 0
        for elem in xml.iter():
            attr = elem.attrib
            if 'data-rtl-node' in attr:
                rules_used.add(attr['data-rtl-node'])
                rtl_nodes += 1
            if 'data-rtl-flow' in attr:
                rules_used.add(attr['data-rtl-flow'])
                rtl_edges += 1
            if 'data-rtl-step' in attr:
                step = attr['data-rtl-step']
                if attr.get('data-measurement-id') != step:
                    raise ValueError(f'SVG detail uses the wrong waveform ID: {step}')
                seen_steps.append(step)
            if 'data-gate-symbol' in attr:
                for instance in attr['data-net-instances'].split():
                    if instances[instance] != attr['data-gate-symbol']:
                        raise ValueError(f'SVG gate uses wrong cell symbol: {instance}')
                    seen_instances.append(instance)
            seen_pins.extend(attr.get('data-net-pins','').split())
            if 'data-net-links' in attr:
                edges = attr['data-net-links'].split()
                nets = attr.get('data-mapped-nets',attr.get('data-net','')).split()
                if [links[edge] for edge in edges] != nets:
                    raise ValueError(f'SVG connection disagrees with net/pin evidence: {edges}')
                seen_links.extend(edges)
            if elem.tag.rsplit('}',1)[-1] in ('path','line'):
                categories = ('data-rtl-flow','data-net-links','data-net-pins','data-presentation')
                if sum(category in attr for category in categories) != 1:
                    raise ValueError(f'SVG stroke needs exactly one evidence category: {attr}')
            if 'data-module-id' in attr and not any(k in attr for k in ('data-rtl-node','data-rtl-step')):
                if attr.get('data-measurement-id') not in instances:
                    raise ValueError(f'SVG interactive module missing hardware evidence: {attr}')
        if rules_used - diagram['rules'].keys():
            raise ValueError(f'Unknown SVG evidence anchors: {sorted(rules_used-diagram["rules"].keys())}')
        exactly(seen_instances,() if overview else instances.keys(),'gate instances')
        exactly(seen_steps,() if overview else steps,'RTL arithmetic details')
        exactly(seen_pins,() if overview else pins,'gate pin stubs')
        exactly(seen_links,() if overview else links.keys(),'physical gate links')
        return dict(rtl_nodes=rtl_nodes, rtl_edges=rtl_edges, rtl_rules_used=sorted(rules_used))

    result = {}
    for filename in architectures:
        path = out/filename
        result[filename] = check(ElementTree.parse(path).getroot())
        result[filename]['sha256'] = sha256(path.read_bytes()).hexdigest()
    primary = result['pe_microarchitecture.svg']
    control = ElementTree.parse(out/'pe_microarchitecture_evidence.svg').getroot()
    edge = next(elem for elem in control.iter() if elem.get('data-net'))
    actual = edge.get('data-net')
    edge.set('data-net','incorrect_net')
    try:
        check(control)
    except ValueError as exc:
        if 'disagrees with net/pin evidence' not in str(exc):
            raise
    else:
        raise ValueError('SVG checker accepted a wrong net')
    edge.set('data-net',actual)
    rule = next(elem for elem in control.iter() if elem.get('data-rtl-flow'))
    del rule.attrib['data-rtl-flow']
    try:
        check(control)
    except ValueError as exc:
        if 'stroke needs exactly one evidence category' not in str(exc):
            raise
    else:
        raise ValueError('SVG checker accepted an unclassified arrow')

    inventory = dict(gate_instances=len(instances), gate_pin_connections=len(pins), gate_nets=len(links),
                     rtl_detail_nodes=len(steps), rtl_nodes=primary['rtl_nodes'], rtl_edges=primary['rtl_edges'],
                     svg_files=result, wrong_net_and_unclassified_arrow_rejected=True)
    (out/'architecture_audit.json').write_text(json.dumps(inventory,ensure_ascii=False,indent=2)+'\n')
    report(out,root,diagram,inventory)
    return inventory


def report(out,root,diagram,stats):
    n = diagram['mapped_checks']
    lines = [
        '# TSMC7 streaming F2 PE 图纸核验',
        '',
        '主图按 lane 显示单 PE MAC 的算术模块、位宽和数据依赖。'
        '离线查看器可展开 lane 0 门级证据，逐项核对综合网表引脚与连线。',
        '波形覆盖 INT4/8/16/32/64、FP4/8/16、BF16、FP32 和 FP64。',
        '',
        '## 核验结果',
        '',
        f'- 主图共核对 {stats["rtl_nodes"]} 处 RTL 节点或标注、{stats["rtl_edges"]} 处 RTL 依赖连线。',
        f'- 证据视图包含 {stats["rtl_detail_nodes"]} 个可点击 RTL 算术子模块。'
        f'网表逐项对应 {stats["gate_instances"]} 个实例、{stats["gate_pin_connections"]} 个引脚和 '
        f'{stats["gate_nets"]} 条实例间连接。合画组仍按精度区分实例 ID、引脚与网名。',
        f'- {len(stats["svg_files"])} 份微架构 SVG 均通过检查。改错网名和删除箭头证据均被检出。',
        f'- 网表 SHA-256 为 {diagram["netlist_sha256"]}。[综合网表]({diagram["netlist"]})',
        '',
        '## 逐段结论',
        '',
        '| 图中部分 | 核验证据与呈现方式 |',
        '|---|---|',
        '| 输入、上下文 C、pending | ctx 选择上下文。clear 或尚未初始化时向 ALU 提供零。'
        'pending 在发射置位、提交清除。streaming 路径通过断言检查上下文可用性。 |',
        '| valid 与元数据 | valid 独立推进，请求元数据另行流水。'
        f'已对照 {n["valid_wire"]["driver"]} 与 {n["valid_wire"]["receiver"]}，同用网 {n["valid_wire"]["net"]}。 |',
        '| 整数乘法、符号扩展、累加 | 生成 RTL 逐精度给出乘法、符号扩展与累加。'
        f'五条累加示例的 C[0] 均来自 {n["integer_c_low_bit"]}。'
        '主图逐格式标出 P、C 和累加结果的位宽。证据视图折叠门型与引脚连接相同的局部图形。 |',
        '| 浮点选择、分类、尾数乘法与对齐 | 经格式与 mask 选择的 A/B/C 进入分类器。24×24 和 53×53 为无符号尾数乘法。'
        '乘积左移两位后与对齐 C 汇入前缀加法，正向进位由有效减法和 sticky 决定。 |',
        '| 正向与反向前缀、规格化与舍入 | 两支分别对应 positive_sum、negative_sum。原始 P₀ 也直接参与最终求和。'
        '规格化丢弃位与寄存后 sticky 合并。RNE 决定条件增量，原始幅值连到增量器。 |',
        '| 浮点特殊值 | 画出分类到特殊值判定、专用中间寄存器及结果/状态选择。'
        '两个核心均找到特殊值选择位和 NV 状态寄存器。 |',
        '| 输出、写回与反馈 | 格式与 mask 控制结果选取。提交按输出 ctx 写回状态，seed 是独立写入来源。'
        '浮点状态按位累或，上下文数据用于下一次 C 读取。 |',
        '',
        '框间依赖经过 RTL 人工核对。自动检查覆盖源码锚点、全部连线图元的证据类别及画出的门级实例和连接。'
        '布局布线时序和未画出的门级逻辑超出图纸核验范围。',
        '',
        f'[上下文 RTL]({root}/src/main/scala/simd/Array.scala:62) · '
        f'[ALU RTL]({root}/src/main/scala/simd/Arithmetic.scala:374) · '
        f'[浮点 RTL]({root}/rtl/SimdFpF2Core.sv:328) · '
        f'[前缀加法 RTL]({root}/rtl/PrefixAdd.sv:4)',
        '',
    ]
    (out/'architecture_audit.md').write_text('\n'.join(lines))
