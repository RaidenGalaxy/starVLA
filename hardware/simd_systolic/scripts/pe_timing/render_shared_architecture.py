#!/usr/bin/env python3
"""Draw the shared streaming F2 PE from its current RTL and the mapped snapshot."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "scripts")]
from pe_timing.audit_shared_architecture import audit_netlists

ALU = "src/main/scala/simd/Arithmetic.scala"
PE = "src/main/scala/simd/Array.scala"
SHARED = "src/main/scala/simd/SharedF2.scala"
ARITH = "rtl/SharedArithmetic.sv"
FP = "rtl/SimdSharedFp32.sv"
INK = "#262221"
COLORS = {
    "plain": ("#ffffff", "#b7afa5"),
    "arithmetic": ("#fff2cc", "#c5a55c"),
    "int": ("#e1d5e7", "#9673a6"),
    "fp": ("#f8cecc", "#b85450"),
    "register": ("#d1d1d1", "#535353"),
}
STROKES = {"data": INK, "control": "#66747e", "bypass": "#b85450"}
ALIGNMENT = {
    "raw.a:=io.in.bits.a":"input", "raw.acc:=Mux":"context", "pending(issueContext):=true.B":"pending",
    "def intOperand":"int_ab", "assign mantissa_a":"fp_prepare", "Mux(fpActive,mantissa":"operand_select",
    "val acc=pick":"int_c", "module SimdSharedProduct":"product", "assign inject_carry_in":"fp_align",
    "begin : special_cases":"fp_special", "val productRows":"row_select", "ROWS(ROWS)) reduce":"accumulate",
    "wire [B:0] sum0":"local_sum", "val q=Pipes.delay":"s1_request", "low0_q <= sum0":"s1_shared",
    "sticky_before_add_q <= ":"s1_fp", "assign g[level][k] = g[level-1][k] |":"prefix",
    "assign reverse_magnitude":"sum_select", "begin : parallel_with_carry":"leading",
    "wire [INDEX:0] positive_lead":"leading",
    "wire [INDEX:0] reverse_lead":"leading", "assign {lzc_zeroes, leading_zero_count}":"leading",
    "val fpFlagEnable=Pipes.delay":"s1_request",
    "assign sum_shifted":"normalize", "assign rounded_abs":"round", "assign result_d":"fp_select",
    "valid(1):=valid(0)":"s2_request", "if(streaming) RegEnable(sum.io.sum":"s2_int",
    "result <= result_d":"s2_fp", "Mux(q.mask(lane),result(aw-1,0)":"result",
    "accum(i):=writeBack.data":"commit", "when(io.seed.valid){accum":"seed",
    "val q=if(fourStage)":"s1_request", "for(stage<-1 until valid.length)":"s2_request",

}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(snapshot, final_inputs, final_sources):
    identity = json.loads((snapshot / "build_identity.json").read_text())
    if (identity["process"], identity["stages"], identity["streaming_pe"]) != ("tsmc7", 2, True):
        raise ValueError("Expected a TSMC7 streaming F2 PE")
    for source in (ALU, PE, SHARED, ARITH, FP):
        if digest(ROOT / source) != digest(final_sources / source):
            raise ValueError(f"Current source differs from final frozen source: {source}")
    for name in ("SimdPE.sv", "SimdAlu.sv", "SharedArithmetic.sv", "SimdSharedFp32.sv"):
        checksum = digest(snapshot / "inputs" / name)
        if checksum != identity["source_files"]["inputs/" + name] or checksum != digest(final_inputs / name):
            raise ValueError(f"Final and synthesized RTL differ: {name}")
    netlist = snapshot / "synth.v"
    if digest(netlist) != identity["mapped_outputs"][str(netlist)]:
        raise ValueError("Synthesized netlist has changed")

    rtl = (final_inputs / "SimdAlu.sv").read_text()
    def parameters(module, keys):
        parsed = []
        for body in re.findall(r"\b"+module+r"\s*#\((.*?)\)\s+\w+\s*\(", rtl, re.S):
            params = dict(re.findall(r"\.(\w+)\((\d+)\)", body))
            parsed.append(tuple(int(params[key]) for key in keys))
        return parsed

    products = parameters("SimdSharedProduct", ("BITS", "WIDTH"))
    sums = parameters("SimdSharedAccumulate", ("WIDTH", "ROWS", "PREDECODE_LEAD"))
    floats = parameters("SimdSharedFp32", ("NARROW_EXPONENTS",))
    expected_products = [(33, 81)] * 2 + [(17, 77)] * 2 + [(9, 77)] * 4 + [(5, 77)] * 8
    expected_sums = [(81, 3, 1)] * 2 + [(77, 3, 1)] * 2 + [(77, 3, 0)] * 12
    if products != expected_products or sums != expected_sums or floats != [(0,)] * 4 + [(1,)] * 12:
        raise ValueError("Lane parameters changed. Update the diagram against the new implementation.")

    if identity["formats"] != ["I4", "I8", "I16", "I32", "F4", "F8", "F16", "BF16", "F32"]:
        raise ValueError("Compute formats changed. Check the diagram against the new implementation.")
    return identity["mapped_outputs"][str(netlist)]


def verify_incremental(snapshot, incremental):
    identity = json.loads((snapshot / "build_identity.json").read_text())
    parent = snapshot / "design.ddc"
    child = incremental / "synth.v"
    stage = json.loads((incremental / "dc.json").read_text())
    command = (incremental / "dc.tcl").read_text()
    if (digest(parent) != identity["mapped_outputs"][str(parent)] or
            f"read_ddc {{{parent}}}" not in command or not stage["passed"] or
            digest(child) != stage["outputs"][str(child)]):
        raise ValueError("Incremental netlist has a different parent or SHA-256")
    return stage["outputs"][str(child)]


class Diagram:
    def __init__(self, source_root):
        self.source_root = source_root
        self.root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="1340",
                               height="1270", viewBox="0 0 1340 1270")
        self.root.set("font-family", "Noto Sans CJK SC, sans-serif")
        self.add(self.root, "title").text = "TSMC7 streaming F2 PE · INT/FP 共享算术"
        self.add(self.root, "rect", width=1340, height=1270, fill="white")
        defs = self.add(self.root, "defs")
        for kind, color in STROKES.items():
            marker = self.add(defs, "marker", id=kind, viewBox="0 0 8 8", refX=7, refY=4,
                              markerWidth=5, markerHeight=5, orient="auto")
            self.add(marker, "path", d="M0 0 L8 4 L0 8 Z", fill=color)

    @staticmethod
    def add(parent, tag, **attrs):
        return ET.SubElement(parent, tag, {k.replace("_", "-"): str(v) for k, v in attrs.items()})

    def text(self, x, y, value, size=13, weight=400, anchor="start", color=INK, group=None):
        elem = self.add(self.root if group is None else group, "text", x=x, y=y, fill=color,
                        font_size=size, font_weight=weight, text_anchor=anchor)
        elem.text = value

    def box(self, x, y, w, h, lines, theme="plain", *, rule, mux=False, cycle_id=None):
        source, expression = rule
        matches = [(i, line.strip()) for i, line in enumerate((self.source_root / source).read_text().splitlines(), 1)
                   if expression in line]
        if len(matches) != 1:
            raise ValueError(f"Expected one RTL source anchor: {rule}")
        line_number, statement = matches[0]
        group = self.add(self.root, "g", data_source=f"{source}:{line_number}")
        group.set("data-cycle-id", cycle_id or ALIGNMENT[expression])
        self.add(group, "title").text = f"{source}:{line_number}\n{statement}"
        fill, stroke = COLORS[theme]
        if mux:
            points = f"{x},{y} {x+w},{y} {x+w-12},{y+h} {x+12},{y+h}"
            self.add(group, "polygon", points=points, fill=fill, stroke=stroke)
        else:
            self.add(group, "rect", x=x, y=y, width=w, height=h, rx=0 if theme == "register" else 5,
                     fill=fill, stroke=stroke)
        y0 = y + h/2 - (len(lines)-1)*9 + 5
        for i, line in enumerate(lines):
            self.text(x+w/2, y0+i*18, line, size=14 if i == 0 else 12, weight=650 if i == 0 else 400,
                      anchor="middle", group=group)

    def rail(self, y):
        self.add(self.root, "rect", x=40, y=y, width=1100, height=44, fill="#d1d1d1", stroke="#535353")
        self.add(self.root, "path", d=f"M40 {y+8} l22 14 -22 14 Z", fill="#66747e", stroke="#535353")

    def route(self, path, kind="data", arrow=True, cycle_id=None):
        attrs = {"d": path, "fill": "none", "stroke": STROKES[kind], "stroke_width": 1.45}
        if kind in ("control", "bypass"):
            attrs["stroke_dasharray"] = "5 4"
        if arrow:
            attrs["marker_end"] = f"url(#{kind})"
        if cycle_id:
            attrs["data_cycle_id"] = cycle_id
        self.add(self.root, "path", **attrs)


def main_path(d, mapped):
    alu_source = (d.source_root / ALU).read_text()
    early_status = 'val fpFlagEnable=Pipes.delay' in alu_source
    q_anchor = "val q=if(fourStage)" if "val q=if(fourStage)" in alu_source else "val q=Pipes.delay"
    valid_anchor = "for(stage<-1 until valid.length)" if "for(stage<-1 until valid.length)" in alu_source else "valid(1):=valid(0)"
    accumulator_source = (d.source_root / ARITH).read_text()
    parallel_propagate = 'wire block_propagate' in accumulator_source
    parallel_leading = 'wire [INDEX:0] positive_lead' in accumulator_source
    d.text(38, 41, "TSMC7 Streaming PE · INT/FP 共享微架构", 28, 720)
    d.add(d.root, "rect", x=465, y=244, width=370, height=351, rx=12, fill="#fffbef", stroke="#e8d8ab")
    d.add(d.root, "rect", x=465, y=681, width=370, height=169, rx=12, fill="#fffbef", stroke="#e8d8ab")
    for y in (619, 1046):
        d.rail(y)
    d.text(190, 150, "整数操作数", 16, 700)
    d.text(861, 150, "FP32 辅助通路", 16, 700)
    d.text(56, 304, "控制与元数据", 13, 650)
    d.text(56, 326, "valid / fmt", 11)
    d.text(56, 345, "mask / ctx", 11)
    d.text(56, 370, "两级共用 ce", 11)

    paths = [
        ("M 495 112 V 126 H 302 V 162", "data"), ("M 495 126 H 1060 V 162", "data"),
        ("M 725 87 H 856", "control"), ("M 1114 112 V 162", "data"),
        ("M 877 112 V 134 H 165 V 350 H 190", "data"),
        ("M 165 134 H 141 V 602 H 173 V 619", "data"),
        ("M 265 85 H 85 V 241", "control"), ("M 265 100 H 24 V 602 H 74 V 619", "control"),
        ("M 74 663 V 1046", "control"), ("M 74 1090 V 1137 H 298", "control"),
        ("M 313 226 V 271 H 507", "data"), ("M 861 198 H 821 V 271 H 793", "data"),
        ("M 650 294 V 317", "data"), ("M 650 383 V 409", "data"),
        ("M 420 350 H 444 V 430 H 494", "data"), ("M 985 226 V 254", "data"),
        ("M 861 312 H 844 V 430 H 806", "data"),
        ("M 1134 195 H 1149 V 360 H 1134", "bypass"),
        ("M 1050 388 V 619", "bypass"), ("M 953 322 V 619", "data"),
        ("M 650 451 V 481", "data"), ("M 650 525 V 544", "data"),
        ("M 650 584 V 619", "data"), ("M 650 663 V 695", "data"),
        ("M 650 740 V 773", "data"), ("M 485 805 H 312 V 1046", "data"),
        ("M 1059 663 V 681 H 1128 V 873 H 1120", "data"),
        ("M 812 831 H 846 V 875 H 861", "data"),
        ("M 1000 905 V 922", "data"), ("M 1000 963 V 981", "data"),
        ("M 1087 663 H 1139 V 998 H 1115", "bypass"),
        ("M 1000 1023 V 1046", "data"), ("M 312 1090 V 1113", "data"),
        ("M 1000 1090 V 1101 H 520 V 1113", "data"),
        ("M 572 1138 H 698", "data"), ("M 435 1161 V 1186", "data"),
        ("M 166 1200 H 917 V 1161", "data"), ("M 904 1161 V 1181 H 150 V 259 H 133", "control"),
    ]
    if parallel_leading:
        paths.extend([
            ("M 814 719 H 923 V 748", "data"), ("M 923 719 H 1058 V 748", "data"),
            ("M 824 663 H 842 V 700 H 905 V 748", "data"), ("M 905 700 H 1040 V 748", "data"),
            ("M 923 782 V 796", "data"), ("M 1058 782 V 796", "data"),
            ("M 814 805 H 855 V 815 H 868", "control"), ("M 1000 834 V 850", "data"),
        ])
    else:
        paths.extend([("M 814 805 H 861", "data"), ("M 824 663 H 842 V 783 H 861", "data"),
                      ("M 1000 827 V 850", "data")])
    for path, kind in paths:
        d.route(path, kind)
    if early_status:
        d.route("M 85 382 V 471 H 190", "control")
        d.route("M 300 494 V 619", "control")
    d.route("M 1000 1138 H 1154 V 86 H 1134", cycle_id="feedback")

    boxes = [
        (265, 62, 460, 50, ("A / B 各 64 位 · fmt / mask / ctx / clear", "A 低位元素广播 · B 按 lane 取片"), "plain", (PE, "raw.a:=io.in.bits.a"), False),
        (856, 62, 278, 50, ("按 ctx 读取 512 位 C", "clear 或未初始化时取 0"), "plain", (PE, "raw.acc:=Mux"), True),
        (40, 241, 93, 40, ("pending", "发射 / 提交"), "register", (PE, "pending(issueContext):=true.B"), False),
        (190, 162, 245, 64, ("按格式选整数 A/B 位段", "按所在 lane 的容量做符号扩展"), "int", (SHARED, "def intOperand"), False),
        (861, 162, 273, 64, ("FP32 扩展、分类与解包", "24 位尾数含隐藏位 · 读 FP32 累加值"), "fp", (FP, "assign mantissa_a"), False),
        (501, 251, 298, 43, ("按格式选乘数", "整数补符号位 · FP 取尾数最高 k 位后补零"), "plain", (SHARED, "Mux(fpActive,mantissa"), True),
        (190, 317, 230, 66, ("整数累加值符号扩展", "32 / 32 / 48 / 80 位 C"), "int", (SHARED, "val acc=pick"), False),
        (486, 317, 328, 66, ("共享 radix-4 Booth 部分积与 CSA", "生成带校正的部分积 · 压成两条乘积行"), "arithmetic", (ARITH, "module SimdSharedProduct"), False),
        (861, 254, 273, 68, ("C 指数对齐 / sticky", "指数差 → C 尾数右移 → 异号时取反", "产生 cin 与有效减法标记"), "fp", (FP, "assign inject_carry_in"), False),
        (988, 340, 146, 48, ("特殊值判定", "NaN / Inf · 结果及状态"), "fp", (FP, "begin : special_cases"), False),
        (488, 409, 324, 42, ("选择加数与乘积行", "FP 两条乘积行左移 2(24−k)+2 位"), "plain", (SHARED, "val productRows"), True),
        (486, 481, 328, 44, ("共享 3:2 CSA", "本 lane 的两条乘积行与一条 C 行"), "arithmetic", (ARITH, "ROWS(ROWS)) reduce"), False),
        (486, 544, 328, 40, ("8 位分块局部和与 G/P", "P 直接从块操作数异或归约" if parallel_propagate
                             else "P 由局部和的低位全 1 判定"), "arithmetic", (ARITH, "wire [B:0] sum0"), False),
        (87, 619, 242, 44, ("请求元数据 / valid / 原 C",), "register", (ALU, q_anchor), False),
        (470, 619, 360, 44, ("块内和、G/P、cin / 异号位、首位候选",), "register", (ARITH, "low0_q <= sum0"), False),
        (861, 619, 273, 44, ("FP 指数 / sticky / 符号 / 特殊值",), "register", (FP, "sticky_before_add_q <= "), False),
        (486, 695, 328, 45, ("共享块间并行前缀", "G/P 跨块解析进位 · 并行重建块和 +1"), "arithmetic", (ARITH, "assign g[level][k] = g[level-1][k] |"), False),
        (485, 773, 329, 66, ("按进位选块和 / 判定反向幅值", "整数取共享和 · FP 异号负向取补", "FP 幅值低 76 位送规格化"), "arithmetic", (ARITH, "assign reverse_magnitude"), False),
        (861, 850, 259, 55, ("规格化移位与指数修正", "恢复符号 · 合并尾数丢弃位与 sticky"), "fp", (FP, "assign sum_shifted"), False),
        (861, 922, 259, 41, ("RNE 舍入", "23 位尾数增量 · 出进位则修正指数"), "fp", (FP, "assign rounded_abs"), False),
        (861, 981, 259, 42, ("常规 / 特殊值 / 窄格式精确抵消零",), "plain", (FP, "assign result_d"), True),
        (87, 1046, 140, 44, ("状态控制 / valid / C" if early_status else "元数据 / valid / C",), "register", (ALU, valid_anchor), False),
        (241, 1046, 207, 44, ("整数结果寄存器",), "register", (SHARED, "if(streaming) RegEnable(sum.io.sum"), False),
        (861, 1046, 259, 44, ("FP32 结果与异常标志寄存器",), "register", (FP, "result <= result_d"), False),
        (298, 1113, 274, 48, ("结果选择 · 溢出 / 分组 flags" if early_status else "结果选择 · 溢出 / flags",
                              "按 fmt 打包 · mask 关闭回传原 C"), "plain", (SHARED, "Mux(q.mask(lane),result(aw-1,0)"), True),
        (698, 1113, 302, 48, ("上下文状态 · 16 × 512 位", "按 ctx 提交 C / sticky flags · readData 512 位"), "register", (PE, "accum(i):=writeBack.data"), False),
        (46, 1184, 120, 32, ("seed / ctx",), "plain", (PE, "when(io.seed.valid){accum"), False),
    ]
    if parallel_leading:
        boxes.extend([
            (861, 748, 124, 34, ("正向首位搜索",), "fp", (ARITH, "wire [INDEX:0] positive_lead"), False),
            (996, 748, 124, 34, ("反向首位搜索",), "fp", (ARITH, "wire [INDEX:0] reverse_lead"), False),
            (861, 796, 259, 38, ("末端选择方向", "6 位前导零计数 · 1 位零标志"),
             "plain", (ARITH, "assign {lzc_zeroes, leading_zero_count}"), True),
        ])
    else:
        boxes.append((861, 767, 259, 60, ("51 位首位选择 / 前导零计数", "按进位与方向选块首位"),
                      "fp", (ARITH, "begin : parallel_with_carry"), False))
    if early_status:
        boxes.append((190, 448, 230, 46, ("写回状态预译码", "lane 使能 · 整数格式 · 合法性"),
                      "plain", (ALU, "val fpFlagEnable=Pipes.delay"), False))
    for x, y, w, h, lines, theme, rule, mux in boxes:
        d.box(x, y, w, h, lines, theme, rule=rule, mux=mux)
    d.text(44, 591, "第一级捕获", 13, 650)
    d.text(44, 1033, "第二级捕获", 13, 650)
    d.text(213, 798, "整数共享和", 12, 600)
    d.text(836, 862, "幅值", 11, anchor="end")
    d.text(1147, 1110, "C 反馈", 12, anchor="end")
    d.text(435, 1197, "外部状态 · flags / overflow", 11, anchor="middle")
    d.text(210, 607, "k = min(w, 24)，w 为不含扩展位的乘数容量", 11, color="#665b56")
    evidence = "共享实例、寄存器与连线已对照 N7 网表" if mapped else "RTL 阶段 · 按源码布局"
    d.text(40, 1238, "单 lane 的算术分组 · " + evidence, 11, color="#665b56")


def legend(d):
    group = d.add(d.root, "g", id="pe-legend")
    d.text(1182, 92, "图例", 16, 700, group=group)
    for i, (label, theme) in enumerate((("共享算术", "arithmetic"), ("整数专用", "int"),
                                      ("浮点专用", "fp"), ("寄存器", "register"))):
        y = 118 + i*24
        fill, stroke = COLORS[theme]
        d.add(group, "rect", x=1182, y=y-10, width=16, height=11, fill=fill, stroke=stroke)
        d.text(1214, y, label, 12, group=group)
    for y, (label, kind) in zip((214, 238), (("控制", "control"), ("特殊值旁路", "bypass")), strict=True):
        d.add(group, "line", x1=1182, y1=y-4, x2=1203, y2=y-4,
              stroke=STROKES[kind], stroke_width=1.45, stroke_dasharray="5 4")
        d.text(1214, y, label, 12, group=group)


def diagram(mapped=True, source_root=ROOT):
    d = Diagram(source_root)
    main_path(d, mapped)
    legend(d)
    return d.root


def write_diagram(out, mapped, source_root=ROOT):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "pe_microarchitecture_shared.svg"
    svg = diagram(mapped, source_root)
    ET.indent(svg)
    ET.ElementTree(svg).write(path, encoding="utf-8", xml_declaration=True)
    return path


def render(snapshot, incremental, final_inputs, final_sources, out):
    primary_hash = verify(snapshot, final_inputs, final_sources)
    netlists, checksums = [snapshot/"synth.v"], [primary_hash]
    if incremental is not None:
        netlists.append(incremental/"synth.v")
        checksums.append(verify_incremental(snapshot, incremental))
    reports = audit_netlists(netlists)
    for report, checksum in zip(reports, checksums, strict=True):
        report["sha256"] = checksum
    path = write_diagram(out, mapped=True)
    (out/"pe_microarchitecture_netlist_audit.json").write_text(json.dumps(
        dict(scope="streaming_f2_pe", source_level="rtl_with_mapped_connectivity", mappings=reports),
        ensure_ascii=False, indent=2)+"\n")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    art = ROOT / "artifacts/shared_arithmetic/int64_core_removal"
    parser.add_argument("--snapshot", type=Path, default=art / "candidate/physical/pe1_streaming/synth")
    parser.add_argument("--incremental", type=Path)
    parser.add_argument("--final-inputs", type=Path, default=ROOT / ".build/gemm_2_8x8_int64_removed_vcs/inputs")
    parser.add_argument("--final-sources", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=art / "deliverables")
    parser.add_argument("--rtl-only", action="store_true", help="render directly from RTL anchors before synthesis")
    args = parser.parse_args()
    if args.rtl_only:
        print(write_diagram(args.out, mapped=False, source_root=args.final_sources.resolve()))
    else:
        incremental = args.incremental.resolve() if args.incremental else None
        print(render(args.snapshot.resolve(), incremental, args.final_inputs.resolve(), args.final_sources.resolve(), args.out))
