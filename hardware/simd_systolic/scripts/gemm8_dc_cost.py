#!/usr/bin/env python3
"""Reconcile 8x8 mapped hierarchy, per-PE ownership, SRAM and DC power."""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import replace
from decimal import Decimal
from functools import cache
import json
from pathlib import Path
import re
import struct
import tempfile

from pe_dc_cost import NAND2, mapped_modules, rows_for, technology
from pe_cost_variants import ARCHIVE, ROOT
from synopsys import authenticate, digest, local_manifest, require_equivalence, require_stage

FINAL = ARCHIVE / "pe_four_stage/four_stage_norm/recovery_20261202/gemm8_bounded/gemm8/synth"
F2 = ARCHIVE / "int64_core_removal/candidate/physical/gemm8/synth"
STUDY = ARCHIVE / "pe_cost_throughput"
TOP = "GemmSystem"
PE_REF = "SIMD_NATIVE_SimdPE"
MODULE = re.compile(r"^module\s+(\w+)\s*\(")
INSTANCE = re.compile(r"^\s+([A-Za-z_$][\w$]*)\s+([A-Za-z_$][\w$]*)\s*\(")
OWNERS = {"int_dedicated": "INT 专用", "fp_dedicated": "FP 专用",
          "shared_arithmetic": "共用算术", "reuse_control": "复用选择与控制",
          "general": "通用控制与状态", "unresolved": "归属未确认"}
MEASURES = ("standard_cells", "combinational_cells", "sequential_cells", "sram_macros",
            "nand2_ge", "logic_mos", "sram_mos", "mos", "area_um2")


def sram_model(manifest):
    spec = manifest["sram"]
    native = spec["native"]
    lib = authenticate(spec["corners"]["tt25"]["liberty"])
    path = lib.parents[1] / "SPICE" / f"{native.lower()}.spi"
    text = re.sub(r"\n[ \t]*\+[ \t]*", " ", path.read_text())
    definitions = {}
    defaults = {}
    active = None

    def bindings(line):
        return {k.lower(): v.lower() for k, v in re.findall(r"(?i)\b(\w+)\s*=\s*([^\s]+)", line)}

    for line in text.splitlines():
        entry = line.split()
        if not entry:
            continue
        tag = entry[0].lower()
        if tag == ".subckt":
            active = entry[1].lower()
            if active in definitions:
                raise ValueError(f"Duplicate SRAM subcircuit: {active}")
            definitions[active] = []
            defaults[active] = bindings(line)
        elif tag == ".ends":
            active = None
        elif active and tag[0] in "mx":
            position = re.split(r"(?i)\s+(?:params:|\w+\s*=)", line.strip(), maxsplit=1)[0]
            child = position.split()[-1].lower() if tag[0] == "x" else None
            definitions[active].append((child, bindings(line)))

    def resolve(value, env):
        if value in env:
            return env[value]
        return value

    @cache
    def count(ref, overrides):
        env = defaults[ref] | dict(overrides)
        total = 0
        for child, params in definitions[ref]:
            current = {k: resolve(v, env) for k, v in params.items()}
            mult = int(current.pop("m", "1"))
            total += mult * (count(child, tuple(sorted(current.items()))) if child else 1)
        return total

    area = Decimal(re.search(r"(?m)^\s*area\s*:\s*([\d.]+)\s*;", lib.read_text())[1])
    mos = count(native.lower(), ())
    if mos < 6 * spec["depth"] * spec["width"] or area <= 0:
        raise ValueError("Native SRAM model has inconsistent bit capacity or area")
    return native, area, mos, dict(liberty_sha256=digest(lib), schematic_sha256=digest(path),
                                  schematic_mos_per_macro=mos, area_per_macro_um2=float(area),
                                  bit_capacity_per_macro=spec["depth"] * spec["width"])


def structural_inventory(path):
    """Collect definition-local instance multiplicities without flat expansion."""
    modules = {}
    ports = defaultdict(dict)
    owner = None
    walkable = {TOP, "TileSystem", "SystolicArray"}
    with path.open() as stream:
        for line in stream:
            declaration = line.lstrip()
            if declaration.startswith("module "):
                owner = MODULE.match(declaration)[1]
                if owner in modules:
                    raise ValueError(f"Duplicate Verilog module {owner}")
                modules[owner] = Counter()
            elif declaration.startswith("endmodule"):
                owner = None
            elif owner and (inst := INSTANCE.match(line)):
                ref, name = inst.groups()
                modules[owner][ref] += 1
                if owner in walkable:
                    if name in ports[owner]:
                        raise ValueError(f"Duplicate instance {owner}/{name}")
                    ports[owner][name] = ref
    return modules, ports


def histograms(definitions, masters, macro):
    @cache
    def count(ref):
        if ref in masters or ref == macro:
            return Counter({ref: 1})
        if ref not in definitions:
            raise ValueError(f"Unmapped or unrecognized master {ref}")
        total = Counter()
        for kind, n in definitions[ref].items():
            total.update({leaf: k * n for leaf, k in count(kind).items()})
        return total
    return count


def semantic_histograms(path, ref, definitions, masters, label):
    wanted = set()

    def register(n):
        if n not in wanted and n in definitions:
            wanted.add(n)
            for child in definitions[n]:
                register(child)
    register(ref)

    with tempfile.TemporaryDirectory() as tmp:
        subset = Path(tmp) / "subset.v"
        with path.open() as source, subset.open("w") as dest:
            keep = False
            for line in source:
                declaration = line.lstrip()
                if declaration.startswith("module "):
                    keep = MODULE.match(declaration)[1] in wanted
                if keep:
                    dest.write(line)
                if declaration.startswith("endmodule"):
                    keep = False
        parsed = mapped_modules(subset)

    if set(parsed) != wanted:
        raise ValueError(f"Missing detail for {ref}")
    def normalized(name):
        if name == ref and ref != PE_REF:
            return "SimdAlu"
        return name.removeprefix("SIMD_NATIVE_")

    modules = {}
    for name, module in parsed.items():
        new = normalized(name)
        if new in modules:
            raise ValueError(f"Ambiguous normalized reference {new}")
        modules[new] = replace(module, name=new, cells={
            k: (normalized(kind), pins) for k, (kind, pins) in module.cells.items()
        })
    owners, blocks = defaultdict(Counter), defaultdict(Counter)
    for _, master, _, owner, block, _, _ in rows_for(modules, masters, label, root=normalized(ref)):
        owners[owner][master] += 1
        blocks[block][master] += 1
    return owners, blocks


def power_report(path):
    text = path.read_text()
    units = {"W": 1000.0, "mW": 1.0, "uW": 0.001, "nW": 0.000001}

    def get(label):
        number, unit = re.search(rf"(?m)^\s*{re.escape(label)}\s*=\s*([\d.eE+-]+)\s+(\w+)", text).groups()
        return float(number) * units[unit]

    groups = {}
    for m in re.finditer(r"(?m)^\s*(\w+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+"
                         r"([\d.eE+-]+)\s+\(\s*([\d.]+)%\)", text):
        name = m[1]
        if name not in {"memory", "clock_network", "register", "combinational",
                        "sequential", "black_box", "io_pad"}:
            continue
        groups[name] = dict(internal_mw=float(m[2]), switching_mw=float(m[3]),
                            leakage_mw=float(m[4]) / 1e6, total_mw=float(m[5]), percent=float(m[6]))
    grouped_total = re.search(r"(?m)^Total\s+[\d.eE+-]+ mW.*?([\d.eE+-]+) mW\s*$", text)
    if set(groups) != {"memory", "clock_network", "register", "combinational",
                       "sequential", "black_box", "io_pad"} or not grouped_total:
        raise ValueError("DC report is missing grouped power")
    return dict(internal_mw=get("Cell Internal Power"), switching_mw=get("Net Switching Power"),
                dynamic_mw=get("Total Dynamic Power"), leakage_mw=get("Cell Leakage Power"),
                grouped_total_mw=float(grouped_total[1]), groups=groups,
                default_activity_warnings=sorted(set(re.findall(r"\bPWR-(?:414|415|428)\b", text))),
                report_sha256=digest(path))


def read_design(snapshot, label, masters, macro, macro_area, macro_mos, library, require_formal):
    identity = json.loads((snapshot / "build_identity.json").read_text())
    synthesis = require_stage(snapshot / "synthesis.json")
    if require_formal:
        require_equivalence(snapshot.parent / "formal", snapshot)
    if (identity["scope"], identity["rows"], identity["cols"]) != ("gemm", 8, 8):
        raise ValueError("Expected the full 8x8 DC scope")
    path = snapshot / "synth.v"
    if synthesis["outputs"][str(path)] != digest(path):
        raise ValueError("DC receipt and netlist differ")
    defs, hierarchy = structural_inventory(path)
    count = histograms(defs, masters, macro)
    top = count(TOP)
    mesh = count("SystolicArray")
    pe = count(PE_REF)
    sites = {name for name, ref in hierarchy["SystolicArray"].items() if ref == PE_REF}
    if sites != {f"pes_{i}_{j}" for i in range(8) for j in range(8)}:
        raise ValueError(f"Incorrect PE placement sites: {sites}")

    def stats(hist):
        count_macros = hist.get(macro, 0)
        std = {k: n for k, n in hist.items() if k != macro and n}
        if any(masters[k].mos < 0 for k in std):
            raise ValueError(f"Missing vendor SPICE model(s): {[k for k in std if masters[k].mos < 0]}")
        instances = sum(std.values())
        seq = sum(n for k, n in std.items() if masters[k].sequential)
        logic_mos = sum(n * masters[k].mos for k, n in std.items())
        area = sum((n * masters[k].area for k, n in std.items()), Decimal(0))
        sram_area = count_macros * macro_area
        return dict(standard_cells=instances, combinational_cells=instances-seq, sequential_cells=seq,
                    sram_macros=count_macros, nand2_ge=float(area/masters[NAND2].area),
                    logic_mos=logic_mos, sram_mos=count_macros*macro_mos,
                    mos=logic_mos+count_macros*macro_mos, area_um2=float(area+sram_area))

    def scaled(base):
        return stats(Counter({k: v * len(sites) for k, v in base.items()}))

    def semantic(ref):
        owners, blocks = semantic_histograms(path, ref, defs, masters, label)
        if sum(owners.values(), Counter()) != count(ref) or sum(blocks.values(), Counter()) != count(ref):
            raise ValueError(f"Semantic partition and DC structural references disagree for {ref}")
        return owners, blocks

    pe_owners, pe_blocks = semantic(PE_REF)
    aux_ref = hierarchy["TileSystem"]["auxiliary"]
    aux_owners, _ = semantic(aux_ref)
    pe_array = Counter({k: v * len(sites) for k, v in pe.items()})
    layout = {}
    for owner, skip in ((TOP, "tile"), ("TileSystem", "array")):
        instances = hierarchy[owner]
        layout[f"{owner}/local"] = stats(Counter({k:n for k,n in defs[owner].items() if k in masters}))
        for name, ref in instances.items():
            if name != skip and ref in defs:
                block_static = count(ref).copy()
                block_static.pop(macro, None)
                layout[f"{owner}/{name}"] = stats(block_static)
    layout["SystolicArray/surroundings"] = stats(mesh - pe_array)
    layout["SystolicArray/64_PEs"] = stats(pe_array)
    layout["GemmSystem/16_SRAM_macros"] = stats(Counter({macro: top[macro]}))

    def verify_sum(values, total):
        for key in MEASURES:
            if abs(sum(m[key] for m in values) - total[key]) > 1e-6:
                raise ValueError(f"Partition does not reconcile {key}")
    area_path = snapshot / "area.rpt"
    area_text = area_path.read_text()
    exact_dc = Decimal(re.search(r"(?m)^Total cell area:\s+(\d+\.\d+)", area_text)[1])
    def area32(value):
        return Decimal.from_float(struct.unpack("f", struct.pack("f", float(value)))[0])

    reproduced = sum(n * area32(macro_area if k == macro else masters[k].area) for k, n in top.items())
    if abs(exact_dc - reproduced) > Decimal("0.000001"):
        raise ValueError(f"DC area mismatch {exact_dc} vs {reproduced}")
    dc_total = stats(top)
    for name, key in (("combinational cells", "combinational_cells"), ("sequential cells", "sequential_cells"),
                      ("macros/black boxes", "sram_macros")):
        observed = int(re.search(rf"(?m)^Number of {name}:\s+(\d+)", area_text)[1])
        if dc_total[key] != observed:
            raise ValueError(f"DC leaf count mismatch {key}: {dc_total[key]} vs {observed}")
    verify_sum(layout.values(), dc_total)
    power = power_report(snapshot / "power.rpt")
    return dict(
        total=dc_total, dc_area_um2=float(exact_dc), dc_reproduced_area_um2=float(reproduced),
        mesh=stats(mesh), pe64=stats(pe_array), pe_one=stats(pe), mesh_non_pe=stats(mesh - pe_array),
        outside_mesh=stats(top - mesh), full_non_pe=stats(top - pe_array),
        pe_owner={name: scaled(h) for name, h in sorted(pe_owners.items())},
        pe_blocks={name: scaled(h) for name, h in sorted(pe_blocks.items())},
        aux_owner={name: stats(h) for name, h in sorted(aux_owners.items())},
        aux_cost=stats(count(aux_ref)), modules=layout, used_masters=dict(sorted(top.items())),
        dc_power=power, pe_sites=sorted(sites), formats=identity["formats"],
        sram_bank_counts=identity["native_macro_counts"], rtl_sha256=identity["rtl_sha256"],
        netlist_sha256=digest(path), area_report_sha256=digest(area_path),
        library_identity=identity["library_identity"], stdcell_views=library,
    )


def standard_pe(values, n):
    return dict(standard_cells=values["instances"]*n, combinational_cells=values["combinational_cells"]*n,
                sequential_cells=values["sequential_cells"]*n, sram_macros=0,
                nand2_ge=values["nand2_ge"]*n, logic_mos=values["mos_transistors"]*n, sram_mos=0,
                mos=values["mos_transistors"]*n, area_um2=values["area_um2"]*n)


def combine(a, b, sign=1):
    return {k: a[k] + sign*b[k] for k in MEASURES}


def baseline_projections(current, f2, study):
    result = {}
    for label, base in (("original_11", current), ("independent_f2_9", f2),
                        ("int_only", current), ("fp_only", current)):
        evidence = study / "cost" / label / "cost.json"
        pe = json.loads(evidence.read_text())
        if not pe["passed"] or not pe["full_leaf_mos_coverage"] or pe["library_identity"] != current["library_identity"]:
            raise ValueError(f"Unqualified single-PE control: {label}")
        pe64 = standard_pe(pe["total"], 64)
        result[label] = dict(
            scope="counterfactual physical accounting with fixed measured surrounding logic",
            reference_shell="shared_f2_9" if label == "independent_f2_9" else "four_stage_norm",
            pe64=pe64, mesh=combine(base["mesh_non_pe"], pe64),
            system=combine(base["full_non_pe"], pe64),
            pe_owners={owner: standard_pe(value, 64) for owner, value in pe["ownership"].items()},
            source_pe_evidence_sha256=digest(evidence),
        )
    return result


def table(label, values):
    return (f"| {label} | {values['standard_cells']:,} | {values['nand2_ge']:,.2f} | "
            f"{values['mos']:,} | {values['area_um2']:,.2f} |")


HEADER = ["| 项目 | 标准单元 | 标准单元 NAND2 GE | MOS | 面积（µm²） |",
          "| --- | ---: | ---: | ---: | ---: |"]


def write_reports(out, data):
    cur, f2, estimates = (data[k] for k in ("current", "shared_f2", "controls"))
    memory = cur["modules"]["GemmSystem/16_SRAM_macros"]
    power = cur["dc_power"]
    baseline, linked = estimates["original_11"], estimates["independent_f2_9"]
    equivalent = combine(linked["system"], f2["total"], -1)
    zero = dict.fromkeys(MEASURES, 0)
    system_owners = {k: combine(cur["pe_owner"].get(k, zero), cur["aux_owner"].get(k, zero))
                     for k in OWNERS}
    system_owners["other_logic"] = combine(combine(cur["full_non_pe"], cur["aux_cost"], -1), memory, -1)
    system_owners["sram"] = memory
    for key in MEASURES:
        if abs(sum(x[key] for x in system_owners.values()) - cur["total"][key]) > 1e-6:
            raise ValueError(f"Full-system ownership does not add up for {key}")
    data["system_ownership"] = system_owners
    other_owners = {"other_logic": "互连、调度、DMA、输出转换等外围", "sram": "SRAM 宏"}
    mesh_delta = combine(cur["mesh"], f2["mesh"], -1)
    system_delta = combine(cur["total"], f2["total"], -1)
    lines = [
        "# GEMM8 的 DC 面积、晶体管与功耗", "",
        "统计边界分为 64 颗 PE、完整 SystolicArray mesh，以及含 TileSystem、辅助 ALU、DMA、"
        "调度和 16 个 SRAM 宏的 GemmSystem。GEMM8 使用已通过 Formality 的 DC 映射网表。"
        "逐模块统计实际实例数，再按层级乘以各子模块的实例次数。每个用于归属的 PE 算术模块来自整阵列网表。", "",
        "## 当前映射结构", "", *HEADER,
        *[table(title, values) for title, values in (
            ("64 颗 PE", cur["pe64"]), ("阵列互连、计数与其他 mesh 逻辑", cur["mesh_non_pe"]),
            ("完整 SystolicArray", cur["mesh"]), ("外围逻辑（含辅助 ALU 与 DMA，不含 SRAM）", combine(cur["outside_mesh"], memory, -1)),
            ("16 个 SRAM 宏", memory), ("完整 GemmSystem", cur["total"]))], "",
        f"完整 GEMM8 合计 {cur['dc_area_um2']:,.6f} µm²（DC）。SRAM 原理图按层级展开，"
        f"累计 {memory['sram_mos']:,} 个 MOS。其余 {cur['total']['logic_mos']:,} 个 MOS 按同版本标准单元 SPICE 计数。"
        f"表中为 Liberty 十进制面积。重建 DC 所用的单精度后，差值对应 "
        f"{cur['dc_area_um2'] - cur['total']['area_um2']:.4f} µm²，且六位小数的 DC 面积和叶级计数均对账。", "",
        "## 64 颗 PE 的 INT、FP 与共享归属", "", *HEADER,
        *[table(name, cur["pe_owner"][key]) for key, name in OWNERS.items()], "",
        "## 辅助 ALU 的独立账", "", *HEADER,
        *[table(name, cur["aux_owner"][key]) for key, name in OWNERS.items() if key in cur["aux_owner"]],
        table("辅助 ALU 合计", cur["aux_cost"]), "",
        "## 完整 GEMM8 的汇总归属", "",
        "INT、FP 和共有算术行包含 64 颗 PE 与辅助 ALU 两部分。其余外围保留物理层级归属。", "",
        *HEADER,
        *[table(name, system_owners[key]) for key, name in (OWNERS | other_owners).items()],
        table("完整 GEMM8 合计", cur["total"]), "",
        "## 原始独立版与等格式对照", "", *HEADER,
        table("原始独立 11 格式，64 颗冻结 PE 成本合计", baseline["pe64"]),
        table("九格式独立 F2，64 颗对照 PE 成本合计", linked["pe64"]),
        table("九格式共享 F2，64 颗实际映射 PE 合计", f2["pe64"]),
        table("四级共享版，64 颗实际映射 PE 合计", cur["pe64"]), "",
        "归档的原始独立版、九格式独立版和两个单族版均有单 PE DC 账。整阵列反事实账在相应的"
        "实际映射外围上，以 64 颗对照 PE 的面积及晶体管数替入。原始独立版的档案范围是单 PE，"
        "其合计用于面积和晶体管对照，独立整阵列的实际映射与功耗仍待取得。九格式 F2 使用共同的 F2 外围成本。", "",
        *HEADER,
        table("原始独立 11 格式，冻结 PE 换入当前外围的会计对照", baseline["system"]),
        table("九格式独立 F2，换入已映射 F2 外围的会计对照", linked["system"]),
        table("九格式共享 F2，完整 GEMM8 实际 DC", f2["total"]),
        table("四级共享，完整 GEMM8 实际 DC", cur["total"]), "",
        f"固定九格式 F2 外围时，从独立 PE 换成共享 PE 可节约 {equivalent['area_um2']:,.2f} µm²、"
        f"{equivalent['mos']:,} 个 MOS 和 {equivalent['standard_cells']:,} 个标准单元。", "",
        f"两个共享版本的实际映射相比，四级版 mesh 面积变化 {mesh_delta['area_um2']:+,.2f} µm²，"
        f"完整 GEMM8 面积变化 {system_delta['area_um2']:+,.2f} µm²。"
        "比较同时跨越流水切分和整机 DC 映射策略。", "",
        "### 原始独立 PE 与当前单族边际成本", "", *HEADER,
        *[table(f"原始独立 64 颗 PE · {name}", baseline["pe_owners"][key])
          for key, name in OWNERS.items() if key in baseline["pe_owners"]],
        table("当前四级 PE 阵列从仅 INT 加入 FP", combine(cur["pe64"], estimates["int_only"]["pe64"], -1)),
        table("当前四级 PE 阵列从仅 FP 加入 INT", combine(cur["pe64"], estimates["fp_only"]["pe64"], -1)), "",
        "## DC 功耗估计", "",
        f"当前四级版报告头给出动态功耗 **{power['dynamic_mw']:,.1f} mW**，泄漏 **{power['leakage_mw']:.4f} mW**。"
        f"分组表合计另列 {power['grouped_total_mw']:,.1f} mW，其时钟组占 {power['groups']['clock_network']['percent']:.2f}%，"
        f"memory 组为 {power['groups']['memory']['total_mw']:.4f} mW。", "",
        f"九格式共享 F2 的 DC 报告头为动态 {f2['dc_power']['dynamic_mw']:,.1f} mW，"
        f"泄漏 {f2['dc_power']['leakage_mw']:.4f} mW。两份报告的综合策略及默认活动传播可能不同。"
        "当前报告使用 TT25、0.75 V 和默认活动传播，主输入、时序单元输出及黑盒输出均有未标注警告。"
        "DC 分组表和报告头保留各自的工具数值，INT、FP 和共享 datapath 的运行功耗需要匹配负载的活动记录。", "",
        "[账目与证据 JSON](summary.json) · [实际模块 CSV](modules.csv) · [PE 归属 CSV](pe_ownership.csv) · "
        "[整机归属 CSV](system_ownership.csv) · [同壳对照 CSV](comparison.csv)", "",
    ]
    (out / "report.md").write_text("\n".join(lines))
    (out / "summary.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tables = {
        "modules.csv": cur["modules"],
        "pe_ownership.csv": cur["pe_owner"],
        "pe_modules.csv": cur["pe_blocks"],
        "aux_ownership.csv": cur["aux_owner"],
        "system_ownership.csv": system_owners,
        "comparison.csv": {
            **{f"projection/{k}/{s}": v[s] for k, v in estimates.items() for s in ("pe64", "mesh", "system")},
            **{f"mapped/{k}/{s}": v[s] for k,v in (("current", cur),("shared_f2", f2))
               for s in ("pe64","mesh","total")},
        },
    }
    for filename, values in tables.items():
        with (out / filename).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=("scope", *MEASURES))
            writer.writeheader()
            writer.writerows(dict(scope=k, **value) for k, value in values.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=FINAL)
    parser.add_argument("--shared-f2", type=Path, default=F2)
    parser.add_argument("--pe-study", type=Path, default=STUDY)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    _, masters, library = technology()
    name, area, mos, sram = sram_model(local_manifest())
    current = read_design(args.snapshot.resolve(), "four_stage_norm", masters, name, area, mos, library, True)
    f2 = read_design(args.shared_f2.resolve(), "shared_f2_9", masters, name, area, mos, library, False)
    if current["library_identity"] != f2["library_identity"] or current["formats"] != f2["formats"]:
        raise ValueError("Mapped array references differ in library or format set")
    controls = baseline_projections(current, f2, args.pe_study.resolve())
    args.out.mkdir(parents=True, exist_ok=True)
    write_reports(args.out.resolve(), dict(passed=True, current=current, shared_f2=f2, controls=controls, sram=sram))
    print(args.out / "report.md")


if __name__ == "__main__":
    main()
