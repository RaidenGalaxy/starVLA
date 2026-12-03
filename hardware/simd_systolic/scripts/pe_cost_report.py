#!/usr/bin/env python3
"""Assemble verified PE throughput and post-DC cost results."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

from pe_cost_variants import ARCHIVE, PE, VARIANTS
from pe_dc_cost import SCOPES, mapped_modules
from simd_eval.technology import digest
from synopsys import require_equivalence
from vcs_backend import ports

LABELS = {
    "original_11": "原始独立 11 格式", "independent_f2_9": "独立 F2 九格式",
    "shared_f2_9": "共享 F2 九格式", "four_stage_norm": "四级共享九格式",
    "int_only": "四级仅 INT", "fp_only": "四级仅 FP",
}
OWNERS = {
    "int_dedicated": "INT 专用", "fp_dedicated": "FP 专用",
    "shared_arithmetic": "共用算术", "reuse_control": "复用选择与控制",
    "general": "PE 通用", "unresolved": "归属未确认",
}
HEAD = ("叶级标准单元", "NAND2 GE", "MOS 晶体管", "面积（µm²）")


def load(path):
    data = json.loads(path.read_text())
    if not data.get("passed"):
        raise ValueError(f"Verification missing or failed: {path}")
    return data


def recipe(snapshot):
    tcl = (snapshot / "synthesis.tcl").read_text()
    log = (snapshot / "synthesis.log").read_text()
    version = re.search(r"(?m)^\s*Version (\S+)", log)
    return dict(version=version[1] if version else None,
                cores=int(re.search(r"(?m)^set_host_options -max_cores (\d+)", tcl)[1]),
                compile=re.search(r"(?m)^compile_ultra.*", tcl)[0],
                constraints=digest(snapshot / "flow_inputs/tsmc7_constraints.tcl"))


def compare(cost, source, target):
    a, b = cost[source]["total"], cost[target]["total"]
    return dict(source=source, target=target,
                delta={k: b[k] - a[k] for k in a},
                percent={k: (b[k] / a[k] - 1) * 100 if a[k] else None for k in a})


def row(label, v):
    return [label, f"{v.get('instances', 0):,}", f"{v.get('nand2_ge', 0):,.2f}",
            f"{v.get('mos_transistors', 0):,}", f"{v.get('area_um2', 0):,.2f}"]


def table(head, rows):
    return ["| " + " | ".join(head) + " |",
            "| " + " | ".join(["---"] + ["---:"] * (len(head) - 1)) + " |",
            *["| " + " | ".join(r) + " |" for r in rows]]


def audit(out, snapshots, cost):
    recipes = {label: recipe(path) for label, path in snapshots.items()}
    if len({(j["library_identity"], j["library"]["db_sha256"],
             j["library"]["spice_archive_sha256"]) for j in cost.values()}) != 1:
        raise ValueError("Controlled study uses more than one library identity")
    if len({tuple(recipes[label].items()) for label in LABELS if label != "original_11"}) != 1:
        raise ValueError(f"Controlled DC recipe differs: {recipes}")
    if cost["independent_f2_9"]["formats"] != cost["shared_f2_9"]["formats"]:
        raise ValueError("The F2 controls have different formats")
    if ((snapshots["independent_f2_9"] / "inputs/SimdPE.sv").read_bytes()
            != (snapshots["shared_f2_9"] / "inputs/SimdPE.sv").read_bytes()):
        raise ValueError("The F2 controls must use the exact same PE shell")
    reference_ports = set(ports(snapshots["four_stage_norm"] / "inputs/SimdPE.sv", "SimdPE"))
    for label in ("int_only", "fp_only"):
        if set(ports(snapshots[label] / "inputs/SimdPE.sv", "SimdPE")) != reference_ports:
            raise ValueError(f"{label}: top-level control pin shape differs")
    proofs = {}
    for label in ("four_stage_norm", *VARIANTS):
        synth = snapshots[label]
        formal = synth.parent / "formal"
        require_equivalence(formal, synth)
        proofs[label] = {"formality": str(formal / "evidence.json")}
        for mode in ("rtl", "gls"):
            folder = out / f"current_{mode}" if label == "four_stage_norm" else out / label / mode
            path = folder / "throughput.json"
            run = load(path)
            if run["rtl_sha256"] != cost[label]["rtl_sha256"]:
                raise ValueError(f"{label}: cost and simulation RTL differ")
            if mode == "gls" and run["mapped_netlist_sha256"] != cost[label]["netlist_sha256"]:
                raise ValueError(f"{label}: cost and simulation netlist differ")
            proofs[label][mode] = str(path)
    rtl, gls = (load(out / f"current_{mode}/throughput.json") for mode in ("rtl", "gls"))
    if rtl["stimuli_sha256"] != gls["stimuli_sha256"] or rtl["groups"] != gls["groups"]:
        raise ValueError("RTL and GLS used different schedules")
    for key in ("actual_context_readback_checked", "actual_write_select_checked", "actual_stage_valids_checked"):
        if not (rtl[key] and gls[key]):
            raise ValueError(f"Expected measured check {key}")
    return recipes, proofs, gls


def markdown(cost, changes, gls, tile, mesh, timing):
    lines = [
        "# 四级流式 PE 吞吐与 DC 开销", "", "## 吞吐与争用", "",
        "每拍进入 PE 的请求最多一个，格式随请求传递。INT/FP 在各 lane 按格式选用同一组乘积和累加单元。"
        "独立的请求可以在 E1、E2、E3、E4 同时推进。共享单元没有仲裁器和可变周期占用，阵列写回端每拍接收。", "",
        "| 阶段 | 资源 |", "| --- | --- |",
        "| E1 | C 反馈读、格式选择、16 组 Booth 乘积、CSA、块内预加、FP 分类与对齐 |",
        "| E2 | 共享进位与局部和选择、INT 结果和 FP 幅值及规格化控制捕获 |",
        "| E3 | INT 打包、FP 规格化与舍入、结果和独热写地址寄存 |",
        "| E4 | 单个上下文提交 C、更新标志、释放 pending |", "",
        f"RTL 和零延迟 DC 网表逐拍通过 {gls['cycles']:,} 拍、{gls['adjacent_format_pairs']} 种相邻格式组合，"
        f"覆盖 {gls['tracked_resets_discarded']} 笔在途复位中止、{gls['fp_exception_vectors']} 笔 FP 异常提交"
        f"和 {gls['integer_overflow_vectors']} 笔 INT 溢出提交。每一拍核对 E1–E3 有效位、E4 写选择及写后 C。"
        "E1 至 E4 相隔 3 个上升沿。同一上下文合法发射间隔至少为 4 拍。共享资源阻塞和意外提交空拍均为 0。", "",
    ]
    matched = {r["contexts"]: r for r in tile["cases"] if r["core_period_ps"] == 1000}
    lines += table(("轮转上下文", "提交间隔（拍）", "饱和稳态更新/拍", "TileSystem 反馈等待拍数",
                    "TileSystem 最终 C/计算拍"),
                   [[str(n), "/".join(map(str, gls["groups"][f"rotate_{n}"]["commit_gaps"])),
                     f"{min(n, 4)/4:.2f}", str(matched[n]["feedback_stall_cycles"]),
                     f"{matched[n]['final_vectors_per_compute_cycle']:.3f}"] for n in (1, 2, 3, 4, 16)])
    signed = "已通过" if timing["signed_1ghz"] is True else (
        "未通过" if timing["signed_1ghz"] is False else "待签核")
    lines += [
        "", f"mesh 边界插入 {mesh['input_empty_clocks']} 拍供数空缺，{mesh['injected_waves']} 笔请求全部提交。"
        "TileSystem 的 K=8 对照先预填波前队列，运行期供数空拍为 0。每个上下文完成 8 项后计作一个最终 C。"
        "实际最终 C 产出率包含反馈等待和排空。", "",
        f"四级版 1 ns 的 ssn40 布局前 setup WNS 为 {timing['worst_setup_ps']:.3f} ps，1 GHz 物理验证状态为{signed}。",
        "上述每拍结果为功能与调度验证。", "",
        "[RTL 逐拍轨迹](current_rtl/cycles.csv) · [DC 网表逐拍轨迹](current_gls/cycles.csv) · "
        "[TileSystem 最终 C 和等待计数](tile/tile_throughput.json) · [mesh 输入空缺](mesh/mesh_throughput.json)", "",
        "## 六份 DC 网表总账", "",
    ]
    lines += table(("设计", *HEAD), [row(LABELS[k], cost[k]["total"]) for k in LABELS])
    lines += [
        "", "受控比较统一 TSMC N7 TT25 库、DC 版本、8 个综合核心、1 ns 约束与保层映射选项。"
        "原始 11 格式使用冻结的 16 核综合记录。两个九格式 F2 设计使用字节相同的 PE 外围。"
        "两个单族设计沿用四级版的接口、宽度、阶段和 16 个上下文，另一族的状态输出固定为零。"
        "新对照分别通过保留格式的 RTL、零延迟门级回放和 Formality。", "",
    ]
    for key, name in (("historical_to_current", "原始独立版到四级共享版"),
                      ("f2_sharing", "同九格式 F2 的共享收益"),
                      ("pipeline", "共享 F2 到当前四级的变化")):
        d, p = changes[key]["delta"], changes[key]["percent"]
        lines.append(f"- **{name}**。叶级单元 {d['instances']:+,}（{p['instances']:+.2f}%），"
                     f"MOS {d['mos_transistors']:+,}（{p['mos_transistors']:+.2f}%），"
                     f"面积 {d['area_um2']:+,.2f} µm²（{p['area_um2']:+.2f}%），"
                     f"时序单元 {d['sequential_cells']:+,}。")
    lines += ["", "原始到当前的差额包含 64 位格式删除、通路共享、流水重切分和历史映射差异。"
              "同九格式 F2 的差额覆盖复用算术及其操作数和结果选择逻辑。", "",
              "## 原始与当前的硬件归属", ""]
    for label in ("original_11", "four_stage_norm"):
        entry = cost[label]
        lines += [f"### {LABELS[label]}", ""]
        lines += table(("归属", *HEAD),
                       [row(v, entry["ownership"].get(k, {})) for k, v in OWNERS.items()] +
                       [row("合计", entry["total"])])
        lines += [""]
    lines += [
        "INT/FP 专用按层级、命名寄存器及端口扇入归属。组合扇入在层级端口和寄存器 Q 处截止，"
        "选择逻辑单列。每个叶级单元只计一次。未确认归属计入合计。FP 前导零中仅供 FP 使用的部分计入 FP 专用。", "",
        "## 当前四级 PE 的模块账", "",
    ]
    current = cost["four_stage_norm"]
    lines += table(("模块", *HEAD), [row(k, v) for k, v in current["modules"].items()])
    lines += ["", "按捕获边沿查看时序单元。此表是同一批单元的另一种索引。", ""]
    lines += table(("寄存器边沿", *HEAD), [row(k, v) for k, v in current["register_stages"].items()])
    lines += ["", "## 继续支持另一计算族的边际开销", ""]
    lines += table(("受控差值", *HEAD), [
        row("双族减仅 INT，启用 FP", changes["add_fp"]["delta"]),
        row("双族减仅 FP，启用 INT", changes["add_int"]["delta"]),
    ])
    lines += ["", "边际差值各自包含重新映射的影响，双族合计直接取双族网表。", "",
              "## 复核方法", "",
              f"门数分别报告叶级标准单元数和由 {current['library']['ge_reference']} 的"
              f" {current['library']['ge_area_um2']} µm² 归一化的 NAND2 GE。"
              "逐实例复核 DC DDC 与门级网表的路径、型号和 Liberty 面积。"
              "按 DC 每格面积的单精度舍入重建总面积，六份网表均与 DC 报告的六位小数一致。"
              "晶体管数取同版 SPICE 的 MOS 器件实例，已用型号模型覆盖为 100%。"
              "计量边界为单 PE 的 DC 叶级映射标准单元。", "",
              "[完整 JSON](summary.json) · [对照差值 CSV](comparisons.csv) · "
              "[当前模块 CSV](cost/four_stage_norm/modules.csv) · [原始模块 CSV](cost/original_11/modules.csv) · "
              "[当前逐实例账](cost/four_stage_norm/attributed_leaves.csv.gz)", ""]
    return "\n".join(lines)


def main(out):
    snapshots = {label: SCOPES.get(label, out / label / PE / "synth") for label in LABELS}
    cost = {label: load(out / "cost" / label / "cost.json") for label in LABELS}
    recipes, verify, gls = audit(out, snapshots, cost)
    tile = load(out / "tile/tile_throughput.json")
    mesh = load(out / "mesh/mesh_throughput.json")
    hazard = ARCHIVE / "pe_four_stage/four_stage_norm/array_hazard.log"
    early_reuse = load(hazard)
    if early_reuse["rtl_sha256"] != mesh["rtl_sha256"] or not early_reuse["invalid_early_reuse_asserted"]:
        raise ValueError("Early-reuse assertion is missing for this mesh build")
    cells = mapped_modules(snapshots["four_stage_norm"] / "synth.v")["SimdAlu"].cells.values()
    resources = {prefix: sum(ref.startswith(prefix) for ref, _ in cells)
                 for prefix in ("SimdSharedProduct", "SimdSharedAccumulate", "SimdSharedFp32")}
    if set(resources.values()) != {16}:
        raise ValueError("Unexpected physical lane resource count")
    status = ARCHIVE / "pe_four_stage/backend_status.json"
    status_raw = status.read_bytes()
    timing = json.loads(status_raw)["variants"]["four_stage_norm"]
    changes = {name: compare(cost, a, b) for name, a, b in (
        ("historical_to_current", "original_11", "four_stage_norm"),
        ("f2_sharing", "independent_f2_9", "shared_f2_9"),
        ("pipeline", "shared_f2_9", "four_stage_norm"),
        ("add_fp", "int_only", "four_stage_norm"),
        ("add_int", "fp_only", "four_stage_norm"),
    )}
    result = dict(passed=True, measured_costs=cost, comparisons=changes, recipes=recipes,
                  verification=verify, throughput=gls, tile=tile, mesh=mesh, lane_resources=resources,
                  early_reuse_evidence=str(hazard), early_reuse_sha256=digest(hazard),
                  timing_status_readback=timing, timing_status_sha256=hashlib.sha256(status_raw).hexdigest())
    (out / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    with (out / "comparisons.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("comparison", "from", "to", "metric", "delta", "percent"))
        for name, delta in changes.items():
            writer.writerows((name, delta["source"], delta["target"], k, delta["delta"][k], delta["percent"][k])
                             for k in delta["delta"])
    report = out / "report.md"
    report.write_text(markdown(cost, changes, gls, tile, mesh, timing))
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    main(parser.parse_args().out.resolve())
