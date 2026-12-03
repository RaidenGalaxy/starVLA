#!/usr/bin/env python3
"""Audit mapped SimdPE leaf counts, area, and vendor-model MOS counts."""
import argparse
import collections
import csv
import gzip
import json
import re
import struct
import tarfile
from dataclasses import dataclass
from decimal import Decimal
from functools import cache
from pathlib import Path

from pe_cost_variants import CURRENT, ORIGINAL, PE, ROOT, SHARED_F2, VARIANTS
from synopsys import authenticate, digest, invoke, local_manifest, q, require_stage

NAND2 = "ND2D1BWP240H8P57PDLVT"
NUMERIC = r"[-+0-9.eE]+"
ID = r"[A-Za-z_$][\w$]*"
BIT = rf"{ID}(?:\[\d+(?::\d+)?\])?"
TOKEN = re.compile(rf"\d+'[bhd][0-9a-fxz]+|{BIT}", re.I)
CONNECTION = re.compile(rf"\.({ID})\s*\(([^()]*)\)")
INSTANCE = re.compile(rf"^\s*({ID})\s+({ID})\s*\((.*)\)\s*$", re.S)
REG_D_INPUTS = {"D", "D0", "D1", "DI", "SI", "SE", "E", "RN", "SN", "RESET", "SET"}
SCOPES = {"original_11": ORIGINAL / PE / "synth",
          "shared_f2_9": SHARED_F2 / PE / "synth",
          "four_stage_norm": CURRENT / PE / "synth"}
VIEWS = ("instances", "combinational_cells", "sequential_cells",
         "buffers_inverters", "tie_cells", "mos_transistors", "area_um2", "nand2_ge")


@dataclass(frozen=True)
class Master:
    area: Decimal
    pin_directions: dict
    sequential: bool
    buf_inv: bool
    tie: bool
    mos: int


def technology():
    manifest = local_manifest()
    corner = manifest["standard_cells"]["corners"]["tt25"]
    liberty, db = (authenticate(corner[k]) for k in ("liberty", "db"))
    delivery = Path(manifest["standard_cells"]["delivery"])
    archives = list(delivery.glob("*_130a_spi.tar.gz"))
    if len(archives) != 1:
        raise ValueError("Expected one SPICE delivery from the same standard-cell release")
    archive, = archives
    device = {}
    with tarfile.open(archive, "r:gz") as tar:
        member, = [m for m in tar.getmembers() if m.isfile() and m.name.endswith(".spi")]
        name = None
        with tar.extractfile(member) as source:
            # Reassemble SPICE continuations before reading multiplicity.
            raw = re.sub(r"\n[ \t]*\+[ \t]*", " ", source.read().decode())
        for line in raw.splitlines():
            fields = line.split()
            if not fields:
                continue
            tag = fields[0].upper()
            if tag == ".SUBCKT":
                name = fields[1].upper()
                if name in device:
                    raise ValueError(f"Duplicate MOS model {name}")
                device[name] = []
            elif tag == ".ENDS":
                name = None
            elif name and tag[0] in "MX":
                factor = re.search(r"(?i)\bm\s*=\s*(\d+)\b", line)
                mult = int(factor[1]) if factor else 1
                if tag.startswith("M"):
                    device[name].append((None, mult))
                else:
                    positional = [f for f in fields[1:] if "=" not in f and f.upper() != "PARAMS:"]
                    device[name].append((positional[-1].upper(), mult))

    @cache
    def mos_for(name):
        return sum(mult * (mos_for(child) if child else 1) for child, mult in device[name])

    with gzip.open(liberty, "rt") as stream:
        raw = stream.read()
    cells = re.split(rf"(?m)^\s*cell\s*\(\s*({ID})\s*\)\s*{{", raw)
    masters = {}
    for name, block in zip(cells[1::2], cells[2::2]):
        area = Decimal(re.search(rf"\barea\s*:\s*({NUMERIC})\s*;", block)[1])
        pins = re.split(rf"(?m)^\s*pin\s*\(\s*({ID})\s*\)\s*{{", block)
        dirs = {pin: re.search(r'\bdirection\s*:\s*"?(\w+)"?\s*;', p)[1]
                for pin, p in zip(pins[1::2], pins[2::2])}
        masters[name] = Master(area, dirs, bool(re.search(r"(?m)^\s*(?:ff|latch)\s*\(", block)),
                               name.startswith(("BUF", "INV")), name.startswith(("TIE", "TIEL", "TIEH")),
                               mos_for(name.upper()) if name.upper() in device else -1)
    if NAND2 not in masters or masters[NAND2].mos != 4:
        raise ValueError("NAND2 cross-view audit failed")
    return db, masters, dict(liberty_sha256=digest(liberty), db_sha256=digest(db),
                             spice_archive_sha256=digest(archive), spice_member=Path(member.name).name,
                             ge_reference=NAND2, ge_area_um2=str(masters[NAND2].area),
                             mos_unit="MOS instances in the vendor schematic model, including M multiplicity")


@dataclass
class Module:
    name: str
    widths: dict
    inputs: list
    outputs: list
    cells: dict
    assigns: list

    def signals(self, value):
        for match in TOKEN.finditer(value):
            item = match[0]
            if "'" in item:
                continue
            if "[" in item:
                base, index = item[:-1].split("[")
                if ":" in index:
                    left, right = map(int, index.split(":"))
                    yield from bits(base, left, right)
                else:
                    yield item
            elif item in self.widths:
                yield from bits(item, *self.widths[item])
            else:
                yield item


def bits(name, left, right):
    step = -1 if left > right else 1
    return [f"{name}[{n}]" for n in range(left, right + step, step)]


def mapped_modules(path):
    result = {}
    text = re.sub(r"/\*.*?\*/|//[^\n]*", "", path.read_text(), flags=re.S)
    for match in re.finditer(rf"\bmodule\s+({ID})\s*\([^;]*\);(.*?)\bendmodule\b", text, re.S):
        name = match[1]
        module = Module(name, {}, [], [], {}, [])
        for statement in match[2].split(";"):
            statement = statement.strip()
            if not statement:
                continue
            decl = re.fullmatch(r"(input|output|inout|wire|tri)\s+(?:\[(\d+):(\d+)\]\s*)?(.*)", statement, re.S)
            if decl:
                ports = [v.strip() for v in decl[4].split(",")]
                if decl[2]:
                    module.widths.update({v: (int(decl[2]), int(decl[3])) for v in ports})
                if decl[1] in ("input", "output"):
                    getattr(module, decl[1] + "s").extend(ports)
                continue
            if statement.startswith("assign "):
                dst, src = statement.removeprefix("assign ").split("=", 1)
                module.assigns.append((dst, src))
                continue
            cell = INSTANCE.fullmatch(statement)
            if not cell or cell[2] in module.cells:
                raise ValueError(f"{name}: unsupported structural statement {statement[:140]}")
            module.cells[cell[2]] = (cell[1], dict(CONNECTION.findall(cell[3])))
        result[name] = module
    return result


class Cones:
    """Local primitive cones. Hierarchical ports and FF Q are cut points."""
    def __init__(self, module, masters):
        self.module = module
        self.producers = collections.defaultdict(set)
        self.aliases = collections.defaultdict(set)
        self.inputs = {}
        self.sequential = set()
        for dest, source in module.assigns:
            d, s = list(module.signals(dest)), list(module.signals(source))
            if len(d) == len(s):
                for left, right in zip(d, s):
                    self.aliases[left].add(right)
            else:
                for left in d:
                    self.aliases[left].update(s)
        for name, (master, pins) in module.cells.items():
            if master not in masters:
                continue
            cell = masters[master]
            direction = cell.pin_directions
            outputs = [net for pin, net in pins.items() if direction.get(pin) == "output"]
            for net in outputs:
                for bit in module.signals(net):
                    self.producers[bit].add(name)
            self.inputs[name] = [bit for pin, net in pins.items() if direction.get(pin) == "input"
                                 for bit in module.signals(net)]
            if cell.sequential:
                self.sequential.add(name)

    def back(self, roots, stop=None):
        return self._back_bits((bit for net in roots for bit in self.module.signals(net)), stop)

    def _back_bits(self, start, stop):
        todo = list(start)
        seen, cells = set(), set()
        while todo:
            net = todo.pop()
            if net in seen:
                continue
            seen.add(net)
            if stop and stop.search(net):
                continue
            todo.extend(self.aliases.get(net, ()))
            for cell in self.producers.get(net, ()):
                if cell in cells:
                    continue
                cells.add(cell)
                if cell not in self.sequential:
                    todo.extend(self.inputs[cell])
        return cells

    def regs(self, pattern):
        return {key for key in self.sequential if re.search(pattern, key)}

    def into(self, register_names):
        regs = set(register_names)
        pins = [net for name in regs for pin, net in self.module.cells[name][1].items()
                if pin in REG_D_INPUTS]
        return regs | self.back(pins)

    def children_inputs(self, prefix, pins):
        return [net for ref, ports in self.module.cells.values() if ref.startswith(prefix)
                for pin, net in ports.items() if pin in pins]

    def named(self, pattern):
        return self.back([net for net in self.producers if re.search(pattern, net)])


def attribution(module, masters, family, commit_stage):
    """Assign one category and one functional block per primitive."""
    graph = Cones(module, masters)
    result = {}
    local = set(graph.inputs)

    def add(cells, group, block):
        for name in cells & local:
            result.setdefault(name, (group, block))

    n = module.name
    if n == "SimdPE":
        banks = graph.regs(r"^(accum|flags|pending|initialized).*reg")
        add(banks, "general", f"{commit_stage}_context_state")
        add(graph.back(["io_readData", "io_readFlags"]) - banks, "general", "context_observation")
        accum_in = graph.children_inputs("SimdAlu", {"io_in_bits_acc"})
        add(graph.back(accum_in) - banks, "general", "context_feedback_read")
        add(graph.into(banks), "general", "context_write_seed_control")
        add(local, "general", "PE_control")
    elif n == "SimdAlu":
        if family == "independent":
            product = graph.into(graph.regs(r"^pieces_(?:prod|old)_"))
            accum = graph.into(graph.regs(r"^pieces_reg_"))
            fp_prepare = graph.back(graph.children_inputs("SimdFpF2", {"a", "b", "c"}))
            int_status = graph.back(["io_out_bits_overflow"])
            add(product & fp_prepare, "general", "shared_input_decode")
            add(product, "int_dedicated", "INT_multiply_and_S1")
            add(accum & fp_prepare, "general", "shared_input_decode")
            add(accum, "int_dedicated", "INT_accumulate_and_S2")
            add(fp_prepare, "fp_dedicated", "FP_expand_input")
            add(int_status, "int_dedicated", "INT_overflow")
            add(graph.back(["io_out_bits_flags"]), "fp_dedicated", "FP_flags_pack")
        else:
            int_regs = graph.regs(r"^lanes_(?:integerResult|\d+_1_reg)")
            fp_prepare = graph.back(graph.children_inputs("SimdSharedFp32", {"a", "b", "c"}))
            selectors = graph.back(graph.children_inputs("SimdSharedProduct", {"a", "b"})) | graph.back(
                graph.children_inputs("SimdSharedAccumulate", {"rows", "cin", "fp_subtract"}))
            int_inputs = graph.named(r"^cores_(?:a|b|acc)(?:_|\[)")
            add(graph.into(int_regs), "int_dedicated", "INT_S2_capture")
            add(int_inputs - fp_prepare, "int_dedicated", "INT_operand_prepare")
            add(fp_prepare & selectors, "reuse_control" if family == "shared" else family,
                "operand_decode_and_selection")
            add(fp_prepare, "fp_dedicated", "FP_expand_input")
            add(selectors, "reuse_control" if family == "shared" else family,
                "operand_product_row_and_carry_selection")
            overflow_regs = graph.regs(r"^e3Result_overflow")
            fp_flag_regs = graph.regs(r"^e3Result_flags")
            add(graph.into(overflow_regs) | graph.back(["io_out_bits_overflow"]),
                "int_dedicated", "INT_overflow")
            add(graph.into(fp_flag_regs) | graph.back(["io_out_bits_flags"]),
                "fp_dedicated", "FP_flags_pack")
        protocol = graph.regs(r"^(valid|q_(r_)?(fmt|mask|ctx|acc)|e3WriteSelect|e3Result_illegal)")
        add(protocol, "general", "pipeline_metadata")
        add(graph.back(["io_out_valid", "io_out_bits_illegal", "io_out_bits_ctx", "io_writeSelect"]),
            "general", "pipeline_metadata")
        packed = graph.regs(r"^e3Result_data")
        add(packed, "general", "E3_result_register")
        add(graph.into(packed) | graph.back(["io_out_bits_data"]), "general", "format_result_pack")
    elif n.startswith("SimdSharedAccumulate"):
        arithmetic = "shared_arithmetic" if family == "shared" else family
        lead = graph.back(["leading_zero_count", "lzc_zeroes", "reverse_magnitude"])
        sum_cells = graph.back(["sum"])
        lead_regs = graph.regs(r"lead\w*|(?:pos|neg)[01]_reg")
        sum_regs = graph.regs(r"(?:generate|propagate|low[01]|cin)_q_reg")
        lead |= graph.into(lead_regs)
        sum_cells |= graph.into(sum_regs)
        add(lead - sum_cells, "fp_dedicated", "FP_leading_zero_sign")
        add(sum_cells, arithmetic, "carry_prefix_and_local_add")
        add(local, arithmetic, "carry_prefix_and_local_add")
    elif n.startswith("SimdSharedFp32"):
        prep_regs = graph.regs(r"^(?:effective_subtraction|tentative_sign|sticky_before_add|"
                               r"result_is_special|exponent_product|tentative_exponent|product_anchor|"
                               r"addend_shamt|special_result|special_flags|exponent_addend)_q")
        prep = graph.back(["mantissa_a", "mantissa_b", "addend_shifted", "inject_carry_in",
                           "effective_subtraction"]) | graph.into(prep_regs)
        finish = graph.back(["result", "flags"]) | graph.into(graph.sequential - prep_regs)
        add(prep & finish - prep_regs, "fp_dedicated", "FP_align_normalize_common")
        add(prep, "fp_dedicated", "FP_classify_align")
        add(finish, "fp_dedicated", "FP_normalize_round")
        add(local, "fp_dedicated", "FP_side_logic")
    return result


def register_stage(module, name, commit_stage):
    if module == "SimdPE":
        return f"{commit_stage}_context" if name.startswith(("accum", "pending", "initialized", "flags")) else "PE_state_other"
    if module == "SimdAlu":
        if name.startswith(("e3", "valid_2")):
            return "E3"
        if name.startswith(("q_r_", "pieces_prod", "pieces_old", "valid_0")):
            return "E1"
        if name.startswith(("q_", "lanes_", "pieces_reg", "valid_1")):
            return "E2"
    if module.startswith("SimdSharedAccumulate"):
        return "E1" if "reg" in name else "unresolved_register_stage"
    if module.startswith("SimdSharedFp32"):
        if name.startswith(("finish", "captured", "result_reg", "flags_reg")):
            return "E2"
        if "_q" in name:
            return "E1"
    return "unresolved_register_stage"


def family_for(label):
    if label in ("original_11", "independent_f2_9"):
        return "independent"
    return {"int_only": "int_dedicated", "fp_only": "fp_dedicated"}.get(label, "shared")


def inherited_role(ref, parent, family):
    if ref.startswith("SimdSharedProduct"):
        return ("shared_arithmetic" if family == "shared" else family, "Booth_product")
    if ref.startswith("SimdSharedAccumulate"):
        return ("shared_arithmetic" if family == "shared" else family, "carry_prefix_and_local_add")
    if ref.startswith("SimdCarrySaveRows") and parent and parent[1] != "Booth_product":
        return parent[0], "accumulate_carry_save"
    if ref.startswith("SimdSharedFp32"):
        return "fp_dedicated", "FP_side_logic"
    if ref.startswith(("SimdFpF2", "fpnew_fma")) and (parent is None or parent[1] == "independent_FP_FMA"):
        return "fp_dedicated", "independent_FP_FMA"
    if ref.startswith("fpnew_classifier"):
        return "fp_dedicated", "FP_classify_align"
    if ref.startswith("fpnew_rounding"):
        return "fp_dedicated", "FP_normalize_round"
    if ref.startswith("SimdSourceFormatDecode"):
        return "fp_dedicated", "FP_expand_input"
    return parent


def rows_for(modules, masters, label, *, root="SimdPE"):
    family = family_for(label)
    commit_stage = "E4" if label in ("four_stage_norm", "int_only", "fp_only") else "E3"

    def walk(module_name, parent_path="", inherited=None):
        module = modules[module_name]
        owned = attribution(module, masters, family, commit_stage)
        for name, (ref, _) in module.cells.items():
            path = parent_path + name
            if ref in modules:
                yield from walk(ref, path + "/", inherited_role(ref, inherited, family))
            else:
                master = masters[ref]
                if master.mos < 0:
                    raise ValueError(f"{path}: used cell has no authenticated MOS model: {ref}")
                group, block = owned.get(name, inherited or ("unresolved", "unresolved"))
                if module_name == "SimdAlu" and block == "unresolved":
                    # Unanchored gates are carried in the physical total and
                    # are visible as uncertainty in the semantic split.
                    group, block = "unresolved", "ALU_unresolved"
                stage = register_stage(module_name, name, commit_stage) if master.sequential else ""
                yield path, ref, parent_path.rstrip("/") or "SimdPE", group, block, stage, master
    yield from walk(root)


def dc_inventory(snapshot, out, db):
    inventory = out / "dc_leaves.tsv"
    text = (ROOT / "scripts/pe_cost/dc_inventory.tcl").read_text()
    body = f"set tt25 {q(db)}\nset checkpoint {q(snapshot / 'design.ddc')}\nset inventory {q(inventory)}\n" + text
    if inventory.is_file():
        stage = require_stage(out / "leaf_inventory.json")
        tcl = (out / "leaf_inventory.tcl").read_text()
        if body in tcl and stage["outputs"].get(str(inventory)) == digest(inventory):
            return inventory
    invoke("dc_shell", body, out, "leaf_inventory", [inventory], timeout=900)
    return inventory


def sum_rows(selected, nand_area):
    masters = list(selected)
    area = sum((m.area for m in masters), Decimal(0))
    seq = sum(m.sequential for m in masters)
    return dict(instances=len(masters), combinational_cells=len(masters) - seq, sequential_cells=seq,
                buffers_inverters=sum(m.buf_inv for m in masters), tie_cells=sum(m.tie for m in masters),
                mos_transistors=sum(m.mos for m in masters), area_um2=float(area),
                nand2_ge=float(area / nand_area))


def breakdown(rows, field, nand_area):
    groups = collections.defaultdict(list)
    for row in rows:
        if row[field]:
            groups[row[field]].append(row[-1])
    return {key: sum_rows(val, nand_area) for key, val in sorted(groups.items())}


def audit_one(label, snapshot, out, db, masters, library):
    out.mkdir(parents=True, exist_ok=True)
    identity = json.loads((snapshot / "build_identity.json").read_text())
    synth = require_stage(snapshot / "synthesis.json")
    netlist = snapshot / "synth.v"
    mapped = list(rows_for(mapped_modules(netlist), masters, label))
    unique = {row[0]: row for row in mapped}
    if len(mapped) != len(unique):
        raise ValueError("Duplicate leaf paths")
    inventory = dc_inventory(snapshot, out, db)
    with inventory.open() as stream:
        dc = {r["instance"]: r for r in csv.DictReader(stream, delimiter="\t")}
    expected = {path: row[1] for path, row in unique.items()}
    observed = {path: row["master"] for path, row in dc.items()}
    if observed != expected:
        absent = sorted(expected.keys() - observed.keys())[:5]
        extra = sorted(observed.keys() - expected.keys())[:5]
        mismatch = sorted(k for k in expected.keys() & observed.keys() if expected[k] != observed[k])[:5]
        raise ValueError(f"DC and mapped primitive lists disagree: missing={absent}, extra={extra}, masters={mismatch}")
    nand_area = masters[NAND2].area
    total = sum_rows((row[-1] for row in mapped), nand_area)
    area = (snapshot / "area.rpt").read_text()
    reported = Decimal(re.search(r"^Total cell area:\s+(\S+)", area, re.M)[1])
    exact_area = sum((row[-1].area for row in mapped), Decimal(0))
    # DC stores each Liberty area in single precision. Reproduce that
    # conversion per master before checking the six-decimal report.
    area32 = {name: Decimal.from_float(struct.unpack("f", struct.pack("f", float(m.area)))[0])
              for name, m in masters.items()}
    dc_area = sum((area32[row[1]] for row in mapped), Decimal(0))
    if abs(reported - dc_area) > Decimal("0.0000005"):
        raise ValueError(f"Area inventory differs from DC: {reported} versus {dc_area}")
    if any(Decimal(row["area_um2"]) != masters[row["master"]].area for row in dc.values()):
        raise ValueError("DC leaf area differs from the Liberty value at exported precision")
    for field in ("combinational", "sequential"):
        count = int(re.search(rf"^Number of {field} cells:\s+(\d+)", area, re.M)[1])
        if count != total[field + "_cells"]:
            raise ValueError(f"DC {field} count differs from Liberty classification")
    for filename, field in (("ownership.csv", 3), ("modules.csv", 4),
                            ("hierarchy.csv", 2), ("register_stages.csv", 5), ("used_masters.csv", 1)):
        table = breakdown(mapped, field, nand_area)
        with (out / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=("group", *VIEWS))
            writer.writeheader()
            writer.writerows(dict(group=group, **values) for group, values in table.items())
    with gzip.open(out / "attributed_leaves.csv.gz", "wt", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("instance", "master", "hierarchy", "owner", "block", "register_stage", "area_um2", "mos"))
        writer.writerows((*row[:6], row[-1].area, row[-1].mos) for row in mapped)
    result = dict(passed=True, variant=label, formats=identity["formats"], total=total,
                  modules=breakdown(mapped, 4, nand_area), ownership=breakdown(mapped, 3, nand_area),
                  register_stages=breakdown(mapped, 5, nand_area), library=library,
                  full_leaf_mos_coverage=True, dc_reported_area_um2=float(reported),
                  summed_liberty_area_um2=float(exact_area), reconstructed_dc_area_um2=float(dc_area),
                  dc_instance_inventory_sha256=digest(inventory),
                  rtl_sha256=identity["rtl_sha256"], netlist_sha256=digest(netlist),
                  library_identity=identity["library_identity"], constraints_sha256=digest(snapshot / "design.sdc"),
                  synthesis_record=synth, area_report_sha256=digest(snapshot / "area.rpt"))
    (out / "cost.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(variant=label, total=total, ownership=result["ownership"])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=(*SCOPES, *VARIANTS))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    label = args.variant
    snapshot = SCOPES.get(label, out / label / PE / "synth")
    db, masters, library = technology()
    audit_one(label, snapshot, out / "cost" / label, db, masters, library)


if __name__ == "__main__":
    main()
