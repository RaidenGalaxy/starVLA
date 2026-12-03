"""Check the register and lane connections behind the shared PE diagram."""
import re

from simd_eval.technology import authenticate, local_manifest
from .probes import index, retimed_fp_register
from .structure import cell_models


class Scope:
    def __init__(self, body, instances, cells):
        self.instances = instances
        self.ports = {}
        self.buses = {}
        for kind, upper, lower, signals in re.findall(
            r"\b(input|output|wire)\s*(?:\[\s*(\d+)\s*:\s*(\d+)\s*\])?\s+([^;]+);", body
        ):
            for signal in signals.split(","):
                name = signal.strip()
                bits = tuple(f"{name}[{i}]" for i in range(int(upper), int(lower)-1, -1)) if upper else (name,)
                self.buses[name] = bits
                if kind != "wire":
                    self.ports[name] = (kind, len(bits))

        self.drivers = {}
        for ref, pins in instances.values():
            if ref not in cells:
                continue
            directions, _ = cells[ref]
            inputs = tuple(bit for port in directions["input"] for bit in self.bits(pins.get(port, "")))
            for port in directions["output"]:
                for bit in self.bits(pins.get(port, "")):
                    self.drivers[bit] = inputs
        for dest, source in re.findall(r"\bassign\s+([^=;]+)=\s*([^;]+);", body):
            try:
                a, b = self.bits(dest), self.bits(source)
            except ValueError:
                continue
            if len(a) == len(b):
                for lhs, rhs in zip(a, b):
                    self.drivers[lhs] = (rhs,)

    def bits(self, expr):
        bits = []
        for token in re.sub(r"[{}\s]", "", expr).split(","):
            if not token:
                continue
            if token in self.buses:
                bits.extend(self.buses[token])
            elif match := re.fullmatch(r"(\w+)\[(\d+)(?::(\d+))?\]", token):
                name, a, b = match.groups()
                bits.extend(f"{name}[{i}]" for i in range(int(a), int(b or a)-1, -1))
            elif re.fullmatch(r"\w+", token):
                bits.append(token)
            elif match := re.fullmatch(r"(\d+)'[bBhHdD][0-9a-fA-FxzXZ]+", token):
                bits.extend([token]*int(match[1]))
            else:
                raise ValueError(f"Unsupported mapped bit expression: {expr}")
        return tuple(bits)

    def fanin(self, seeds):
        visited = set()
        todo = list(seeds)
        while todo:
            item = todo.pop()
            if item not in visited:
                visited.add(item)
                todo.extend(self.drivers.get(item, ()))
        return visited

    def ff(self, name):
        _, pins = self.instances[name]
        return pins if {"D", "Q", "CP"} <= pins.keys() else None


def audit_netlists(netlists):
    manifest = local_manifest()
    record = manifest["standard_cells"]["views"]["vlg"][manifest["profile"]["family"]+".v"]
    cells = cell_models(authenticate(record))
    return [audit_one(path, cells) for path in netlists]


def audit_one(netlist, cells):
    bodies, modules = index(netlist)

    def scope(ref, include_cells=True):
        return Scope(bodies[ref], modules[ref], cells if include_cells else {})

    def check(condition, item):
        if not condition:
            raise ValueError(f"{netlist}: no mapped evidence for {item}")

    pe = scope("SimdPE")
    alu_ref, alu_ports = pe.instances["alu"]
    alu = scope(alu_ref)
    pe_expected = {"io_in_bits_a": ("input", 64), "io_in_bits_b": ("input", 64),
                   "io_seed_bits_data": ("input", 512), "io_readData": ("output", 512),
                   "io_out_bits_flags": ("output", 5), "io_out_bits_overflow": ("output", 16)}
    for name, port in pe_expected.items():
        check(pe.ports.get(name)==port, name)
    check(alu.ports["io_in_bits_acc"]==("input", 512) and
          alu.ports["io_out_bits_data"]==("output", 512), "ALU C and result widths")
    check(not any("tag" in name for name in pe.ports | alu.ports), "streaming tag pruning")
    check(not any(name in pe.ports for name in ("io_out_bits_data", "io_out_bits_ctx")), "streaming internal writeback")
    check(len([key for key in pe.instances if re.fullmatch(r"accum_\d+_reg_\d+_", key) and pe.ff(key)])==8192, "16×512 C registers")
    check(all(pe.ff(f"initialized_{i}_reg") and pe.ff(f"pending_{i}_reg") for i in range(16)), "initialization and pending bits")
    previous = alu.ff("valid_0_reg")["Q"]
    second_valid=alu.ff("valid_1_reg")
    check(previous in alu.fanin(alu.bits(second_valid["D"])), "E1→E2 valid")
    four_stage="valid_2_reg" in alu.instances
    if four_stage:
        check(second_valid["Q"] in alu.fanin(alu.bits(alu.ff("valid_2_reg")["D"])), "E2→E3 valid")
    read_c = pe.bits(alu_ports["io_in_bits_acc"])
    results = pe.bits(alu_ports["io_out_bits_data"])
    for bit in (0, 31, 32, 511):
        read_cone = pe.fanin((read_c[-1-bit],))
        for ctx in range(16):
            state = pe.ff(f"accum_{ctx}_reg_{bit}_")
            check(state["Q"] in read_cone, f"ctx {ctx} C[{bit}] read")
            check(results[-1-bit] in pe.fanin(pe.bits(state["D"])), f"ctx {ctx} C[{bit}] commit")
        # The delayed C is the bypass value for masked lanes.
        q0 = alu.ff(f"q_r_acc_reg_{bit}_")
        q1 = alu.ff(f"q_acc_reg_{bit}_")
        packed=alu.ff(f"e3Result_data_reg_{bit}_") if four_stage else None
        result_cone=alu.fanin(alu.bits(packed["D"])) if four_stage and packed else alu.fanin((f"io_out_bits_data[{bit}]",))
        if four_stage:
            check(packed and packed["Q"] in alu.fanin((f"io_out_bits_data[{bit}]",)), f"E3 packed bit {bit}")
        check(f"io_in_bits_acc[{bit}]" in alu.fanin(alu.bits(q0["D"])) and
              q0["Q"] in alu.fanin(alu.bits(q1["D"])) and
              q1["Q"] in result_cone, f"mask C bypass bit {bit}")

    products = ["cores_terms_unit"] + [f"cores_terms_unit_{i}" for i in range(1,16)]
    accumulators = ["lanes_sum"] + [f"lanes_sum_{i}" for i in range(1,16)]
    floats = [f"cores_{i}_1" for i in range(16)]
    for prefix, expected in [
        ("SimdSharedProduct", products), ("SimdSharedAccumulate", accumulators),
        ("SimdSharedFp32", floats),
    ]:
        check({name for name,(ref,_) in alu.instances.items() if ref.startswith(prefix)}==set(expected), prefix)
    check(not any("SimdFpF2" in ref for ref,_ in alu.instances.values()), "independent FMA absent")
    product_outputs = {
        name: [set(alu.bits(alu.instances[name][1][field])) for field in ("term0", "term1")]
        for name in products
    }
    widths = [81]*2+[77]*14
    multiplier_widths = [33]*2+[17]*2+[9]*4+[5]*8
    ff_widths = [81]*2+[49]*2+[33]*12

    lanes = []
    for i,(p_name,s_name,f_name) in enumerate(zip(products,accumulators,floats)):
        p_ref,p = alu.instances[p_name]
        s_ref,s = alu.instances[s_name]
        f_ref,f = alu.instances[f_name]
        product = scope(p_ref, False)
        summation = scope(s_ref, False)
        fp = scope(f_ref, four_stage or "RETIME_OUTPUT1" in f_ref)
        width = widths[i]
        nrows = 3
        check(all(product.ports[field]==("input", multiplier_widths[i]) for field in ("a","b")), p_name)
        check(all(product.ports[field]==("output", width) for field in ("term0","term1")), f"{p_name} row widths")
        check(not any(product.ff(n) for n in product.instances), f"{p_name} combinational")
        check(summation.ports["rows"]==("input", nrows*width) and
              summation.ports["sum"]==("output", width), s_name)
        check(f"NARROW_EXPONENTS{int(i>=4)}" in f_ref and
              all(fp.ports[k]==("input", 32) for k in ("a","b","c")) and
              fp.ports["result"]==("output", 32), f_name)

        row_bits = alu.bits(s["rows"])[::-1]
        row_cone = alu.fanin(row_bits)
        check(f"io_in_bits_acc[{32*i}]" in alu.fanin(row_bits[2*width:3*width]), f"lane {i} C → addend row")
        sources = [name for name, pair in product_outputs.items() if any(bits & row_cone for bits in pair)]
        check(sources==[p_name] and all(bits & row_cone for bits in product_outputs[p_name]),
              f"CSA sources {s_name}")
        for f_out,p_in in (("mantissa_a","a"),("mantissa_b","b")):
            fp_bits = set(alu.bits(f[f_out]))
            multiplicand_cone = alu.fanin(alu.bits(p[p_in]))
            check(fp_bits & multiplicand_cone, f"{f_name} {f_out} → {p_name}")
            check(set(alu.buses[f"io_in_bits_{p_in}"]) & multiplicand_cone,
                  f"integer operand {p_in} → {p_name}")
        check(set(alu.bits(f["addend_shifted"])) & row_cone, f"{f_name} aligned C → {s_name}")
        for f_out,s_in in (("inject_carry_in","cin"),("effective_subtraction","fp_subtract")):
            check(set(alu.bits(f[f_out])) & alu.fanin(alu.bits(s[s_in])), f"{f_name} {f_out} → {s_name}")
        check(alu.bits(f["sum_q"])==alu.bits(s["sum"])[-76:], f"{s_name} low 76 bits → {f_name}")
        for signal in ("reverse_magnitude","leading_zero_count","lzc_zeroes"):
            check(alu.bits(f[signal])==alu.bits(s[signal]), f"{s_name} {signal} → {f_name}")

        s1 = [name for name in summation.instances if summation.ff(name)]
        csa_cut="CSA_CUT1" in s_ref
        cut_signals=(("left","right") if csa_cut else ("low0_q","generate_q","propagate_q"))
        for signal in (*cut_signals,"cin_q","fp_subtract_q"):
            check(any(signal+"_reg" in name for name in s1), f"{s_name} S1 {signal}")
        check(any("__lead_pos" in name or "_lead_pos" in name for name in s1)==(i<4 and not csa_cut), f"{s_name} S1 lead candidates")
        check(any("exponent_product_q_reg" in name and fp.ff(name) for name in fp.instances), f"{f_name} S1 FP")
        finish = [fp.ff(name) for name in fp.instances if retimed_fp_register(name) and fp.ff(name)]
        if finish:
            fp_result_cone = fp.fanin(fp.buses["result"])
            check(any(register["Q"] in fp_result_cone for register in finish), f"{f_name} E2 to FP result")
        else:
            check(all(fp.ff(f"result_reg_{bit}_") for bit in range(32)) and
                  any(name.startswith("flags_reg") and fp.ff(name) for name in fp.instances), f"{f_name} S2 FP")
        stem = f"lanes_{i}_1_reg_"
        integer_ffs = sorted(int(name[len(stem):-1]) for name in alu.instances
                             if name.startswith(stem) and re.fullmatch(r"\d+_",name[len(stem):]) and alu.ff(name))
        check(integer_ffs==list(range(ff_widths[i])), f"lane {i} mapped S2 integer bits")
        sum_bits = alu.bits(s["sum"])
        for bit in integer_ffs:
            reg = alu.ff(f"{stem}{bit}_")
            check(sum_bits[-1-bit] in alu.fanin(alu.bits(reg["D"])), f"lane {i} sum {bit} → S2")
        lanes.append(dict(lane=i, product=p_name, accumulate=s_name, fp=f_name, multiplier_bits=multiplier_widths[i],
                          shared_width=width, rows=nrows, mapped_integer_result_bits=len(integer_ffs),
                          product_row_sources=sources, predecode_leading=i<4 and not csa_cut, narrow_exponents=i>=4,
                          retimed_fp_output=bool(finish)))

    retimed_modes = {lane["retimed_fp_output"] for lane in lanes}
    check(len(retimed_modes)==1, "consistent FP capture across all streaming lanes")
    return dict(netlist=str(netlist), pe_ports=pe_expected, context_bank_bits=8192,
                feedback_tested_bits=[0,31,32,511], contexts=16,
                streaming_output_ports=sorted(name for name,(direction,_) in pe.ports.items() if direction=="output"),
                mapped_product_instances=len(products), retimed_fp_output=retimed_modes.pop(),
                four_stage=four_stage, lanes=lanes)
