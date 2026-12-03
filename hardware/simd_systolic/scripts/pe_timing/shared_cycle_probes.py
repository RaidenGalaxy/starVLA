"""Waveform aliases for the synthesized streaming shared PE (lane 0)."""
import re

from .audit_shared_architecture import Scope
from .probes import index, retimed_fp_register


def resolve(netlist):
    bodies, instances = index(netlist)
    taps = {}
    scopes = {}

    def child(parent, name):
        return parent + "." + name

    def unit(path, ref):
        scopes[path] = Scope(bodies[ref], instances[ref], {})
        return path

    def sub(parent, name):
        return unit(child(parent, name), scopes[parent].instances[name][0])

    def probe(name, path, expr, width=1):
        if name in taps:
            raise ValueError(f"Duplicate shared PE probe {name}")
        taps[name] = dict(scope=path, expression=expr, width=width)
        return name

    def bus(name, path, expr, optional=False):
        bits = scopes[path].buses.get(expr)
        if bits is None:
            if optional:
                return None
            raise ValueError(f"Missing mapped port {path}.{expr}")
        return probe(name, path, expr, len(bits))

    def pin(name, path, cell, port):
        if port not in scopes[path].instances[cell][1]:
            raise ValueError(f"Missing mapped pin {path}.{cell}.{port}")
        return probe(name, path, cell+"."+port)

    def registers(prefix, path, predicate):
        names = sorted(name for name in scopes[path].instances
                       if predicate(name) and scopes[path].ff(name))
        if not names:
            raise ValueError(f"No D/Q probes for {prefix}")
        return {kind: [pin(f"{prefix}_{i}_{kind}",path,name,kind) for i,name in enumerate(names)]
                for kind in ("D","Q")}

    pe = unit("tb.dut", "SimdPE")
    alu = sub(pe, "alu")
    fp = sub(alu, "cores_0_1")
    classifier = sub(fp, "classify_inputs")
    prod = sub(alu, "cores_terms_unit")
    acc = sub(alu, "lanes_sum")
    reducer = sub(acc, "reduce")
    four_stage = "valid_2_reg" in scopes[alu].instances

    for name in ("clock","reset","io_in_valid","io_in_bits_a","io_in_bits_b","io_in_bits_fmt",
                 "io_in_bits_ctx","io_in_bits_mask","io_in_bits_clear","io_readCtx","io_seed_valid",
                 "io_seed_bits_ctx","io_seed_bits_data","io_seed_bits_flags","io_out_valid","io_pending"):
        bus(name, pe, name)
    for key,expr in (("overflow","io_out_bits_overflow"),("flags","io_out_bits_flags"),
                     ("state","io_readData"),("state_flags","io_readFlags")):
        bus(key,pe,expr)
    context_output = ("write_select","io_writeSelect") if four_stage else ("out_ctx","io_out_bits_ctx")
    for key,expr in (("result","io_out_bits_data"),context_output,("context_acc","io_in_bits_acc"),
                     ("c_pipe1","q_r_acc"),("c_pipe2","q_acc")):
        bus(key,alu,expr)
    taps["drive_index"] = dict(scope="tb",expression="drive_index",width=32)

    registers_by_role = {}
    for p,stem in [("meta0","q_r_"),("meta1","q_")]:
        registers_by_role[p] = registers(p,alu,lambda name: re.match(stem+r"(ctx|fmt|mask)_reg",name))
        for bit in range(4):
            pin(f"{p}_ctx_{bit}",alu,f"{stem}ctx_reg_{bit}_","Q")
        for kind in ("CP","D","Q"):
            pin(f"valid{p[-1]}_{kind}",alu,f"valid_{p[-1]}_reg",kind)
    registers_by_role["four_stage"] = four_stage
    if four_stage:
        for kind in ("CP","D","Q"):
            pin(f"valid2_{kind}",alu,"valid_2_reg",kind)
        pin("packed_capture",alu,"e3Result_data_reg_0_","CP")
        registers_by_role["e3_result"] = registers("e3_result",alu,lambda n: n.startswith("e3Result_"))
        registers_by_role["e3_select"] = registers("e3_select",alu,lambda n: n.startswith("e3WriteSelect_"))
        registers_by_role["e3_overflow"] = registers("e3_overflow",alu,lambda n: n.startswith("e3Result_overflow"))
    for ctx in range(16):
        for kind in ("CP","D","Q"):
            pin(f"write{ctx}_{kind}",pe,f"accum_{ctx}_reg_0_",kind)
            pin(f"pending{ctx}_{kind}",pe,f"pending_{ctx}_reg",kind)
        if four_stage:
            for kind in ("D","Q"):
                for bit in (31,32,511):
                    pin(f"write{ctx}_{bit}_{kind}",pe,f"accum_{ctx}_reg_{bit}_",kind)
                pin(f"sticky{ctx}_{kind}",pe,f"flags_{ctx}_reg_0_",kind)

    for key,scope,names in [
        ("fp",fp,("a","b","c","mantissa_a","mantissa_b","addend_shifted","inject_carry_in",
                  "effective_subtraction","sum_q","leading_zero_count","lzc_zeroes","reverse_magnitude","result","flags")),
        ("classifier",classifier,("operands_i","info_o")),
        ("product",prod,("a","b","term0","term1")),
        ("shared",acc,("rows","cin","fp_subtract","sum","reverse_magnitude","leading_zero_count","lzc_zeroes")),
        ("reduce",reducer,("term0","term1")),
    ]:
        for name in names:
            bus(key+"_"+name,scope,name)
    for key,expr in [("pre_round_mantissa","pre_round_mantissa"),("pre_round_exponent","pre_round_exponent"),
                     ("round_sticky_bits","round_sticky_bits"),("rounded_abs","rounded_abs"),
                     ("regular_result","regular_result"),("regular_status","regular_status")]:
        bus(key,fp,expr,optional=True)

    prefix = []
    # DC retains the group-prefix vectors, but may fold selection mux pins.
    for expr in scopes[acc].buses:
        if re.fullmatch(r"(?:g|p)_\d+_|carry_selected(?:_\d+_)?|carry_zero(?:_\d+_)?",expr):
            prefix.append(bus("prefix_"+expr,acc,expr))
    registers_by_role["prefix"] = prefix
    capture_row = ("left_reg","right_reg") if four_stage else ()
    registers_by_role["local"] = registers("local",acc,lambda n: any(
        x in n for x in ("low0_q_reg","generate_q_reg","propagate_q_reg","_lead_","cin_q_reg","fp_subtract_q_reg",*capture_row)))
    registers_by_role["fpmeta"] = registers("fpmeta",fp,lambda n: "_q_reg" in n and not n.startswith("special"))
    registers_by_role["special"] = registers("special",fp,lambda n: n.startswith(("special_","result_is_special_q")))
    registers_by_role["intresult"] = registers("intresult",alu,lambda n: n.startswith("lanes_0_1_reg_"))
    retimed = [name for name in scopes[fp].instances if retimed_fp_register(name) and scopes[fp].ff(name)]
    registers_by_role["retimed_fp"] = bool(retimed)
    registers_by_role["fpresult"] = registers("fpresult",fp,lambda n: n.startswith(("result_reg_","flags_reg_"))
                                              or retimed_fp_register(n))
    fp_capture = sorted(retimed)[0] if retimed else "result_reg_0_"
    shared_capture = next(n for n in scopes[acc].instances
                          if scopes[acc].ff(n) and re.search(r'(?:low0_q|left)_reg_0_',n))
    for name,path,cell in (("shared_capture",acc,shared_capture),
                           ("int_capture",alu,"lanes_0_1_reg_0_"),("fp_capture",fp,fp_capture)):
        pin(name,path,cell,"CP")

    # The two low rows carry the product and the upper row carries C.
    row_width = len(scopes[acc].buses["sum"])
    probe("row_c",acc,f"rows[{3*row_width-1}:{2*row_width}]",row_width)
    return taps, registers_by_role
