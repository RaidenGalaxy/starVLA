"""Measure the mapped shared PE at its actual launch, capture and commit boundaries."""
from collections import Counter
import json
import os
from pathlib import Path
import re

from simd_eval.technology import digest
from .measure import Wave, context_sample, intvalue, observed_activity, parse_violations, ps, read_hex, transition

# The IDs are shared with the SVG nodes.
MODULES = {
    "input": ("A / B 输入与请求", "all"),
    "context": ("上下文 C 读取 / 清零", "all"),
    "pending": ("上下文 pending", "all"),
    "int_ab": ("整数 A/B 取片 / 符号扩展", "int"),
    "fp_prepare": ("FP32 扩展、分类与解包", "fp"),
    "operand_select": ("按格式选乘数", "all"),
    "int_c": ("整数累加值符号扩展", "int"),
    "product": ("共享 radix-4 Booth 部分积与 CSA", "all"),
    "fp_align": ("C 指数对齐 / sticky / cin", "fp"),
    "fp_special": ("特殊值判定", "fp"),
    "row_select": ("选择加数与乘积行", "all"),
    "accumulate": ("共享多行 CSA 再压缩", "all"),
    "local_sum": ("8 位分块局部加法与 G/P", "all"),
    "s1_request": ("捕获 1 · 请求元数据 / valid / C", "all"),
    "s1_shared": ("捕获 1 · 共享块内和 / G/P / 控制", "all"),
    "s1_fp": ("捕获 1 · FP 指数 / sticky / 特殊值", "fp"),
    "prefix": ("共享块间并行前缀 / 局部 +1", "all"),
    "sum_select": ("按进位选块和 / 反向幅值（含前缀）", "all"),
    "leading": ("51 位首位选择 / 前导零计数", "fp"),
    "normalize": ("规格化移位与指数修正", "fp"),
    "round": ("RNE 舍入", "fp"),
    "fp_select": ("常规 / 特殊值选择 → D（含 FP 后处理）", "fp"),
    "s2_request": ("捕获 2 · 元数据 / valid / C", "all"),
    "s2_int": ("捕获 2 · 整数结果寄存器", "int"),
    "s2_fp": ("捕获 2 · FP32 结果 / flags 寄存器", "fp"),
    "result": ("结果选择 / mask / flags / 溢出", "all"),
    "commit": ("上下文写回 / 状态寄存器", "all"),
    "seed": ("seed / ctx", "all"),
    "feedback": ("累加反馈 C", "all"),
}
RETIMED_FP_CAPTURE = "捕获 2 · FP 幅值 / 首位或规格化控制"
FOUR_STAGE_MODULES = {
    "int_overflow": ("检测整数溢出", "int"),
    "s3_result": ("E3 · 打包后的结果与状态", "all"),
    "s3_control": ("E3 · valid / 独热写地址", "all"),
    "writeback": ("E3→E4 · 上下文数据写入", "all"),
    "status": ("E3→E4 · sticky flags / pending", "all"),
}
COLORS = {}
for keys,tone in [
    (("product","accumulate","local_sum","prefix","sum_select"),"#c29c3c"),
    (("int_ab","int_c"),"#9673a6"),
    (("fp_prepare","fp_align","fp_special","leading","normalize","round"),"#b85450"),
    (("s1_request","s1_shared","s1_fp","s2_request","s2_int","s2_fp","pending","commit"),"#493f3b"),
]:
    COLORS.update(dict.fromkeys(keys,tone))


def active(key, fmt):
    family=(MODULES.get(key) or FOUR_STAGE_MODULES[key])[1]
    return family=="all" or family==("int" if fmt.startswith("I") else "fp")


def observe(wave, reference, tap_inputs, tap_outputs, start, stop, *, kind="logic", anchor=None, late=None):
    src=transition(wave,tap_inputs,start,stop)
    changes=transition(wave,tap_outputs,start,stop)
    initial=anchor if anchor is not None else src[0][0] if src else None
    paired=[event for event in changes if initial is not None and event[0]>=initial]
    unknown=any(intvalue(wave.before(signal,stop)) is None for signal in tap_outputs)
    flags=[]
    if not tap_inputs or not tap_outputs:
        flags.append("unmapped")
        paired=[]
    elif unknown:
        flags.append("unsettled")
        paired=[]
    elif not changes:
        flags.append("no_transition")
    elif not paired:
        flags.append("unpaired_transition")
    first,last=(paired[0][0],paired[-1][0]) if paired else (None,None)
    row=dict(kind=kind,inputs=tap_inputs,outputs=tap_outputs,flags=flags,transitions=len(changes),
             reference_ps=ps(initial),first_ps=ps(first),stable_ps=ps(last),window_ps=[ps(start),ps(stop)],
             delay_ps=ps(last-initial) if last is not None else None,
             stable_signal=paired[-1][1] if paired else None)
    if late and reference and src and tap_outputs:
        incoming=transition(wave,tap_inputs,stop,late)
        limit=incoming[0][0] if incoming else late
        expected=[intvalue(reference.before(signal,stop)) for signal in tap_outputs]
        before=[intvalue(wave.before(signal,stop)) for signal in tap_outputs]
        after=transition(wave,tap_outputs,stop,limit)
        if (after and None not in expected and before!=expected and
                expected==[intvalue(wave.before(signal,limit)) for signal in tap_outputs]):
            row["capture_coincident_ps" if after[-1][0]==stop else "late_span_ps"] = (
                ps(stop) if after[-1][0]==stop else [ps(initial), ps(after[-1][0])])
    return row


def measure_transaction(wave, baseline, fmt, tx, period_ps, probes, regs, violations):
    period=period_ps*1000
    launch=wave.drives[tx["accept"]]
    from bisect import bisect_right
    pos=bisect_right(wave.edges,launch)
    origin,edge1,edge2,edge3=wave.edges[pos-1:pos+3]
    four=regs.get("four_stage",False)
    nominal_commit=wave.edges[pos+3] if four else edge3
    is_fp=not fmt.startswith("I")
    retimed_fp=is_fp and regs.get("retimed_fp",False)
    ctx=tx["ctx"]

    def capture(pin, edge):
        value=wave.rise(pin,edge)
        if value is None:
            raise ValueError(f"{pin} missing at {edge} fs")
        return value

    e1=capture("shared_capture",edge1)
    e2=capture("fp_capture" if is_fp else "int_capture",edge2)
    e3=capture("packed_capture",edge3) if four else capture(f"write{ctx}_CP",edge3)
    commit_edge=capture(f"write{ctx}_CP",nominal_commit) if four else e3
    valid1=capture("valid0_CP",edge1)
    valid2=capture("valid1_CP",edge2)
    accepted=wave.before("valid0_D",valid1)=="1" and wave.before("reset",valid1)=="0"
    reset_edge=next((edge for edge in (e2,e3,commit_edge) if wave.before("reset",edge)=="1"),None)
    reset=reset_edge is not None
    captured=accepted and reset_edge!=e2 and wave.before("valid1_D",valid2)=="1"
    result_capture=captured and (not four or (reset_edge not in (e2,e3) and
                                              wave.before("valid2_D",capture("valid2_CP",edge3))=="1"))
    valid_now=wave.before("io_out_valid",commit_edge)=="1"
    out_register=e3 if four else e2
    if four:
        select=intvalue(wave.before("write_select",commit_edge))
        stage2_ctx=select.bit_length()-1 if select and select & (select-1)==0 else None
    else:
        stage2_ctx=intvalue(wave.before("out_ctx",commit_edge))
    committed=result_capture and valid_now and stage2_ctx==ctx and not reset and wave.before("reset",commit_edge)=="0"
    out_cont=result_capture and valid_now and wave.before("io_out_valid",out_register)=="1"
    out_edges=transition(wave,["io_out_valid"],out_register,commit_edge) if result_capture else []
    first_valid=next((time for time,_,value in out_edges if value=="1"),None)
    trace=dict(origin_ps=ps(origin),launch_ps=ps(launch),accepted_ps=ps(e1) if accepted else None,
               first_capture_ps=ps(e1) if accepted else None,second_capture_ps=ps(e2) if captured else None,
               result_valid_ps=ps(out_register if out_cont else first_valid),
               commit_ps=ps(commit_edge) if committed else None,reset_ps=ps(reset_edge),
               output_valid_continuous=bool(out_cont))
    if four:
        trace["third_capture_ps"]=ps(e3) if result_capture else None
        trace["capture_clock_ps"]=[ps(edge) for edge in (e1,e2,e3,commit_edge)]
    launch_inputs=["io_in_bits_a","io_in_bits_b","io_in_bits_fmt","io_in_bits_mask","io_in_valid"]
    tx_proof=dict(result=read_hex(wave,"result",commit_edge), flags=intvalue(wave.before("flags",commit_edge)),
                  overflow=intvalue(wave.before("overflow",commit_edge)), valid=intvalue(wave.before("io_out_valid",commit_edge)),
                  stage0_ctx=context_sample(wave,0,e2), stage1_ctx=context_sample(wave,1,e3), out_ctx=stage2_ctx)
    checks=dict(accepted=accepted)
    if tx["aborted"]:
        cleared=wave.before("io_out_valid",reset_edge+period//4)=="0" if four and reset else not valid_now
        checks.update(reset=reset, no_commit=not committed, cleared_valid=cleared)
    else:
        checks.update({k:tx[k]==tx_proof[k] for k in ("result","flags","overflow")})
        checks.update(commit=committed, ctx=tx_proof["stage0_ctx"]==tx_proof["stage1_ctx"]==ctx)
    checks["drive"] = all(intvalue(wave.before(key,e1))==value for key,value in [
        ("io_in_bits_a",int(tx["a"],16)),("io_in_bits_b",int(tx["b"],16)),
        ("io_in_bits_mask",tx["mask"]),("io_in_bits_ctx",ctx)
    ])
    if four:
        checks["input_accumulator"]=intvalue(wave.before("context_acc",e1))==int(tx["accumulator"],16)
    scoped_violations=[item for item in violations if item.get("time_ps") is not None and
                       ps(launch)<=item["time_ps"]<ps(commit_edge+100000)]
    rows={}

    def add(key, ins=(), outs=(), start=launch, stop=e1, *, kind="logic", anchor=None, note="", forced=None):
        if not active(key,fmt):
            return
        ins=[s for s in ins if s in probes]
        outs=[s for s in outs if s in probes]
        boundaries=(e1,e2,e3,commit_edge) if four else (e1,e2)
        safe=tx["isolated"] and stop in boundaries and kind=="logic" and not forced and not reset
        row=observe(wave,baseline,ins,outs,start,stop,kind=kind,anchor=anchor,
                    late=stop+period if safe else None)
        if forced:
            row["flags"]=[forced]
            for field in ("stable_ps","first_ps","delay_ps"):
                row[field]=None
        label=RETIMED_FP_CAPTURE if retimed_fp and key=="s2_fp" else (MODULES.get(key) or FOUR_STAGE_MODULES[key])[0]
        row.update(id=key,label=label,notes=note,transaction_id=tx["transaction_id"],ctx=ctx,
                   delay_cycles=row["delay_ps"]/period_ps if row["delay_ps"] is not None else None)
        if row.get("late_span_ps"):
            a,b=row["late_span_ps"]
            row["late_delay_cycles"]=(b-a)/period_ps
        endpoints={probes[s]["scope"]+"."+probes[s]["expression"].split(".")[0] for s in ins+outs}
        row["timing_checks"]=[v for v in scoped_violations if v["instance"].strip() in endpoints]
        rows[key]=row

    mask_status="masked_lane" if not tx["mask"]&1 else None
    second_status="interrupted" if reset else mask_status
    fp_inputs=["fp_a","fp_b","fp_c"]
    prod_inputs=["product_a","product_b"]
    prod_rows=["product_term0","product_term1"]
    collapsed=["reduce_term0","reduce_term1"]
    q1=regs["local"]["Q"]
    side_inputs=regs["fpmeta"]["Q"]+regs["special"]["Q"]
    add("input",launch_inputs,launch_inputs,kind="event",anchor=launch)
    add("context",["io_in_bits_ctx","io_in_bits_clear"],["context_acc"],
        note="从输入 ctx/clear 的变化到已选择 C。反馈引起的变化在底部另列。")
    add("int_ab",forced=mask_status or "combined",note="取片与符号扩展已并入下游乘数选择。")
    add("fp_prepare",launch_inputs+["context_acc"],fp_inputs+["classifier_info_o","fp_mantissa_a","fp_mantissa_b"],
        forced=mask_status,note="覆盖输入扩展、分类输出与解包后的尾数端点。")
    add("operand_select",["fp_mantissa_a","fp_mantissa_b","io_in_bits_fmt","io_in_bits_mask"] if is_fp else launch_inputs,
        prod_inputs,forced=mask_status,
        note="终点为共享 Booth 实例的 A/B 端口。")
    add("int_c",["context_acc","io_in_bits_fmt","io_in_bits_mask"],["row_c"],forced=mask_status)
    add("product",prod_inputs,prod_rows,forced=mask_status,note="终点为两条进位保存行，横条覆盖该激励的端口变化。")
    add("fp_align",fp_inputs,["fp_addend_shifted","fp_inject_carry_in","fp_effective_subtraction"],forced=mask_status)
    add("fp_special",fp_inputs+["classifier_info_o"],regs["special"]["D"],forced=mask_status)
    add("row_select",prod_rows+["context_acc"]+(["fp_addend_shifted"] if is_fp else []),
        ["shared_rows","shared_cin","shared_fp_subtract"],forced=mask_status)
    add("accumulate",["shared_rows"],collapsed,forced=mask_status)
    add("local_sum",collapsed+["shared_cin","shared_fp_subtract"],regs["local"]["D"],forced=mask_status,
        note="局部和、G/P、方向控制和首位候选对应已保留的 D 端点。")

    def reg(key,ins,outs,begin,until,held,forced=None):
        add(key,ins,outs,begin,min(until,begin+period//4),kind="clock_to_q",anchor=begin,forced=forced)
        if held and not forced:
            rows[key]["residence_ps"]=[ps(begin),ps(until)]
            rows[key]["residence_cycles"]=(until-begin)/period

    reg("s1_request",["valid0_CP"],["valid0_Q","c_pipe1"]+regs["meta0"]["Q"],e1,e2,accepted)
    reg("s1_shared",["shared_capture"],q1,e1,e2,accepted,mask_status)
    if is_fp:
        reg("s1_fp",["shared_capture"],side_inputs,e1,e2,accepted,mask_status)
    prefix=[s for s in regs["prefix"] if s!="prefix_carry_selected_0_"]
    add("prefix",q1,prefix,e1,e2,forced=second_status,
        note="第 0 块仅连接 cin。未保留的跨块前缀及 +1 候选包含在共享和组合窗口内。")
    add("sum_select",q1,["shared_sum","shared_reverse_magnitude"],e1,e2,forced=second_status,
        note="起点为 S1 Q，包含跨块前缀和局部候选逻辑。")
    add("leading",q1+["shared_reverse_magnitude"],["shared_leading_zero_count","shared_lzc_zeroes"],e1,e2,
        forced=second_status)
    round_in=["pre_round_exponent","pre_round_mantissa","round_sticky_bits"]
    round_out=["rounded_abs","regular_result","regular_status"]
    core_in=["fp_sum_q","fp_reverse_magnitude","fp_leading_zero_count","fp_lzc_zeroes"]+side_inputs
    first,last=(e2,e3) if retimed_fp else (e1,e2)
    finish_in=regs["fpresult"]["Q"] if retimed_fp else core_in
    finish_status=("interrupted" if reset else mask_status) if retimed_fp else second_status
    add("normalize",finish_in,round_in,first,last,forced=finish_status,note="分界点为规格化器的舍入输入。")
    add("round",round_in,round_out,first,last,forced=finish_status,
        note="只有舍入前后端点均保留时才画独立区间。")
    isolated_mux=any(s in probes for s in round_out)
    finish_out=["fp_result","fp_flags"] if retimed_fp else regs["fpresult"]["D"]
    direct=round_out+(finish_in if retimed_fp else regs["special"]["Q"])
    add("fp_select",direct if isolated_mux else finish_in,finish_out,first,last,
        forced=finish_status,note=("常规结果与特殊值选择。" if isolated_mux else
        "前两者缺少独立的保留端点，显示规格化、RNE 与结果选择的组合窗口。"))
    reg("s2_request",["valid1_CP"],["valid1_Q","c_pipe2"]+regs["meta1"]["Q"],e2,e3,captured,
        "interrupted" if reset else None)
    for kind in ("int","fp"):
        if active("s2_"+kind,fmt):
            reg("s2_"+kind,[kind+"_capture"],regs[kind+"result"]["Q"],e2,e3,captured,second_status)
    result_inputs=["fp_result","fp_flags"] if retimed_fp else regs["fpresult" if is_fp else "intresult"]["Q"]
    add("result",result_inputs+["c_pipe2","valid1_Q"]+regs["meta1"]["Q"],
        regs["e3_result"]["D"] if four else ["result","flags","overflow","out_ctx"],
        e2,e3,forced="interrupted" if reset else None,
        note="ALU 输出打包总线，采样全部 lane 的结果，计算核心探针位于 lane 0。")
    write_d=[f"write{ctx}_D"]
    write_q=[f"write{ctx}_Q"]
    if four:
        write_d += [f"write{ctx}_{bit}_D" for bit in (31,32,511)]
        write_q += [f"write{ctx}_{bit}_Q" for bit in (31,32,511)]
        add("int_overflow",regs["intresult"]["Q"],regs["e3_overflow"]["D"],e2,e3,forced=second_status,
            note="合并优化后的溢出端点通过 S3 数据寄存器 D 核对。")
        reg("s3_result",["packed_capture"],regs["e3_result"]["Q"],e3,commit_edge,result_capture)
        reg("s3_control",["valid2_CP"],["valid2_Q"]+regs["e3_select"]["Q"],e3,commit_edge,result_capture)
        add("writeback",["result","write_select","valid2_Q"],write_d,e3,commit_edge,
            forced=None if committed else "no_commit",
            note="S4 终点为所选上下文的代表性 D。全部 512 位由完整读回比较。")
        add("status",["flags","write_select","valid2_Q"],[f"sticky{ctx}_D",f"pending{ctx}_D"],
            e3,commit_edge,forced=None if committed else "no_commit")
    add("commit",[f"write{ctx}_CP"],write_q,commit_edge,commit_edge+period//4,
        kind="clock_to_q",anchor=commit_edge,forced=None if committed else "no_commit",
        note="上下文寄存器代表位的 CQ，功能校验同时比较完整 512 位。")
    add("seed",forced="precondition")
    hold_end=commit_edge+min(period//4,100000)
    add("pending",[f"pending{ctx}_CP"],[f"pending{ctx}_Q"],e1,hold_end,kind="activity")
    busy_edges=transition(wave,[f"pending{ctx}_Q"],e1,hold_end)
    begin=next((t for t,_,v in busy_edges if v=="1"),None)
    end=next((t for t,_,v in busy_edges if v=="0" and begin is not None and t>begin),None)
    if begin is not None and end is not None:
        rows["pending"].update(residence_ps=[ps(begin),ps(end)],
                               residence_cycles=bisect_right(wave.edges,end)-bisect_right(wave.edges,begin))
    if committed and intvalue(wave.before("io_in_bits_ctx",commit_edge))==ctx:
        horizon=commit_edge+(period if four else 400000)
        end=next((t for t,_,_ in transition(wave,["io_in_bits_ctx","io_in_bits_clear"],commit_edge,horizon)),horizon)
        add("feedback",write_q,["context_acc"],commit_edge,end)
    else:
        add("feedback",forced="context_changed" if committed else "no_commit")
    ordered=[rows[k] for k in (MODULES | FOUR_STAGE_MODULES) if k in rows]
    edges=[origin,e1,e2,e3]+([commit_edge] if four else [])
    trace["observed_activity_cycles"]=observed_activity(ordered,[ps(edge) for edge in edges],period_ps)
    return {**tx,"trace":trace,"sampled":tx_proof,"checks":checks,"numeric_match":all(checks.values()),
            "rows":ordered,"timing_violations":scoped_violations}


def measure(wave, baseline, stimulus, period, taps, registers, violations):
    results=[]
    for case in stimulus:
        fmt=case["format"]
        txs=[measure_transaction(wave,baseline,fmt,tx,period,taps,registers,violations) for tx in case["transactions"]]
        for first,second in zip(txs,txs[1:]):
            a,b=first["trace"]["accepted_ps"],second["trace"]["accepted_ps"]
            if first["ctx"]==second["ctx"] and None not in (a,b):
                first["same_ctx_issue_cycles"]=(b-a)/period
                if registers.get("four_stage") and first["trace"]["commit_ps"] is not None:
                    first["commit_to_reuse_cycles"]=(b-first["trace"]["commit_ps"])/period
        readback={}
        for ctx,exp in case["readback"].items():
            time=wave.edges[exp["cycle"]-1]
            values=dict(state=read_hex(wave,"state",time),sticky=intvalue(wave.before("state_flags",time)))
            values["match"]=(values["state"]==exp["state"] and values["sticky"]==exp["sticky"] and
                              intvalue(wave.before("io_readCtx",time))==ctx)
            readback[ctx]=values
        results.append({**case,"transactions":txs,"observed_readback":readback,
                        "state_match":all(v["match"] for v in readback.values())})
    pair_refs={(c["format"],c["scenario"]):c for c in results if c["evidence_only"]}
    for case in results:
        if case["view_mode"]!="dual":
            continue
        first,second=case["transactions"]
        a,b=first["trace"],second["trace"]
        origin=a["origin_ps"]
        for i,tx in enumerate((first,second),1):
            ref=pair_refs[case["format"],f"dual_reference_t{i}"]["transactions"][0]
            if any(tx[k]!=ref[k] for k in ("ctx","a","b","mask","accumulator","result")):
                raise ValueError("Isolated pair reference used different request data")
            rows={r["id"]:r for r in ref["rows"]}
            for row in tx["rows"]:
                window=rows[row["id"]].get("late_span_ps")
                if window:
                    row["isolated_reference"]=dict(transaction_id=ref["transaction_id"],
                                                    late_span_ps=window,delay_cycles=(window[1]-window[0])/period)
        issue=(b["accepted_ps"]-a["accepted_ps"])/period if None not in (a["accepted_ps"],b["accepted_ps"]) else None
        gap=(b["commit_ps"]-a["commit_ps"])/period if None not in (a["commit_ps"],b["commit_ps"]) else None
        same_edge=a["second_capture_ps"] is not None and a["second_capture_ps"]==b["first_capture_ps"]
        case["pipeline"]=dict(common_origin_ps=origin,issue_interval_cycles=issue,commit_interval_cycles=gap,
                              simultaneous_capture=same_edge,output_valid_continuous=b["output_valid_continuous"],
                              identity_checked=bool(issue==1 and same_edge and first["checks"]["ctx"] and second["checks"]["ctx"]))
    return results


def verify_replay(out, name, corner, fingerprints):
    folder=out/"waveforms"/name
    identity=json.loads((folder/"identity.json").read_text())
    vcs=out/"vcs"/("tt25" if name=="functional" else name)
    origin = fingerprints | {
        "wave_sha256":digest(folder/"wave.vcd"),"log_sha256":digest(folder/"run.log"),
        "tb_sha256":digest(vcs/"tb.sv"),"simulator_sha256":digest(vcs/"simv"),
        "sdf_sha256":corner["sdf_sha256"] if name!="functional" else None,
        "annotation_sha256":digest(vcs/"annotation.log") if name!="functional" else None,
        "delay_column":corner["delay_column"],
    }
    if identity!=origin:
        raise ValueError("Replay provenance mismatch: "+name)
    return folder,identity


def audit_annotation(source, wave, vcs, first, column):
    annotation=(vcs/"annotation.log").read_text()
    warnings=Counter(re.findall(r"Warning-\[([^\]]+)\]",annotation))
    if ("SDF annotation completed" not in annotation or "Total errors: 0" not in annotation or
            set(warnings)-{"SDFCOM_SWC","SDFCOM_NL","SDFCOM_IWSBA"}):
        raise ValueError(f"Unexpected SDF annotation result: {vcs}")
    n=int(re.search(r"Total warnings:\s*(\d+)",annotation)[1])
    if n!=sum(warnings.values()):
        raise ValueError("Incomplete SDF warning inventory")
    with open(source) as f:
        for line in f:
            if "(INSTANCE alu/valid_0_reg)" in line:
                break
        expected_delays=[]
        for line in f:
            if "(TIMINGCHECK" in line or re.match(r"\s*\(CELL\s*$",line):
                break
            # An async clear cell may list falling-only alternatives as ().
            match=re.search(r"IOPATH \(posedge CP\) Q\s*\(([^)]+)",line)
            if match:
                alternatives=[float(v)*1000 for v in match[1].split(":") if v]
                expected_delays.append(alternatives[0 if column=="MINIMUM" else -1])
    if not expected_delays:
        raise ValueError("SDF lacks a rising clock-to-Q arc for the calibration FF")
    first_edge=wave.edges[first["transactions"][0]["accept"]-1]
    rising=next((t for t,_,v in transition(wave,["valid0_Q"],first_edge,first_edge+100000) if v=="1"),None)
    observed=ps(rising-first_edge) if rising is not None else None
    if observed is None or observed<=0:
        raise ValueError(f"SDF CP→Q transition is absent or undelayed: {vcs}")
    expected=min(expected_delays,key=lambda delay:abs(observed-delay))
    if abs(observed-expected)>1:
        raise ValueError(f"SDF CP→Q mismatch {vcs}: expected {expected_delays}, waveform {observed}")
    return dict(observed_clock_to_q_ps=observed,sdf_clock_to_q_ps=expected,annotation_warnings=dict(warnings))


def package(out,snapshot,identity,corners,model,taps,registers,vectors,cases,source_root):
    from .shared_cycle_view import write_viewer
    result_dir=out/"deliverables"
    result_dir.mkdir(parents=True,exist_ok=True)
    netlist=snapshot/"synth.v"
    fingerprints=dict(netlist_sha256=digest(netlist),model_sha256=digest(model),vectors_sha256=digest(vectors))
    baseline_folder,_=verify_replay(out,"functional",corners[0],fingerprints)
    baseline=Wave(baseline_folder/"wave.vcd",taps)
    reference=measure(baseline,None,cases,corners[0]["period_ps"],taps,registers,[])
    failures=[(c["format"],c["scenario"],[t["checks"] for t in c["transactions"]])
              for c in reference if not c["state_match"] or any(not t["numeric_match"] for t in c["transactions"])]
    if failures:
        raise ValueError(f"Functional baseline failed: {failures[:4]}")
    modules=MODULES | (FOUR_STAGE_MODULES if registers.get("four_stage") else {})
    if registers.get("retimed_fp"):
        modules=modules | {"s2_fp":(RETIMED_FP_CAPTURE,"fp")}
    runs=[]
    for corner in corners:
        name=corner["corner"]
        folder,proof=verify_replay(out,name,corner,fingerprints)
        wave=Wave(folder/"wave.vcd",taps)
        annotations=audit_annotation(corner["sdf"],wave,out/"vcs"/name,cases[0],corner["delay_column"])
        violations=parse_violations((folder/"run.log").read_text())
        measured=measure(wave,baseline,cases,corner["period_ps"],taps,registers,violations)
        for c in (c for c in measured if not c["evidence_only"]):
            active_ids={key for key in modules if active(key,c["format"])}
            if any({r["id"] for r in tx["rows"]}!=active_ids for tx in c["transactions"]):
                raise ValueError(f"Missing alignment row in {name} {c['format']}")
        summary=dict(transactions=sum(len(c["transactions"]) for c in measured),
                     numeric_matches=sum(t["numeric_match"] for c in measured for t in c["transactions"]),
                     state_matches=sum(c["state_match"] for c in measured),scenarios=len(measured),
                     violations=len(violations),dual_identity_matches=sum(c["pipeline"]["identity_checked"]
                         for c in measured if c["view_mode"]=="dual"))
        run=dict(corner=name,period_ps=corner["period_ps"],delay_column=corner["delay_column"],
                 setup_ps=corner["setup_ps"],hold_ps=corner["hold_ps"],stage_sta=corner["stages"],
                 summary=summary,annotation=annotations,proof=proof,cases=measured,
                 waveform=os.path.relpath(folder/"wave.vcd",result_dir),
                 paths=os.path.relpath(corner["paths"],result_dir),
                 log=os.path.relpath(folder/"run.log",result_dir),
                 annotation_log=os.path.relpath(out/"vcs"/name/"annotation.log",result_dir))
        json_name=f"{name}.json"
        (result_dir/json_name).write_text(json.dumps(run,ensure_ascii=False,indent=2)+"\n")
        runs.append({**run,"json":json_name})
        print(name,summary,flush=True)
    write_viewer(result_dir,snapshot,identity,runs,taps,modules,COLORS,source_root)
    return result_dir
