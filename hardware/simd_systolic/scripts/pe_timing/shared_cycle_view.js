"use strict";
const $ = id => document.getElementById(id);
const data = JSON.parse($("cycle-data").textContent);
const formats = {I4:"INT4",I8:"INT8",I16:"INT16",I32:"INT32",F4:"FP4 E2M1",F8:"FP8 E5M2",F16:"FP16",BF16:"BF16",F32:"FP32"};
const scenarios = {single:"定向单笔",dual:"双笔连续注入",independent:"连续独立上下文",feedback:"同上下文反馈",
  masked:"lane 屏蔽",arithmetic:"算术边界向量",isolated:"隔离重放",reset:"E2 复位中断",
  reset_e3:"E3 复位中断",reset_e4:"E4 复位中断",special:"浮点特殊值"};
const stageLabels = {S1_shared:"S1 共享算术",S1_fp_metadata:"S1 浮点元数据",
  S2_int:"S2 整数",S2_fp:"S2 浮点",S3_int:"S3 整数",S3_fp:"S3 浮点",
  S3_control:"S3 控制",S4_writeback:"S4 上下文写回",E4_feedback:"E4→E5 反馈",status_ports:"状态输出"};
const rowStates = {
  no_transition:"观测点未翻转",unmapped:"缺独立端点",unsettled:"捕获前有 X/Z",
  unpaired_transition:"输出翻转未与输入配对",combined:"并入乘数选择",masked_lane:"lane 0 已屏蔽",
  interrupted:"复位中断",no_commit:"本笔未提交",precondition:"事务前初始化",context_changed:"当前 ctx 未保持选中"
};
const info = data.modules;
const svgNS = "http://www.w3.org/2000/svg";
let selected = null;

function svgNode(parent,tag,attrs={},value) {
  const e=document.createElementNS(svgNS,tag);
  for (const [k,v] of Object.entries(attrs)) e.setAttribute(k,v);
  if (value!==undefined) e.textContent=value;
  parent.append(e);
  return e;
}
function text(parent,x,y,label,style={}) {
  return svgNode(parent,"text",{x,y,"font-size":12,fill:"#292320",...style},label);
}
function list(id,items,fallback) {
  const field=$(id), choice=field.value||fallback;
  field.replaceChildren(...items.map(([value,label])=>new Option(label,value)));
  if (items.some(([value])=>value===choice)) field.value=choice;
}
function current() {
  const run=data.runs.find(r=>r.corner===$("corner").value);
  const c=run.cases.find(c=>c.format===$("format").value && c.scenario===$("scenario").value);
  return {run,c,tx:c.transactions[Number($("transaction").value)]};
}
function active(id,fmt) {
  const group=info[id][1];
  if (group==="all") return true;
  return group===(fmt.startsWith("I")?"int":"fp");
}
function update() {
  list("corner",data.runs.map(r=>[r.corner,r.corner+" · "+r.delay_column]),"tt25");
  const run=data.runs.find(r=>r.corner===$("corner").value);
  list("format",[...new Set(run.cases.map(c=>c.format))].map(f=>[f,formats[f]]),"I8");
  const cases=run.cases.filter(c=>!c.evidence_only && c.format===$("format").value);
  list("scenario",cases.map(c=>[c.scenario,scenarios[c.scenario]]),"single");
  const c=cases.find(c=>c.scenario===$("scenario").value);
  list("transaction",c.transactions.map((t,i)=>[String(i),t.transaction_label+" · ctx "+t.ctx]),"0");
  if (selected && !active(selected,c.format)) selected=null;
  draw();
}
function keyboard(e,action) {
  e.addEventListener("click",action);
  e.addEventListener("keydown",event=>{
    if (event.key==="Enter" || event.key===" ") {
      event.preventDefault();
      action();
    }
  });
}
function pick(id,track=null) {
  if (track!==null) $("transaction").value=String(track);
  if (!active(id,$("format").value)) {
    $("format").value=({int:"I8",fp:"F16"})[info[id][1]];
  }
  selected=id;
  update();
}
function draw() {
  const {run,c,tx}=current();
  $("identity").textContent="单 PE · 布局前 VCS/SDF · ZeroWireload · lane 0 算术探针 · 网表 "+data.netlist_sha256.slice(0,12);
  for (const [id,link] of Object.entries({wave:run.waveform,paths:run.paths,log:run.log,
      annotation:run.annotation_log,"run-json":run.json})) $(id).href=link;
  const filename={I8:"int8",F16:"fp16"}[c.format];
  const pdf=$("cycle-pdf");
  pdf.hidden=!(filename && run.corner==="tt25" && ["single","dual"].includes(c.scenario));
  if (!pdf.hidden) pdf.href="pe_cycle_alignment_"+filename+(c.scenario==="dual"?"_dual":"")+".pdf";
  $("status").textContent=run.corner+" · setup "+run.setup_ps.toFixed(2)+" ps · hold "+run.hold_ps.toFixed(2)+
    " ps · "+tx.transaction_label+" 数值"+(tx.numeric_match?"通过":"失败")+" · ctx 读回"+(c.state_match?"通过":"失败")+
    " · 本笔 VCS 违例 "+tx.timing_violations.length+" 条";
  $("stage-slack").hidden=!data.four_stage;
  if (data.four_stage) $("stage-metrics").replaceChildren(...Object.entries(run.stage_sta).map(([group,slack])=>{
    const tr=document.createElement("tr");
    for (const value of [stageLabels[group]??group,slack.setup.wns_ps.toFixed(2),slack.hold.wns_ps.toFixed(2)]) {
      tr.insertCell().textContent=value;
    }
    return tr;
  }));
  const row=tx.rows.find(r=>r.id===selected);
  const detail=[tx.transaction_id+" · ctx "+tx.ctx+" · mask 0x"+tx.mask.toString(16)];
  if (row) {
    detail.push(row.label+" · "+metrics(row),row.notes);
    if (row.window_ps) detail.push("采样窗口 "+row.window_ps.join(" → ")+" ps");
    if (row.reference_ps!==null && row.stable_ps!==null) detail.push("首个输入事件 "+row.reference_ps+
      " ps · 输出末次翻转 "+row.stable_ps+" ps");
    const alias=key=>data.probes[key].scope+"."+data.probes[key].expression;
    for (const [label,items] of [["输入",row.inputs],["输出",row.outputs]]) {
      if (items.length) detail.push(label+" "+items.slice(0,5).map(alias).join("、")+
        (items.length>5?" 等 "+items.length+" 个":""));
    }
    if (row.isolated_reference) detail.push("隔离对照 "+row.isolated_reference.transaction_id+" · "+
      row.isolated_reference.late_span_ps.join(" → ")+" ps · 时间轴按实际双笔波形绘制");
    for (const ref of data.sources[selected]??[]) detail.push(ref);
  } else {
    detail.push("从微架构或时间行选择模块可查看探针与观察区间。双笔视图中点击 T1/T2 可切换详情。");
  }
  $("detail").textContent=detail.filter(Boolean).join("\n");
  for (const el of $("architecture").querySelectorAll("[data-cycle-id]")) {
    const selectedHere=el.dataset.cycleId===selected;
    el.classList.toggle("picked",selectedHere);
    el.setAttribute("aria-pressed",String(selectedHere));
  }
  timeline(run,c,tx);
}
function metrics(row) {
  const out=[];
  if (row.residence_cycles!==undefined) out.push(row.residence_cycles.toFixed(3)+"c 驻留");
  if (row.delay_ps!==null && row.kind!=="activity" && row.kind!=="event") {
    out.push((row.kind==="clock_to_q"?"CQ ":"")+row.delay_cycles.toFixed(3)+"c / "+row.delay_ps.toFixed(1)+" ps");
  }
  if (!out.length) out.push(row.flags.map(f=>rowStates[f]??f).join(" · ")||"区间见波形");
  if (row.late_span_ps) out.push("晚到 "+row.late_delay_cycles.toFixed(3)+"c");
  if (row.capture_coincident_ps!=null) out.push("沿上变化");
  if (row.isolated_reference) out.push("隔离对照晚到");
  if (row.timing_checks.length) out.push("违例 "+row.timing_checks.length);
  return out.join(" · ");
}
function timeline(run,c,tx) {
  const svg=$("timeline"), pair=c.view_mode==="dual", txs=pair?c.transactions:[tx];
  const origin=pair?c.pipeline.common_origin_ps:tx.trace.origin_ps, period=run.period_ps;
  const ids=Object.keys(info).filter(id=>active(id,c.format));
  const rowsByTx=txs.map(t=>new Map(t.rows.map(row=>[row.id,row])));
  const w=1496,left=350,right=1070,top=pair?247:137,rowHeight=pair?43:28,h=top+rowHeight*ids.length+68;
  const last=Math.max((pair?4.30:3.30)+(data.four_stage?1:0),...txs.flatMap(t=>t.rows.map(r=>
    ((r.late_span_ps?.[1]??r.stable_ps??r.residence_ps?.[1]??origin)-origin)/period)));
  const at=ps=>left+(ps-origin)/period/last*(right-left);
  const cycle=ps=>ps===null?"—":((ps-origin)/period).toFixed(3)+"c";
  svg.replaceChildren();
  for (const [k,v] of Object.entries({viewBox:"0 0 "+w+" "+h,width:w,height:h,
    "font-family":"Noto Sans CJK SC, sans-serif",role:"group","aria-label":"共享 PE 模块 cycle 对齐图"})) svg.setAttribute(k,v);
  svgNode(svg,"rect",{width:w,height:h,fill:"#fff"});
  const pattern=svgNode(svgNode(svg,"defs"),"pattern",{id:"t2",width:5,height:5,patternUnits:"userSpaceOnUse",
    patternTransform:"rotate(35)"});
  svgNode(pattern,"line",{x1:0,x2:0,y1:0,y2:5,stroke:"#fff","stroke-width":1.2});
  text(svg,16,30,(pair?"双笔连续注入 · ":"")+"共享 PE 模块 cycle 对齐图",{"font-size":22,"font-weight":700});
  text(svg,w-16,27,run.corner+" · "+run.delay_column+" · "+formats[c.format]+" · "+period+" ps/c · lane 0",{"text-anchor":"end"});
  text(svg,16,51,"TSMC7 布局前 VCS/SDF · 灰条为驻留 · 彩条为波形观测窗口 · 网表 "+data.netlist_sha256.slice(0,12));
  const gap=x=>x===null?"—":x.toFixed(3)+"c";
  if (pair) {
    text(svg,16,72,"T1 实填 / T2 斜纹 · 发射间隔 "+gap(c.pipeline.issue_interval_cycles)+
      " · 提交间隔 "+gap(c.pipeline.commit_interval_cycles)+
      (c.pipeline.output_valid_continuous?" · 输出 valid 连续，以 ctx 区分事务":""));
    for (const [i,t] of txs.entries()) {
      const tr=t.trace,yy=108+31*i;
      text(svg,16,yy+15,t.transaction_label+" · ctx "+t.ctx,{"font-weight":700});
      const retimed=data.retimed_fp_output && !c.format.startsWith("I");
      const middle=c.format.startsWith("I")?"前缀进位 / 结果":retimed?"前缀进位 / 幅值 / 首位":"前缀进位 / 规格化 / RNE";
      const windows=[[tr.launch_ps,tr.first_capture_ps,"Booth / CSA / 局部和","#fff2cc"],
                     [tr.first_capture_ps,tr.second_capture_ps,middle,"#f8cecc"]];
      if (data.four_stage) {
        windows.push([tr.second_capture_ps,tr.third_capture_ps,"舍入 / 打包","#f8cecc"],
          [tr.third_capture_ps,tr.commit_ps,"上下文写回","#dedbd7"]);
      } else windows.push([tr.second_capture_ps,tr.commit_ps,retimed?"规格化 / RNE / 写回":"打包 / 写回","#dedbd7"]);
      for (const [a,b,label,fill] of windows) {
        if (a===null||b===null) continue;
        const attrs={x:at(a),y:yy,width:at(b)-at(a),height:21,rx:3};
        svgNode(svg,"rect",{...attrs,fill,stroke:"#aaa","stroke-width":.75});
        if (i) svgNode(svg,"rect",{...attrs,fill:"url(#t2)"});
        if (attrs.width>110) text(svg,(at(a)+at(b))/2,yy+14,label,{"font-size":10,"text-anchor":"middle"});
      }
      text(svg,right+14,yy+14,t.numeric_match?"数值通过":"数值失败",{"font-weight":700,fill:t.numeric_match?"#39322d":"#a02e29"});
    }
  }
  for (const [i,t] of txs.entries()) {
    const tr=t.trace;
    const events=[["驱动",tr.launch_ps],["捕获 1",tr.first_capture_ps],["捕获 2",tr.second_capture_ps],
      ...(data.four_stage?[["捕获 3",tr.third_capture_ps]]:[]),
      ["结果有效",tr.output_valid_continuous?null:tr.result_valid_ps],["提交",tr.commit_ps],["复位",tr.reset_ps]]
      .filter(([,v])=>v!==null);
    let feedback=t.same_ctx_issue_cycles!==undefined?" · 同 ctx 发射间隔 "+t.same_ctx_issue_cycles.toFixed(3)+"c":"";
    if (t.commit_to_reuse_cycles!==undefined) feedback+=" · 写回→复用 "+t.commit_to_reuse_cycles.toFixed(3)+"c";
    text(svg,16,pair?185+i*20:75,t.transaction_label+" · "+events.map(([k,v])=>k+" "+cycle(v)).join("  →  ")+feedback);
    for (const [event,time] of events) {
      const x=at(time),g=svgNode(svg,"g",{"data-event":event,"data-track":t.transaction_label,"data-cycle":(time-origin)/period});
      if (pair && event!=="结果有效") svgNode(g,"line",{x1:x,x2:x,y1:106+i*31,y2:131+i*31,stroke:"#68574f"});
      svgNode(g,"title",{},t.transaction_label+" "+event+" "+cycle(time));
    }
  }
  text(svg,16,top-13,"微架构模块",{"font-weight":700});
  text(svg,right+14,top-13,"实测驻留 / 传播 / 状态",{"font-weight":700});
  for (let i=0;i<=Math.floor(last);i++) {
    const x=at(origin+i*period);
    text(svg,x,pair?97:116,"cycle "+i,{"text-anchor":"middle","font-size":11});
    svgNode(svg,"line",{x1:x,x2:x,y1:top-2,y2:h-55,stroke:"#a29a91","stroke-dasharray":"3 4"});
  }
  for (const [i,id] of ids.entries()) {
    const y=top+i*rowHeight, tone=data.colors[id]??"#655d55";
    const group=svgNode(svg,"g",{"data-cycle-row":id,role:"button",tabindex:0,
      "aria-pressed":String(selected===id),"aria-label":info[id][0]});
    keyboard(group,()=>pick(id));
    svgNode(group,"rect",{x:7,y,width:w-14,height:rowHeight-1,
      fill:selected===id?"#fff2cc":i%2?"#f9f6f2":"#fff","fill-opacity":.65});
    svgNode(group,"rect",{x:17,y:y+rowHeight/2-4,width:8,height:8,rx:2,fill:tone});
    text(group,32,y+rowHeight/2+4,info[id][0],{"font-size":11});
    for (const [j,t] of txs.entries()) {
      const row=rowsByTx[j].get(id), mid=pair?y+11+j*20:y+14;
      const band=svgNode(group,"g",{"data-track":t.transaction_label,"data-transaction-id":t.transaction_id,
        "data-module":id,role:"button",tabindex:0,"aria-label":t.transaction_label+" "+info[id][0]});
      keyboard(band,()=>pick(id,pair?j:null));
      band.addEventListener("click",ev=>ev.stopPropagation());
      band.addEventListener("keydown",ev=>ev.stopPropagation());
      svgNode(band,"rect",{x:left-33,y:mid-8,width:w-left+22,height:17,fill:"transparent"});
      if (pair) text(band,left-27,mid+3,t.transaction_label,{"font-size":9});
      const bar=(a,b,color,height,offset=0)=>{
        const attrs={x:at(a),y:mid-height/2+offset,width:Math.max(1.5,at(b)-at(a)),height,rx:1.4};
        svgNode(band,"rect",{...attrs,fill:color});
        if (pair && j) svgNode(band,"rect",{...attrs,fill:"url(#t2)"});
      };
      if (row.residence_ps) bar(...row.residence_ps,"#c6c4c1",8);
      if (row.stable_ps!==null && !["event","activity"].includes(row.kind)) {
        bar(row.reference_ps,row.stable_ps,tone,5);
        svgNode(band,"circle",{cx:at(row.stable_ps),cy:mid,r:2.1,fill:tone});
      }
      if (row.late_span_ps) bar(...row.late_span_ps,"#b85450",2,6);
      if (id==="input") svgNode(band,"circle",{cx:at(t.trace.launch_ps),cy:mid,r:3,fill:"#66747e"});
      if (id==="commit" && t.trace.commit_ps!==null) {
        const x=at(t.trace.commit_ps);
        svgNode(band,"line",{x1:x,x2:x,y1:mid-6,y2:mid+6,stroke:"#433933"});
      }
      const label=id==="input"?"驱动 "+cycle(t.trace.launch_ps):
        id==="commit" && t.trace.commit_ps!==null?"提交 "+cycle(t.trace.commit_ps)+" · "+metrics(row):metrics(row);
      text(band,right+14,mid+4,(pair?t.transaction_label+"  ":"")+label,
        {"font-size":10,fill:row.late_span_ps||row.timing_checks.length?"#a02e29":"#392f2a"});
    }
  }
  text(svg,16,h-35,pair?(c.pipeline.simultaneous_capture?"同一上升沿捕获 T1 第二级与 T2 第一级":"两笔捕获身份见波形")+
    " · 独立端点折叠的模块保留对应行":"捕获沿按波形编号 · 组合窗口可能重叠 · 无翻转与缺端点分别标记",
    {"font-size":11});
  text(svg,16,h-17,"全局 setup "+run.setup_ps.toFixed(2)+" ps / hold "+run.hold_ps.toFixed(2)+" ps · "+
    txs.map(t=>t.transaction_label+" 校验"+(t.numeric_match?"通过":"失败")).join(" · ")+
    (data.four_stage?" · 组合观测窗口与全 lane STA 裕量分别统计":""),{"font-size":11});
}
for (const e of $("architecture").querySelectorAll("[data-cycle-id]")) {
  const id=e.dataset.cycleId;
  e.setAttribute("role","button");
  e.setAttribute("tabindex","0");
  e.setAttribute("aria-label",info[id][0]);
  keyboard(e,()=>pick(id));
}
for (const id of ["corner","format","scenario","transaction"]) $(id).addEventListener("change",update);
$("export").addEventListener("click",()=>{
  const url=URL.createObjectURL(new Blob([new XMLSerializer().serializeToString($("timeline"))],{type:"image/svg+xml"}));
  const link=document.createElement("a");
  link.href=url; link.download="pe_module_cycle.svg"; link.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
});
update();
