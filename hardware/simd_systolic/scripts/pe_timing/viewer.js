"use strict";
const $ = id => document.getElementById(id);
const data = JSON.parse($("data").textContent);
const controls = ["corner","format","scenario","transaction"];
const names = {I4:"INT4", I8:"INT8", I16:"INT16", I32:"INT32", I64:"INT64",
  F4:"FP4 E2M1", F8:"FP8 E5M2", F16:"FP16", BF16:"BF16", F32:"FP32", F64:"FP64",
  single:"定向单笔",independent:"连续独立上下文",dual:"双笔连续注入",feedback:"同上下文反馈",masked:"lane 屏蔽",
  arithmetic:"乘积、进位与次正规数", isolated:"隔离重放", reset:"复位中断",special:"浮点特殊值旁路"};
// Vector fills and strokes sampled directly from Ten-Four v3, p. 3, Fig. 2.
const fig2 = {
  ink:"#000000", neutral:"#ffffff", gate:"#f5f5f5", gateStroke:"#666666",
  arithmetic:{fill:"#fff2cc",stroke:"#d6b656"},
  exponent:{fill:"#f8cecc",stroke:"#b85450"},
  integerAdd:{fill:"#e1d5e7",stroke:"#9673a6"},
  register:{fill:"#c7c7c7",stroke:"#000000"}, clock:"#647687"
};
function moduleTone(id) {
  if (/^(s[12](?:_valid)?|commit|pending)$/.test(id)) return fig2.register;
  if (id==="int_add") return fig2.integerAdd;
  if (/fp_(align|exp_delta|norm_shift)$/.test(id)) return fig2.exponent;
  if (/^(gate_|int_mul|fp_(product|sum|lzc|norm|c_|round))/.test(id)) return fig2.arithmetic;
  return {fill:fig2.neutral,stroke:fig2.gateStroke};
}
const branchOf = fmt => fmt === "F64" ? "fp64" : fmt.startsWith("I") ? "int" : "fp32";
const branchFormat = {int:"I8", fp32:"F8", fp64:"F64"};
const arithmeticFor = fmt => data.groups[fmt.startsWith("I") ? fmt : fmt === "F64" ? "FP64" : "FP32"];
const displayLabel = (id, label) => ({s1:"乘积 / 中间结果寄存器", s2:"算术结果寄存器",
  s1_valid:"输入级 valid / 元数据", s2_valid:"输出级 valid / 元数据", valid_wire:"级间 valid 连线",
  int_add:"累加加法 / 输入选择", fp_sum_select:"累加结果选择", fp_round_select:"舍入 / 特殊值选择"
}[id] ?? label);
let selection = null;
let selectedCycle = null;
let cycleIndex = new Map();
const ns = "http://www.w3.org/2000/svg";
function node(parent,tag,attributes={},content) {
  const child = document.createElementNS(ns,tag);
  for (const [key,value] of Object.entries(attributes)) child.setAttribute(key,value);
  if (content !== undefined) child.textContent = content;
  parent.append(child);
  return child;
}
function txt(parent,x,y,value,extra={}) {
  return node(parent,"text",{x,y,fill:fig2.ink,"font-size":12,...extra},value);
}
function rtlFlow(rule) {
  if (!data.diagram.rules[rule]) throw new Error("Missing diagram evidence: "+rule);
  return {"data-rtl-flow":rule};
}
function evidenceTitle(parent,rule) {
  const refs=data.diagram.rules[rule];
  if (!refs) throw new Error("Missing diagram evidence: "+rule);
  node(parent,"title",{},refs.map(ref=>ref.path+":"+ref.line+" · "+ref.expression).join("\n"));
}
function moduleEvidence(id,branch) {
  if (id==="s1") return branch==="int"?"int_mul":"fp_mid";
  if (id==="s2") return branch==="int"?"int_acc":"fp_result_reg";
  if (id==="expand") return branch==="fp64"?"fp64_input":"fp32_input";
  return data.diagram.modules[id];
}
function startSvg(svg,w,h,label) {
  svg.replaceChildren();
  for (const [name,value] of Object.entries({viewBox:`0 0 ${w} ${h}`,width:w,height:h,
      role:"group","aria-label":label,"font-family":"system-ui, sans-serif"})) svg.setAttribute(name,value);
  node(svg,"rect",{width:w,height:h,fill:"#fff"});
}
function interactive(parent,row, select = () => {selection=row.id; draw();}, key = row.id, active = true) {
  const el = node(parent,"g",{"data-module-id":key,"data-measurement-id":row.id,"aria-label":row.label,
    "aria-pressed":String(active && selection===row.id),role:"button",tabindex:0});
  el.addEventListener("click",select);
  el.addEventListener("keydown",ev=>{
    if (ev.key==="Enter" || ev.key===" ") {
      ev.preventDefault();
      const svg=parent.closest("svg");
      select();
      svg.querySelector(`[data-module-id="${key}"]`)?.focus({preventScroll:true});
    }
  });
  return el;
}
function fillSelect(id, values, initial) {
  const el = $(id);
  const choice = el.value || initial;
  el.replaceChildren(...values.map(([value,label])=>new Option(label,value)));
  if (values.some(([value])=>value===choice)) el.value=choice;
}
function current() {
  const r=data.runs.find(r=>r.corner===$("corner").value);
  const c=r.cases.find(c=>c.format===$("format").value && c.scenario===$("scenario").value);
  return {r,c,t:c.transactions[Number($("transaction").value)]};
}
function update() {
  fillSelect("corner",data.runs.map(r=>[r.corner,`${r.corner} · ${r.delay_column}`]),"tt25");
  const r=data.runs.find(r=>r.corner===$("corner").value);
  const formats=[...new Set(r.cases.map(c=>c.format))];
  fillSelect("format",formats.map(f=>[f,names[f]]),"I8");
  branchFormat[branchOf($("format").value)]=$("format").value;
  const cases=r.cases.filter(c=>c.format===$("format").value&&!c.evidence_only);
  fillSelect("scenario",cases.map(c=>[c.scenario,names[c.scenario]]),"arithmetic");
  const c=cases.find(c=>c.scenario===$("scenario").value);
  $("transaction-label").textContent=c.view_mode==="dual"?"详情事务（图中同时显示两笔）":"事务";
  fillSelect("transaction",c.transactions.map((t,i)=>[String(i),t.transaction_label+" · ctx "+t.ctx]),"0");
  draw();
}
function architectureOverview(svg, fmt) {
  const activeBranch=branchOf(fmt);
  const w=1528,h=1018,first=520,second=792,railHeight=32;
  startSvg(svg,w,h,"TSMC7 Streaming F2 PE · MAC 数据通路");
  svg.dataset.architectureView="overview";
  txt(svg,30,34,"TSMC7 Streaming PE · MAC 微架构",{"font-size":23,"font-weight":720});
  txt(svg,1490,34,"F2 · 单 lane 数据通路",{"font-size":13,"text-anchor":"end",fill:"#555"});
  const defs=node(svg,"defs");
  for (const [id,color] of [["data",fig2.ink],["control",fig2.clock],["exception",fig2.exponent.stroke]]) {
    const marker=node(defs,"marker",{id:"pe-"+id,viewBox:"0 0 8 8",refX:7,refY:4,
      markerWidth:5,markerHeight:5,orient:"auto"});
    node(marker,"path",{d:"M0 0 L8 4 L0 8 Z",fill:color,"data-presentation":"arrowhead-glyph"});
  }

  function flow(d,rule,type="data",target=null) {
    const control=type==="control",exception=type==="exception";
    const color=control?fig2.clock:exception?fig2.exponent.stroke:fig2.ink;
    const path=node(svg,"path",{d,fill:"none",stroke:color,"stroke-width":type==="feedback"?1.55:1.12,
      "stroke-dasharray":control?"4 3":exception?"6 3":"none",
      "marker-end":"url(#pe-"+(type==="feedback"?"data":type)+")",...rtlFlow(rule)});
    evidenceTitle(path,rule);
    if (target) {
      path.dataset.cycleTarget=target;
      path.setAttribute("aria-label","定位 累加反馈 C");
      bindAlignedElement(path,()=>target);
    }
    return path;
  }

  const visible=new Map();
  function block(id,x,y,width,height,lines,options={}) {
    const {color=fig2.neutral,shape="box",rule,selectedFormat=null,branch="common",heading=false,
      cycleLabel=lines[0]}=options;
    const logicalId=id?.split(":").at(-1);
    const evidence=rule??moduleEvidence(logicalId,branch);
    const active=(branch==="common"||branch===activeBranch)&&(!selectedFormat||fmt===selectedFormat);
    const selected=id&&id===selectedCycle&&active;
    const g=id?interactive(svg,{id:logicalId,label:lines[0]},()=>pickCycle(id),id,active):node(svg,"g");
    if (id) {
      visible.set(id,{element:g,label:cycleLabel,x,y,tone:typeof color==="string"?null:color});
      g.setAttribute("aria-pressed",String(!!selected));
    }
    g.dataset.rtlNode=evidence;
    g.dataset.shape=shape;
    evidenceTitle(g,evidence);
    const tone=typeof color==="string"?{fill:color,stroke:"#aaa198"}:color;
    const attrs={fill:tone.fill,stroke:selected?fig2.ink:tone.stroke,"stroke-width":selected?2.3:1};
    if (shape==="mux") {
      node(g,"polygon",{points:[x+","+y,(x+width)+","+y,(x+width-10)+","+(y+height),
        (x+10)+","+(y+height)].join(" "),...attrs});
    } else {
      node(g,"rect",{x,y,width,height,rx:shape==="reg"?0:5,...attrs});
    }
    const lineHeight=16;
    const baseline=heading?y+26:y+height/2-(lines.length-1)*lineHeight/2+4;
    for (const [i,line] of lines.entries()) txt(g,x+width/2,baseline+i*lineHeight,line,
      {"text-anchor":"middle","font-size":i?11:width<105?11:13,"font-weight":i?400:650,fill:i?"#423b35":"#171310"});
    return g;
  }
  function label(x,y,value,rule,extra={}) {
    txt(svg,x,y,value,{"font-size":11,fill:"#504840","data-rtl-node":rule,...extra});
  }
  function integerTile(format,id,x,y,lines,tone,rule) {
    const tile=block(null,x,y,92,68,lines,{rule,color:fmt===format?tone:fig2.neutral});
    tile.setAttribute("role","button");
    tile.setAttribute("tabindex","0");
    tile.setAttribute("aria-label",names[format]+" "+(id==="int_mul"?"有符号乘法":"符号扩展与累加"));
    tile.setAttribute("aria-pressed",String(fmt===format && selectedCycle==="int:"+id));
    tile.dataset.overviewIntegerTile=id+":"+format;
    const select=()=>{
      $("format").value=format;
      selection=id;
      selectedCycle="int:"+id;
      update();
      svg.querySelector('[data-overview-integer-tile="'+id+':'+format+'"]').focus({preventScroll:true});
    };
    tile.addEventListener("click",select);
    tile.addEventListener("keydown",event=>{
      if (event.key==="Enter" || event.key===" ") {
        event.preventDefault();
        select();
      }
    });
  }

  for (const y of [first,second]) {
    node(svg,"rect",{x:29,y,width:1459,height:railHeight,fill:fig2.register.fill,stroke:fig2.ink,
      "data-register-boundary":""});
    node(svg,"path",{d:"M30 "+(y+6)+" l14 10 -14 10 Z",fill:fig2.clock,stroke:fig2.ink,
      "data-presentation":"clock-glyph"});
  }

  const intPaths=Object.entries(data.groups).filter(([,group])=>group.signed)
    .map(([format,group],i)=>({format,group,x:174+i*106}));
  const floats=[["fp32",758,24],["fp64",1128,53]];
  const titles=[["int",174,"整数 MAC"],["fp32",758,"FP32 FMA 核"],["fp64",1128,"FP64 FMA 核"]];
  for (const [branch,x,title] of titles) {
    const g=node(svg,"g",{"data-branch":branch,"data-active":String(branch===activeBranch)});
    txt(g,x,139,title,{"font-size":17,"font-weight":700});
  }

  flow("M 631 91 V 108 H 441 V 170","int_operands");
  flow("M 631 108 H 902 V 170","fp32_input");
  flow("M 902 108 H 1280 V 170","fp64_input");
  flow("M 890 72 H 1050","context","control");
  flow("M 370 74 H 91 V 169","pending","control");
  flow("M 91 139 H 23 V 505 H 91 V 520","valid","control");
  flow("M 91 552 V 645","valid","control");
  flow("M 91 677 V 792","valid","control");
  flow("M 62 552 H 40 V 768 H 62 V 792","metadata","control");
  flow("M 91 824 V 848 H 571 V 868","metadata","control");
  label(36,736,"fmt / ctx / mask","metadata");
  label(111,839,"延迟元数据 / 原 C","metadata");

  flow("M 1373 91 V 156 H 710 V 501 H 241 V 520","context");
  flow("M 1373 156 H 1406 V 170","fp_c_input");
  flow("M 1036 156 V 170","fp_c_input");
  label(719,151,"C · 按各格式取 lane 位段","context");

  for (const {format,x} of intPaths) {
    const center=x+50;
    flow("M "+center+" 212 V 232","int_operands");
    flow("M "+center+" 361 V 520","int_mul");
    if (format!=="I4") flow("M "+(center+17)+" 501 V 520","int_mul");
    flow("M "+center+" 552 V 616","int_acc");
    flow("M "+center+" 743 V 792","int_acc");
    flow("M "+center+" 824 V 855 H 695 V 868","int_mask");
  }
  label(178,479,"P · 有符号乘积","int_mul");
  label(708,496,"C · 原累加值","context",{"text-anchor":"end"});

  for (const [branch,x,p] of floats) {
    const wide=branch==="fp64";
    const key=id=>branch+":"+id;
    const cx=x+127;
    const bus=x+291;
    flow("M "+(x+82)+" 216 V 242","fp_class");
    flow("M "+(x+278)+" 216 V 229 H "+(x+220)+" V 242","fp_class");
    flow("M "+(x+62)+" 280 V 306","fp_product");
    flow("M "+(x+190)+" 280 V 306","fp_align");
    flow("M "+(x+62)+" 365 V 392","fp_shift");
    flow("M "+(x+190)+" 365 V 392","fp_addend");
    flow("M "+(x+244)+" 263 H "+bus+" V 306","fp_special","exception");
    flow("M "+bus+" 365 V 520","fp_special","exception");
    flow("M "+cx+" 458 V 472","fp_sum_select");
    flow("M "+cx+" 501 V 520","fp_mid");
    flow("M "+cx+" 552 V 578","fp_lzc");
    flow("M "+(x+210)+" 552 H "+(x+261)+" V 650 H "+(x+245),"fp_norm");
    flow("M "+cx+" 616 V 629","fp_norm");
    flow("M "+cx+" 672 V 684","fp_round");
    flow("M "+cx+" 727 V 744","fp_regular");
    flow("M "+bus+" 552 V 762 H "+(x+245),"fp_special_mux","exception");
    flow("M "+cx+" 778 V 792","fp_result_reg");
    flow("M "+cx+" 824 V 855 H "+(wide?900:788)+" V 868","result");
    label(x+10,383,"P << 2","fp_shift");
    label(x+244,383,"C / cin","fp_addend",{"text-anchor":"end"});

    const b=(id,dx,y,width,height,lines,options={})=>block(key(id),x+dx,y,width,height,lines,{branch,...options});
    b("expand",0,170,206,46,wide?["FP64 A/B 选择","FP64 · 1 lane"]:
      ["低精度扩展 / FP32 直通","FP4 E2M1 · FP8 E5M2 · FP16 · BF16","16 / 8 / 4 / 4 / 2 lanes"],
      {shape:"mux"});
    b("fp_c_input",218,170,119,46,["C 选择",(wide?64:32)+" 位 · fmt / mask"],{shape:"mux"});
    b("fp_class",0,242,244,38,["A / B / C 分类、解包","符号 / 指数 / 含隐藏位的尾数"]);
    b("fp_product",0,306,126,59,["尾数乘法",p+" × "+p+" → "+2*p+" 位","无符号"],
      {color:fig2.arithmetic,shape:"mul",cycleLabel:"尾数乘法 · "+p+" × "+p+" → "+2*p+" 位"});
    b("fp_align",136,306,118,59,["指数差与 C 对齐","C 尾数右移","丢弃位归约 sticky"],{color:fig2.exponent});
    b("fp_special",264,306,73,59,["特殊值判定","NaN / Inf","结果与状态"],{color:fig2.exponent});
    b("fp_sum",0,392,254,66,[(3*p+4)+" 位并行前缀加法 × 2",
      "正向 P ± C  ｜  反向 C − P","P/G 生成 → 并行前缀 → 进位与和"],{color:fig2.arithmetic,shape:"add"});
    b("fp_sum_select",0,472,254,29,["异号且正向无进位时选反向差"],{shape:"mux",cycleLabel:"前缀加法结果选择"});
    b("s1",0,first,254,railHeight,["FMA 中间寄存器 · 和 / 符号 / 指数 / sticky"],
      {shape:"reg",color:fig2.register,cycleLabel:"FMA 中间寄存器"});
    b("fp_special_reg",264,first,73,railHeight,["结果 / 状态"],
      {shape:"reg",color:fig2.register,cycleLabel:"特殊值结果 / 状态寄存器"});
    b("fp_lzc",10,578,234,38,[(2*p+3)+" 位前导零检测"],{color:fig2.arithmetic});
    b("fp_norm",10,629,234,43,["规格化移位与指数修正","更新尾数与 sticky"],{color:fig2.exponent});
    b("fp_round",10,684,234,43,["RNE 舍入","判定后对 "+(wide?63:31)+" 位指数/尾数字段条件加一"],{color:fig2.arithmetic});
    b("fp_round_select",10,744,235,34,["常规结果 / 特殊值与状态选择"],{shape:"mux"});
    b("s2",10,second,234,railHeight,[(wide?"FP64":"FP32")+" 结果 / 状态寄存器"],
      {shape:"reg",color:fig2.register});
  }

  flow("M 747 911 V 922","write_mux");
  flow("M 489 941 H 601","seed");
  flow("M 871 941 H 931","commit");
  flow("M 1166 941 H 1498 V 72 H 1390","context","feedback","feedback");
  label(1485,921,"累加反馈 C","context",{"text-anchor":"end"});

  block("input",370,53,520,38,["A / B 操作数　·　fmt / mask　·　ctx / clear / valid"]);
  block("context",1050,53,340,38,["ctx 读取 C · clear 或未初始化时置零"],{shape:"mux",cycleLabel:"上下文 C 读取 / 清零"});
  block("pending",33,169,116,51,["上下文 pending","发射置位 / 提交清除"],{shape:"reg",color:fig2.register});
  block("s1_valid",49,first,99,railHeight,["valid / 元数据"],
    {shape:"reg",color:fig2.register,cycleLabel:"第一级 valid / 元数据"});
  block("valid_wire",49,645,99,32,["valid 直连"]);
  block("s2_valid",49,second,99,railHeight,["valid / 元数据"],
    {shape:"reg",color:fig2.register,cycleLabel:"第二级 valid / 元数据"});

  block("int:int_operands",174,170,530,42,["按格式取 A / B 位段 · 由 lane mask 使能"],
    {rule:"int_operands",branch:"int",cycleLabel:"整数 A / B 位段选择"});
  block("int:int_mul",174,232,530,129,["有符号乘法"],
    {rule:"int_mul",branch:"int",color:fig2.arithmetic,shape:"mul",heading:true});
  block("int:int_add",174,616,530,127,["符号扩展后累加 · P + C"],
    {rule:"int_acc",branch:"int",color:fig2.integerAdd,shape:"add",heading:true});
  for (const {format,group,x} of intPaths) {
    const label=names[format];
    const p=group.product_bits, width=group.accumulation.width;
    const branch="int", selectedFormat=format;
    integerTile(format,"int_mul",x+4,275,[label,group.lanes+" lane",group.operand_bits+" × "+group.operand_bits+" → "+p+" 位"],
      fig2.arithmetic.fill,"int_mul");
    block("int:"+format+":s1",x+1,first,101,railHeight,["P "+p+" / C "+(width-1)+" 位"],
      {shape:"reg",color:fig2.register,branch,selectedFormat,cycleLabel:"乘积 / C 寄存器 · P "+p+" / C "+(width-1)+" 位"});
    integerTile(format,"int_add",x+4,658,[label,"P / C 符号扩展",width+" 位累加"],fig2.integerAdd.fill,"int_acc");
    block("int:"+format+":s2",x+1,second,101,railHeight,[width+" 位结果"],
      {shape:"reg",color:fig2.register,branch,selectedFormat,cycleLabel:"整数结果寄存器 · "+width+" 位"});
  }
  block("result",533,868,429,43,["按 fmt / mask 选择结果、浮点 flags 与整数 overflow",
    "屏蔽 lane 回传原 C · 整数溢出取结果最高两位异或"],{shape:"mux",cycleLabel:"结果 / flags / overflow 选择"});
  block("seed",368,922,121,38,["seed / ctx"]);
  block("write_mux",601,922,270,38,["写回选择 · 提交或 seed"],{shape:"mux"});
  block("commit",931,922,235,38,["上下文状态 · 16 × 512 位","累加值 / sticky flags / initialized"],
    {shape:"reg",color:fig2.register,cycleLabel:"上下文状态写回"});
  visible.set("feedback",{element:svg.querySelector('[data-cycle-target="feedback"]'),label:"累加反馈 C",x:1488,y:941});

  const legend=[
    [32,"算术",fig2.arithmetic],[141,"指数 / 特殊值",fig2.exponent],
    [287,"整数累加",fig2.integerAdd],[408,"寄存器边界",fig2.register],
  ];
  for (const [x,name,tone] of legend) {
    node(svg,"rect",{x,y:986,width:15,height:10,...tone});
    txt(svg,x+21,996,name,{"font-size":11});
  }
  txt(svg,560,996,"实线 数据 / 反馈　·　灰色虚线 元数据　·　红色虚线 特殊值旁路",{"font-size":11,fill:"#504840"});
  txt(svg,1488,996,"TSMC7 综合后 · RTL 数据依赖",{"text-anchor":"end","font-size":11,fill:"#504840"});
  return visible;
}

function detailedArchitecture(svg, activeBranch, variant) {
  startSvg(svg,1970,1400,"TSMC7 Streaming F2 PE · MAC 数据通路");
  svg.dataset.architectureView="detail";
  txt(svg,28,29,"TSMC7 streaming F2 PE · MAC · lane 0",{"font-size":19,"font-weight":700});
  txt(svg,1940,29,"当前波形 · "+variant,{"font-size":14,"text-anchor":"end"});
  const branches = [
    {id:"int",x:193,title:"整数"},
    {id:"fp32",x:1086,title:"FP32 FMA"},
    {id:"fp64",x:1511,title:"FP64 FMA"}
  ];
  const integerPaths=Object.entries(data.groups).filter(([,group])=>group.signed)
    .map(([fmt,group],i)=>({fmt,group,x:157+176*i,width:168}));
  for (const {id,x,title} of branches) {
    const g=node(svg,"g",{"data-branch":id,"data-active":String(id===activeBranch)});
    txt(g,x,123,title,{"font-weight":700,"font-size":15});
  }
  for (const y of [781,1197]) {
    node(svg,"rect",{x:28,y,width:1889,height:21,...fig2.register,"stroke-width":1.5,
      "data-register-boundary":""});
    node(svg,"path",{d:["M",29,y+1,"l",18,9.5,"l",-18,9.5,"Z"].join(" "),
      fill:fig2.clock,stroke:fig2.ink,"stroke-width":.85,"data-presentation":"clock-glyph"});
  }

  const arrow=node(node(svg,"defs"),"marker",{id:"flow-arrow",viewBox:"0 0 8 8",refX:7,refY:4,
    markerWidth:5,markerHeight:5,orient:"auto"});
  node(arrow,"path",{d:"M0 0 L8 4 L0 8 Z",fill:fig2.ink,"data-presentation":"arrowhead-glyph"});

  const parts=new Map();
  const routeOrdinals=new Map();
  function part(id,label,x,y,width,height,shape,branch="common",tone=moduleTone(id),fmt=null) {
    const key=branch==="common"?id:[branch,fmt,id].filter(Boolean).join(":");
    const block={key,id,label,x,y,width,height,shape,branch,tone,fmt};
    parts.set(key,block);
    return block;
  }
  part("input","A / B · 格式 / mask · ctx / clear / valid",1125,51,325,33,"box");
  part("context","C 读出 / 按需清零",1701,51,202,33,"mux");
  part("pending","上下文 pending",32,279,87,39,"reg");
  part("s1_valid","valid / 元数据",50,781,100,21,"rail");
  part("valid_wire","valid 直连",46,971,90,29,"port");
  part("s2_valid","valid / 元数据",50,1197,100,21,"rail");
  part("int_mul","整数有符号乘法",145,218,896,280,"integer_mul","int");
  part("int_add","整数有符号累加",145,830,896,340,"integer_add","int");
  for (const {fmt,group,x,width} of integerPaths) {
    const aw=group.accumulation.width-1;
    part("s1","P "+group.product_bits+" 位 · C 取 "+aw+" 位",x,781,width,21,"rail","int",fig2.register,fmt);
    part("s2","结果 "+(aw+1)+" 位",x,1197,width,21,"rail","int",fig2.register,fmt);
  }

  for (const {id,x} of branches.slice(1)) {
    const wide=id==="fp64";
    part("expand",wide?"FP64 A/B 选择":"FP4/8/16/BF16 扩展 · FP32 直通",x+23,133,229,32,wide?"mux":"box",id);
    part("fp_input_wire","FMA · A/B 端口",x+61,174,153,21,"port",id);
    part("fp_c_input","C 按格式 / mask 选择",x+263,174,137,21,"rtl_box",id);
    part("fp_class","A / B / C 分类与解包",x+33,202,212,22,"rtl_box",id);
    part("fp_product",wide?"尾数 · 53 × 53 → 106 位":"尾数 · 24 × 24 → 48 位",
      x,229,274,228,"mul",id);
    part("fp_align","指数与 C 对齐",x+288,229,112,228,"group",id);
    part("fp_special","特殊值判定",x+317,720,90,24,"rtl_box",id);
    part("fp_sum","并行前缀加法",x+30,490,326,221,"group",id);
    part("fp_sum_select","异号且正向无进位 → 反向差",x+79,733,228,29,"mux",id, moduleTone(""));
    part("s1","FMA 中间结果寄存器",x+95,781,196,21,"rail",id);
    part("fp_special_reg","特殊值",x+364,781,43,21,"rtl_rail",id);
    part("fp_lzc","前导零计数",x+76,836,234,66,"group",id);
    part("fp_norm","规格化",x+30,925,326,67,"group",id);
    part("fp_round","RNE 舍入",x+30,1028,326,78,"group",id);
    part("fp_round_select","舍入 / 特殊值选择",x+94,1140,198,31,"mux",id);
    part("s2",wide?"FP64 结果寄存器":"FP32 结果寄存器",x+95,1197,196,21,"rail",id);
  }
  part("result","格式 / mask · 结果 / 异常标志选择",1149,1251,266,31,"mux");
  part("write_mux","写回选择",1181,1314,202,31,"mux");
  part("seed","seed / ctx",1017,1314,120,31,"rtl_box");
  part("commit","上下文写回",1453,1314,160,31,"reg");
  part("feedback","累加反馈 C",1700,1314,117,31,"port");

  function activate(p) {
    selection=p.id;
    selectedCycle=p.key??p.id;
    const requested=p.fmt??branchFormat[p.branch];
    if ((p.fmt && p.fmt!==$("format").value) ||
        (p.branch!=="common" && p.branch!==activeBranch)) {
      $("format").value=requested;
      update();
    } else {
      draw();
    }
  }
  function route(d,target,rule,type="data",measurement="",format=null) {
    const p=parts.get(target);
    const path=node(svg,"path",{d,fill:"none",stroke:fig2.ink,"stroke-width":type==="feedback"?1.7:1.18,
      "stroke-dasharray":type==="control"?"4 3":"none","marker-end":"url(#flow-arrow)","pointer-events":"none",
      ...rtlFlow(rule)});
    evidenceTitle(path,rule);
    const pattern=rule+":"+target;
    const ordinal=(routeOrdinals.get(pattern)??0)+1;
    routeOrdinals.set(pattern,ordinal);
    path.setAttribute("data-cycle-route","rtl:"+pattern+":"+ordinal);
    path.setAttribute("data-cycle-target",target);
    path.setAttribute("data-cycle-probe",measurement);
    if (format) path.dataset.cycleFormat=format;
    if (!p||p.shape.startsWith("rtl_")) return path;
    const hit=node(svg,"path",{d,fill:"none",stroke:"transparent","stroke-width":9,"pointer-events":"stroke",
      role:"button",tabindex:0,"aria-label":"定位 "+p.label,"data-presentation":"hit-target"});
    const selectRoute=()=>pickCycle("rtl:"+pattern+":"+ordinal);
    hit.addEventListener("click",selectRoute);
    hit.addEventListener("keydown",event=>{
      if (event.key==="Enter" || event.key===" ") {
        event.preventDefault();
        selectRoute();
      }
    });
    return path;
  }
  const center = p => p.x+p.width/2;
  function descend(from,to,rule,knee,type="data") {
    const a=parts.get(from),b=parts.get(to);
    const x0=center(a),x1=center(b),y0=a.y+a.height;
    const y=knee??(y0+b.y)/2;
    route(x0===x1?["M",x0,y0,"V",b.y].join(" "):
      ["M",x0,y0,"V",y,"H",x1,"V",b.y].join(" "),to,rule,type);
  }

  route("M 1287.5 84 V 95 H 175 V 218","int:int_mul","int_operands");
  txt(svg,185,206,"A / B 位段 · 格式与 lane mask",{"font-size":12,"data-rtl-node":"int_operands",
    "data-cycle-structure":"int:int_operands","data-cycle-branch":"int","aria-label":"整数 A / B 位段选择"});
  route("M 1223.5 84 V 133","fp32:expand","fp32_input");
  route("M 1287.5 95 H 1648.5 V 133","fp64:expand","fp64_input");
  route("M 1450 67.5 H 1701","context","context","control");
  route("M 1125 66 H 76 V 279","pending","pending","control");
  route("M 440 66 H 21 V 764 H 100 V 781","s1_valid","valid","control");
  descend("s1_valid","valid_wire","valid",undefined,"control");
  descend("valid_wire","s2_valid","valid",undefined,"control");
  route("M 62 802 V 824 H 34 V 1154 H 62 V 1197","s2_valid","metadata","control","metadata");
  txt(svg,41,880,"fmt / ctx / mask",{"font-size":10,"data-rtl-node":"metadata"});
  route("M 1802 84 V 107 H 1058 V 758 H 277 V 781","int:I4:s1","context");
  txt(svg,1048,749,"C 低位",{"font-size":12,"text-anchor":"end","data-rtl-node":"int_mul"});
  for (const {fmt,group,x,width} of integerPaths) {
    const mid=x+width/2;
    const key="int:"+fmt+":";
    route(["M",mid,498,"V",781].join(" "),key+"s1","int_mul");
    txt(svg,mid+8,533,"P · "+group.product_bits+" 位",{"font-size":11,"data-rtl-node":"int_mul"});
    if (fmt!=="I4") route(["M",mid+36,758,"V",781].join(" "),key+"s1","int_mul");
    for (const dx of [-38,38]) route(["M",mid+dx,802,"V",830].join(" "),"int:int_add","int_acc","data","",fmt);
    route(["M",mid,1170,"V",1197].join(" "),key+"s2","int_acc");
    descend(key+"s2","result","int_mask",1234);
  }
  txt(svg,159,1257,"整数溢出 = 结果最高两位异或 ∧ lane mask",{"font-size":12,"data-rtl-node":"int_mask"});
  route("M 1417.5 107 V 174","fp32:fp_c_input","fp_c_input");
  route("M 1842.5 84 V 174","fp64:fp_c_input","fp_c_input");
  for (const {id,x} of branches.slice(1)) {
    const key=name=>id+":"+name;
    for (const [a,b,why] of [
      ["expand","fp_input_wire",id==="fp64"?"fp64_input":"fp32_input"],
      ["fp_class","fp_product","fp_product"],
      ["fp_sum_select","s1","fp_mid"],["s1","fp_lzc","fp_lzc"],["fp_lzc","fp_norm","fp_norm"],
      ["fp_norm","fp_round","fp_round"],["fp_round","fp_round_select","fp_regular"],
      ["fp_round_select","s2","fp_result_reg"]
    ]) descend(key(a),key(b),why);
    route(["M",x+137.5,195,"V",202].join(" "),key("fp_class"),"fp_class","data","fp_b_input_wire");
    route(["M",x+263,184.5,"H",x+254,"V",212,"H",x+245].join(" "),key("fp_class"),"fp_class");
    route(["M",x+245,218,"H",x+344,"V",229].join(" "),key("fp_align"),"fp_align");
    route(["M",x+137,457,"V",474,"H",x+119,"V",490].join(" "),key("fp_sum"),"fp_shift");
    route(["M",x+344,457,"V",474,"H",x+274,"V",490].join(" "),key("fp_sum"),"fp_addend");
    txt(svg,x+143,470,"P << 2",{"font-size":10,"data-rtl-node":"fp_shift"});
    txt(svg,x+265,473,"对齐 C / cin",{"font-size":10,"text-anchor":"end","data-rtl-node":"fp_addend"});
    for (const [from,to] of [[x+114,x+151],[x+272,x+235]]) {
      route(["M",from,711,"V",722,"H",to,"V",733].join(" "),key("fp_sum_select"),"fp_sum_select");
    }
    route(["M",x+193,802,"V",817,"H",x+371,"V",958.5,"H",x+356].join(" "),key("fp_norm"),"fp_norm");
    route(["M",x+245,206,"H",x+413,"V",732,"H",x+407].join(" "),key("fp_special"),"fp_special","control");
    route(["M",x+362,744,"V",758,"H",x+386,"V",781].join(" "),key("fp_special_reg"),"fp_special","control");
    route(["M",x+386,802,"V",1155.5,"H",x+292].join(" "),key("fp_round_select"),"fp_special_mux","control");
    txt(svg,x+384,770,"特殊值 / 标志",{"font-size":10,"text-anchor":"end","data-rtl-node":"fp_special"});
  }
  for (const {id} of branches.slice(1)) descend(id+":s2","result","result",1234);
  route("M 100 1218 V 1266.5 H 1149","result","metadata","control");
  descend("result","write_mux","write_mux");
  route("M 1137 1329.5 H 1188","write_mux","seed");
  route("M 1383 1329.5 H 1453","commit","commit");
  route("M 1613 1329.5 H 1700","feedback","context","feedback","feedback");
  route("M 1817 1329.5 H 1940 V 67.5 H 1903","feedback","context","feedback");

  function drawPart(p) {
    const {key,id,label,x,y,width:w,height:h,shape,branch,tone}=p;
    const rtlOnly=shape.startsWith("rtl_");
    const rail=shape==="rail"||shape==="rtl_rail";
    const active=branch==="common"||(branch===activeBranch&&(!p.fmt||p.fmt===$("format").value));
    const selected=active&&selection===id;
    const integerBank=shape.startsWith("integer_");
    const box=shape==="mul"||shape==="group"||integerBank;
    const shell=box?node(svg,"g",{"data-datapath-unit":key}):svg;
    const g=interactive(shell,p,()=>activate(p),key,active);
    const rule=moduleEvidence(id,branch);
    g.setAttribute("data-rtl-node",rule);
    g.setAttribute("data-cycle-branch",branch);
    if (p.fmt) g.setAttribute("data-cycle-format",p.fmt);
    evidenceTitle(g,rule);
    g.setAttribute("data-shape",rail?"reg":integerBank?shape.slice(8):shape);
    g.setAttribute("data-active",String(active));
    const attrs={...tone,stroke:selected?fig2.ink:tone.stroke,"stroke-width":selected?2.4:1.1};
    if (shape==="mux") {
      const points=[[x,y],[x+w,y],[x+w-14,y+h],[x+14,y+h]];
      node(g,"polygon",{points:points.map(q=>q.join(",")).join(" "),...attrs});
    } else if (rail) {
      node(g,"rect",{x,y,width:w,height:h,fill:"transparent",
        stroke:selected?fig2.ink:"none","stroke-width":selected?2:0});
    } else {
      node(g,"rect",{x,y,width:w,height:h,rx:shape==="port"?h/2:shape==="reg"?0:box?9:4,...attrs});
      if (shape==="reg") {
        node(g,"path",{d:["M",x,y+h-12,"l",6,5,"l",-6,5].join(" "),fill:"none",stroke:fig2.ink,
          "data-presentation":"register-glyph"});
      }
    }
    const bankLabel=shape==="integer_add";
    txt(g,bankLabel?x+12:center(p),box?y+19:y+h/2+4,bankLabel?"累加":label,
      {"text-anchor":bankLabel?"start":"middle",
      "font-size":w<120?11:13,"font-weight":rail?600:700});
    return shell;
  }
  for (const p of parts.values()) {
    const shell=drawPart(p);
    const group=p.branch==="common"?null:arithmeticFor(branchFormat[p.branch]);
    if (p.shape==="mul") {
      drawMappedGates(shell,p,group,activeBranch,activate);
    } else if (p.shape.startsWith("integer_")) {
      drawIntegerBank(shell,p,integerPaths,activeBranch,activate);
    } else if (p.shape==="group") {
      const steps=group.rtl_steps.filter(step=>step.parent===p.id);
      if (p.id==="fp_sum") drawFpPrefix(shell,p,steps,3*group.operand_bits+4,activeBranch,activate);
      else drawFpDetail(shell,p,steps,activeBranch,activate);
    }
  }
  txt(svg,31,1379,"框间箭头为 RTL 数据依赖 · 虚线为控制或异常旁路 · 门级小框内连线对应网表引脚",
    {"font-size":12});
  txt(svg,1917,1379,"TSMC7 布局前综合网表",{"text-anchor":"end","font-size":12});
}

function integerSignal(net) {
  const match=net?.match(/^pieces_(prod|old|reg)(?:_\d+)?\[(\d+)\]$/);
  return match?{prod:"P",old:"C",reg:"Q"}[match[1]]+"["+match[2]+"]":"";
}

function gatePattern(fragment) {
  const locations=new Map(fragment.nodes.map((gate,i)=>[gate.id,i]));
  return JSON.stringify({
    cells:fragment.nodes.map(gate=>[
      gate.cell,gate.inputs.map(pin=>[pin,integerSignal(gate.nets[pin])]),
      gate.outputs.map(pin=>[pin,(gate.terminal[pin]??"").replace(/^(pieces_(?:prod|reg))(?:_\d+)?_reg_/,"$1_reg_")])
    ]),
    links:fragment.links.map(edge=>[locations.get(edge.from_id),edge.from_pin,locations.get(edge.to_id),edge.to_pin])
  });
}

function drawIntegerBank(shell,p,paths,activeBranch,activate) {
  const adding=p.shape==="integer_add";
  const bottom=p.y+p.height;
  const y=p.y+34, h=adding?298:226;
  if (!adding) {
    const first=paths[0],last=paths.at(-1);
    node(shell,"path",{d:"M 175 "+p.y+" V "+(p.y+27)+" H "+(last.x+last.width/2),
      fill:"none",stroke:fig2.ink,"pointer-events":"none",...rtlFlow("int_operands")});
    txt(shell,first.x+39,p.y+20,"共用 A/B 输入",{"font-size":11});
  }
  const merged=[];
  for (const path of paths) {
    const fragment=adding?path.group.accumulation:path.group;
    const pattern=gatePattern(fragment);
    if (merged.at(-1)?.pattern!==pattern) merged.push({pattern,variants:[]});
    merged.at(-1).variants.push({...path,fragment});
  }

  for (const {variants} of merged) {
    const first=variants[0],last=variants.at(-1);
    const x=first.x,width=last.x+last.width-x;
    const active=activeBranch==="int"&&variants.some(entry=>entry.fmt===$("format").value);
    const card=node(shell,"g",{"data-integer-formats":variants.map(v=>v.fmt).join(" "),
      "data-card-module":p.id,"data-active":String(active)});
    node(card,"rect",{x,y,width,height:h,rx:7,fill:fig2.neutral,
      stroke:active?fig2.ink:fig2.gateStroke,"stroke-width":active?2.4:1});
    for (const entry of variants) {
      const {fmt,group}=entry, mid=entry.x+entry.width/2;
      const tileActive=active&&fmt===$("format").value;
      if (!adding) {
        node(card,"line",{x1:mid,x2:mid,y1:p.y+27,y2:y,stroke:fig2.ink,"marker-end":"url(#flow-arrow)","data-cycle-format":fmt,
          ...rtlFlow("int_operands")});
      } else {
        for (const dx of [-38,38])
          node(card,"line",{x1:mid+dx,x2:mid+dx,y1:p.y,y2:y,stroke:fig2.ink,"data-cycle-format":fmt,...rtlFlow("int_acc")});
      }
      const picker=adding?"data-acc-format-pick":"data-format-pick";
      const label=adding?names[fmt]+" · "+group.accumulation.width+" 位":names[fmt]+" · "+group.lanes+" lane";
      const button=node(card,"g",{role:"button",tabindex:0,[picker]:fmt,"aria-pressed":String(tileActive),
        "aria-label":"定位 "+names[fmt]+(adding?" 有符号累加":" 有符号乘法")});
      node(button,"rect",{x:entry.x+4,y:y+3,width:entry.width-8,height:21,rx:3,
        fill:tileActive?p.tone.fill:fig2.neutral,stroke:"none"});
      txt(button,mid,y+18,label,{"text-anchor":"middle","font-size":12,"font-weight":700});
      function select() {
        const svg=shell.closest("svg");
        activate({...p,fmt});
        svg.querySelector("["+picker+'="'+fmt+'"]')?.focus({preventScroll:true});
      }
      button.addEventListener("click",select);
      button.addEventListener("keydown",event=>{
        if (event.key==="Enter" || event.key===" ") {
          event.preventDefault();
          select();
        }
      });
      if (adding) drawIntegerOperands(card,{x:entry.x,y,fmt},group.accumulation);
      else txt(card,mid,y+36,group.operand_bits+" × "+group.operand_bits+" → "+group.product_bits+" 位",
        {"text-anchor":"middle","font-size":11});
      node(card,"line",{x1:mid,x2:mid,y1:y+h,y2:bottom,stroke:fig2.ink,"pointer-events":"none",
        "data-cycle-format":fmt,...rtlFlow(adding?"int_acc":"int_mul")});
    }
    const tile={...p,fmt:first.fmt,x,y,width,height:h};
    drawMappedGates(card,tile,first.fragment,activeBranch,activate,variants.length>1?variants:[]);
  }
}

function drawIntegerOperands(shell,p,accumulation) {
  const width=accumulation.width, y=p.y+31;
  const labels=["P "+accumulation.product_bits+" → "+width,"C "+(width-1)+" → "+width];
  for (const [i,label] of labels.entries()) {
    const x=p.x+8+i*76, mid=x+36;
    node(shell,"rect",{x,y,width:72,height:35,rx:4,fill:fig2.neutral,stroke:fig2.gateStroke,
      "data-rtl-node":"int_acc","data-cycle-structure":"int:"+p.fmt+":extend:"+i,
      "data-cycle-format":p.fmt,"data-cycle-branch":"int","data-cycle-parent":"int:int_add",
      "aria-label":labels[i]+" 符号扩展"});
    txt(shell,mid,y+14,label,{"text-anchor":"middle","font-size":11,"font-weight":650});
    txt(shell,mid,y+28,"符号扩展",{"text-anchor":"middle","font-size":10});
    node(shell,"line",{x1:mid,x2:mid,y1:p.y+24,y2:y,stroke:fig2.ink,"marker-end":"url(#flow-arrow)",
      "data-cycle-target":"int:"+p.fmt+":extend:"+i,...rtlFlow("int_acc")});
  }
}

function drawMappedGates(shell, p, group, activeBranch, activate, variants=[]) {
  const adding=p.id==="int_add";
  const compact=Boolean(p.fmt);
  const layout=adding?{panelY:74,panelHeight:200,first:100,pitch:49,half:15,captionY:288}:
    compact?{panelY:41,panelHeight:169,first:80,pitch:71,half:18,captionY:200}:
      {panelY:29,panelHeight:180,first:73,pitch:78,half:20,captionY:202};
  const active=p.branch===activeBranch&&(!p.fmt||p.fmt===$("format").value);
  const pinY=(pins,i,y)=>y+(i-(pins.length-1)/2)*(adding?10:13);
  const loc=new Map();
  const margin=compact?5:12;
  node(shell,"rect",{x:p.x+margin,y:p.y+layout.panelY,width:p.width-2*margin,height:layout.panelHeight,rx:9,
    fill:fig2.neutral,stroke:fig2.ink,"stroke-width":.8});
  for (const [i,gate] of group.nodes.entries()) {
    const y=p.y+layout.first+i*layout.pitch, h=layout.half;
    const left=p.x+(compact?49:93), right=p.x+(compact?111:171);
    loc.set(gate.id,{gate,y,left,right});
    const mapped=variants.map(v=>({fmt:v.fmt,gate:v.fragment.nodes[i]}));
    const instances=mapped.length?mapped.map(v=>v.gate):[gate];
    const pinRefs=pin=>instances.map(g=>g.id+"."+pin).join(" ");
    const g=mapped.length?node(shell,"g"):interactive(shell,{...gate,label:gate.instance+" "+gate.symbol},
      ()=>activate({...gate,branch:p.branch,fmt:p.fmt}),gate.id,active);
    g.setAttribute("data-gate-symbol",gate.symbol);
    g.setAttribute("data-net-instances",instances.map(item=>item.id).join(" "));
    g.setAttribute("data-active",String(active));
    g.setAttribute("data-shape",gate.kind);
    const on=mapped.length?mapped.some(v=>activeBranch===p.branch&&v.fmt===$("format").value&&selection===v.gate.id):
      active&&selection===gate.id;
    const attrs={fill:on?fig2.arithmetic.fill:fig2.gate,
      stroke:on?fig2.ink:fig2.gateStroke,"stroke-width":on?2.2:1};
    if (gate.kind==="fa") {
      const pts=[[left+7,y-h],[right-7,y-h],[right,y],[right-7,y+h],[left+7,y+h],[left,y]];
      node(g,"polygon",{points:pts.map(q=>q.join(",")).join(" "),...attrs});
    } else {
      node(g,"rect",{x:left,y:y-h,width:right-left,height:2*h,rx:gate.kind==="ha"?18:4,...attrs});
    }
    txt(g,(left+right)/2,y+(mapped.length?4:-2),gate.symbol,{"text-anchor":"middle","font-weight":700,"font-size":12});
    if (!mapped.length) txt(g,(left+right)/2,y+13,gate.instance,{"text-anchor":"middle","font-size":11});
    const step=(p.width-170)/Math.max(1,mapped.length);
    for (const [j,{fmt,gate:instance}] of mapped.entries()) {
      const selectedFormat=activeBranch===p.branch&&fmt===$("format").value;
      const selectedGate=selectedFormat&&selection===instance.id;
      const label=names[fmt]+" · "+instance.instance;
      const badge=interactive(shell,{...instance,label},
        ()=>activate({...instance,branch:p.branch,fmt}),instance.id,selectedFormat);
      badge.setAttribute("data-active",String(selectedFormat));
      const w=Math.min(104,step-8), x=p.x+160+(j+.5)*step-w/2;
      node(badge,"rect",{x,y:y-10,width:w,height:20,rx:3,
        fill:selectedGate?p.tone.fill:fig2.gate,stroke:selectedGate?fig2.ink:fig2.gateStroke,
        "stroke-width":selectedGate?1.7:.7});
      txt(badge,x+w/2,y+4,label,{"text-anchor":"middle","font-size":10});
    }
    for (const [k,pin] of gate.inputs.entries()) {
      const py=pinY(gate.inputs,k,y);
      const connected=group.links.some(l=>l.to_id===gate.id&&l.to_pin===pin);
      node(g,"line",{x1:left-12,x2:left,y1:py,y2:py,stroke:fig2.ink,"data-net-pins":pinRefs(pin)});
      txt(g,left-(connected?(compact?25:34):14),py+(connected?-3:3),pin,{"text-anchor":"end","font-size":10});
      if (adding&&i===0&&!connected) {
        const label=integerSignal(gate.nets[pin]);
        if (label) txt(g,left-28,py+3,label,{"text-anchor":"end","font-size":8,fill:fig2.gateStroke});
      }
    }
    for (const [k,pin] of gate.outputs.entries()) {
      const py=pinY(gate.outputs,k,y), terminal=gate.terminal[pin];
      const connected=group.links.some(l=>l.from_id===gate.id&&l.from_pin===pin);
      node(g,"line",{x1:right,x2:right+9,y1:py,y2:py,stroke:fig2.ink,"data-net-pins":pinRefs(pin)});
      txt(g,right+12,py+(connected?-3:3),pin,{"font-size":10});
      if (terminal) {
        const bit=terminal.match(/_reg_(\d+)_\.D$/)?.[1];
        const label=bit===undefined?terminal:(adding?"R":"P")+"["+bit+"] D";
        txt(g,right+(compact?29:31),py+3,label,{"font-size":compact?8:10});
      }
    }
  }
  for (const [i,link] of group.links.entries()) {
    const a=loc.get(link.from_id),b=loc.get(link.to_id);
    const from=pinY(a.gate.outputs,a.gate.outputs.indexOf(link.from_pin),a.y);
    const to=pinY(b.gate.inputs,b.gate.inputs.indexOf(link.to_pin),b.y);
    const gap=compact?(a.y+b.y)/2:to-26;
    const d=["M",a.right+9,from,"H",p.x+(compact?135:222),"V",gap,
      "H",p.x+(compact?11:30),"V",to,"H",b.left-12].join(" ");
    const line=node(shell,"path",{d,fill:"none",stroke:fig2.ink,"stroke-width":1.1,
      "marker-end":"url(#flow-arrow)","pointer-events":"none"});
    const edges=variants.length?variants.map(v=>v.fragment.links[i]):[link];
    line.setAttribute("data-net-links",edges.map(edge=>
      edge.from_id+"."+edge.from_pin+">"+edge.to_id+"."+edge.to_pin).join(" "));
    if (variants.length) {
      line.setAttribute("data-mapped-nets",variants.map(v=>v.fragment.links[i].net).join(" "));
      const evidence=variants.map(v=>{
        const edge=v.fragment.links[i];
        const from=v.fragment.nodes.find(n=>n.id===edge.from_id).instance;
        const to=v.fragment.nodes.find(n=>n.id===edge.to_id).instance;
        return names[v.fmt]+" "+from+"."+edge.from_pin+" → "+to+"."+edge.to_pin+" · "+edge.net;
      });
      node(line,"title",{},evidence.join("\n"));
    } else {
      line.setAttribute("data-net",link.net);
      node(line,"title",{},a.gate.instance+"."+link.from_pin+" → "+b.gate.instance+"."+link.to_pin+" · "+link.net);
    }
  }
  const caption=variants.length?"相同门级片段 · 各格式实例分列":
    adding?"低位进位 → 求和 → 捕获":"网表局部连线";
  txt(shell,p.x+p.width/2,p.y+layout.captionY,caption,{"text-anchor":"middle","font-size":10,fill:fig2.gateStroke});
}

function drawFpPrefix(shell,p,steps,width,activeBranch,activate) {
  const active=p.branch===activeBranch;
  const levels=Math.ceil(Math.log2(width));
  const strides=Array.from({length:levels},(_,i)=>2**i).join("·");
  function prefixBox(g,x,y,w,h,lines,rule,name,key) {
    node(g,"rect",{x,y,width:w,height:h,rx:3,fill:fig2.gate,stroke:fig2.gateStroke,"data-rtl-node":rule,
      "data-cycle-structure":key,"data-cycle-branch":p.branch,"data-cycle-parent":g.dataset.moduleId,
      "aria-label":name});
    for (const [i,line] of lines.entries())
      txt(g,x+w/2,y+h/2+4+(i-(lines.length-1)/2)*12,line,{"text-anchor":"middle","font-size":10});
  }
  for (const [i,step] of steps.entries()) {
    const x=p.x+11+i*158, y=p.y+28, w=146, mid=x+w/2;
    const g=interactive(shell,step,()=>activate({...step,branch:p.branch}),step.id,active);
    const on=active&&selection===step.id;
    g.setAttribute("data-rtl-step",step.id);
    g.setAttribute("data-active",String(active));
    g.setAttribute("data-prefix-width",width);
    node(g,"rect",{x,y,width:w,height:181,rx:7,fill:fig2.neutral,
      stroke:on?fig2.ink:fig2.gateStroke,"stroke-width":on?2.4:1});
    txt(g,mid,y+17,(i===0?"正向候选":"反向差")+" · "+width+" 位",
      {"text-anchor":"middle","font-size":12,"font-weight":700});
    txt(g,mid,y+34,i===0?"M, C′ · cin = 注入进位":"C, ¬M · cin = 1",
      {"text-anchor":"middle","font-size":10});
    prefixBox(g,x+7,y+42,w-14,22,["P₀ = A ⊕ B    G₀ = A ∧ B"],"fp_prefix","P/G 生成",step.id+":pg");
    prefixBox(g,x+7,y+73,w-14,45,[strides,"P′ = P高 ∧ P低","G′ = G高 ∨ (P高 ∧ G低)"],
      "fp_prefix","并行前缀归约",step.id+":prefix");
    prefixBox(g,x+7,y+127,w-14,42,["Cᵢ = G组 ∨ (P组 ∧ cin)","Sᵢ = P₀ᵢ ⊕ Cᵢ · 末位 Cw"],
      "fp_sum_bits","进位与和",step.id+":sum");
    for (const [from,to,rule] of [[64,73,"fp_prefix"],[118,127,"fp_sum_bits"]]) {
      node(g,"line",{x1:mid,x2:mid,y1:y+from,y2:y+to,stroke:fig2.ink,"marker-end":"url(#flow-arrow)",
        ...rtlFlow(rule)});
    }
    node(g,"path",{d:["M",x+7,y+53,"H",x+3,"V",y+146,"H",x+7].join(" "),
      fill:"none",stroke:fig2.ink,"stroke-width":.8,...rtlFlow("fp_sum_bits")});
    node(g,"line",{x1:mid,x2:mid,y1:y+169,y2:p.y+p.height,stroke:fig2.ink,...rtlFlow("fp_sum")});
    node(g,"title",{},i===0?
      "M 为左移两位的尾数乘积。同号时加 C；异号时翻转 C，注入进位由 sticky 决定。":
      "计算对齐后的 C 减 M。异号且正向加法器无最高位进位时选此支。");
  }
}

function drawFpDetail(shell,p,steps,activeBranch,activate) {
  const active=p.branch===activeBranch;
  for (const [i,step] of steps.entries()) {
    const stacked=p.id==="fp_align", split=!stacked&&steps.length===2;
    const w=split?(p.width-34)/2:p.width-22, h=stacked?28:25;
    const x=p.x+11+(split?i*(w+12):0), y=p.y+(stacked?38+50*i:29);
    const g=interactive(shell,step,()=>activate({...step,branch:p.branch}),step.id,active);
    g.setAttribute("data-rtl-step",step.id);
    g.setAttribute("data-active",String(active));
    const mapped=step.inputs.length>0&&step.outputs.length>0;
    const on=active&&selection===step.id;
    const tone=step.id.endsWith("norm_shift")?fig2.exponent:{fill:fig2.neutral,stroke:fig2.gateStroke};
    node(g,"rect",{x,y,width:w,height:h,rx:3,fill:on?fig2.gate:tone.fill,
      stroke:on?fig2.ink:tone.stroke,"stroke-width":on?2.2:1,"stroke-dasharray":mapped?"none":"3 2"});
    txt(g,x+w/2,y+h/2+4,stacked?step.label.replace(" / 移位量",""):step.label,
      {"text-anchor":"middle","font-size":stacked?10:12});
    if (stacked && i<steps.length-1) {
      const mid=x+w/2;
      node(shell,"line",{x1:mid,x2:mid,y1:y+h,y2:y+50,stroke:fig2.ink,
        "marker-end":"url(#flow-arrow)","pointer-events":"none",...rtlFlow("fp_align")});
    }
  }
  if (p.id==="fp_round"||p.id==="fp_norm") {
    const x=p.x+p.width/2;
    node(shell,"line",{x1:x-6,x2:x+6,y1:p.y+41.5,y2:p.y+41.5,stroke:fig2.ink,"marker-end":"url(#flow-arrow)",
      ...rtlFlow(p.id)});
    if (p.id==="fp_round") txt(shell,x,p.y+68,"abs 值进增量器 · round / sticky 决定 cin",
      {"text-anchor":"middle","font-size":11,"data-rtl-node":"fp_round"});
  }
}
function hardwareDetails() {
  const details=new Map();
  for (const [family,group] of Object.entries(data.groups)) {
    const branch=family==="FP64"?"fp64":family==="FP32"?"fp32":"int";
    const format=branch==="int"?family:null;
    const add=(parts,parent,sources)=>parts.forEach(part=>details.set(part.id,{
      branch,format,parent,sources:part.sources??sources
    }));
    add(group.nodes,branch+":"+(branch==="int"?"int_mul":"fp_product"),[group.source]);
    if (group.accumulation) add(group.accumulation.nodes,"int:int_add",group.accumulation.sources);
    for (const step of group.rtl_steps??[]) add([step],branch+":"+step.parent,step.sources);
  }
  return details;
}
const detailIndex=hardwareDetails();

function alignArchitecture(svg) {
  const index=new Map();
  function register(item,el) {
    if (index.has(item.id)) throw new Error("Repeated PE alignment ID "+item.id);
    index.set(item.id,{...item,element:el});
    el.dataset.cycleIds=[el.dataset.cycleIds,item.id].filter(Boolean).join(" ");
    if (selectedCycle===item.id) el.classList.add("cycle-highlight");
  }
  for (const el of svg.querySelectorAll("[data-module-id],[data-cycle-structure]")) {
    const id=el.dataset.moduleId??el.dataset.cycleStructure, measurement=el.dataset.measurementId;
    const fallback=detailIndex.get(id);
    register({
      id,measurement:measurement??null,kind:"module",label:el.getAttribute("aria-label"),
      branch:el.dataset.cycleBranch??fallback?.branch??"common",
      format:el.dataset.cycleFormat??fallback?.format??null,
      parent:el.dataset.cycleParent??fallback?.parent??null,
      sources:data.diagram.rules[el.dataset.rtlNode]??fallback?.sources??[]
    },el);
    if (!measurement) bindAlignedElement(el,()=>id);
  }
  const ordinals=new Map();
  for (const el of svg.querySelectorAll("[data-rtl-flow],[data-net-links]")) {
    if (el.dataset.netLinks) {
      const nets=(el.dataset.mappedNets??el.dataset.net).split(" ");
      const items=el.dataset.netLinks.split(" ").map((edge,i)=>{
        const [from,to]=edge.split(">");
        const detail=detailIndex.get(from.split(".")[0]);
        const id="edge:"+edge;
        register({id,measurement:id,kind:"wire",label:from.split("_").at(-1)+" → "+to.split("_").at(-1),
          branch:detail.branch,format:detail.format,parent:detail.parent,net:nets[i],from,to,sources:detail.sources},el);
        return index.get(id);
      });
      bindAlignedElement(el,()=>items.find(item=>applies(item,$("format").value))?.id??items[0].id);
      continue;
    }
    const parent=el.dataset.cycleTarget??el.closest("[data-module-id]")?.dataset.moduleId??
      el.closest("[data-datapath-unit]")?.dataset.datapathUnit;
    const base=index.get(parent);
    if (!base) throw new Error("RTL alignment edge has no diagram endpoint: "+el.dataset.rtlFlow);
    const rule=el.dataset.rtlFlow, stem=parent+":"+rule;
    const ordinal=(ordinals.get(stem)??0)+1;
    ordinals.set(stem,ordinal);
    const id=el.dataset.cycleRoute??"internal:"+stem+":"+ordinal;
    const measurement=el.dataset.cycleProbe||null;
    register({id,measurement,kind:"path",label:measurement==="fp_b_input_wire"?"FMA B 输入连线":
        measurement==="metadata"?"fmt / ctx / mask 级间通路":"到 "+base.label+(ordinal>1?" · "+ordinal:""),
      branch:el.dataset.cycleBranch??base.branch,format:el.dataset.cycleFormat??base.format,parent,
      sources:data.diagram.rules[rule]},el);
    if (!el.dataset.cycleRoute || el.nextElementSibling?.dataset.presentation!=="hit-target") {
      bindAlignedElement(el,()=>id);
    }
  }
  return index;
}
function applies(item,fmt) {
  return (!item.format||item.format===fmt) && (item.branch==="common"||item.branch===branchOf(fmt));
}
function bindAlignedElement(el,idFor) {
  el.setAttribute("role","button");
  el.setAttribute("tabindex","0");
  if (el.tagName.toLowerCase()!=="rect") el.style.pointerEvents="stroke";
  el.addEventListener("click",event=>{
    event.stopPropagation();
    pickCycle(idFor());
  });
  el.addEventListener("keydown",event=>{
    if (event.key==="Enter"||event.key===" ") {
      event.preventDefault();
      event.stopPropagation();
      pickCycle(idFor(),true);
    }
  });
}
function pickCycle(id,focus=false) {
  const entry=cycleIndex.get(id);
  if (!entry) return;
  selectedCycle=id;
  selection=entry.measurement;
  if (entry.kind!=="module") $("cycle-links").checked=true;
  if (!applies(entry,$("format").value)) {
    $("format").value=entry.format??branchFormat[entry.branch];
    update();
  } else {
    draw();
  }
  if (focus) cycleIndex.get(id)?.element.focus({preventScroll:true});
}
let detailedIndex;
function drawArchitecture(fmt) {
  const svg=$("architecture");
  if ($("architecture-detail").checked) {
    detailedArchitecture(svg,branchOf(fmt),names[fmt]);
    return alignArchitecture(svg);
  }
  if (!detailedIndex) {
    const evidenceSvg=document.createElementNS(ns,"svg");
    detailedArchitecture(evidenceSvg,branchOf(fmt),names[fmt]);
    detailedIndex=alignArchitecture(evidenceSvg);
  }
  const visible=architectureOverview(svg,fmt);
  function findVisible(item) {
    for (let entry=item;entry;entry=detailedIndex.get(entry.parent)) {
      if (visible.has(entry.id)) return entry.id;
    }
  }
  const index=new Map();
  for (const [id,item] of detailedIndex) {
    const overviewId=findVisible(item);
    const element=visible.get(overviewId)?.element;
    const overview=visible.get(id);
    index.set(id,{...item,overviewId,overview,element});
    if (id===selectedCycle && element) {
      element.classList.add("cycle-highlight");
      element.setAttribute("aria-pressed","true");
    }
  }
  return index;
}
function exportedCycleIndex() {
  return [...cycleIndex.values()].map(({element,overview,overviewId,...entry})=>entry);
}
function cycleItems(fmt,rank) {
  const expanded=$("architecture-detail").checked;
  const showInactive=$("cycle-inactive").checked;
  const showLinks=$("cycle-links").checked;
  return [...cycleIndex.values()].filter(item=>{
    const active=showInactive||applies(item,fmt);
    if (!expanded) return active&&item.overview;
    return (active&&(showLinks||item.kind==="module"))||item.id===selectedCycle;
  }).sort(expanded?(a,b)=>rank(a)-rank(b):
    (a,b)=>a.overview.y-b.overview.y||a.overview.x-b.overview.x);
}
function cycleLabel(item,row,fmt) {
  if (item.overview) {
    if (!applies(item,fmt)) {
      const branch=item.format?names[item.format]:{int:"整数",fp32:"FP32 FMA",fp64:"FP64 FMA"}[item.branch];
      return branch+" · "+item.overview.label;
    }
    const group=item.branch==="int"&&fmt.startsWith("I")?arithmeticFor(fmt):null;
    if (group&&item.measurement==="int_mul") return "有符号乘法 · "+group.operand_bits+" × "+group.operand_bits+" → "+group.product_bits+" 位";
    if (group&&item.measurement==="int_add") return "符号扩展后累加 · "+group.accumulation.width+" 位 P + C";
    return item.overview.label;
  }
  return row?displayLabel(row.id,row.label):item.label;
}
function cycleSelected(item) {
  const selected=cycleIndex.get(selectedCycle);
  return item.id===(selected?.overviewId??selectedCycle);
}
function missingCycleSample(item) {
  if (item.id==="int:int_operands") return "并入有符号乘法窗口";
  if (item.kind==="path") return "RTL 依赖 · 见端点";
  if (item.measurement==="feedback") return "本上下文未保持选中";
  return item.measurement?"当前事务无对应采样":"端点未保留";
}
function cycleRowLabel(g,item,label,x,y,active) {
  const tone=item.overview?.tone;
  if (tone) node(g,"rect",{x,y:y-8,width:8,height:8,rx:1,fill:tone.fill,stroke:tone.stroke,"stroke-width":.75});
  txt(g,x+(item.overview?15:0),y,(item.kind==="module"?"":"↳ ")+label,
    {"font-size":11,fill:active?"#171717":"#666"});
}
function cycleTone(item) {
  return item.overview?(item.overview.tone??moduleTone("")):moduleTone(item.measurement??"");
}
function rowStatus(row) {
  const flags=row?.flags??[];
  if (flags.includes("masked_lane")) return "lane 0 已屏蔽";
  if (flags.includes("interrupted")) return "复位中断";
  if (flags.includes("bypassed")) return "特殊值旁路";
  if (flags.includes("no_commit")) return "该事务未提交";
  if (flags.includes("transaction_mismatch")) return "事务元数据不匹配";
  if (flags.includes("precondition")) return "事务前初始化";
  if (flags.includes("unsettled")) return "捕获前有 X/Z";
  if (flags.includes("unmapped")) return "端点未保留";
  if (flags.includes("no_transition")) return "未翻转";
  if (flags.includes("unpaired_transition")) return row.inputs.length?"翻转未对齐":"仅输出端点";
  return "无可归属样本";
}
function timeline(svg,t,run,fmt) {
  const rowsById=new Map(t.rows.map((r,i)=>[r.id,{...r,order:i}]));
  const {origin_ps:origin,launch_ps:launch,accepted_ps:accept,second_capture_ps:second,
    commit_ps:commit,result_valid_ps:valid,reset_ps:reset}=t.trace;
  const rowOrder=item=>{
    const observed=rowsById.get(item.measurement);
    const parent=rowsById.get(cycleIndex.get(item.parent)?.measurement);
    return observed?.order ?? (parent?parent.order+.5:1000);
  };
  const items=cycleItems(fmt,rowOrder);
  const expanded=$("architecture-detail").checked;
  const period=run.period_ps,right=967,left=359,w=1310;
  const last=Math.max(3.22,...t.rows.flatMap(r=>[(r.stable_ps-origin)/period,
      r.late_span_ps?(r.late_span_ps[1]-origin)/period:0]));
  const h=166+items.length*27, at=ps=>left+(ps-origin)/period/last*(right-left);
  const title=expanded?"PE cycle 对齐图 · 门级证据":"PE 模块 cycle 对齐图";
  startSvg(svg,w,h,title);
  txt(svg,13,24,title,{"font-size":20,"font-weight":700});
  txt(svg,w-17,25,run.corner+" · "+run.delay_column+" · "+names[fmt]+" · lane 0 · "+period+" ps / cycle",
    {"text-anchor":"end","font-size":13});
  txt(svg,13,48,"TSMC7 布局前 VCS/SDF · 灰条为寄存器驻留 · 实测传播沿用模块配色 · 晚到与违例有文字标记",{"font-size":12});
  const eventLine=[[launch,"驱动"],[accept,"接收 / 捕获 1"],[second,"捕获 2"],[commit,"提交"],[reset,"复位"]]
    .filter(([time])=>time!==null).map(([time,label])=>label+" "+((time-origin)/period).toFixed(3)+"c");
  if (valid!==null) eventLine.push(t.trace.output_valid_continuous?"输出 valid 持续有效":
    "结果 valid "+((valid-origin)/period).toFixed(3)+"c");
  if (t.same_ctx_issue_cycles!==undefined) eventLine.push("同 ctx 发射间隔 "+t.same_ctx_issue_cycles+"c");
  txt(svg,13,71,eventLine.join("   ·   "),{"font-size":12,fill:"#333"});
  txt(svg,13,101,expanded?"模块 / 通路":"微架构模块",{"font-weight":700});
  txt(svg,right+14,101,"周期占用 / 观测延迟",{"font-weight":700});
  for (let k=0;k<=Math.floor(last);k++) {
    const x=at(origin+k*period);
    txt(svg,x,99,"cycle "+k,{"text-anchor":"middle","font-size":11});
    txt(svg,x,114,k*period+" ps",{"text-anchor":"middle","font-size":9});
  }
  for (const [i,item] of items.entries()) {
    const active=applies(item,fmt), measured=active?rowsById.get(item.measurement):null;
    const y=126+i*27, mid=y+13, tone=cycleTone(item);
    const label=cycleLabel(item,measured,fmt);
    const selected=cycleSelected(item);
    const g=interactive(svg,{id:item.measurement??item.id,label},()=>pickCycle(item.id),
      active&&item.kind==="module"&&item.measurement?item.measurement:item.id,active);
    g.dataset.cycleRow=item.id;
    g.setAttribute("aria-pressed",String(selected));
    node(g,"rect",{x:6,y,width:w-12,height:25,fill:selected?fig2.arithmetic.fill:i%2?"#f5f5f5":"#fff"});
    for (let k=0;k<=Math.floor(last);k++) {
      const x=at(origin+k*period);
      node(g,"line",{x1:x,x2:x,y1:y,y2:y+25,stroke:"#c7c7c7","stroke-dasharray":"3 3"});
    }
    cycleRowLabel(g,item,label,item.parent?27:13,mid+4,active);
    const blocked=measured?.flags.some(f=>["masked_lane","interrupted","bypassed","no_commit"].includes(f));
    let metrics="";
    if (active&&measured&&!blocked) {
      if (measured.residence_ps) {
        const [a,b]=measured.residence_ps;
        node(g,"rect",{x:at(a),y:mid-5,width:at(b)-at(a),height:10,rx:2,fill:fig2.register.fill});
        metrics=measured.residence_cycles+" cycle 驻留";
      }
      if (measured.stable_ps!==null&&measured.kind!=="activity"&&measured.kind!=="event") {
        const x=at(measured.reference_ps), x1=at(measured.stable_ps);
        const cq=measured.kind==="clock_to_q"?"CQ ":"";
        node(g,"line",{x1:x,x2:x1,y1:mid,y2:mid,stroke:tone.stroke,"stroke-width":4});
        node(g,"circle",{cx:x1,cy:mid,r:2.6,fill:tone.stroke});
        metrics+=(metrics?" · ":"")+cq+measured.delay_cycles.toFixed(3)+"c / "+measured.delay_ps.toFixed(1)+"ps";
      }
      if (measured.late_span_ps) {
        const [a,b]=measured.late_span_ps;
        node(g,"line",{x1:at(a),x2:at(b),y1:mid+6,y2:mid+6,stroke:"#b85450","stroke-width":3});
        metrics=(metrics?metrics+" · ":"")+"晚到 "+measured.late_delay_cycles.toFixed(3)+"c";
      }
      if (measured.kind==="event"&&measured.id==="input") {
        const x=at(launch);
        node(g,"circle",{cx:x,cy:mid,r:3,fill:fig2.clock});
        metrics="驱动事件 "+((launch-origin)/period).toFixed(3)+"c";
      }
      if (measured.id==="commit"&&commit!==null) {
        const x=at(commit);
        node(g,"line",{x1:x,x2:x,y1:mid-5,y2:mid+5,stroke:fig2.ink});
        if (!metrics) metrics="提交沿 "+((commit-origin)/period).toFixed(3)+"c · "+rowStatus(measured);
      }
    }
    if (!metrics) metrics=!active?"当前精度未参与":
      measured?rowStatus(measured):missingCycleSample(item);
    const violation=measured?.timing_checks?.length;
    if (measured?.capture_coincident_ps!=null) metrics+=" · 沿上变化";
    if (violation) metrics+=" · 违例 "+violation;
    txt(g,right+14,mid+4,metrics,{"font-size":11,fill:measured?.late_span_ps||measured?.capture_coincident_ps||violation?"#a02e29":"#333"});
  }
  for (const [i,time] of [launch,valid,reset].entries()) {
    if (time===null) continue;
    const x=at(time), color=i===2?"#b85450":"#647687";
    node(svg,"line",{x1:x,x2:x,y1:119,y2:h-30,stroke:color,"stroke-width":1.1,"stroke-dasharray":"2 5",
      "pointer-events":"none"});
  }
  const status=t.aborted?"复位中断":t.numeric_match?"事务校验通过":"事务数值校验失败";
  txt(svg,13,h-31,"各窗口内全部探针的组合活动并集  "+t.trace.observed_activity_cycles.map(c=>c.toFixed(3)+"c").join(" / "),
    {"font-size":11,fill:"#333"});
  txt(svg,13,h-12,status+" · 关联 VCS 违例 "+t.timing_violations.length+" 条 · 全局 setup "+run.setup_ps.toFixed(2)+
    " ps / hold "+run.hold_ps.toFixed(2)+" ps",{"font-size":12,fill:t.numeric_match?"#333":"#a02e29"});
}
function selectPairSegment(id,transaction) {
  $("transaction").value=String(transaction);
  pickCycle(id);
}
function pairTimeline(svg,c,run) {
  const fmt=c.format,period=run.period_ps,origin=c.pipeline.common_origin_ps;
  const txs=c.transactions;
  const maps=txs.map(t=>new Map(t.rows.map((r,i)=>[r.id,{...r,order:i}])));
  const rank=item=>{
    const indices=maps.map(rows=>rows.get(item.measurement)?.order).filter(v=>v!==undefined);
    if (indices.length) return Math.min(...indices);
    const parent=cycleIndex.get(item.parent);
    return maps.map(rows=>rows.get(parent?.measurement)?.order).find(v=>v!==undefined)??1000;
  };
  const items=cycleItems(fmt,rank);
  const expanded=$("architecture-detail").checked;
  const w=1510,left=326,right=1092,top=266,rowHeight=44,h=top+items.length*rowHeight+74;
  const last=Math.max(4.28,...txs.flatMap(t=>t.rows.map(r=>((r.stable_ps??origin)-origin)/period)));
  const at=ps=>left+(ps-origin)/period/last*(right-left);
  const cycle=ps=>ps===null?"—":((ps-origin)/period).toFixed(3)+"c";
  startSvg(svg,w,h,"双笔连续注入 · PE cycle 对齐图");
  const hatch=node(node(svg,"defs"),"pattern",{id:"dual-hatch",width:5,height:5,
    patternUnits:"userSpaceOnUse",patternTransform:"rotate(35)"});
  node(hatch,"line",{x1:0,x2:0,y1:0,y2:5,stroke:"#fff","stroke-width":1.3});
  txt(svg,13,25,"双笔连续注入 · PE 模块 cycle 对齐图",{"font-size":21,"font-weight":700});
  txt(svg,w-15,25,run.corner+" · "+run.delay_column+" · "+names[fmt]+" · 1 ns · lane 0",
    {"text-anchor":"end","font-size":13});
  txt(svg,13,48,"TSMC7 布局前 VCS/SDF · T1 实填 / T2 斜纹 · 浅灰为寄存器驻留 · 模块配色与微架构一致",{"font-size":12});
  const commitGap=c.pipeline.commit_interval_cycles;
  txt(svg,13,72,"实测发射间隔 "+c.pipeline.issue_interval_cycles.toFixed(3)+" cycle"+
    " · 提交间隔 "+(commitGap===null?"未形成两次有效提交":commitGap.toFixed(3)+" cycle")+
    " · T2 输出 valid "+(c.pipeline.output_valid_continuous?"持续有效，按 ctx 与数据区分":"独立有效事件"),
    {"font-size":12});
  txt(svg,13,96,"阶段概览：驱动 / 捕获 / 提交边界",{"font-size":11});
  for (let k=0;k<=Math.floor(last);k++) {
    const x=at(origin+k*period);
    txt(svg,x,102,"cycle "+k,{"text-anchor":"middle","font-size":11});
    node(svg,"line",{x1:x,x2:x,y1:111,y2:181,stroke:"#ccc","stroke-dasharray":"3 3"});
  }
  for (const [j,tx] of txs.entries()) {
    const yy=117+j*34;
    txt(svg,13,yy+15,tx.transaction_label+" · ctx "+tx.ctx,{"font-weight":700,"font-size":13});
    const tr=tx.trace;
    const phases=[
      [tr.launch_ps,tr.first_capture_ps,fmt.startsWith("I")?"乘法":"尾数乘法 / 对齐 / 加法",fig2.arithmetic.fill],
      [tr.first_capture_ps,tr.second_capture_ps,fmt.startsWith("I")?"累加":"规格化 / RNE",fmt.startsWith("I")?fig2.integerAdd.fill:fig2.arithmetic.fill],
      [tr.second_capture_ps,tr.commit_ps,"输出 / 写回",fig2.register.fill]
    ];
    for (const [a,b,label,fill] of phases) {
      if (a===null||b===null) continue;
      const attrs={x:at(a),y:yy,width:at(b)-at(a),height:23,rx:3};
      node(svg,"rect",{...attrs,fill,stroke:"#777","stroke-width":.7});
      if (j===1) node(svg,"rect",{...attrs,fill:"url(#dual-hatch)"});
      txt(svg,(at(a)+at(b))/2,yy+15,label,{"text-anchor":"middle","font-size":11});
    }
    for (const [time,label] of [[tr.launch_ps,"注入"],[tr.first_capture_ps,"捕获1"],
      [tr.second_capture_ps,"捕获2"],[tr.commit_ps,"提交"]]) {
      if (time===null) continue;
      const mark=node(svg,"g",{"data-pipeline-event":label,"data-transaction-id":tx.transaction_id,
        "data-cycle":(time-origin)/period});
      node(mark,"line",{x1:at(time),x2:at(time),y1:yy-2,y2:yy+25,stroke:"#333","stroke-width":1});
      node(mark,"title",{},tx.transaction_label+" "+label+" "+cycle(time));
    }
    txt(svg,right+16,yy+9,tx.transaction_label+"  "+(tx.numeric_match?"数值通过":"数值失败"),
      {"font-size":12,fill:tx.numeric_match?"#333":"#a02e29","font-weight":700});
    txt(svg,right+16,yy+25,"ctx "+tx.ctx+" · "+tx.transaction_id,{"font-size":10});
  }
  for (const [j,tx] of txs.entries()) txt(svg,13,203+j*21,tx.transaction_label+
    "  注入 "+cycle(tx.trace.launch_ps)+" → 捕获 "+cycle(tx.trace.first_capture_ps)+
    " / "+cycle(tx.trace.second_capture_ps)+" → 提交 "+cycle(tx.trace.commit_ps),{"font-size":12});
  txt(svg,13,251,(expanded?"模块 / 通路":"微架构模块")+" · 每行各含 T1、T2",{"font-size":13,"font-weight":700});
  txt(svg,right+16,251,"每笔实测驻留 / 传播 / 状态",{"font-size":13,"font-weight":700});

  const hidden=new Set(["masked_lane","interrupted","bypassed","no_commit","transaction_mismatch"]);
  for (const [i,item] of items.entries()) {
    const y=top+i*rowHeight,active=applies(item,fmt),tone=cycleTone(item);
    const observed=maps.map(rows=>active?rows.get(item.measurement):null);
    const label=cycleLabel(item,observed.find(Boolean),fmt);
    const selected=cycleSelected(item);
    const group=interactive(svg,{id:item.measurement??item.id,label},()=>pickCycle(item.id),
      active&&item.kind==="module"&&item.measurement?item.measurement:item.id,active);
    group.dataset.cycleRow=item.id;
    group.setAttribute("aria-pressed",String(selected));
    node(group,"rect",{x:5,y,width:w-10,height:rowHeight-1,fill:selected?fig2.arithmetic.fill:i%2?"#f5f5f5":"#fff"});
    cycleRowLabel(group,item,label,item.parent?23:13,y+25,active);
    for (let k=0;k<=Math.floor(last);k++) {
      const x=at(origin+k*period);
      node(group,"line",{x1:x,x2:x,y1:y,y2:y+rowHeight,stroke:"#d3d3d3","stroke-dasharray":"3 3"});
    }
    for (const [j,tx] of txs.entries()) {
      const row=observed[j],mid=y+11+j*20;
      const segment=node(group,"g",{role:"button",tabindex:0,"data-cycle-segment":item.id,
        "data-transaction-id":tx.transaction_id,"data-ctx":tx.ctx,"data-track":tx.transaction_label});
      function select(event) {
        event.stopPropagation();
        if (event.type==="keydown"&&event.key!=="Enter"&&event.key!==" ") return;
        event.preventDefault();
        selectPairSegment(item.id,j);
      }
      segment.addEventListener("click",select);
      segment.addEventListener("keydown",select);
      node(segment,"rect",{x:left-27,y:mid-8,width:w-left+20,height:17,fill:"transparent"});
      txt(segment,left-23,mid+3,tx.transaction_label,{"font-size":9});
      const blocked=row?.flags.some(f=>hidden.has(f));
      let metrics="";
      if (active&&row&&!blocked) {
        if (row.residence_ps) {
          const [a,b]=row.residence_ps;
          const attrs={x:at(a),y:mid-4,width:at(b)-at(a),height:8,rx:1.5};
          node(segment,"rect",{...attrs,fill:fig2.register.fill});
          if (j===1) node(segment,"rect",{...attrs,fill:"url(#dual-hatch)"});
          metrics=row.residence_cycles+"c 驻留";
        }
        if (row.stable_ps!==null&&!["activity","event"].includes(row.kind)) {
          const a=row.reference_ps,b=row.stable_ps;
          const attrs={x:at(a),y:mid-3,width:Math.max(1.5,at(b)-at(a)),height:6,rx:1};
          node(segment,"rect",{...attrs,fill:tone.stroke});
          if (j===1) node(segment,"rect",{...attrs,fill:"url(#dual-hatch)",stroke:tone.stroke,"stroke-width":.6});
          node(segment,"circle",{cx:at(b),cy:mid,r:2.3,fill:tone.stroke});
          metrics+=(metrics?" · ":"")+(row.kind==="clock_to_q"?"CQ ":"")+
            row.delay_cycles.toFixed(3)+"c / "+row.delay_ps.toFixed(1)+"ps";
        }
        if (row.id==="input") {
          node(segment,"circle",{cx:at(tx.trace.launch_ps),cy:mid,r:3,fill:fig2.clock});
          metrics="驱动 "+cycle(tx.trace.launch_ps);
        }
        if (row.id==="commit"&&tx.trace.commit_ps!==null) {
          const x=at(tx.trace.commit_ps);
          node(segment,"line",{x1:x,x2:x,y1:mid-6,y2:mid+6,stroke:"#333"});
          if (!metrics) metrics="提交 "+cycle(tx.trace.commit_ps)+" · "+rowStatus(row);
        }
      }
      if (!metrics) metrics=!active?"当前精度未参与":row?rowStatus(row):missingCycleSample(item);
      if (row?.isolated_reference) metrics+=" · 隔离对照晚到";
      if (row?.capture_coincident_ps!=null) metrics+=" · 沿上变化";
      const violations=row?.timing_checks?.length;
      if (violations) metrics+=" · 违例 "+violations;
      txt(segment,right+16,mid+4,tx.transaction_label+"  "+metrics,{"font-size":10,
        fill:violations||blocked?"#a02e29":"#333"});
    }
  }
  for (const [j,tx] of txs.entries()) {
    const x=at(tx.trace.commit_ps??tx.edges_ps[3]);
    node(svg,"line",{x1:x,x2:x,y1:top,y2:h-58,stroke:"#999","stroke-dasharray":j?"2 5":"4 4",
      "pointer-events":"none"});
  }
  txt(svg,13,h-42,"重叠窗口 "+cycle(c.pipeline.overlap_ps[0])+" → "+cycle(c.pipeline.overlap_ps[1])+
    " · T1 第二级与 T2 第一级同时工作 · 灰条按捕获沿计数",{"font-size":12});
  txt(svg,13,h-22,"全部探针的组合活动并集 · T1 "+txs[0].trace.observed_activity_cycles.map(v=>v.toFixed(3)+"c").join(" / ")+
    "  ·  T2 "+txs[1].trace.observed_activity_cycles.map(v=>v.toFixed(3)+"c").join(" / "),{"font-size":11});
  txt(svg,w-15,h-22,"全局 setup "+run.setup_ps.toFixed(2)+"ps / hold "+run.hold_ps.toFixed(2)+"ps",
    {"text-anchor":"end","font-size":11});
}
function draw() {
  const {r,c,t}=current();
  cycleIndex=drawArchitecture(c.format);
  $("cycle-links").disabled=!$("architecture-detail").checked;
  $("summary").textContent = `核心 ${r.period_ps} ps · STA setup ${r.setup_ps.toFixed(2)} ps · hold ${r.hold_ps.toFixed(2)} ps · ctx ${t.ctx} · mask 0x${t.mask.toString(16)}`;
  $("status").textContent = `全局 STA 未通过 · 本笔数值${t.numeric_match?"与参考一致":"未通过"} · 本场景上下文读回${c.state_match?"一致":"不同"}${t.timing_violations.length?" · 捕获窗口有时序违例":""}`;
  if (c.view_mode==="dual") {
    const results=c.transactions.map(tx=>tx.transaction_label+" · ctx "+tx.ctx+" "+(tx.numeric_match?"数值通过":"数值失败"));
    $("status").textContent="全局 STA 未通过 · "+results.join(" · ")+" · 两上下文读回"+(c.state_match?"一致":"不同");
  }
  $("wave").href=r.waveform;
  $("path").href=r.module_paths;
  $("data-link").href=r.json;
  const pair=c.view_mode==="dual", pdfFormat=["I8","F16"].includes(c.format)?c.format:"I8";
  const suffix=pair?(pdfFormat==="I8"?"_int8_dual":"_fp16_dual"):pdfFormat==="F16"?"_fp16":"";
  $("cycle-pdf").hidden=pair && !["I8","F16"].includes(c.format);
  $("cycle-pdf").href="pe_cycle_alignment"+suffix+".pdf";
  $("cycle-pdf").textContent="模块图 PDF（TT25 "+names[pdfFormat]+"）";
  const details=$("details");
  details.replaceChildren();
  const aligned=cycleIndex.get(selectedCycle);
  const row=t.rows.find(x=>x.id===(aligned?.measurement??selection));
  const group=arithmeticFor(c.format);
  const accumulation=group.accumulation;
  const accGate=accumulation?.nodes.find(n=>n.id===selection);
  const gate=accGate??group.nodes.find(n=>n.id===selection);
  const step=(group.rtl_steps||[]).find(n=>n.id===selection);
  const product=t.product_check;
  const lines=row ? [
    displayLabel(row.id,row.label)+ (row.delay_ps===null?" · 无独立延迟值":` · ${row.delay_ps.toFixed(3)} ps`),
    row.notes || "传播区间取观测窗口内输入首次变化到输出最后一次变化。",
    `输入 ${row.inputs.slice(0,8).map(p=>pin(p)).join(", ") || "—"}${row.inputs.length>8?` · 共 ${row.inputs.length} 个探针` : ""}`,
    `首变 ${row.first_ps??"—"} ps · 稳定 ${row.stable_ps??"—"} ps · ${row.stable_signal?pin(row.stable_signal):"—"}`,
  ] : [aligned?cycleLabel(aligned,null,c.format)+" · "+missingCycleSample(aligned):`中间值捕获 ${t.edges_ps[1]} ps · 结果捕获 ${t.edges_ps[2]} ps · 提交 ${t.edges_ps[3]} ps`,
    `参考 ${t.result} · VCS ${t.sampled.result??"X/Z"}`];
  lines.unshift(t.transaction_label+" · ctx "+t.ctx+" · "+t.transaction_id);
  if (row?.residence_cycles!==undefined) lines.push("实测驻留 "+row.residence_cycles+" cycle · "+row.residence_ps.join(" → ")+" ps");
  if (row?.delay_cycles!=null) lines.push("观测延迟 "+row.delay_cycles.toFixed(3)+" cycle");
  if (row?.late_span_ps) lines.push("晚到 "+row.late_delay_cycles.toFixed(3)+" cycle · "+row.late_span_ps.join(" → ")+" ps");
  if (row?.capture_coincident_ps!=null) lines.push("输出恰在捕获沿 "+row.capture_coincident_ps+" ps 变化，沿前值尚未达到隔离功能对照值。");
  if (row?.timing_checks?.length) lines.push(...row.timing_checks.slice(0,4).map(v=>v.check+" · "+v.instance+" · "+v.time_ps+" ps"));
  if (gate) {
    lines.push(gate.scope+"."+gate.instance+" · "+gate.cell);
    for (const p of [...gate.inputs,...gate.outputs]) {
      const value=row?.gate_sample[p]??"—";
      lines.push(p+" · "+gate.nets[p]+" · 捕获前 "+value+
        (gate.terminal[p]?" · "+gate.terminal[p]:""));
    }
    for (const pair of (row?.pin_transitions??[]).slice(0,4)) {
      lines.push(pair.input_pin+" → "+pair.output_pin+" · "+pair.delay_ps.toFixed(3)+" ps · "+
        pair.input_ps+" → "+pair.output_ps+" ps · 单输入翻转配对");
    }
  }
  const sources=aligned?.sources??step?.sources??(accGate||selection==="int_add"?accumulation?.sources??[]:
    (gate||selection==="int_mul"||selection==="fp_product")?[group.source]:
    data.diagram.rules[moduleEvidence(selection,branchOf(c.format))]??[]);
  if (c.view_mode==="dual") {
    lines.push("双笔共同时间原点 "+c.pipeline.common_origin_ps+" ps");
    if (row?.reference_ps!=null && row.stable_ps!=null) lines.push("本笔窗口距共同原点 "+
      ((row.reference_ps-c.pipeline.common_origin_ps)/r.period_ps).toFixed(3)+"c → "+
      ((row.stable_ps-c.pipeline.common_origin_ps)/r.period_ps).toFixed(3)+"c");
    if (row?.isolated_reference) lines.push("单笔隔离对照 "+row.isolated_reference.transaction_id+
      " · "+row.isolated_reference.delay_cycles.toFixed(3)+"c；用于解释晚到");
  }
  if (aligned) lines.push("对齐 ID "+aligned.id+(aligned.net?" · "+aligned.net:""));
  for (const ref of sources) lines.push(ref.path+":"+ref.line+" · "+ref.expression);
  if ((gate&&!accGate)||selection==="int_mul"||selection==="fp_product") {
    const result=product.status==="masked_lane"?"lane 0 已屏蔽":
      "参考 "+product.expected+" · 波形 "+(product.observed??"X/Z");
    lines.push("捕获前乘积 · "+result);
  }
  for (const [i,value] of lines.entries()) {
    if (!value) continue;
    const el=document.createElement(i<2?"p":"code");el.textContent=value;details.append(el);
    if(i>=2)details.append(document.createElement("br"));
  }
  for (const violation of t.timing_violations.slice(0,3)) {
    const p=document.createElement("p");p.textContent=violation.lines.join(" ");details.append(p);
  }
  if (c.view_mode==="dual") pairTimeline($("timeline"),c,r);
  else timeline($("timeline"),t,r,c.format);
}
function pin(name) {
  const p=data.probes[name];
  return p ? p.scope+"."+p.expression : name;
}
for (const id of ["architecture-detail","cycle-links","cycle-inactive"]) $(id).addEventListener("change",draw);
for(const id of controls) $(id).addEventListener("change",update);
for(const btn of document.querySelectorAll("[data-export]")) btn.addEventListener("click",()=>{
  const svg=$(btn.dataset.export);
  const url=URL.createObjectURL(new Blob([new XMLSerializer().serializeToString(svg)],{type:"image/svg+xml"}));
  const a=document.createElement("a");a.href=url;a.download=svg.id+".svg";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
});
update();
