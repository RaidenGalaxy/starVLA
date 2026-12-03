'use strict';
const $ = id => document.getElementById(id);
const runIndex = JSON.parse($('run-index').textContent);
const packed = JSON.parse($('run-payload').textContent);
const cache = new Map();
const ns = 'http://www.w3.org/2000/svg';
const colors = { ink:'#182b39', muted:'#526776', grid:'#dce6eb', selected:'#176587', data:'#637b8c',
  control:'#76879a', exception:'#a87214', feedback:'#187a70', bypass:'#82909b', register:'#4386b3',
  wait:'#edb264', event:'#167367', cancel:'#a13d31', comb:'#8b64ad' };
const familyFill = {common:'#edf4f7', control:'#edf0f4', int:'#eaf4fb', fp:'#f1eafa', shared:'#e2f3ee'};
const eventNames = {offer:'提出', accept:'接受', s1:'S1 捕获', s2:'S2 捕获', visible:'结果可见', commit:'提交', cancel:'复位取消'};
const spanNames = {comb:'组合逻辑归属沿', resident:'驻留', hold:'流水保持', dependency:'上下文相关等待',
  backpressure:'下游背压', offer:'请求等待', commit:'状态提交', accept:'接受', cancel:'复位取消', visible:'结果可见'};
const state = {data:null, cell:'0,0', lane:0, context:'all', tx:'0', module:null, full:false, loadId:0};

function svgElement(tag, attributes = {}, content = null) {
  const node = document.createElementNS(ns, tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, String(value));
  if (content !== null) node.textContent = content;
  return node;
}
function svg(parent, width, height, title, id) {
  const node = svgElement('svg', {id, viewBox:`0 0 ${width} ${height}`, width, height, role:'img', 'aria-label':title,
    'font-family':'Inter, Noto Sans CJK SC, Microsoft YaHei, sans-serif'});
  node.append(svgElement('title', {}, title), svgElement('rect', {width, height, fill:'#fff'}));
  parent.replaceChildren(node);
  return node;
}
function text(parent, x, y, content, extra = {}) {
  parent.append(svgElement('text', {x, y, fill:colors.ink, 'font-size':13, ...extra}, content));
}
function line(parent, x1, y1, x2, y2, stroke, extra = {}) {
  parent.append(svgElement('line', {x1,y1,x2,y2,stroke,...extra}));
}
function clickable(element, label, callback) {
  element.setAttribute('role', 'button');
  element.setAttribute('tabindex', '0');
  element.setAttribute('aria-label', label);
  element.addEventListener('click', callback);
  element.addEventListener('keydown', event => {
    if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); callback(); }
  });
}
function option(select, value, label) {
  const element = document.createElement('option');
  element.value = value;
  element.textContent = label;
  select.append(element);
}
function fail(error) {
  $('error').hidden = false;
  $('error').textContent = error.message || String(error);
}
function requireData(condition, message) { if (!condition) throw new Error(message); }
function validate(data) {
  requireData(data.schema_version === 1 && data.architecture?.process === 'tsmc7' && data.architecture?.stages === 2,
    '请选择版本 1 的 TSMC N7 F2 场景 JSON。');
  requireData(data.run && data.formats?.[data.run.format] && Number.isInteger(data.run.duration_cycles) &&
    data.run.duration_cycles > 0 && ['standalone','streaming'].includes(data.run.variant) &&
    /^[a-z][a-z0-9_]*$/.test(data.run.id), '场景信息缺失或无效。');
  requireData(Array.isArray(data.modules) && data.modules.length && Array.isArray(data.links) &&
    Array.isArray(data.spans) && Array.isArray(data.events?.waves) && Array.isArray(data.events?.resets) &&
    Array.isArray(data.events?.drains) && data.events?.pe?.['0,0'] && data.event_phases &&
    data.evidence?.waveform_signals, '模块或波形记录缺失。');
  const keys = new Set(data.modules.map(module => module.key));
  requireData(keys.size === data.modules.length && data.modules.every(m => /^[a-z][a-z0-9_]*$/.test(m.key) &&
    typeof m.label === 'string' && m.layout?.length === 3 && m.layout.every(Number.isFinite) && m.source?.path) &&
    data.links.every(link => keys.has(link.source) && keys.has(link.target)), '模块 ID 或连接关系无效。');
  for (const [cell, transactions] of Object.entries(data.events.pe)) {
    requireData(/^[0-7],[0-7]$/.test(cell) && Array.isArray(transactions) && data.evidence.waveform_signals[cell], 'PE 波形映射无效。');
    for (const [i, tx] of transactions.entries()) {
      const e = tx.events;
      requireData(tx.id === i && data.formats[tx.format] && Array.isArray(tx.wait) && e &&
        Number.isInteger(e.accept) && e.s1 === e.accept && (Number.isInteger(e.commit) !== Number.isInteger(e.cancel)),
      `PE(${cell}) 的事务或 cycle 边界无效。`);
    }
  }
  return data;
}
async function loadRun(id) {
  const sequence = ++state.loadId;
  try {
    let data = cache.get(id);
    if (!data) {
      const bytes = Uint8Array.from(atob(packed[id]), ch => ch.charCodeAt(0));
      const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
      data = validate(JSON.parse(await new Response(stream).text()));
      cache.set(id, data);
    }
    if (sequence !== state.loadId) return;
    state.data = data;
    if (!(state.cell in data.events.pe)) state.cell = '0,0';
    state.context = 'all';
    state.tx = '0';
    state.full = false;
    $('error').hidden = true;
    $('run-json').href = `runs/${id}.json`;
    $('run-json').hidden = !(id in packed);
    refresh();
  } catch (error) { if (sequence === state.loadId) fail(error); }
}
function transactions() { return state.data.events.pe[state.cell]; }
function filtered() { return transactions().filter(tx => state.context === 'all' || String(tx.ctx) === state.context); }
function focused() { return state.tx === 'all' ? null : transactions()[Number(state.tx)]; }
function precision() { return state.data.formats[focused()?.format ?? state.data.run.format]; }
function moduleId(module) {
  return `${state.data.run.variant}/${state.cell}/${module.lane_scoped ? state.lane : '*'}/${module.key}`;
}
function inVariant(item) { return !item.variants || item.variants.includes(state.data.run.variant); }
function applicable(module, tx) {
  if (module.lane_scoped) {
    if (module.family !== 'shared' && module.family !== state.data.formats[tx.format].family) return 'inactive';
    if (!(tx.mask & (1 << state.lane))) return 'masked';
  }
  const operations = state.data.formats[tx.format].family === 'int' ? (module.integer_operations ?? module.operations) : module.operations;
  return operations && !operations.includes(tx.op) ? 'bypassed' : 'active';
}
function waveformSignal(module) {
  const key={offer:'valid',wait:'valid',pending:'pending',commit:'pending',output:'valid_out'}[module.kind]
    ?? (module.stage==='s1'?'v1':module.stage==='s2'?'v2':'valid_out');
  return state.data.evidence.waveform_signals[state.cell][key];
}
function spanList(module, tx) {
  if (applicable(module, tx) !== 'active') return [];
  const e = tx.events;
  const end = e.commit ?? e.cancel;
  const result = [];
  function add(start, stop, kind, phase = null) {
    if (Number.isInteger(start) && Number.isInteger(stop) && stop >= start) {
      const mapped = kind === 'comb';
      result.push({module_id:moduleId(module), transaction_id:tx.id, start_cycle:start, end_cycle:stop, kind, phase,
        duration_cycles:mapped ? null : stop-start, evidence_kind:mapped ? 'rtl_mapping' : 'waveform',
        signal:waveformSignal(module)});
    }
  }
  const point = (name, kind = name) => add(e[name], e[name], kind, state.data.event_phases[name]);
  if (module.kind === 'comb') {
    const boundary = module.stage === 's1' ? e.s1 : module.stage === 's2' ? e.s2 : e.visible;
    add(boundary, boundary, 'comb', 'post');
  } else if (module.kind === 'register') {
    const start = module.stage === 's1' ? e.s1 : e.s2;
    const stop = module.stage === 's1' ? (e.s2 ?? end) : end;
    if (Number.isInteger(start)) {
      add(start, Math.min(start+1, stop), 'resident', 'post');
      if (stop > start+1) add(start+1, stop, 'hold');
    }
  } else if (module.kind === 'offer') {
    if (e.offer < e.accept) add(e.offer, e.accept, 'offer');
    point('accept');
  } else if (module.kind === 'wait') {
    for (const [start, stop, reason] of tx.wait) add(start, stop, reason);
    point('accept');
  } else if (module.kind === 'output') {
    point('visible');
    if (e.visible + 1 < end) add(e.visible+1, end, 'backpressure');
  } else if (module.kind === 'commit') {
    if ('commit' in e) point('commit'); else point('cancel');
  } else if (module.kind === 'pending') {
    add(e.accept, end, 'resident', 'post');
  }
  return result;
}
function project() {
  const selected = focused();
  const current = selected ? [selected] : filtered();
  const nodes = state.data.modules.filter(inVariant).map(module => ({...module, id:moduleId(module)}));
  const links = state.data.links.filter(inVariant).map(link => ({...link,
    source:nodes.find(m => m.key === link.source)?.id, target:nodes.find(m => m.key === link.target)?.id}));
  const rows = nodes.map(module => {
    const statuses = new Set(current.map(tx => applicable(module, tx)));
    const spans = current.flatMap(tx => spanList(module, tx));
    return {module_id:module.id, key:module.key, spans,
      status:spans.length ? 'active' : statuses.has('active') ? 'unobserved' : (statuses.values().next().value ?? 'unobserved')};
  });
  return {schema_version:1, run:state.data.run, cell:state.cell, lane:state.lane,
    transaction_id:selected?.id ?? null, architecture:state.data.architecture, modules:nodes, links, rows};
}
function union(spans) {
  let length = 0, end = -Infinity;
  for (const span of [...spans].sort((a,b) => a.start_cycle-b.start_cycle)) {
    length += Math.max(0, span.end_cycle - Math.max(end, span.start_cycle));
    end = Math.max(end, span.end_cycle);
  }
  return length;
}
function windowBounds(view) {
  if (state.full) return [0, view.run.duration_cycles];
  const events = focused() ? [focused()] : filtered();
  if (!events.length) return [0, view.run.duration_cycles];
  const low = Math.min(...events.map(tx => tx.events.offer));
  const high = Math.max(...events.map(tx => tx.events.commit ?? tx.events.cancel));
  return [Math.max(0, low-2), Math.min(view.run.duration_cycles, high+2)];
}
function updateControls() {
  const tx = focused();
  const lanes = precision().lanes;
  if (state.lane >= lanes) state.lane = 0;
  $('lane').replaceChildren();
  for (let i=0; i<lanes; i++) option($('lane'), i, String(i));
  $('lane').value = state.lane;
  $('context').replaceChildren();
  option($('context'), 'all', '全部');
  for (const ctx of [...new Set(transactions().map(tx => tx.ctx))].sort((a,b)=>a-b)) option($('context'), ctx, String(ctx));
  $('context').value = state.context;
  $('transaction').replaceChildren();
  option($('transaction'), 'all', '全部事务');
  for (const t of filtered()) option($('transaction'), t.id, `#${t.id} · ${t.op} · C${t.ctx} · cycle ${t.events.accept}${'cancel' in t.events ? ' · 取消' : ''}`);
  $('transaction').value = tx?.id ?? 'all';
  $('window').textContent = state.full ? '聚焦事务' : '全程';
}
function stat(label, value) {
  const group = document.createElement('div'); group.className = 'stat';
  const number = document.createElement('span'); number.className = 'stat-value'; number.textContent = value;
  const caption = document.createElement('span'); caption.className = 'muted'; caption.textContent = label;
  group.append(number, caption); return group;
}
function drawOverview(view) {
  const {run} = view;
  const waveCount = state.data.events.waves.length;
  const tx = focused();
  $('summary').replaceChildren(stat('任务 cycles', run.duration_cycles.toLocaleString()),
    stat('有效 lane', precision().lanes), stat('累加位宽', `${precision().accumulator_bits} bit`),
    stat(waveCount ? '注入波前' : 'PE 事务', waveCount || transactions().length),
    ...(tx && 'commit' in tx.events ? [stat('RTL 接受 → 提交', `${tx.events.commit-tx.events.accept} cycle`)] : []),
    ...(tx && 'commit' in tx.events && tx.events.offer < tx.events.accept
      ? [stat('提出 → 提交', `${tx.events.commit-tx.events.offer} cycle`)] : []));
  $('run-note').textContent = [run.shape ? `M×N×K ${run.shape.join('×')}` : '独立 SimdPE', run.memory, 'seed 207'].filter(Boolean).join(' · ');
  const root = svg($('overview-plot'), 820, 91, '完整任务 cycle 概览', 'task-overview');
  const left = 4, width = 811, total = run.duration_cycles;
  const px = cycle => left + width*cycle/total;
  const phaseColors = ['#8bb8cf','#8cc8b9','#ceb5d8','#d9b779','#a3bdde','#b1c5cc'];
  const phaseLabels = [...new Set(state.data.spans.map(span => span[2]))];
  for (const [start,end,kind] of state.data.spans) {
    const rect = svgElement('rect', {x:px(start), y:12, width:Math.max(.4,px(end)-px(start)), height:21,
      fill:phaseColors[phaseLabels.indexOf(kind)%phaseColors.length]});
    rect.append(svgElement('title', {}, `${kind} · [${start}, ${end})`)); root.append(rect);
    if (px(end)-px(start)>95) text(root,(px(start)+px(end))/2,27,kind,{'font-size':11,'text-anchor':'middle'});
  }
  const [start,end] = windowBounds(view);
  root.append(svgElement('rect',{x:px(start), y:9, width:Math.max(2,px(end)-px(start)),height:27,
    fill:'none',stroke:colors.selected,'stroke-width':2}));
  for (let i=0; i<=5; i++) {
    const c = Math.round(total*i/5);
    line(root,px(c),36,px(c),42,colors.grid);
    text(root,px(c),56,c.toLocaleString(),{fill:colors.muted,'font-size':11,'text-anchor':i===0?'start':i===5?'end':'middle'});
  }
  for (const tx of transactions()) {
    const x=px(tx.events.accept);
    line(root,x,66,x,76,colors.selected,{'stroke-width':focused()?.id===tx.id?3:1,opacity:focused()?.id===tx.id?1:.45});
  }
  text(root,815,87,'核心 cycle',{'text-anchor':'end','font-size':10,fill:colors.muted});
  $('cell-label').textContent = `PE(${state.cell})`;
  $('mesh').replaceChildren();
  for (let r=0;r<8;r++) for (let c=0;c<8;c++) {
    const cell = `${r},${c}`;
    const button = document.createElement('button'); button.type='button'; button.textContent=cell;
    button.dataset.pe=cell; button.setAttribute('aria-label',`PE(${cell})`);
    button.setAttribute('aria-pressed', String(state.cell===cell));
    button.disabled=!(cell in state.data.events.pe);
    button.title=`PE(${cell}) · ${state.data.events.pe[cell]?.length ?? 0} 个捕获事务`;
    button.addEventListener('click',()=>{state.cell=cell;state.tx='0';state.context='all';refresh();});
    $('mesh').append(button);
  }
  $('mesh-note').textContent = run.variant === 'streaming' ? 'A 向右，B 向下。点击坐标查看该 PE。' : '独立 PE，坐标固定为 (0,0)。';
}
function edgePath(source, target, rail) {
  const [sx,sy,sw]=source.layout, [tx,ty,tw]=target.layout, h=34;
  if (rail !== undefined) {
    const a = rail < sx ? sx : sx+sw, b = rail < tx ? tx : tx+tw;
    return `M${a},${sy+h/2} H${rail} V${ty+h/2} H${b}`;
  }
  if (sy === ty) {
    return sx < tx ? `M${sx+sw},${sy+h/2} H${tx}` : `M${sx},${sy+h/2} H${tx+tw}`;
  }
  const a=sx+sw/2,b=tx+tw/2,mid=(sy+h+ty)/2;
  return `M${a},${sy+h} V${mid} H${b} V${ty}`;
}
function drawArchitecture(view) {
  const root=svg($('architecture-plot'), 764, 847, 'N7 RTL 仿真 · PE 微架构', 'pe-architecture');
  text(root,16,20,`N7 RTL 仿真 · PE(${state.cell}) · lane ${state.lane} · ${precision().label}`,
    {fill:colors.muted,'font-size':13});
  for (const [y,h,caption] of [[111,283,'S1 · 输入处理与算术'],[407,281,'S2 · 结果计算']]) {
    root.append(svgElement('rect',{x:8,y,width:748,height:h,rx:4,fill:'#f7fafb'}));
    text(root,22,y+21,caption,{'font-weight':650,'font-size':13});
  }
  for (const [y,label] of [[390,'S1 捕获沿'],[682,'S2 捕获沿']]) {
    line(root,10,y,754,y,'#6e899a',{'stroke-width':4});
    text(root,747,y+15,label,{'text-anchor':'end','font-size':10,fill:colors.muted});
  }
  text(root,22,148,'整数 lane',{'font-size':11,fill:colors.selected});
  text(root,294,148,'FP32 FMA lane',{'font-size':11,fill:colors.comb});
  const defs=svgElement('defs'); root.append(defs);
  for (const kind of ['data','control','exception','feedback','bypass']) {
    const marker=svgElement('marker',{id:`arrow-${kind}`,viewBox:'0 0 8 8',refX:7,refY:4,markerWidth:5,markerHeight:5,orient:'auto'});
    marker.append(svgElement('path',{d:'M0,0 L8,4 L0,8 Z',fill:colors[kind]})); defs.append(marker);
  }
  const byId=new Map(view.modules.map(module=>[module.id,module]));
  for (const edge of view.links) {
    const a=byId.get(edge.source), b=byId.get(edge.target);
    if (!a || !b) continue;
    root.append(svgElement('path',{d:edgePath(a,b,edge.rail),fill:'none',stroke:colors[edge.kind],
      'stroke-width':edge.kind==='feedback'?2:1.3,'stroke-dasharray':edge.kind==='control'||edge.kind==='bypass'?'5 4':'none',
      'marker-end':`url(#arrow-${edge.kind})`,opacity:!state.module||[a.key,b.key].includes(state.module)?1:.56}));
  }
  for (const node of view.modules) {
    const [x,y,width]=node.layout;
    const row=view.rows.find(row=>row.module_id===node.id), selected=node.key===state.module;
    const group=svgElement('g',{'data-module-id':node.id,'data-module-key':node.key,'aria-pressed':String(selected),
      opacity:selected||row.status==='active'?1:.58});
    group.append(svgElement('rect',{x,y,width,height:34,rx:4,fill:selected?'#d2eaf7':familyFill[node.family],
      stroke:selected?colors.selected:node.kind==='register'?'#7b9cad':'#b7cad5','stroke-width':selected?2.5:1}));
    text(group,x+width/2,y+21,node.label,{'text-anchor':'middle','font-size':13,'font-weight':selected?650:500});
    group.append(svgElement('title',{},node.detail));
    clickable(group,node.label,()=>selectModule(node.key)); root.append(group);
  }
}
function statusText(status) {
  return {inactive:'当前精度未走',masked:'lane 屏蔽',bypassed:'该操作旁路',unobserved:'无捕获区间'}[status] || '';
}
function drawTimeline(view) {
  const left=188,right=746,width=right-left,step=26,top=82;
  const root=svg($('timeline-plot'),764,top+step*view.rows.length+40,'N7 RTL 仿真 · PE 模块甘特图','pe-timeline');
  const [start,end]=windowBounds(view), px=c=>left+(c-start)*width/Math.max(1,end-start);
  const clamp=c=>px(Math.max(start,Math.min(end,c)));
  text(root,12,20,`N7 RTL 仿真 · PE(${state.cell}) · lane ${state.lane} · ${precision().label}`,
    {'font-size':13,fill:colors.muted});
  text(root,12,54,'模块',{'font-weight':650});
  text(root,right,20,`核心 cycle ${start}–${end}`,{'text-anchor':'end',fill:colors.muted,'font-size':12});
  const tickStep=Math.max(1,Math.ceil((end-start)/8));
  for (let t=start;t<=end;t+=tickStep) {
    line(root,px(t),60,px(t),top+step*view.rows.length,colors.grid);
    text(root,px(t),53,t,{'font-family':'monospace','font-size':12,'text-anchor':t===end?'end':'middle',fill:colors.muted});
  }
  for (const cycle of state.data.events.resets) if (cycle>=start&&cycle<=end)
    line(root,px(cycle),60,px(cycle),top+step*view.rows.length,colors.cancel,{'stroke-dasharray':'4 4'});
  // Put the timeline in reading order, including the inactive path rows.
  const rows=[...view.rows].sort((a,b)=>{
    const am=view.modules.find(m=>m.key===a.key), bm=view.modules.find(m=>m.key===b.key);
    return am.layout[1]-bm.layout[1]||am.layout[0]-bm.layout[0];
  });
  rows.forEach((row,i)=>{
    const node=view.modules.find(module=>module.id===row.module_id);
    const y=top+i*step, selected=row.key===state.module;
    const group=svgElement('g',{'data-module-id':row.module_id,'data-module-key':row.key,'aria-pressed':String(selected)});
    group.append(svgElement('rect',{x:4,y:y-1,width:748,height:step-1,fill:selected?'#e2f1f7':i%2?'#f7fafb':'#fff',opacity:.84}));
    line(group,7,y+step-2,right,y+step-2,colors.grid,{'stroke-width':.6});
    text(group,12,y+16,node.label,{'font-size':12,fill:selected?colors.selected:colors.ink,'font-weight':selected?650:400});
    clickable(group,node.label,()=>selectModule(row.key));
    if (!row.spans.length) text(group,left+6,y+16,statusText(row.status),{'font-size':11,fill:colors.muted});
    for (const span of row.spans) {
      if (span.end_cycle<start||span.start_cycle>end) continue;
      const x=clamp(span.start_cycle), stop=clamp(span.end_cycle), middle=y+12;
      const dot=span.start_cycle===span.end_cycle;
      const fill=span.kind==='comb'?colors.comb:span.kind==='resident'?colors.register:
        span.kind==='cancel'?colors.cancel:dot?colors.event:colors.wait;
      const attributes={'data-tx':span.transaction_id,'data-kind':span.kind,fill,
        opacity:state.module && !selected ? 0.4 : 1};
      let bar;
      if (span.kind==='comb') {
        bar=svgElement('circle',{cx:x,cy:middle,r:5,...attributes,fill:'#fff',stroke:fill,'stroke-width':2});
      } else if (dot) {
        bar=svgElement('path',{d:`M${x},${middle-5} l5,5 -5,5 -5,-5 Z`,...attributes});
      } else {
        bar=svgElement('rect',{x,y:middle-6,width:Math.max(.9,stop-x),height:12,rx:2,...attributes});
      }
      const label=`#${span.transaction_id} ${spanNames[span.kind]} · ${dot?span.start_cycle:`[${span.start_cycle}, ${span.end_cycle})`}`;
      bar.append(svgElement('title',{},label));
      clickable(bar,label,()=>{state.tx=String(span.transaction_id);state.module=row.key;state.full=false;refresh();});
      bar.addEventListener('click',event=>event.stopPropagation());
      bar.addEventListener('keydown',event=>event.stopPropagation());
      group.append(bar);
    }
    root.append(group);
  });
  text(root,left,top+step*rows.length+22,'空心圆标记组合逻辑归属沿。实际传播延迟由物理 STA 给出。',{'font-size':11,fill:colors.muted});
}
function detailLine(parent, content, css='detail-line') {
  const node=document.createElement('p'); node.className=css; node.textContent=content; parent.append(node);
}
function drawDetails(view) {
  const node=view.modules.find(module=>module.key===state.module);
  const row=view.rows.find(item=>item.module_id===node?.id);
  const tx=focused();
  const details=$('details'); details.replaceChildren();
  detailLine(details,node ? `${node.label} · ${node.stage.toUpperCase()} · PE(${state.cell})` : '事务观测', 'detail-title');
  if (tx) {
    const observed=Object.entries(tx.events).map(([kind,cycle])=>`${eventNames[kind]} ${cycle} ${state.data.event_phases[kind]}`).join(' · ');
    detailLine(details,`#${tx.id} · ${tx.op} · context ${tx.ctx} · mask 0x${tx.mask.toString(16)} · ${observed}`);
  }
  if (node) {
    detailLine(details,node.detail);
    const measured=row.spans.filter(span=>span.kind!=='comb');
    const mapped=row.spans.filter(span=>span.kind==='comb');
    const summary=[mapped.length?`${mapped.length} 个组合归属沿，传播延迟需 STA`:null,measured.length?`实测区间并集 ${union(measured)} cycle`:null,
      !row.spans.length?statusText(row.status):null].filter(Boolean).join(' · ');
    if (row.spans.length) {
      const intervals=row.spans.slice(0,5).map(span=>{
        const {start_cycle:start,end_cycle:end}=span;
        return `${spanNames[span.kind]} ${start===end?start:`[${start}, ${end})`}`;
      });
      detailLine(details,intervals.join(' · ')+(row.spans.length>5?` · 共 ${row.spans.length} 段`:''));
    }
    detailLine(details,`${summary} · ${node.source.path}:${node.source.line} · VCD ${waveformSignal(node)}`, 'detail-line muted mono');
  } else if (tx) {
    detailLine(details,`A ${tx.a} · B ${tx.b} · C ${tx.acc}${tx.result ? ` · 结果 ${tx.result} · flags 0x${tx.flags.toString(16)} · overflow 0x${tx.overflow.toString(16)}` : ''}`,
      'detail-line muted mono');
  } else {
    detailLine(details,`当前上下文范围有 ${filtered().length} 个事务。点击模块或时间条查看证据。`);
  }
}
function selectModule(key) {
  const plot=document.activeElement?.closest('svg')?.id;
  state.module=state.module===key?null:key;
  if (state.module) state.full=false;
  refresh();
  if (plot) $(plot).querySelector(`[data-module-key="${key}"]`)?.focus({preventScroll:true});
}
function refresh() {
  updateControls();
  const view=project();
  if (!view.modules.some(module=>module.key===state.module)) state.module=null;
  drawOverview(view); drawDetails(view); drawArchitecture(view); drawTimeline(view);
}
function download(name, type, value) {
  const url=URL.createObjectURL(new Blob([value],{type}));
  const link=document.createElement('a'); link.href=url; link.download=name; link.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}
function saveSvg(id) {
  download(`${state.data.run.id}_${id}.svg`,'image/svg+xml',new XMLSerializer().serializeToString($(id)));
}
for (const group of [['同工作量 GEMM',run=>run.id.startsWith('same_')],['各精度满载 tile',run=>run.id.startsWith('tile_')],
  ['独立 PE',run=>run.variant==='standalone']]) {
  const choices=document.createElement('optgroup'); choices.label=group[0];
  for (const run of runIndex.filter(group[1])) {
    const label={I4:'INT4',I8:'INT8',I16:'INT16',F8:'FP8 E5M2',F16:'FP16'}[run.format];
    option(choices,run.id,`${label} · ${run.scenario}${run.shape?` · ${run.shape.join('×')}`:''}`);
  }
  $('run').append(choices);
}
$('run').addEventListener('change',()=>loadRun($('run').value));
$('lane').addEventListener('change',()=>{state.lane=Number($('lane').value);refresh();});
$('context').addEventListener('change',()=>{state.context=$('context').value;state.tx=String(filtered()[0]?.id??'all');refresh();});
$('transaction').addEventListener('change',()=>{state.tx=$('transaction').value;state.full=false;refresh();});
$('window').addEventListener('click',()=>{state.full=!state.full;refresh();});
$('save-architecture').addEventListener('click',()=>saveSvg('pe-architecture'));
$('save-timeline').addEventListener('click',()=>saveSvg('pe-timeline'));
$('save-view').addEventListener('click',()=>download(`${state.data.run.id}_view.json`,'application/json',JSON.stringify(project(),null,2)));
$('import-run').addEventListener('change',async event=>{
  const file=event.target.files[0];
  if (!file) return;
  try {
    const data=validate(JSON.parse(await file.text()));
    const key=`imported_${data.run.id}`;
    cache.set(key,data);
    if (![...$('run').options].some(item=>item.value===key)) option($('run'),key,`导入 · ${data.run.id}`);
    $('run').value=key;
    await loadRun(key);
  } catch(error) { fail(error); }
  event.target.value='';
});
$('run').value='same_i8';
loadRun('same_i8');
