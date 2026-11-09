"""Cycle ledger for the saved INT8 task, including FSMs, FIFOs and all 64 output iterations."""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path

from model import csv_write
from publication import Drawing, ROOT, FONT, DATA, RETURN, CONTROL, INK
from publication_cycles import read_csv
from trace import PREFIX, samples

STATE_NAMES = {1:'setup',5:'element',11:'missRequest',12:'missResponse',13:'store',14:'launch',
               15:'compute',16:'select',17:'read',18:'result',19:'startWrite',20:'pushWrite',21:'waitWrite'}
FIFO_NAMES = ['waves','reads','results','dones','auxRequests','auxResults','seeds','seedAcks']


def accounting(out, directory=None):
    tables = out / 'tables'
    if directory is None:
        layout = json.loads((out/'sources/03_cycle_architecture.layout.json').read_text())
        directory = Path(layout['raw'])
    analysis = json.loads((directory/'trace_analysis.json').read_text())
    proof = json.loads((directory/'verification.json').read_text())
    case = json.loads((directory/'input.json').read_text())
    assert analysis['passed'] and proof['passed'] and case['name']=='int8_dram'
    assert (case['m'],case['n'],case['k'],case['fmt']) == (8,64,8,'I8')
    waveform_hash=hashlib.sha256((directory/'wave.vcd').read_bytes()).hexdigest()
    assert waveform_hash==proof['waveform_sha256'], 'saved waveform differs from verified simulation'
    events = read_csv(directory/'events.csv')
    activity = read_csv(directory/'activity.csv')
    intervals = read_csv(directory/'intervals.csv')
    cp,mp,_,cphase,mphase = proof['records']['J']
    assert cp==1000 and mp==2000 and cphase==mphase==0
    get_events = lambda kind:[e for e in events if e['event']==kind]
    cycles = lambda kind:[int(e['cycle']) for e in get_events(kind)]
    budget=[]
    for original in analysis['modules']:
        r=dict(original)
        r['unit']='c' if r['domain']=='core' else 'm' if r['domain']=='memory' else 'excluded'
        r['nonwaiting_active_cycles']=r['active_cycles']-r['wait_cycles']
        r['inactive_cycles_within_span']=r['occupied_span_cycles']-r['active_cycles']
        assert r['nonwaiting_active_cycles']>=0 and r['inactive_cycles_within_span']>=0
        budget.append(r)
    by_module={(r['module_id'],r['domain']):r for r in budget}
    load_end=max(cycles('load'));tile=cycles('tile')[0];tile_done=cycles('tileDone')[0]
    output_end=max(cycles('outputDone'));descriptor_done=cycles('done')[0]
    windows=[('P1','输入收集与装载',0,load_end),('P2','Tile命令接受',load_end,tile),
             ('P3','波前组装、核心执行与返回',tile,tile_done),
             ('P4','64轮读回与写出',tile_done,output_end),
             ('P5','描述符完成握手',output_end,descriptor_done)]
    phases=[];phase_modules=[]
    for ident,label,start,end in windows:
        p=dict(id=ident,name=label,start_memory_cycle=start,end_memory_cycle=end,
               elapsed_memory_cycles=end-start,counted_by_memoryCycles=ident!='P5')
        phases.append(p)
        for r in budget:
            period=cp if r['domain']=='core' else mp
            lo,hi=start*mp,end*mp
            active=wait=0
            for a in activity:
                if (a['module_id'],a['domain'])!=(r['module_id'],r['domain']):continue
                duration=max(0,min(hi,int(a['end_ps']))-max(lo,int(a['start_ps'])))
                assert duration%period==0
                active+=duration//period
                if a['waiting']=='True':wait+=duration//period
            phase_modules.append(dict(phase=ident,module_id=r['module_id'],domain=r['domain'],
                                      active_cycles=active,wait_cycles=wait,nonwaiting_active_cycles=active-wait))
    for r in budget:
        selected=[x for x in phase_modules if (x['module_id'],x['domain'])==(r['module_id'],r['domain'])]
        assert sum(x['active_cycles'] for x in selected)==r['active_cycles'],r
        assert sum(x['wait_cycles'] for x in selected)==r['wait_cycles'],r
    assert sum(p['elapsed_memory_cycles'] for p in phases)==descriptor_done
    assert sum(p['elapsed_memory_cycles'] for p in phases if p['counted_by_memoryCycles'])==proof['records']['D'][5]
    states=collections.Counter(int(r['state']) for r in intervals)
    state_wait=collections.Counter()
    for interval in intervals:
        for a in activity:
            if a['module_id']!='M01' or a['waiting']!='True':continue
            overlap=max(0,min(int(interval['end_ps']),int(a['end_ps']))-
                        max(int(interval['start_ps']),int(a['start_ps'])))
            assert overlap%mp==0
            state_wait[int(interval['state'])]+=overlap//mp
    memory_state_rows=[dict(module_id='M01',state=STATE_NAMES[state],cycles=count,domain='memory',
                           active_cycles=count,wait_cycles=state_wait[state],
                           nonwaiting_active_cycles=count-state_wait[state])
                       for state,count in sorted(states.items())]
    assert sum(state_wait.values())==by_module['M01','memory']['wait_cycles']
    # Read the original pre-edge snapshots; no RTL rebuild or simulation is performed.
    keys=['io_coreClock','io_memoryClock','tile.writer.state','tile.writer.active','tile.writer.completed',
          'tile.state','tile.running','tile.drain','tile.array.io_busy','tile.array.io_inject']
    for name in ['writeRequest','writeData','writeResponse']:
        keys += ['io_'+name+'_'+v for v in ['valid','ready']]
    for fifo in FIFO_NAMES:
        keys += ['tile.'+fifo+'.'+v for v in ['wvalid','wready','rvalid','rready']]
    counters=collections.defaultdict(collections.Counter)
    fifo_ticks=collections.defaultdict(set)
    t0=analysis['t0_absolute_ps'];stop=t0+analysis['descriptor_completion_ps']
    for fs,held in samples(directory/'wave.vcd',[PREFIX+'.'+key for key in keys]):
        if fs%1000 or not t0<=fs//1000<=stop:continue
        t=fs//1000
        get=lambda name:held[PREFIX+'.'+name]
        if (t-mphase)%mp==0 and not get('io_memoryClock'):
            ws=get('tile.writer.state')
            fire=lambda ch:get('io_'+ch+'_valid') and get('io_'+ch+'_ready')
            if get('tile.writer.active') or get('tile.writer.completed') or ws:
                wait=(ws==1 and not fire('writeRequest') or ws==2 and not fire('writeData') or ws==3 and not fire('writeResponse'))
                counters['writer'][str(ws)]+=1;counters['writer_wait'][str(ws)]+=bool(wait)
                if ws==0:counters['collect']['active' if get('tile.writer.active') else 'completed']+=1
            if get('tile.state'):counters['frontend'][str(get('tile.state'))]+=1
        for domain,period,phase,clock in [('memory',mp,mphase,'io_memoryClock'),('core',cp,cphase,'io_coreClock')]:
            if (t-phase)%period or get(clock):continue
            for fifo in FIFO_NAMES:
                forward=fifo in ['waves','reads','auxRequests','seeds']
                end='w' if (domain=='memory')==forward else 'r'
                valid,ready=get(f'tile.{fifo}.{end}valid'),get(f'tile.{fifo}.{end}ready')
                if valid:
                    counter=counters[domain+'_'+fifo]
                    counter['active']+=1;counter['wait']+=not ready;counter['transfer']+=bool(ready)
                    fifo_ticks[domain,fifo].add(t)
                    if domain=='core' and fifo=='waves' and not ready:
                        counters['waves_wait']['cooldown' if get('tile.running') else 'before_running']+=1
        if (t-cphase)%cp==0 and not get('io_coreClock'):
            running,drain,busy=get('tile.running'),get('tile.drain'),get('tile.array.io_busy')
            if running or drain or busy:
                counters['array']['running' if running else 'drain_busy' if busy else 'drain_done']+=1
    fifo_rows=[]
    for fifo in FIFO_NAMES:
        for domain in ['memory','core']:
            c=counters[domain+'_'+fifo]
            row=dict(fifo=fifo,domain=domain,active_cycles=c['active'],wait_cycles=c['wait'],transfers=c['transfer'])
            fifo_rows.append(row)
    for domain in ['memory','core']:
        ticks=set().union(*(fifo_ticks[domain,f] for f in FIFO_NAMES))
        assert len(ticks)==by_module['M04',domain]['active_cycles']
    writer_rows=[]
    for state,name in enumerate(['collect','header','transfer','ack']):
        total=counters['writer'][str(state)];wait=counters['writer_wait'][str(state)]
        writer_rows.append(dict(module_id='M08',state=name,domain='memory',active_cycles=total,
                                wait_cycles=wait,nonwaiting_active_cycles=total-wait))
    assert sum(r['active_cycles'] for r in writer_rows)==by_module['M08','memory']['active_cycles']
    assert sum(r['wait_cycles'] for r in writer_rows)==by_module['M08','memory']['wait_cycles']
    assert sum(counters['frontend'].values())==by_module['M09','memory']['active_cycles']
    assert sum(counters['array'].values())==by_module['M05','core']['active_cycles']
    assert counters['array']['running']+counters['array']['drain_busy']==proof['records']['D'][2]
    iteration_rows=[];previous=tile_done
    read,result,starts,push,request,ack,done=[cycles(k) for k in
        ['read','result','outputStart','outputPush','writeRequest','writeResponse','outputDone']]
    data=cycles('writeData')
    assert all(len(x)==64 for x in [read,result,starts,push,request,ack,done])
    for i in range(64):
        beats=[c for c in data if request[i]<c<=ack[i]]
        assert len(beats)==4
        stalls=max(beats)-request[i]-4
        elapsed=done[i]-previous
        assert elapsed==20+stalls and result[i]-read[i]==6
        iteration_rows.append(dict(iteration=i,row=i//8,col=i%8,ctx=0,start_memory_cycle=previous,
            read_cycle=read[i],result_cycle=result[i],outputStart_cycle=starts[i],outputPush_cycle=push[i],
            writeRequest_cycle=request[i],data_cycles=beats,writeResponse_cycle=ack[i],outputDone_cycle=done[i],
            elapsed_memory_cycles=elapsed,select_read_result_cycles=8,output_control_cycles=12+stalls,
            writer_active_cycles=11+stalls,write_data_stall_cycles=stalls))
        previous=done[i]
    assert sum(r['elapsed_memory_cycles'] for r in iteration_rows)==output_end-tile_done
    assert sum(r['write_data_stall_cycles'] for r in iteration_rows)==counters['writer_wait']['2']
    assert sum(r['writer_active_cycles'] for r in iteration_rows)==by_module['M08','memory']['active_cycles']
    banks=[]
    for bank in ['a','b','c','aggregates']:
        rd={int(e['time_ps']) for e in events if e['event']=='sram_read' and e['bank']==bank}
        wr={int(e['time_ps']) for e in events if e['event']=='sram_write' and e['bank']==bank}
        rmw={int(e['time_ps']) for e in events if e['event']=='sram_rmw_commit' and e['bank']==bank}
        banks.append(dict(bank=bank,read_accept_cycles=len(rd),write_accept_cycles=len(wr),
                          rmw_cycles=len(rmw),active_union_cycles=len(rd|wr|rmw)))
    state_rows=memory_state_rows+writer_rows
    state_rows += [dict(module_id='M09',state=name,domain='memory',cycles=counters['frontend'][str(i)])
                   for i,name in [(1,'fetch'),(2,'push'),(3,'waitDone')]]
    state_rows += [dict(module_id='M05',state=k,domain='core',cycles=v) for k,v in counters['array'].items()]
    result=dict(passed=True,case='int8_dram',definition='pre-edge activity; waiting is included in active; per-domain cycles',
        modules=budget,flow=phases,phase_modules=phase_modules,states=state_rows,fifos=fifo_rows,banks=banks,
        writer_collect=dict(counters['collect']),waves_wait=dict(counters['waves_wait']),outputs=iteration_rows,
        output_elapsed_histogram=dict(collections.Counter(r['elapsed_memory_cycles'] for r in iteration_rows)),
        descriptor_elapsed_memory_cycles=descriptor_done,
        final_drain_reference_core_cycles=analysis['final_drain_ps']//cp,
        extra_drain_reference_core_cycles=(analysis['final_drain_ps']-analysis['descriptor_completion_ps'])//cp,
        source_sha256={name:hashlib.sha256((directory/name).read_bytes()).hexdigest()
                       for name in ['events.csv','activity.csv','intervals.csv','trace_analysis.json','wave.vcd']},
        check_results=dict(verified_waveform_hash_matched=True,all_module_phase_sums_closed=True,
                          scheduler_state_activity_and_wait_closed=True,writer_states_closed=True,
                          all_64_output_iterations_closed=True,fifo_endpoint_unions_closed=True,
                          array_timer_equals_running_plus_busy_drain=True))
    for name,rows in [('module_cycle_budget',budget),('flow_cycle_budget',phases),('phase_module_cycles',phase_modules),
                      ('state_cycle_budget',state_rows),('fifo_cycle_budget',fifo_rows),
                      ('sram_bank_cycle_budget',banks),('output_iterations',iteration_rows)]:
        csv_write(tables/(name+'.csv'),rows)
    (tables/'cycle_accounting.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    return result


class Ledger(Drawing):
    def __init__(self,data):
        super().__init__(False)
        self.data=data;self.height=1720;self.boxes={}
        self.title='一趟INT8任务的逐模块Cycle账本'

    def layout(self):
        d=self.data
        self.rect(0,0,2300,self.height,'white','none',layer=self.background)
        self.text(64,47,'SIMD SYSTOLIC ARRAY   /   03e  CYCLE LEDGER',size=14,color='#697e91',weight=700)
        self.text(64,96,'一趟完整任务，各模块承担多少 Cycle',size=36,weight=700)
        self.text(64,131,'INT8 · 8×64×8 · DRAMSim3 · 单ctx；m=存储周期，c=核心周期',size=18,color=CONTROL)
        self.text(2220,75,'1907 m → 描述符完成',size=24,anchor='end',weight=700)
        self.text(2220,108,'其中调度器活动1906 m，完成握手另1 m',size=16,anchor='end',color=CONTROL)
        for i,p in enumerate(d['flow']):
            x=64+435*i
            self.rect(x,185,400,153,'#f4f7fa','#a9bac9')
            self.text(x+16,215,p['id']+'  '+p['name'],size=18,weight=700,max_width=368)
            self.text(x+16,264,str(p['elapsed_memory_cycles'])+' m',size=34,weight=700)
            self.text(x+16,306,f'm[{p["start_memory_cycle"]},{p["end_memory_cycle"]})',size=18,color=CONTROL)
            if i<4:self.line([(x+400,260),(x+431,260)],color=CONTROL,width=2,name='phase_order')
        self.text(64,382,'整趟流程：463 + 1 + 77 + 1365 + 1 = 1907 m；各模块在其中并行或交替承担工作。',size=22,weight=700)
        self.text(64,418,'下面每行给出模块自己的clock周期。活动 = 非等待活动 + 等待；跨度还包含未活动空洞。',size=17,color=CONTROL)
        for x,label in [(64,'模块'),(410,'单位'),(550,'活动 A'),(790,'非等待 A−W'),(1060,'等待 W'),(1320,'跨度'),(1600,'活动内部构成（每行独立100%）')]:
            self.text(x,472,label,size=17,weight=700)
        keys=[('M01','memory'),('M02','memory'),('M03','memory'),('M04','memory'),('M04','core'),
              ('M05','core'),('M06','core'),('M06[0,0]','core'),('M06[7,7]','core'),('M07','core'),
              ('M08','memory'),('M09','memory'),('M10','memory'),('M11','memory'),('M12','memory'),('M13','memory'),('M14','dual')]
        rows={(r['module_id'],r['domain']):r for r in d['modules']}
        names={'M01':'任务调度','M02':'Gather/cache','M03':'共享SRAM','M04':'跨域FIFO',
               'M05':'阵列控制','M07':'辅助ALU','M08':'写DMA','M09':'波前前端',
               'M10':'结果读回功能组','M11':'Scratch','M12':'输出转换','M13':'独立读DMA'}
        for i,key in enumerate(keys):
            r=rows[key];y=515+41*i
            self.rect(64,y-22,2160,39,'#f7f9fb' if i%2==0 else 'white','none',radius=0,layer=self.background)
            label=key[0]+' '+names.get(key[0], '任意PE并集' if key[0]=='M06' else
                                     '复位区间外' if key[0]=='M14' else 'PE')
            self.text(78,y+5,label,size=17)
            self.text(410,y+5,r['unit'] if r['unit']!='excluded' else '—',size=17)
            for x,k in [(550,'active_cycles'),(790,'nonwaiting_active_cycles'),(1060,'wait_cycles'),(1320,'occupied_span_cycles')]:
                self.text(x,y+5,str(r[k]),size=19,weight=700 if k=='active_cycles' else 400)
            if r['active_cycles']:
                color='#ac975e' if key[1]=='core' else RETURN
                part=600*r['nonwaiting_active_cycles']/r['active_cycles']
                self.rect(1600,y-10,part,20,color,'none',radius=0)
                self.rect(1600+part,y-10,600-part,20,'#c3cbd4','none',radius=0)
        self.text(64,1237,'条形仅比较本行非等待/等待占比；长度不是跨模块时间轴。A−W也不等于纯算术或每拍一次有效传输。',size=16,color=CONTROL)
        for x,w,title in [(64,1050,'存储侧：工作构成'),(1180,1040,'核心侧：47 / 48 / 24 拍的来历')]:
            self.rect(x,1270,w,310,'#fbfcfd','#c8d2dc')
            self.text(x+20,1308,title,size=23,weight=700)
        left=['M03：128次写 + 32个A/B并行读沿 = 160 m',
              'M08：320 collect + 64 header + 341 transfer + 64 ack = 789 m',
              '其中 transfer：256个成功数据拍 + 85个ready等待拍',
              'M10功能组：64个读命令沿 + 64个结果接受沿 = 128 m',
              '纯结果仲裁：64次成功握手；没有额外固定流水级']
        right=['running 29 = 8个注入沿 + 21个反馈等待沿',
               'drain 19 = 18个busy排空沿 + 1个done入队沿',
               'M05活动48 = 29 + 19；硬件timer47 = 29 + 18',
               '每PE：8次输入 + 8个中间pending采样 + 8次提交 = 24 c',
               '64个PE合计1536 PE·cycle；全阵列活动并集45 c']
        for i,value in enumerate(left):self.text(84,1350+43*i,value,size=16,max_width=1010)
        for i,value in enumerate(right):self.text(1200,1350+43*i,value,size=16,max_width=1000)
        self.text(64,1625,'64轮输出：每轮20 m基础控制/传输 + 写数据回压；43轮21 m、21轮22 m，合计1365 m。',size=20,weight=700)
        self.text(64,1664,'描述符完成后，DRAM另需53个core参考周期排空；这是经过时间，不是额外53个PE工作周期。',size=16,color=CONTROL)
        self.text(64,1696,'来源：原始VCD、events.csv、activity.csv；逐状态、逐FIFO、逐输出和分阶段加和均已闭合。',size=15,color=CONTROL)


def build_cycle_accounting(out,directory=None):
    data=accounting(out,directory)
    os.environ['FONTCONFIG_FILE']=str(FONT.parent/'fonts.conf')
    import cairosvg
    drawing=Ledger(data);drawing.layout();value=drawing.svg().encode()
    name='03e_cycle_ledger'
    (out/(name+'.svg')).write_bytes(value)
    cairosvg.svg2png(bytestring=value,write_to=str(out/(name+'.png')),scale=2)
    cairosvg.svg2pdf(bytestring=value,write_to=str(out/(name+'.pdf')))
    (out/'sources'/(name+'.layout.json')).write_text(json.dumps(dict(canvas=dict(width=2300,height=drawing.height),
        routes=drawing.routes,typography=drawing.text_bounds,source='tables/cycle_accounting.json'),ensure_ascii=False,indent=2)+'\n')
    return data


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'docs/architecture')
    args=p.parse_args()
    d=build_cycle_accounting(args.out.resolve())
    print(json.dumps(dict(passed=d['passed'],flow=d['flow'],checks=d['check_results']),ensure_ascii=False))
