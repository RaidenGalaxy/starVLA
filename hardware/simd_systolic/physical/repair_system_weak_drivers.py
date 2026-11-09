#!/usr/bin/env python3
"""Select actual small overloaded drivers, then use protected system repair."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

from run import ROOT,sha,tool
from asap7_platform import profile
from async_mapping_policy import validate_checkpoint


def run(args):
    source=args.source.resolve();proof=source/'verification.json'
    prior=json.loads(proof.read_text());validate_checkpoint(source,prior)
    if not prior['passed']or(prior['core_period_ns'],prior['memory_period_ns'])!=(1,2):
        raise ValueError('requires a successful corrected system diagnostic at1ns/2ns')
    checkpoint=source/'repaired.odb'
    if prior['evidence'].get(str(checkpoint))!=sha(checkpoint):raise ValueError('source DB changed')
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,out/'selection_driver.py')
    shutil.copy2(ROOT/'physical/weak_driver_selection.tcl',out/'weak_driver_selection.tcl')
    state=dict(kind='actual_small_overloaded_system_driver_repair',passed=False,steps=[],
        core_period_ns=1,memory_period_ns=2,minimum_input_sinks=args.minimum,
        maximum_nets=args.limit,source_verification=str(proof),source_verification_sha256=sha(proof),
        physical_frequency_certified=False)
    def save():
        pending=out/'state.json.pending';pending.write_text(json.dumps(state,indent=2)+'\n');pending.replace(out/'state.json')
    def call(name,command,timeout,env=None):
        state['active_phase']=name;save();log=out/(name+'.log');timed_out=False
        with log.open('w')as stream:
            p=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            state['active_pid']=p.pid;save()
            try:code=p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out=True;os.killpg(p.pid,signal.SIGTERM)
                try:code=p.wait(timeout=10)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);code=p.wait()
        state.pop('active_pid',None)
        state['steps'].append(dict(name=name,command=command,returncode=code,timed_out=timed_out,
            log=str(log),log_sha256=sha(log)));save()
        if code or timed_out:raise RuntimeError('bounded weak-driver phase failed: '+name)
    try:
        technology=profile('TT');script=out/'select.tcl'
        script.write_text(f'''read_liberty {{{technology['liberty']}}}
read_db {{{checkpoint}}}
source {{{out/'weak_driver_selection.tcl'}}}
simd_select_weak_drivers {args.minimum} {args.limit} {{{out/'selected.tsv'}}}
''')
        local=ROOT/'.deps/tools/openroad'
        env={**os.environ,'LD_LIBRARY_PATH':':'.join([str(local/'opt/or-tools/lib'),str(local/'usr/lib/x86_64-linux-gnu')])}
        call('select',[tool('openroad'),'-exit',str(script)],1200,env)
        records=[line.split('\t')for line in(out/'selected.tsv').read_text().splitlines()[1:]]
        if not records:raise ValueError('no overloaded small combinational drivers selected')
        state['selected_nets']=[dict(net=r[0],input_sinks=int(r[1]),driver=r[2],master=r[3])for r in records];save()
        command=[sys.executable,str(ROOT/'physical/repair_system_resets.py'),'--source',str(source),
            '--sram-package',str(args.sram_package.resolve()),'--out',str(out/'repaired'),
            '--controls','--minimum',str(args.minimum),'--limit',str(args.limit),'--timeout','3600']
        for record in records:command.extend(['--control-net',record[0]])
        call('guarded_repair',command,4200)
        result=json.loads((out/'repaired/verification.json').read_text())
        state.update(passed=result['passed'],timing=result['timing'],
            repair_verification_sha256=sha(out/'repaired/verification.json'))
    except Exception as error:state['error']=str(error);raise
    finally:
        state.pop('active_phase',None);save()
        state['evidence']={str(p):sha(p)for p in [proof,checkpoint,*[p for p in out.iterdir()if p.is_file()and p.name not in('state.json','verification.json')]]}
        (out/'verification.json').write_text(json.dumps(state,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--sram-package',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--minimum',type=int,default=128);p.add_argument('--limit',type=int,default=64);a=p.parse_args()
    if a.minimum<2 or not 1<=a.limit<=64:p.error('minimum>=2 and limit1..64 required')
    run(a)
