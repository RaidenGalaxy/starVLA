#!/usr/bin/env python3
"""Finish an independently routed I64 ECO with strict extraction and gates."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from run import ROOT,sha


def run(args):
    source=args.source.resolve();out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,out/'finish_driver.py')
    state=dict(kind='extracted_i64_eco_followup',passed=False,steps=[],arithmetic_stages=2,
        core_period_ns=1,source=str(source),physical_frequency_certified=False)
    export=args.resume_export.resolve()if args.resume_export else source.parent/(source.name+'_export')
    qualified=export.parent/(export.name+'_qualified')if args.resume_export else source.parent/(source.name+'_qualified')
    def save():
        p=out/'state.json.pending';p.write_text(json.dumps(state,indent=2)+'\n');p.replace(out/'state.json')
    def call(name,command,timeout,allow_annotation_failure=False):
        state['active_phase']=name;save();log=out/(name+'.log');timed_out=False
        with log.open('w')as stream:
            p=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            state['active_pid']=p.pid;save()
            try:code=p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out=True;os.killpg(p.pid,signal.SIGTERM)
                try:code=p.wait(timeout=10)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);code=p.wait()
        state.pop('active_pid',None)
        state['steps'].append(dict(name=name,command=command,returncode=code,timed_out=timed_out,
            log=str(log),log_sha256=sha(log)));save()
        if code and not timed_out and allow_annotation_failure:
            record=json.loads((export/'recovery_verification.json').read_text())
            if record.get('error')=='routed STA has no complete, error-free parasitic annotation':
                state['raw_export_requires_driver_audit']=True;save();return
        if code or timed_out:raise RuntimeError('bounded ECO followup phase failed: '+name)
    try:
        state['active_phase']='waiting_for_routed_geometry';save();deadline=time.monotonic()+args.wait_seconds
        checkpoint=source/'detailed_route_checkpoint.json'
        while not checkpoint.exists():
            if(source/'failure.json').exists():raise RuntimeError('ECO reroute failed; original evidence retained')
            if time.monotonic()>=deadline:raise TimeoutError('ECO geometry did not arrive within bound')
            time.sleep(5)
        record=json.loads(checkpoint.read_text())
        if(record['arithmetic_stages'],record['core_period_ns'])!=(2,1):raise ValueError('ECO changed target')
        for p,digest in record['evidence'].items():
            if sha(p)!=digest:raise ValueError('ECO geometry evidence changed: '+p)
        state['geometry_checkpoint_sha256']=sha(checkpoint);save()
        if args.resume_export:
            state['active_phase']='waiting_for_authenticated_export';save();deadline=time.monotonic()+args.wait_seconds
            manifest=export/'recovery_verification.json'
            while not manifest.exists():
                if time.monotonic()>=deadline:raise TimeoutError('export did not finish within bound')
                time.sleep(5)
            previous=json.loads(manifest.read_text())
            if previous['source_checkpoint_sha256']!=sha(checkpoint)or previous['source_database_sha256']!=sha(source/'post_detailed_route.odb'):
                raise ValueError('resumed export belongs to different routed geometry')
            if not previous['passed']and previous.get('error')!='routed STA has no complete, error-free parasitic annotation':
                raise ValueError('resumed export did not finish canonical export and extraction')
            for step in previous['steps']:
                if sha(step['log'])!=step['log_sha256']:raise ValueError('resumed export execution changed')
            state['resumed_export_verification_sha256']=sha(manifest);save()
        else:
            call('canonical_export_and_extraction',[sys.executable,str(ROOT/'physical/recover_routed_export.py'),
                '--source',str(source),'--out',str(export),'--timeout','1800'],2100,True)
        numerical=export/'check_routed/verification.json'
        if numerical.exists():
            checked=json.loads(numerical.read_text());identity=json.loads((export/'build_identity.json').read_text())
            if not checked['passed']or checked['netlist_sha256']!=sha(export/'routed.v')or checked['rtl_sha256']!=identity['rtl_sha256']:
                raise ValueError('existing routed numerical proof differs')
            state['existing_numerical_sha256']=sha(numerical);save()
        else:
            call('routed_numerical',[sys.executable,str(ROOT/'physical/check_int64.py'),str(export),
                '--routed','--count','1000'],1800)
        audit=out/'driver_audit'
        call('parasitic_driver_audit',[sys.executable,str(ROOT/'physical/audit_parasitic_drivers.py'),
            '--directory',str(export),'--out',str(audit)],600)
        call('qualified_sta',[sys.executable,str(ROOT/'physical/recheck_routed_sta.py'),'--source',str(export),
            '--out',str(qualified),'--driver-audit',str(audit/'verification.json')],2100)
        proof=qualified/'recheck_verification.json';result=json.loads(proof.read_text())
        if not result['passed']or not result['routed_numerical_passed']or not result['parasitic_annotation_clean']:
            raise ValueError('final ECO evidence did not qualify for timing assessment')
        state.update(passed=True,qualified_directory=str(qualified),qualified_verification_sha256=sha(proof),
            **{k:result[k]for k in('setup_wns_ns','hold_wns_ns','tns_ns','setup_hold_closed')})
    except Exception as error:state['error']=str(error);raise
    finally:
        state.pop('active_phase',None);save()
        (out/'verification.json').write_text(json.dumps(state,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--wait-seconds',type=int,default=3600)
    p.add_argument('--resume-export',type=Path,help='resume an independently completed export bound to this exact geometry')
    a=p.parse_args()
    if not 0<=a.wait_seconds<=7200:p.error('bounded wait0..7200seconds required')
    run(a)
