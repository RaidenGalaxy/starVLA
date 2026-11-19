#!/usr/bin/env python3
"""Ordered N7 acceptance. An engineering tool run is not a passed gate."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'python'))
from simd_eval.architecture import ARCH
from simd_eval.technology import digest,local_manifest
from freeze_verification import freeze,verify
from prepare_tsmc7 import write_json
from check_descriptor import K_BOUNDARY_CASES


def baseline(path):
    report=json.loads(path.read_text());cohort=json.loads((path.parent/'cohort.json').read_text())
    if report.get('functional_passed')is not True or report.get('cohort_sha256')!=cohort['cohort_sha256']:
        raise RuntimeError('Migration baseline has not passed: '+str(path))
    snapshot=Path(cohort['source_snapshot_directory'])
    for name,expected in cohort['source_manifest'].items():
        if digest(snapshot/name)!=expected:raise RuntimeError('Baseline source changed: '+name)
    for step in report['steps']:
        if step['returncode']or digest(step['log'])!=step['log_sha256']:raise RuntimeError('Baseline evidence changed: '+step['name'])
    return dict(report_sha256=digest(path),cohort_sha256=cohort['cohort_sha256'])


def run(args):
    if ARCH['process']!='tsmc7':raise RuntimeError('Active process must be TSMC N7')
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    base=baseline(args.baseline.resolve());local_manifest()
    cohort_file=out/'cohort.json'
    cohort=verify(cohort_file)if cohort_file.exists()else freeze(cohort_file)
    snapshot=Path(cohort['source_snapshot_directory'])
    if not(snapshot/'.deps').exists():(snapshot/'.deps').symlink_to(ROOT/'.deps',target_is_directory=True)
    report_path=out/'acceptance.json'
    report=json.loads(report_path.read_text())if report_path.exists()else dict(
        schema_version=1,cohort_sha256=cohort['cohort_sha256'],baseline=base,gates={},
        full_hardware_plan_complete=False,physical_frequency_certified=False)
    if report['cohort_sha256']!=cohort['cohort_sha256']or report['baseline']!=base:
        raise RuntimeError('Acceptance evidence belongs to another baseline/cohort')
    def call(name,arguments):
        verify(cohort_file);log=out/(name+'.log')
        command=[sys.executable,*map(str,arguments)]
        with log.open('w')as stream:
            process=subprocess.run(command,cwd=snapshot,stdout=stream,stderr=subprocess.STDOUT)
        result=dict(passed=process.returncode==0,command=command,log=str(log),log_sha256=digest(log),
            environment_overrides={k:v for k,v in os.environ.items()if k in('SIMD_RESET_DOMAIN','SIMD_MEMORY_PHASE_PS','SIMD_CORE_PHASE_PS')})
        report['gates'][name]=result;write_json(report_path,report)
        if process.returncode:raise RuntimeError(name+' failed; inspect '+str(log))
    def require(name):
        gate=report['gates'].get(name,{})
        if not gate.get('passed')or digest(gate['log'])!=gate['log_sha256']:
            raise RuntimeError('Required acceptance gate is missing/changed: '+name)
    if args.stage in('verify','all'):
        for simulator in('vcs','verilator'):
            call('verify_'+simulator,['scripts/verify_migration.py','--simulator',simulator,
                '--jobs',args.jobs,'--out',out/simulator])
        for rows in(2,8):
            call('cross_'+str(rows),['scripts/compare_simulators.py',out/'vcs'/('check_descriptor'+str(rows)),
                out/'verilator'/('check_descriptor'+str(rows)),'--out',out/('cross_'+str(rows)+'.json')])
        for phase in(0,250,500,1500):
            call('cross_phase_'+str(phase),['scripts/compare_simulators.py',out/'vcs'/('phase'+str(phase)),
                out/'verilator'/('phase'+str(phase)),'--out',out/('cross_phase_'+str(phase)+'.json')])
        for case in K_BOUNDARY_CASES:
            label='gemm_k_boundary_'+case
            call('cross_k_boundary_'+case,['scripts/compare_simulators.py',out/'vcs'/label,
                out/'verilator'/label,'--out',out/(label+'_cross.json')])
    def physical(stage,target='gemm',rows=8,streaming=False):
        call(stage+'_'+target+str(rows)+('_streaming'if streaming else''),['physical/synopsys.py','--stage',stage,'--target',target,
            '--rows',rows,'--jobs',args.jobs,'--out',out/'physical',*(['--streaming']if streaming else[])])
    if args.stage in('synth','all'):
        for name in('verify_vcs','verify_verilator','cross_2','cross_8'):require(name)
        for case in K_BOUNDARY_CASES:require('cross_k_boundary_'+case)
        for phase in(0,250,500,1500):require('cross_phase_'+str(phase))
        physical('synth','pe',1,True);physical('equiv','pe',1,True)
        for target,rows in(('alu',1),('pe',1),('gemm',2),('gemm',8)):
            physical('synth',target,rows);physical('equiv',target,rows)
    if args.stage in('pnr','all'):
        for target,rows in(('alu',1),('pe',1),('gemm',2),('gemm',8)):require('equiv_'+target+str(rows))
        physical('pnr');physical('routed-equiv');physical('extract')
    if args.stage in('sta','all'):
        for name in('pnr_gemm8','routed-equiv_gemm8','extract_gemm8'):require(name)
        physical('sta')
    if args.stage in('gls','all'):
        for name in('sta_gemm8','cross_8','cross_2'):require(name)
        for target,rows in(('alu',1),('pe',1),('gemm',2),('gemm',8)):
            scope=out/'physical'/(target+str(rows));synth=scope/'synth'
            identity=json.loads((synth/'build_identity.json').read_text())
            label='qualified_'+target+f'_2_{rows}x{rows}_'+identity['rtl_sha256'][:12]
            def gate_build(routed=False,sdf=None):
                suffix='n7_sdf_'+digest(sdf)[:8]if sdf else'n7_routed_gates'if routed else'n7_synth_gates'
                stage=target+str(rows)+'_'+suffix
                arguments=['scripts/build_gate.py','--snapshot',synth,'--jobs',args.jobs]
                if routed:arguments+=['--routed']
                if sdf:arguments+=['--sdf',sdf]
                call('build_'+stage,arguments)
                build=snapshot/'.build'/(label+'_'+suffix+'_vcs')
                if target=='alu':
                    call('check_'+stage,['scripts/check_alu.py','--build-dir',build,'--exhaustive','--stall'])
                elif target=='pe':
                    call('check_'+stage,['scripts/check_pe.py','--build-dir',build])
                else:
                    results=out/'gls'/stage
                    call('check_'+stage,['scripts/check_descriptor.py','--build-dir',build,'--rows',rows,'--cols',rows,
                        '--dram','--timeout',43200,*(['--smoke']if sdf else[]),'--out',results])
                    if not sdf:
                        call('cross_'+stage,['scripts/compare_simulators.py',out/'vcs'/('check_descriptor'+str(rows)),
                            results,'--out',out/'gls'/(stage+'_comparison.json')])
                    if sdf:
                        call('scratch_'+stage,['scripts/check_scratch.py','--build-dir',build,'--full','--timeout',43200,
                            '--out',out/'gls'/(stage+'_scratch')])
                        for domain in('both','core','memory'):
                            # The same interrupt/restart cases exercise all
                            # read/compute/write phases under annotated delay.
                            previous=os.environ.get('SIMD_RESET_DOMAIN')
                            os.environ['SIMD_RESET_DOMAIN']=domain
                            try:call('reset_'+domain+'_'+stage,['scripts/check_reset.py','--build-dir',build,
                                '--dram','--out',out/'gls'/(stage+'_reset_'+domain)])
                            finally:
                                if previous is None:os.environ.pop('SIMD_RESET_DOMAIN',None)
                                else:os.environ['SIMD_RESET_DOMAIN']=previous
            gate_build()
            if target=='gemm'and rows==8:
                gate_build(routed=True)
                for point in('tt25','ss125','ffn40'):
                    rc='typical'if point=='tt25'else'cworst_CCworst_T'if point=='ss125'else'cbest_CCbest_T'
                    gate_build(True,scope/'sta'/(point+'_'+rc)/'design.sdf')
        # The route audit is emitted by the checked implementation stage.
        route=json.loads((out/'physical/gemm8/pnr/implementation.json').read_text())
        sta=json.loads((out/'physical/gemm8/sta/acceptance.json').read_text())
        report['full_hardware_plan_complete']=bool(route.get('route_clean_certified')and sta.get('passed'))
        report['physical_frequency_certified']=report['full_hardware_plan_complete']
        if not report['full_hardware_plan_complete']:
            write_json(report_path,report)
            raise RuntimeError('Required route/electrical audit is incomplete; overall acceptance remains false')
    write_json(report_path,report)
    print(json.dumps(dict(stage=args.stage,cohort_sha256=cohort['cohort_sha256'],
        requested_stage_passed=True,full_hardware_plan_complete=report['full_hardware_plan_complete'],
        physical_frequency_certified=report['physical_frequency_certified'])))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['verify','synth','pnr','sta','gls','all'],required=True)
    parser.add_argument('--baseline',type=Path,default=ROOT/'artifacts/tsmc7_migration/baseline_qualified/acceptance.json')
    parser.add_argument('--out',type=Path,default=ROOT/'artifacts/tsmc7_migration/acceptance')
    parser.add_argument('--jobs',type=int,default=8)
    run(parser.parse_args())
