#!/usr/bin/env python3
"""Recover completed ECO geometry only after real DB state comparison."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

from run import ROOT,sha,tool
from reroute_checkpoint import checkpoint_exports_match
from simd_eval.constraints import core_policy


def run(args):
    source=args.source.resolve();identity=json.loads((source/'build_identity.json').read_text())
    parent=Path(identity['repair_checkpoint_from']);proof=parent/'verification_repair_checkpoint.json'
    if sha(proof)!=identity['repair_checkpoint_report_sha256']:raise ValueError('ECO parent checkpoint changed')
    record=json.loads(proof.read_text())
    if not record['passed']or(identity['scope'],identity['stages'],record['period_ns'])!=('int64',2,1):
        raise ValueError('requires the original complete I64 repair checkpoint at F2/1ns')
    for name,p in record['files'].items():
        if sha(p)!=record['artifacts_sha256'][name]:raise ValueError('ECO repair evidence changed')
    if sha(source/'seed_repair.odb')!=identity['seed_checkpoint_sha256']or sha(parent/'post_repair.odb')!=identity['seed_checkpoint_sha256']:
        raise ValueError('ECO seed geometry differs')
    if not checkpoint_exports_match(source/'repair_netlist.v',source/'loaded_checkpoint.v',identity.get('core_power_grid_prepared',False)):
        raise ValueError('ECO loaded signal netlist differs')
    if sha(identity['liberty_file'])!=identity['liberty_sha256']:raise ValueError('process library changed')
    if not core_policy((source/'design.sdc').read_text(),1)['clean']or sha(source/'design.sdc')!=sha(parent/'design.sdc'):
        raise ValueError('ECO clocks or constraints differ')
    log=(source/'route.log').read_text()
    if 'SIMD_DETAILED_ROUTE_CHECKPOINT_WRITTEN'not in log or re.search(r'(?m)^(?:Error:|\[ERROR)',log):
        raise ValueError('router did not complete cleanly')
    if not(source/'route.drc').exists()or(source/'route.drc').read_text().strip():raise ValueError('route DRC is missing or failed')
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,out/'recovery_driver.py')
    shutil.copy2(ROOT/'physical/checkpoint_state.tcl',out/'checkpoint_state.tcl')
    local=ROOT/'.deps/tools/openroad';env={**os.environ,'LD_LIBRARY_PATH':':'.join([str(local/'opt/or-tools/lib'),str(local/'usr/lib/x86_64-linux-gnu')])}
    snapshots=[]
    for label,database in [('parent',source/'seed_repair.odb'),('routed',source/'post_detailed_route.odb')]:
        script=out/(label+'.tcl');snapshot=out/(label+'.state')
        script.write_text(f'''read_liberty {{{identity['liberty_file']}}}
read_db {{{database}}}
source {{{out/'checkpoint_state.tcl'}}}
simd_write_checkpoint_state {{{snapshot}}}
''')
        with(out/(label+'.log')).open('w')as stream:
            result=subprocess.run([tool('openroad'),'-exit',str(script)],cwd=ROOT,env=env,
                stdout=stream,stderr=subprocess.STDOUT,timeout=300)
        if result.returncode:raise RuntimeError('actual checkpoint snapshot failed')
        snapshots.append(snapshot)
    if sha(snapshots[0])!=sha(snapshots[1]):raise ValueError('routed cells, PG/signal connections, placement or protection differ')
    for name in('inputs','generated'):
        if(source/name).is_dir():shutil.copytree(source/name,out/name)
    for name in('build_identity.json','synth.v','design.sdc','physical_driver.py','cts_timing.json','post_cts.odb',
            'post_detailed_route.odb','post_detailed_route.v','route.drc','route.log','flow.tcl','failure.json','reroute_driver.py'):
        if(source/name).is_file():shutil.copy2(source/name,out/('parent_failure.json'if name=='failure.json'else name))
    evidence=[proof,source/'build_identity.json',source/'seed_repair.odb',source/'post_detailed_route.odb',
        source/'loaded_checkpoint.v',source/'repair_netlist.v',*[p for p in out.iterdir()if p.is_file()]]
    record=dict(kind='same_completed_eco_route_recovered_by_actual_db_state',arithmetic_stages=2,core_period_ns=1,
        rtl_sha256=identity['rtl_sha256'],mapped_sha256=identity['mapped_sha256'],physical_frequency_certified=False,
        cells_all_signal_and_pg_connections_geometry_protection_preserved=True,
        recovered_from=str(source),source_failure_preserved=True,routing_rerun=False,
        evidence={str(p):sha(p)for p in evidence})
    (out/'detailed_route_checkpoint.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(dict(passed=True,routing_rerun=False,physical_frequency_certified=False)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);run(p.parse_args())
