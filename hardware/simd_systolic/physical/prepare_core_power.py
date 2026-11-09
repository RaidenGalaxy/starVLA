#!/usr/bin/env python3
"""Add checked row/supply grids to an authenticated core repair checkpoint."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

from run import ROOT,sha,tool
from asap7_platform import profile


def signal_verilog(text):
    """Compare signal exports while allowing only explicit supply ports."""
    header=re.search(r'\bmodule\s+(\S+)\s*\((.*?)\);',text,re.S)
    if header is None:raise ValueError('missing module port list')
    ports=[p.strip()for p in header[2].split(',')]
    supplies={p for p in ports if p in('VDD','VSS')}
    body=text[header.end():]
    for name in supplies:
        pattern=r'(?m)^\s*inout[ \t]+'+name+r'[ \t]*;[ \t]*$'
        body,count=re.subn(pattern,'',body)
        if count!=1:raise ValueError('supply port lacks one exact inout declaration')
    return (header[1],tuple(p for p in ports if p not in supplies),
        tuple(line.rstrip()for line in body.splitlines()if line.strip()))


def run(args):
    source=args.source.resolve();parent=source/'verification_repair_checkpoint.json'
    record=json.loads(parent.read_text());identity=json.loads((source/'build_identity.json').read_text())
    if not record['passed']or(record['stages'],record['period_ns'])!=(2,1)or identity['scope']not in('int64','fp64','pe','array'):
        raise ValueError('requires a complete core repair checkpoint at F2/1ns')
    for name,path in record['files'].items():
        if sha(path)!=record['artifacts_sha256'][name]:raise ValueError('repair checkpoint changed')
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    for name in('inputs','generated'):
        if(source/name).is_dir():shutil.copytree(source/name,out/name)
    for name in('synth.v','mapping.lib','cell_statistics.json','synthesis.json','design.sdc',
            'NangateSyncControls.v','sequential_mapping_proof.json','Asap7AsyncFlops.v','mapping_choices.abc',
            'physical_driver.py','post_repair.v'):
        if(source/name).exists():shutil.copy2(source/name,out/name)
    shutil.copy2(__file__,out/'power_driver.py')
    for name in('core_power.tcl','protected_power.tcl'):shutil.copy2(ROOT/'physical'/name,out/name)
    technology=profile('TT')
    if sha(technology['liberty'])!=identity['liberty_sha256']:raise ValueError('core process library changed')
    strategy=technology['root']/'openRoad/pdn/grid_strategy-M1-M2-M5-M6.tcl'
    raw=strategy.read_text().split('define_pdn_grid -name {CORE_macro_grid_1}',1)[0]
    (out/'pdn.tcl').write_text(raw)
    script=out/'power.tcl';script.write_text(f'''read_liberty {{{technology['liberty']}}}
read_db {{{source/'post_repair.odb'}}}
source {{{out/'core_power.tcl'}}}
simd_prepare_core_power {{{out/'pdn.tcl'}}} {{{out/'protected_power.tcl'}}} {{{out}}}
write_db {{{out/'post_repair.odb'}}}
write_verilog {{{out/'power_netlist.v'}}}
''')
    local=ROOT/'.deps/tools/openroad'
    env={**os.environ,'LD_LIBRARY_PATH':':'.join([str(local/'opt/or-tools/lib'),str(local/'usr/lib/x86_64-linux-gnu')])}
    with(out/'power.log').open('w')as stream:
        result=subprocess.run([tool('openroad'),'-exit',str(script)],env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=1200)
    if result.returncode or 'SIMD_CORE_GRID_CONNECTED_SIGNALS_PRESERVED'not in(out/'power.log').read_text():
        raise RuntimeError('core power preparation failed; diagnostic preserved')
    if signal_verilog((out/'power_netlist.v').read_text())!=signal_verilog((source/'post_repair.v').read_text()):
        raise ValueError('power preparation changed the signal netlist export')
    shutil.copy2(source/'post_repair.v',out/'parent_post_repair.v')
    shutil.copy2(out/'power_netlist.v',out/'post_repair.v')
    proof=dict(kind='core_grid_and_signal_invariance',passed=True,physical_frequency_certified=False,
        source_checkpoint=str(parent),source_checkpoint_sha256=sha(parent),reference_pdn_sha256=sha(strategy),
        scope='Placed standard cells, row rails and M5/M6 VDD/VSS connectivity; no IR/EM or full layout DRC claim.',
        signal_netlist_unchanged=True,allowed_export_change='Explicit VDD/VSS supply inout ports only',
        evidence={str(p):sha(p)for p in [parent,technology['liberty'],*[p for p in out.iterdir()if p.is_file()]]})
    (out/'core_power_verification.json').write_text(json.dumps(proof,indent=2)+'\n')
    identity.update(core_power_grid_prepared=True,core_power_verification=str(out/'core_power_verification.json'),
        core_power_verification_sha256=sha(out/'core_power_verification.json'))
    (out/'build_identity.json').write_text(json.dumps(identity,indent=2)+'\n')
    files=[out/n for n in('post_repair.odb','post_repair.v','core_power_verification.json','build_identity.json')]
    checkpoint=dict(passed=True,scope='unrouted_repair_checkpoint',source_scope=identity['scope'],
        stages=2,rows=identity['rows'],cols=identity['cols'],rtl_sha256=identity['rtl_sha256'],period_ns=1,
        timing_validated=False,files={p.name:str(p)for p in files},artifacts_sha256={p.name:sha(p)for p in files})
    (out/'verification_repair_checkpoint.json').write_text(json.dumps(checkpoint,indent=2)+'\n')
    print(json.dumps(dict(passed=True,power_grid_connected=True,physical_frequency_certified=False)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);run(p.parse_args())
