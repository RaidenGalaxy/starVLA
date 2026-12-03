#!/usr/bin/env python3
"""Replace the DUT compilation with an authenticated N7 mapped netlist."""
import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'python'),str(ROOT/'physical')]
from simd_eval.technology import local_manifest,authenticate,digest
from build import build as transaction_build
from vcs_backend import build as vcs_build
from synopsys import require_stage


def build(snapshot,routed=False,sdf=None,jobs=8):
    snapshot=snapshot.resolve();identity=json.loads((snapshot/'build_identity.json').read_text())
    require_stage(snapshot/'synthesis.json')
    netlist=snapshot.parent/'pnr/routed.v'if routed else snapshot/'synth.v'
    if routed:require_stage(snapshot.parent/'pnr/place_route.json')
    if sdf:
        if not routed:raise ValueError('SDF requires the routed netlist')
        sdf=sdf.resolve()
        if not sdf.is_file():raise ValueError('SDF is missing')
    manifest=local_manifest();kind=identity['scope'];rows=identity['rows']
    top={'alu':'SimdAlu','pe':'SimdPE','array':'SystolicArray','gemm':'GemmSystem'}[kind]
    label='n7_sdf_'+digest(sdf)[:8]if sdf else'n7_routed_gates'if routed else'n7_synth_gates'
    # Reuse the authenticated interface and C++ transaction-driver snapshot.
    # The final VCS command below compiles only mapped logic + native cells.
    out=transaction_build(kind,2,rows,rows,jobs,False,snapshot,label=label,simulator='vcs',
        streaming_pipeline=identity.get('streaming_pe_pipeline','baseline'))
    out=Path(out);(out/'.incomplete').write_text('mapped simulation build incomplete\n')
    gate=out/'gate_inputs';gate.mkdir(exist_ok=True);inputs=[]
    standard=[authenticate(v)for n,v in manifest['standard_cells']['views']['vlg'].items()
              if n==manifest['profile']['family']+'.v']
    if len(standard)!=1:raise ValueError('missing normal native standard-cell model')
    for source in [netlist,*standard,authenticate(manifest['sram']['views']['verilog'])]:
        target=gate/source.name;shutil.copy2(source,target);inputs.append(target)
    frozen_sdf=None
    if sdf:frozen_sdf=gate/'design.sdf';shutil.copy2(sdf,frozen_sdf)
    libs=out/'libraries'if kind in('gemm','system')else None
    artifacts=vcs_build(out,top,inputs,out/'testbench',out/'testbench'/f'{kind}_main.cpp',libs,
        interface_file=out/'inputs'/(top+'.sv'),gate_level=True,sdf=frozen_sdf)
    artifacts.update({str(p.relative_to(out)):digest(p)for p in gate.iterdir()if p.is_file()})
    caps=json.loads((out/'capabilities.json').read_text())
    caps.update(simulator_artifacts_sha256=artifacts,simulator_sha256=digest(out/'sim'),
        simulation_source_scope='routed_netlist_sdf'if sdf else'routed_netlist'if routed else'synthesized_netlist',
        mapped_netlist_sha256=digest(netlist),sdf_sha256=digest(sdf)if sdf else None,
        physical_frequency_certified=False)
    (out/'capabilities.json').write_text(json.dumps(caps,indent=2)+'\n')
    (out/'.incomplete').unlink();return out


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--snapshot',type=Path,required=True)
    parser.add_argument('--routed',action='store_true');parser.add_argument('--sdf',type=Path)
    parser.add_argument('--jobs',type=int,default=8)
    args=parser.parse_args();print(build(args.snapshot,args.routed,args.sdf,args.jobs))
