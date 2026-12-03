#!/usr/bin/env python3
"""Compare streaming PE arithmetic revisions under one N7 synthesis/STA setup."""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'physical'),str(ROOT/'python')]

from pe_timing import shared, sta
from pe_timing.probes import index
from simd_eval.technology import authenticate, digest, local_manifest
from synopsys import require_stage


def legacy_endpoints(netlist):
    _, instances = index(netlist)
    alu_ref = instances['SimdPE']['alu'][0]
    alu = instances[alu_ref]

    def registers(scope, ref, pattern):
        return [f'{scope}/{cell}/D' for cell,(_,pins) in instances[ref].items()
                if {'D','Q','CP'} <= pins.keys() and re.match(pattern,cell)]

    groups = {
        'S1_int': registers('alu',alu_ref,r'pieces_(prod|old).*_reg'),
        'S1_fp': [],
        'S2_int': registers('alu',alu_ref,r'pieces_reg.*_reg'),
        'S2_fp': [],
    }
    for name,(ref,_) in alu.items():
        if not ref.startswith(('SimdFpF232','SimdFpF264')):
            continue
        scope = f'alu/{name}'
        groups['S1_fp'].extend(registers(f'{scope}/core',instances[ref]['core'][0],r'mid_pipe_.*_reg'))
        groups['S2_fp'].extend(registers(scope,ref,r'(flags|result)_reg'))
    if not all(groups.values()):
        raise ValueError('Missing mapped independent-path stage registers')
    return groups


def compare(baseline, removed, candidate, out, corners):
    out.mkdir(parents=True,exist_ok=True)
    manifest = local_manifest()
    report = {}
    identities = []
    for name,path in [('baseline',baseline),('fp64_removed',removed),('shared',candidate)]:
        require_stage(path/'synthesis.json')
        identity = json.loads((path/'build_identity.json').read_text())
        if identity['scope']!='pe' or not identity.get('streaming_pe'):
            raise ValueError('Each input must be a streaming PE synthesis snapshot')
        identities.append((identity['architecture_sha256'],identity['library_identity']))
        text = (path/'area.rpt').read_text()
        total = float(re.search(r'^Total cell area:\s+(\S+)',text,re.M)[1])
        # The hierarchy report lists the top-level alu instance followed by
        # absolute and relative area columns and the referenced design.
        alu_row = next(line.split() for line in text.splitlines()
                       if re.match(r'^\s*alu\s+\d',line))
        netlist = path/'synth.v'
        groups = shared.resolve(netlist,identity['formats'])['endpoints'] if name=='shared' else legacy_endpoints(netlist)
        timing = []
        for corner in corners:
            library = authenticate(manifest['standard_cells']['corners'][corner]['db'])
            timing.append(sta.run_corner(path,out/name/corner,corner,library,endpoints=groups))
        report[name] = dict(total_area_um2=total,alu_area_um2=float(alu_row[1]),
                            rtl_sha256=identity['rtl_sha256'],netlist_sha256=digest(netlist),
                            formats=identity['formats'],timing=timing)
    if any(identity!=identities[0] for identity in identities):
        raise ValueError('Architecture or N7 library identity differs across revisions')
    report['shared_area_reduction_um2'] = report['fp64_removed']['total_area_um2']-report['shared']['total_area_um2']
    report['area_gate_passed'] = report['shared_area_reduction_um2']>0
    report['physical_frequency_certified'] = False
    result = out/'comparison.json'
    result.write_text(json.dumps(report,indent=2)+'\n')
    print(result)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--fp64-removed',type=Path,required=True)
    parser.add_argument('--shared',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--corners',nargs='+',default=['tt25','ssn40'])
    args=parser.parse_args()
    compare(args.baseline.resolve(),args.fp64_removed.resolve(),args.shared.resolve(),args.out.resolve(),args.corners)
