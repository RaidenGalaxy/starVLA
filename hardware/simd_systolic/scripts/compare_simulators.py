#!/usr/bin/env python3
"""Compare actual protocol observations, including ordering, clocks and counts."""
import argparse
import hashlib
import json
from pathlib import Path

GEMM_RECORDS={'J','T','D','N','Z','Y','PORTS','W','H','S','C','XR','X','F'}


def events(path):
    records=[]
    for line in path.read_text().splitlines():
        fields=line.split()
        if fields and fields[0]in GEMM_RECORDS:records.append(' '.join(fields))
    if not records:raise AssertionError('no protocol records: '+str(path))
    return records


def compare(left,right,out,migration=False):
    reports=[json.loads((p/'metrics.json').read_text())for p in(left,right)]
    for report in reports:
        if report.get('passed')is not True:raise AssertionError('input run did not pass its reference checker')
    keys=['trace_sha256','dram_config_sha256','rows','cols','stages','formats','sram_read_latency',
          'core_frequency_hz','memory_frequency_hz','macs','output_sha256','verified_output_bytes']
    if not migration:keys+=['architecture_sha256','rtl_sha256']
    if migration and reports[0]['process']==reports[1]['process']:
        raise AssertionError('migration comparison requires different declared processes')
    for key in keys:
        if reports[0][key]!=reports[1][key]:raise AssertionError('cross-simulator input/result mismatch: '+key)
    logs=[p/'simulation.log'for p in(left,right)];observations=[events(p)for p in logs]
    for index in range(max(map(len,observations))):
        a,b=(o[index]if index<len(o)else None for o in observations)
        if a!=b:raise AssertionError(f'protocol or cycle mismatch at record {index}: {a!r} != {b!r}')
    result=dict(passed=True,events=len(observations[0]),cycle_and_protocol_equal=True,
        comparison='process_migration'if migration else'simulator_cross_check',
        input_identities=[{k:r[k]for k in('process','architecture_sha256','rtl_sha256','simulator_sha256')}for r in reports],
        logs={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest()for p in logs},
        architecture_sha256=reports[0]['architecture_sha256'],rtl_sha256=reports[0]['rtl_sha256'],
        trace_sha256=reports[0]['trace_sha256'],physical_frequency_certified=False)
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('left',type=Path);parser.add_argument('right',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--migration',action='store_true',help='compare different process snapshots with identical stimuli and architecture behavior')
    args=parser.parse_args();print(json.dumps(compare(args.left,args.right,args.out,args.migration)))
