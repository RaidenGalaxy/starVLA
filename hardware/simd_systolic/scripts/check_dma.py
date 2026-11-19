#!/usr/bin/env python3
"""Authenticate standalone RTL DMA simulations and retain randomized evidence."""
import argparse,json,subprocess
from pathlib import Path
from runtime import validated_build,default_build
ROOT=Path(__file__).resolve().parents[1]


def check(kind,simulator=None,build_dir=None):
    directory=Path(build_dir)if build_dir else default_build(kind,simulator=simulator);guard,caps=validated_build(directory)
    if(caps['target'],caps['stages'])!=(kind,2):raise ValueError('DMA build scope differs from requested check')
    proc=subprocess.run([str(directory/'sim')],check=True,capture_output=True,text=True,timeout=120)
    records=[line for line in proc.stdout.splitlines()if line.startswith('{')]
    if len(records)!=1:raise AssertionError('missing/duplicate DMA verification report')
    report=json.loads(records[0])
    if report.get('passed')is not True:raise AssertionError(report)
    report.update(kind=kind,rtl_sha256=caps['rtl_sha256'],simulator_sha256=caps['simulator_sha256'],
                  testbench_sha256=caps['testbench_sha256'])
    (directory/'verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=['dma','write_dma','both'],default='both')
    p.add_argument('--simulator',choices=['vcs','verilator']);p.add_argument('--build-dir');a=p.parse_args()
    if a.kind=='both'and a.build_dir:p.error('--build-dir requires a single --kind')
    for kind in (['dma','write_dma']if a.kind=='both'else[a.kind]):check(kind,a.simulator,a.build_dir)
