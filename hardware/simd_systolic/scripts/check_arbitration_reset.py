#!/usr/bin/env python3
"""Retain a failing four-state legacy replay and prove the reset fix."""
import json
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'python'))
from simd_eval.technology import digest


def check():
    out=ROOT/'.build/arbitration_reset';out.mkdir(parents=True,exist_ok=True);runs=[]
    for legacy in(True,False):
        work=out/('legacy'if legacy else'fixed');work.mkdir(exist_ok=True)
        rtl=work/'generated';rtl.mkdir(exist_ok=True)
        with(work/'elaboration.log').open('w')as log:
            subprocess.run(['sbt','-J-Xmx4G','-batch','runMain simd.GenerateArbitrationProbe '+str(rtl)+(' legacy'if legacy else'')],
                cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        command=['/opt/eda/bin/vcs','-full64','-sverilog','-debug_access+all','-timescale=1ps/1fs',
            '-top','ArbitrationResetTest','-o',str(work/'simv'),*map(str,sorted(rtl.glob('*.sv'))),str(ROOT/'tests/arbitration_reset.sv')]
        with(work/'compile.log').open('w')as log:subprocess.run(command,cwd=work,stdout=log,stderr=subprocess.STDOUT,check=True)
        result=subprocess.run(['bash','-c','source /opt/synopsys/synopsys_env.sh; exec "$@"','simd-arbitration',str(work/'simv')],
            cwd=work,capture_output=True,text=True,timeout=60)
        log=work/'simulation.log';log.write_text(result.stdout+result.stderr)
        # This VCS runtime can return zero after $fatal. Require the actual
        # diagnostic/terminal marker instead of relying on process status.
        passed=('Fatal:'in result.stdout and'ARBITER_UNDEFINED_FIRST_GRANT'in result.stdout and
                'SIMD_ARBITRATION_RESET_PASS'not in result.stdout)if legacy else(
            result.returncode==0 and'Fatal:'not in result.stdout and result.stdout.count('SIMD_ARBITRATION_RESET_PASS')==1)
        record=dict(legacy=legacy,expected_failure=legacy,expectation_met=passed,returncode=result.returncode,
            log_sha256=digest(log),rtl_sha256={p.name:digest(p)for p in rtl.glob('*.sv')})
        runs.append(record)
        if not passed:raise AssertionError('arbitration reset replay failed: '+str(log))
    report=dict(passed=True,runs=runs,source_sha256=digest(ROOT/'src/main/scala/simd/Arbitration.scala'))
    (out/'verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':check()
