#!/usr/bin/env python3
"""Run the dynamic F2 reproducer and an actual four-state DPI negative test."""
import json
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'python'))
from vcs_backend import build
from simd_eval.technology import digest


def check():
    out=ROOT/'.build/vcs_portability';out.mkdir(parents=True,exist_ok=True)
    command=['/opt/eda/bin/vcs','-full64','-sverilog','-debug_access+all','-timescale=1ps/1fs','-top','Fp2Portability',
        '+incdir+'+str(ROOT/'vendor'),'-o',str(out/'fp2_simv'),
        *map(str,[ROOT/'vendor/fpnew_pkg.sv',ROOT/'rtl/lzc.sv',ROOT/'vendor/fpnew_classifier.sv',
            ROOT/'rtl/PrefixAdd.sv',ROOT/'rtl/SimdFpF2Core.sv',ROOT/'rtl/SimdFpF2.sv',ROOT/'tests/fp2_portability.sv'])]
    with(out/'fp2_build.log').open('w')as log:subprocess.run(command,cwd=out,stdout=log,stderr=subprocess.STDOUT,check=True)
    run=subprocess.run(['bash','-c','source /opt/synopsys/synopsys_env.sh; exec "$@"','simd-portability',str(out/'fp2_simv')],
        cwd=out,capture_output=True,text=True,timeout=60)
    (out/'fp2_run.log').write_text(run.stdout+run.stderr)
    if run.returncode or run.stdout.count('SIMD_PORTABILITY_PASS')!=1:raise AssertionError('dynamic F2 compiler regression failed')
    inputs=out/'inputs';bench=out/'testbench';inputs.mkdir(exist_ok=True);bench.mkdir(exist_ok=True)
    top=inputs/'UnknownProbe.sv'
    top.write_text('''module UnknownProbe(input clock,reset,readEnable,request_valid,
 output readValid,request_ready,output [63:0] readData);
 assign readValid=readEnable && !reset;
 assign readData=64'bx;
 assign request_ready=1'bx;
 endmodule
''')
    main=bench/'unknown_main.cpp'
    main.write_text('''#include "VUnknownProbe.h"
int main(int argc,char**argv){VUnknownProbe d;d.reset=1;d.eval();d.clock=1;d.eval();
 d.clock=0;d.reset=0;d.eval();
 if(argc>1 && argv[1][0]=='d')d.readEnable=1;
 if(argc>1 && argv[1][0]=='r')d.request_valid=1;
 d.eval();return 0;}
''')
    artifacts=build(out,'UnknownProbe',[top],bench,main)
    for mode,expected in [('inactive',None),('data','readData'),('ready','request_ready')]:
        negative=subprocess.run([str(out/'sim'),mode],cwd=out,capture_output=True,text=True,timeout=60)
        (out/('unknown_'+mode+'.log')).write_text(negative.stdout+negative.stderr)
        if expected:
            if not negative.returncode or 'Unknown valid output: '+expected not in negative.stdout:
                raise AssertionError('four-state DPI bridge accepted unknown '+expected)
        elif negative.returncode:raise AssertionError('inactive payload/ready caused a false failure')
    result=dict(passed=True,dynamic_f2_passed=True,unknown_valid_data_rejected=True,
        unknown_active_ready_rejected=True,inactive_unknowns_allowed=True,
        command=command,compiler_mode='-full64 -debug_access+all',
        logs_sha256={p.name:digest(p)for p in out.glob('*.log')},bridge_artifacts_sha256=artifacts)
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':check()
