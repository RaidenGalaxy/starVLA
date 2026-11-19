#!/usr/bin/env python3
"""Exercise macro-bank arbitration, synchronous reads, masks and reset."""
import hashlib
import json
import subprocess
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'.build/sram_bank';out.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'python'))
from simd_eval.architecture import ARCH
from simd_eval.technology import macro_sources
inputs=[*macro_sources(ARCH['process']),ROOT/'rtl/SramBank.sv',ROOT/'tests/sram_bank_main.cpp']
command=['verilator','--cc','--exe','--build','--assert','-Wno-fatal','-j','4',
         '--top-module','SimdSramBank','-GDEPTH=2048','--Mdir',str(out/'obj'),
         '-o',str(out/'sim'),*map(str,inputs)]
if ARCH['process']=='tsmc7':command+=['+define+TSMC_CM_UNIT_DELAY','--no-timing']
with (out/'build.log').open('w')as log:subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT)
run=subprocess.run([str(out/'sim')],capture_output=True,text=True,check=True,timeout=60)
report=json.loads(run.stdout)
report['inputs_sha256']={str(p.relative_to(ROOT))if ROOT in p.parents else'pdk/'+p.name:
    hashlib.sha256(p.read_bytes()).hexdigest()for p in inputs}
report['physical_certified']=False
(out/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
