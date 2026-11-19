#!/usr/bin/env python3
"""Replay the bank regression against actual generated N7 Verilog in VCS."""
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'python'))
from simd_eval.technology import local_manifest,authenticate
from vcs_backend import build


def check():
    manifest=local_manifest();out=ROOT/'.build/native_sram_vcs';out.mkdir(exist_ok=True)
    snapshot=out/'inputs';snapshot.mkdir(exist_ok=True)
    bench=out/'testbench';bench.mkdir(exist_ok=True)
    inputs=[]
    for p in [ROOT/'rtl/Tsmc7SramWrapper.sv',ROOT/'rtl/SramBank.sv',authenticate(manifest['sram']['views']['verilog'])]:
        target=snapshot/p.name;shutil.copy2(p,target);inputs.append(target)
    raw=(ROOT/'rtl/SramBank.sv').read_text()
    interface=raw[raw.index(') (')+3:raw.index(');')]
    interface=interface.replace('WIDTH/8-1','15').replace('WIDTH-1','127')
    names=[]
    for entry in interface.strip('() \n').split(','):
        entry=re.sub(r'\[[^]]+\]','',entry)
        name=entry.split()[-1];names.append(name)
    top=snapshot/'SramBankProbe.sv'
    top.write_text('module SramBankProbe ('+interface.strip('() \n')+');\n'
        'SimdSramBank #(.WIDTH(128),.DEPTH(2048)) bank ('+
        ','.join('.'+n+'('+n+')'for n in names)+');\nendmodule\n')
    inputs.append(top)
    main=bench/'sram_bank_main.cpp'
    main.write_text((ROOT/'tests/sram_bank_main.cpp').read_text().replace('VSimdSramBank','VSramBankProbe'))
    artifacts=build(out,'SramBankProbe',inputs,bench,main)
    process=subprocess.run([str(out/'sim')],cwd=ROOT,text=True,capture_output=True,timeout=180)
    (out/'run.log').write_text(process.stdout+process.stderr)
    if process.returncode:raise RuntimeError('native SRAM test failed: '+str(out/'run.log'))
    lines=[line for line in process.stdout.splitlines()if line.startswith('{')]
    if len(lines)!=1:raise RuntimeError('missing native SRAM verification response')
    report=json.loads(lines[0])
    if report.get('passed')is not True:raise RuntimeError('native SRAM bank did not pass')
    report.update(simulator_backend='vcs',native_macro=manifest['sram']['native'],physical_certified=False,
        memory_period_ps=2000,inputs_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()for p in inputs},
        simulator_artifacts_sha256=artifacts)
    (out/'verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':check()
