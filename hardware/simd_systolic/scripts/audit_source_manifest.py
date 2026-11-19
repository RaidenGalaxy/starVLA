#!/usr/bin/env python3
"""Inventory the full public subproject without treating parsing as signoff."""
import argparse
import ast
import hashlib
import json
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
NATIVE_PHYSICAL={'synopsys.py','pg_audit.py','timing_audit.py','tsmc7_constraints.tcl','tsmc7_pnr.tcl','tsmc7_sta.tcl','tsmc7_synth_audit.tcl'}
HISTORICAL_RTL={'SimdFpHF.sv','SimdFpHF12.sv','Asap7SramMacro.sv','Asap7SramWrapper.sv'}


def audit(out):
    names=subprocess.run(['git','ls-files','-z','--cached','--others','--exclude-standard','--','.'],
        cwd=ROOT,check=True,capture_output=True).stdout.decode().split('\0')
    files=[];failures=[]
    for name in sorted(set(filter(None,names))):
        path=ROOT/name
        if path.resolve()==out.resolve()or not path.is_file():continue
        # Generated reports can be large; their own acceptance manifests bind
        # them. They are not inputs to elaboration or the native tool flow.
        if path.parts[len(ROOT.parts)]in('artifacts','results'):continue
        raw=path.read_bytes();suffix=path.suffix
        group=path.relative_to(ROOT).parts[0]
        if group=='physical':kind='native_physical'if path.name in NATIVE_PHYSICAL else'legacy_physical_reference'
        elif group=='rtl':kind='legacy_or_baseline_rtl'if path.name in HISTORICAL_RTL else'active_rtl'
        elif group in('src','sim','python','vendor','configs','scripts','tests','project'):kind=group
        else:kind='documentation_or_build_support'
        record=dict(path=name,sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),classification=kind)
        if suffix=='.py':
            try:ast.parse(raw.decode(),filename=name);record['python_parse']='passed'
            except (SyntaxError,UnicodeDecodeError)as error:
                record['python_parse']='failed';failures.append(dict(path=name,error=str(error)))
        files.append(record)
    identity=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    report=dict(schema_version=1,inventory_complete=not failures,files=files,inventory_sha256=identity,
        python_parse_failures=failures,inventory_is_not_semantic_or_physical_signoff=True)
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2)+'\n')
    if failures:raise RuntimeError('Source parsing failed; inspect '+str(out))
    return dict(files=len(files),python_files=sum('python_parse'in f for f in files),inventory_sha256=identity)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=ROOT/'docs/review/source_inventory.json')
    print(json.dumps(audit(parser.parse_args().out.resolve())))
