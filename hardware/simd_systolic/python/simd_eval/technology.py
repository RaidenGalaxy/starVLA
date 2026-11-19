"""Local technology views and identities; no substituted or estimated N7 cells."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb')as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def properties(path):
    values={}
    for raw in Path(path).read_text().splitlines():
        line=raw.strip()
        if not line or line.startswith('#'):continue
        name,value=line.split('=',1);name=name.strip()
        if name in values:raise ValueError('duplicate property: '+name)
        values[name]=value.strip()
    return values


def local_manifest(required=True):
    path=ROOT/'.deps/tsmc7/manifest.json'
    if not path.exists():
        if not required:return None
        raise RuntimeError('N7 collateral not prepared; run scripts/prepare_tsmc7.py')
    data=json.loads(path.read_text())
    if (not data.get('ready')or data.get('profile_sha256')!=digest(ROOT/'configs/tsmc7.json')or
        data.get('profile')!=json.loads((ROOT/'configs/tsmc7.json').read_text())):
        raise RuntimeError('N7 collateral incomplete or profile changed; prepare again')
    return data


def authenticate(record):
    path=Path(record['path'])
    if not path.is_file()or digest(path)!=record['sha256']:raise RuntimeError('technology view changed: '+str(path))
    return path


def macro_sources(process):
    if process=='asap7':return [ROOT/'rtl/Asap7SramMacro.sv',ROOT/'rtl/Asap7SramWrapper.sv']
    if process!='tsmc7':raise ValueError('unsupported process')
    manifest=local_manifest()
    return [ROOT/'rtl/Tsmc7SramWrapper.sv',authenticate(manifest['sram']['views']['verilog'])]
