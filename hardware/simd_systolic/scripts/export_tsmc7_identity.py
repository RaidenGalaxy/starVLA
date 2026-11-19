#!/usr/bin/env python3
"""Publish identities and PVT metadata; retain licensed view contents locally."""
import argparse
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'python'))
from simd_eval.technology import local_manifest,authenticate,digest
from prepare_tsmc7 import write_json


def export(out):
    manifest=local_manifest()
    def public(value):
        if isinstance(value,dict):
            if 'path'in value and 'sha256'in value:
                path=authenticate(value)
                return dict(filename=path.name,sha256=value['sha256'])
            return {k:public(v)for k,v in value.items()if k not in('delivery','generation_log','pdk_root')}
        if isinstance(value,list):return [public(v)for v in value]
        return value
    profile=manifest['profile']
    standard=public(manifest['standard_cells'])
    supplement=ROOT/'.deps/tsmc7/standard_physical.json'
    if 'lef'not in standard['views']and supplement.exists():standard['views']['lef']=public(json.loads(supplement.read_text()))
    macro_root=authenticate(manifest['sram']['views']['lef']).parent.parent
    supplemental={}
    for directory,suffix in(('DATASHEET','*.ds'),('SPICE','*.spi')):
        files=sorted((macro_root/directory).glob(suffix))
        if not files:raise RuntimeError('missing native SRAM '+directory+' views')
        supplemental[directory]=[dict(filename=p.name,sha256=digest(p))for p in files]
    data=dict(schema_version=1,process='tsmc7',profile_sha256=manifest['profile_sha256'],
        standard_cell_delivery=Path(manifest['standard_cells']['delivery']).name,
        standard_cell_internal_release='130a',sram_compiler=profile['sram_compiler'],
        profile=profile,standard_cells=standard,
        technology=public(manifest['technology']),sram=public(manifest['sram']),
        sram_supplemental_views=supplemental,
        local_collateral_ready=True,physical_frequency_certified=False,
        tool_versions_required=dict(vcs='X-2025.06-SP1 -full64',dc='X-2025.06-SP3',
            formality='X-2025.06',icc2='X-2025.06-SP1',starrc='X-2025.06-SP1',primetime='X-2025.06'),
        tool_version_evidence='Actual launch commands, tool banners and log hashes are retained per executed stage')
    write_json(out,data);return dict(identity=str(out),views_authenticated=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=ROOT/'configs/tsmc7_identity.json')
    args=parser.parse_args();print(json.dumps(export(args.out)))
