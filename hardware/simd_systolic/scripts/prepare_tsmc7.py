#!/usr/bin/env python3
"""Prepare authenticated local N7 collateral. Never copy proprietary IP into Git."""
import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PROFILE=ROOT/'configs/tsmc7.json'


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb')as source:
        for chunk in iter(lambda:source.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def write_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data,indent=2)+'\n');temporary.replace(path)


def only(paths,description):
    paths=sorted(paths)
    if len(paths)!=1:raise RuntimeError(f'{description}: expected one file, got {len(paths)}')
    return paths[0]


def extract(archive,dest,select):
    """Stream selected regular members, ignoring links and archive paths."""
    dest.mkdir(parents=True,exist_ok=True);found={}
    with tarfile.open(archive,'r|gz')as source:
        for member in source:
            if not member.isfile()or not select(member.name):continue
            name=Path(member.name).name
            if name in found:raise RuntimeError('ambiguous archive member: '+name)
            target=dest/name
            with source.extractfile(member)as inp,target.open('wb')as out:shutil.copyfileobj(inp,out)
            found[name]=dict(path=str(target.resolve()),sha256=sha(target),member=member.name,archive=str(archive))
    return found


def prepare_standard_cells(pdk,out,profile):
    delivery=only((pdk/'library').glob(profile['family']+'_130b/*'),'standard cell delivery')
    base=profile['family']+'_130a'
    selected={}
    for corner in profile['corners']:
        name=f'{profile["family"]}{corner["process"]}_{corner["voltage"]}v_{corner["temperature"]}_{corner["rc"]}'
        # profile family ends in lvt; the timing name has no separator before process.
        for suffix in('.lib.gz','.db'):selected[name+suffix]=corner['name']
    archives={view:delivery/f'{base}_{view}.tar.gz'for view in('nldm','vlg','ndm','gds','sef')}
    for path in archives.values():
        if not path.is_file():raise FileNotFoundError(path)
    timing=extract(archives['nldm'],out/'stdcell/nldm',lambda name:Path(name).name in selected)
    missing=set(selected)-timing.keys()
    if missing:raise RuntimeError('missing exact standard-cell corners: '+', '.join(sorted(missing)))
    views={}
    for view,suffixes in [('vlg',('.v',)),('ndm',('.ndm','.tcl')),('gds',('.gds',))]:
        views[view]=extract(archives[view],out/'stdcell'/view,lambda name:name.endswith(suffixes))
        if not views[view]:raise RuntimeError('empty standard-cell view: '+view)
    views['lef']=extract(archives['sef'],out/'stdcell/lef',lambda name:Path(name).name==profile['family']+'.lef')
    if len(views['lef'])!=1:raise RuntimeError('missing standard-cell LEF for frame regeneration')
    corners={}
    for name,corner_name in selected.items():
        item=timing[name];entry=corners.setdefault(corner_name,{})
        entry['liberty'if name.endswith('.gz')else'db']=item
        if name.endswith('.gz'):
            with gzip.open(item['path'],'rt')as source:header=source.read(120000)
            if not re.search(r'time_unit\s*:\s*"1ns"',header)or not re.search(r'capacitive_load_unit\s*\(\s*1\s*,\s*pf\s*\)',header,re.I):
                raise RuntimeError('unexpected native Liberty units: '+name)
    return dict(delivery=str(delivery),corners=corners,views=views)


def prepare_technology(pdk,out,profile):
    tech=only((pdk/'techfile/APR_Tech_File/Synopsys').rglob(profile['technology_file']),'N7 technology')
    files={'technology':tech}
    rcroot=pdk/'techfile/RC_Extraction'
    for rc in ('typical','cworst_CCworst_T','cbest_CCbest_T','rcworst_CCworst_T','rcbest_CCbest_T'):
        for kind,suffix in [('TLU+','.tluplus'),('StarRC','.nxtgrd')]:
            files[kind+'_'+rc]=only((rcroot/kind).rglob(profile['rc_prefix']+'_'+rc+suffix),kind+' '+rc)
    mappingroot=pdk/'techfile/APR_Tech_File/Synopsys'
    for kind,pattern in [('stream_map','*gdsout*15M*.map'),('starrc_map','*starrc_15M_1X1Xa1Ya5Y2Yy2Yx2R*.map')]:
        candidates=list(mappingroot.rglob(pattern))
        if not candidates:raise RuntimeError('missing '+kind)
        # Keep every supplied variant; the technology manifest identifies them exactly.
        for i,p in enumerate(sorted(candidates)):files[kind+str(i)]=p
    return {name:dict(path=str(path.resolve()),sha256=sha(path))for name,path in files.items()}


def prepare_sram(pdk,out,profile):
    compiler=pdk/'mc/Compiler'/profile['sram_compiler']
    engine=pdk/'mc/MC2_2015.12.01.k'
    parent=out/'sram';parent.mkdir(parents=True,exist_ok=True)
    work=parent/f'attempt_{len(list(parent.glob("attempt_*")))+1:03d}'
    work.mkdir()
    configuration=work/'config.txt';configuration.write_text(profile['sram_configuration']+'\n')
    database=compiler/(profile['sram_compiler']+'.mco')
    link=work/database.name
    if not link.exists():link.symlink_to(database)
    env={**os.environ,'MC2_INSTALL_DIR':str(engine),'MC_HOME':str(compiler),
         'LM_LICENSE_FILE':str(pdk/'mc/tsn7.lic'),'PATH':str(engine/'bin')+':'+os.environ['PATH'],'PWD':str(work)}
    pvts=[c['process']+'_'+c['sram_voltage']+'v_'+c['temperature']for c in profile['corners']]
    command=[str(compiler/'tsn7_hsspsram_130a.exe'),'-file',str(configuration),'-NonBIST','-NonBWEB',
             '-VERILOG','-NLDM','-LEF','-GDSII','-DATASHEET','-SPICE','-PVT',*pvts]
    with(work/'generation.log').open('w')as log:
        result=subprocess.run(command,cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=900)
    text=(work/'generation.log').read_text(errors='replace')
    if result.returncode or '[ERROR]'in text or 'Total Number of errors : 0'not in text:
        raise RuntimeError('SRAM compiler failed; inspect '+str(work/'generation.log'))
    native=profile['sram_native'];package=work/(native.lower()+'_130a')
    files={}
    for view,suffix in [('VERILOG','.v'),('LEF','.lef'),('GDSII','.gds')]:
        path=package/view/(native.lower()+suffix)
        if not path.is_file():raise RuntimeError('missing SRAM '+view)
        files[view.lower()]=dict(path=str(path),sha256=sha(path))
    corners={}
    for c in profile['corners']:
        pattern=native.lower()+'_'+c['process']+'_'+c['sram_voltage']+'v_'+c['temperature']+'_*.lib'
        path=only((package/'NLDM').glob(pattern),'SRAM corner '+c['name'])
        corners[c['name']]=dict(liberty=dict(path=str(path),sha256=sha(path)))
    return dict(native=native,depth=1024,width=64,count=16,views=files,corners=corners,
                generation_log=str(work/'generation.log'),compiler_sha256=sha(compiler/'tsn7_hsspsram_130a.exe'),
                configuration_sha256=sha(configuration),physical_certified=False)


def prepare(pdk,out,stage):
    pdk=pdk.resolve();out=out.resolve();profile=json.loads(PROFILE.read_text())
    path=out/'manifest.json'
    data=json.loads(path.read_text())if path.exists()else{}
    data.update(schema_version=1,profile_sha256=sha(PROFILE),profile=profile,pdk_root=str(pdk),ready=False)
    write_json(path,data)
    try:
        if stage in('all','standard'):data['standard_cells']=prepare_standard_cells(pdk,out,profile)
        if stage in('all','technology'):data['technology']=prepare_technology(pdk,out,profile)
        if stage in('all','sram'):data['sram']=prepare_sram(pdk,out,profile)
        data['ready']=all(k in data for k in('standard_cells','technology','sram'))
        data.pop('failure',None)
    except Exception as error:
        data['failure']=str(error);write_json(path,data);raise
    write_json(path,data);print(json.dumps(dict(manifest=str(path),ready=data['ready'])))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--pdk-root',type=Path,default=Path(os.environ.get('TSMC7_HOME','/opt/pdk/TSMC7')))
    parser.add_argument('--out',type=Path,default=ROOT/'.deps/tsmc7')
    parser.add_argument('--stage',choices=['all','standard','technology','sram'],default='all')
    args=parser.parse_args();prepare(args.pdk_root,args.out,args.stage)
