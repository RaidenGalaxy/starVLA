#!/usr/bin/env python3
"""Native N7 stages with authenticated collateral and fail-closed reports."""
import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'python')]
from simd_eval.technology import authenticate,digest,local_manifest
from prepare_tsmc7 import write_json,extract as extract_archive
from simd_eval.architecture import ARCH,STREAMING_PE_PIPELINES,validate_generated_contract
from timing_audit import (annotation_problems,check_timing_problems,coverage_problems,
                          spef_header_problems,starrc_warning_problems,spef_network_counts,
                          timing_violation_totals)

TOOLS={
    'lc_shell':'/opt/synopsys/lc/X-2025.06/bin/lc_shell',
    'dc_shell':'/opt/synopsys/syn/X-2025.06-SP3/bin/dc_shell',
    'icc2_lm_shell':'/opt/synopsys/syn/X-2025.06-SP3/icc2/bin/icc2_lm_shell',
    'icc2_shell':'/opt/synopsys/syn/X-2025.06-SP3/icc2/bin/icc2_shell',
    'fm_shell':'/opt/synopsys/fm/X-2025.06/bin/fm_shell',
    'pt_shell':'/opt/synopsys/prime/X-2025.06/bin/pt_shell',
    'starrc_shell':'/opt/eda/bin/starrc_shell'}


def q(value):
    value=str(value)
    if any(c in value for c in '{}\n\r'):raise ValueError('unsupported Tcl path/name: '+value)
    return '{'+value+'}'


def stop_tool(process):
    # The wrapper can exit before its workers finish writing the crash log.
    group=process.pid
    try:os.killpg(group,signal.SIGTERM)
    except ProcessLookupError:pass
    deadline=time.monotonic()+15
    while time.monotonic()<deadline:
        process.poll()
        try:os.killpg(group,0)
        except ProcessLookupError:break
        time.sleep(0.1)
    else:
        try:os.killpg(group,signal.SIGKILL)
        except ProcessLookupError:pass
    process.wait()


def invoke(tool,body,out,label,required=(),timeout=7200):
    out.mkdir(parents=True,exist_ok=True)
    script=out/(label+'.tcl');log=out/(label+'.log');report=out/(label+'.json')
    if log.exists():
        attempts=out/'attempts';attempts.mkdir(exist_ok=True)
        previous=attempts/(label+'_'+str(len(list(attempts.glob(label+'_*')))+1).zfill(3))
        previous.mkdir()
        for path in(script,log,report):
            if path.exists():shutil.copy2(path,previous/path.name)
        if (out/'flow_inputs').exists():shutil.copytree(out/'flow_inputs',previous/'flow_inputs')
        write_json(previous/'locations.json',{str(p):str(previous/p.relative_to(out))
            for p in [script,log,report,*((out/'flow_inputs').glob('*'))]if p.is_file()})
    helper_files={}
    for name in('tsmc7_constraints.tcl','tsmc7_pnr.tcl','tsmc7_sta.tcl','tsmc7_synth_audit.tcl','pg_audit.py'):
        source=ROOT/'physical'/name
        if str(source)in body:
            target=out/'flow_inputs'/name;target.parent.mkdir(exist_ok=True)
            shutil.copy2(source,target);helper_files[str(target)]=digest(target)
            body=body.replace(str(source),str(target))
    script.write_text('if {[catch {\n'+body+'\n} problem options]} {\n'
        'puts stderr "SIMD_STAGE_ERROR: $problem"\nputs stderr [dict get $options -errorinfo]\nexit 2\n}\n'
        'puts "SIMD_STAGE_COMPLETE '+label+'"\nexit 0\n')
    record=dict(stage=label,tool=tool,script_sha256=digest(script),flow_inputs_sha256=helper_files,passed=False)
    previous_outputs={str(p):Path(p).stat().st_mtime_ns if Path(p).exists()else None for p in required}
    write_json(report,record)
    command=['bash','-c','source /opt/synopsys/synopsys_env.sh; exec "$@"',
             'simd-eda',TOOLS[tool],'-f',str(script)]
    try:
        with log.open('w')as stream:
            process=subprocess.Popen(command,cwd=out,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            try:returncode=process.wait(timeout=timeout)
            except (subprocess.TimeoutExpired,KeyboardInterrupt):
                stop_tool(process)
                raise
        text=log.read_text(errors='replace')
        if returncode or 'SIMD_STAGE_COMPLETE '+label not in text or re.search(r'(?mi)^\s*(?:Error:|Fatal:|SIMD_STAGE_ERROR:|Internal error)',text):
            raise RuntimeError(f'{label} failed; inspect {log}')
        for path in required:
            if not Path(path).exists():raise RuntimeError('missing tool output: '+str(path))
            if previous_outputs[str(path)]is not None and Path(path).stat().st_mtime_ns==previous_outputs[str(path)]:
                raise RuntimeError('tool did not refresh previous output: '+str(path))
        record.update(passed=True,outputs={str(p):digest(p)for p in required if Path(p).is_file()})
    except Exception as error:
        record['failure']=str(error);raise
    finally:
        if log.exists():record['log_sha256']=digest(log)
        write_json(report,record)
    return record


def native_point(path):
    opener=gzip.open if str(path).endswith('.gz')else open
    with opener(path,'rt')as stream:raw=stream.read(150000)
    result={}
    for attribute in ('nom_voltage','nom_temperature'):
        match=re.search(r'\b'+attribute+r'\s*:\s*([-+\d.eE]+)',raw)
        if not match:raise RuntimeError('missing native operating point: '+str(path))
        result[attribute]=float(match[1])
    if not re.search(r'time_unit\s*:\s*"1ns"',raw)or not re.search(r'capacitive_load_unit\s*\(\s*1\s*,\s*pf\s*\)',raw,re.I):
        raise RuntimeError('unexpected N7 library units: '+str(path))
    return result


def libraries(manifest,out):
    """Build real timing + physical NDM, not just import physicalonly.ndm."""
    out.mkdir(parents=True,exist_ok=True);source_identity=digest(ROOT/'.deps/tsmc7/manifest.json')
    physical_profile=json.loads((ROOT/'configs/tsmc7_physical.json').read_text())
    roles={name:'filler'for name in physical_profile['fillers']}
    roles.update({physical_profile['tap']:'well_tap',physical_profile['left_boundary']:'end_cap',
                  physical_profile['right_boundary']:'end_cap'})
    role_identity=hashlib.sha256(json.dumps(roles,sort_keys=True).encode()).hexdigest()
    index=out/'libraries.json'
    old={}
    if index.exists():
        old=json.loads(index.read_text())
        if old.get('standard_frame_source')=='native_lef_roles_v2'and old.get('physical_role_identity')==role_identity and old['source_identity']==source_identity and all(Path(p).is_file()and digest(p)==h for p,h in old['files'].items()):return old
    std_views=manifest['standard_cells']['views'].get('lef')
    if not std_views:
        # Older local manifests predate the LEF selection. Authenticate this
        # supplemental original view separately without relabelling PVT files
        # or invalidating timing-only component checkpoints.
        supplement=ROOT/'.deps/tsmc7/standard_physical.json'
        if supplement.exists():std_views=json.loads(supplement.read_text())
        else:
            delivery=Path(manifest['standard_cells']['delivery']);family=manifest['profile']['family']
            std_views=extract_archive(delivery/(family+'_130a_sef.tar.gz'),ROOT/'.deps/tsmc7/stdcell/lef',
                lambda name:Path(name).name==family+'.lef')
            if len(std_views)!=1:raise RuntimeError('Missing native standard-cell LEF')
            write_json(supplement,std_views)
    standard_lef=[authenticate(v)for name,v in std_views.items()if name==manifest['profile']['family']+'.lef']
    if len(standard_lef)!=1:raise RuntimeError('Ambiguous native standard-cell LEF')
    macro_db={}
    for c in manifest['profile']['corners']:
        corner=c['name'];std=manifest['standard_cells']['corners'][corner]
        macro=manifest['sram']['corners'][corner]
        sp=authenticate(std['liberty']);mp=authenticate(macro['liberty'])
        if native_point(sp)!=native_point(mp):raise RuntimeError('native SRAM and cells PVT differ: '+corner)
        raw=mp.read_text();name=re.search(r'\blibrary\s*\(\s*"?([\w.]+)',raw)[1]
        target=out/(corner+'_sram.db')
        body=f'enable_write_lib_mode\nread_lib {q(mp)}\nwrite_lib {q(name)} -format db -output {q(target)}'
        cached=old.get('source_identity')==source_identity and target.is_file()and old.get('files',{}).get(str(target))==digest(target)
        if not cached:invoke('dc_shell',body,out,'compile_'+corner,[target],timeout=300)
        macro_db[corner]=str(target)
    timing=[authenticate(v['db'])for v in manifest['standard_cells']['corners'].values()]
    tech=authenticate(manifest['technology']['technology'])
    lef=authenticate(manifest['sram']['views']['lef'])
    references=[]
    # Standard-cell and SRAM sets have different cells and supply rails.
    # Each set gets its own normal workspace; mixing sets treats them as
    # alternate PVT views of the same cells and fails LM consistency checks.
    for label,databases in [('standard',timing),('sram',list(map(Path,macro_db.values())))]:
        tag='standard_roles'if label=='standard'else label
        ndm=out/(tag+'.ndm');references.append(str(ndm))
        cached_files=[ndm]if ndm.is_file()else sorted(p for p in ndm.rglob('*')if p.is_file())
        if label=='sram'and old.get('source_identity')==source_identity and cached_files and all(old.get('files',{}).get(str(p))==digest(p)for p in cached_files):continue
        workspace_inputs={str(p):digest(p)for p in [tech,*databases,standard_lef[0]if label=='standard'else lef]}
        if label=='standard':workspace_inputs['physical_roles']=role_identity
        recipe='native_lef_role_frames_v2'if label=='standard'else'native_lef_frames_v1'
        workspace_cache=out/(tag+'_workspace.json')
        if workspace_cache.exists():
            cached=json.loads(workspace_cache.read_text())
            if cached.get('recipe')==recipe and cached['inputs']==workspace_inputs and cached.get('outputs')and all(Path(p).is_file()and digest(p)==h for p,h in cached['outputs'].items()):
                require_stage(Path(cached['verification']))
                continue
        if ndm.exists():
            # Library Manager refuses to commit over an existing workspace.
            # Keep the stale candidate so failed readback remains inspectable.
            ndm.rename(ndm.with_name(f'{ndm.stem}.previous_{time.time_ns()}.ndm'))
        body=f'create_workspace -flow normal -technology {q(tech)} simd_n7_{label}\n'
        for database in databases:body+=f'read_db {q(database)}\n'
        body+=f'read_lef {q(standard_lef[0]if label=="standard"else lef)}\n'
        if label=='standard':
            for name,role in roles.items():
                body+=f'set cells [get_lib_cells */{name}]\nif {{![sizeof_collection $cells]}} {{error "Missing native role cell: {name}"}}\nset_attribute $cells design_type {role}\n'
        body+=f'check_workspace\ncommit_workspace -output {q(ndm)}'
        invoke('icc2_lm_shell',body,out,'reference_'+tag,[ndm],timeout=1200)
        verification=out/('reference_'+tag+'.json')
        if label=='standard':
            body=f'open_lib -read {q(ndm)}\nset role_report [open {q(out/"physical_roles.rpt")} w]\n'
            for name,role in roles.items():
                body+=f'set cells [get_lib_cells */{name}]\nif {{[sizeof_collection $cells] != 1 || [get_attribute $cells design_type] ne "{role}"}} {{error "Native physical role did not survive NDM serialization: {name}"}}\nputs $role_report "SIMD_LIB_ROLE {name} [get_attribute $cells design_type]"\n'
            body+='close $role_report\n'
            invoke('icc2_shell',body,out,'physical_roles',[out/'physical_roles.rpt'],timeout=600)
            verification=out/'physical_roles.json'
        ndm_files=[ndm]if ndm.is_file()else sorted(p for p in ndm.rglob('*')if p.is_file())
        write_json(workspace_cache,dict(recipe=recipe,inputs=workspace_inputs,
            outputs={str(p):digest(p)for p in ndm_files},verification=str(verification)))
    files={str(p):digest(p)for p in [*timing,*map(Path,macro_db.values()),tech,lef,*standard_lef]}
    for path in references:
        ndm=Path(path)
        ndmfiles=[ndm]if ndm.is_file()else[p for p in ndm.rglob('*')if p.is_file()]
        files.update({str(p):digest(p)for p in ndmfiles})
    data=dict(source_identity=source_identity,standard_frame_source='native_lef_roles_v2',
              physical_role_identity=role_identity,ndm=references,sram_db=macro_db,files=files)
    write_json(index,data);return data


def snapshot(kind,rows,out,streaming=False,streaming_pipeline='baseline'):
    from build import elaborate,sources,rtl_digest
    generated=out/'generated';inputs=out/'inputs'
    # Extract exactly the module emitted inside the real array. FIRRTL prunes
    # tied MAC/ready/tag ports there; a standalone PE has a different interface
    # and must never be substituted for the array component.
    elaborate('gemm'if streaming else kind,2,2 if streaming else rows,2 if streaming else rows,generated,
              streaming_pipeline=streaming_pipeline)
    capabilities=json.loads((generated/'capabilities.json').read_text())
    validate_generated_contract(capabilities)
    if streaming:
        capabilities.update(target='pe',rows=1,cols=1,streaming_pe=True,output_formats=[],
                            component_source='GemmSystem 2x2 / SimdPE')
        write_json(generated/'capabilities.json',capabilities)
    if inputs.exists():shutil.rmtree(inputs)
    inputs.mkdir(parents=True)
    paths=sources()+sorted(generated.glob('*.sv'))
    for source in paths:shutil.copy2(source,inputs/source.name)
    shutil.copytree(ROOT/'vendor/common_cells',inputs/'common_cells',dirs_exist_ok=True)
    return dict(scope=kind,stages=2,rows=rows,cols=rows,architecture_sha256=ARCH['architecture_sha256'],rtl_digest_schema=2,
        rtl_sha256=rtl_digest(sorted([*inputs.glob('*.sv'),*inputs.glob('*.v')]),inputs/'common_cells'),
        source_files={str(p.relative_to(out)):digest(p)for p in inputs.rglob('*')if p.is_file()},
        process='tsmc7',streaming_pe=streaming,streaming_pe_pipeline=streaming_pipeline,
        formats=capabilities['formats'])


def namespaced_component(manifest,refs,shared):
    """Freeze mapped names in a separate session before parent elaboration."""
    require_stage(shared/'synth/synthesis.json');require_equivalence(shared/'formal',shared/'synth')
    identity=json.loads((shared/'synth/build_identity.json').read_text())
    if (not identity.get('streaming_pe')or identity['architecture_sha256']!=ARCH['architecture_sha256']or
        identity['library_identity']!=refs['source_identity']):
        raise RuntimeError('Mapped component architecture or native libraries differ')
    out=shared/'namespace_native';binding=dict(checkpoint=digest(shared/'synth/design.ddc'),
        source_svf=digest(shared/'synth/design.svf'),library_identity=refs['source_identity'],
        recipe='unique_structural_namespace_after_elaboration_v3')
    if (out/'binding.json').exists()and json.loads((out/'binding.json').read_text())==binding:
        require_stage(out/'namespace.json');return out
    target=authenticate(manifest['standard_cells']['corners']['tt25']['db'])
    body=f'''set_app_var link_library [list * {q(target)}]
read_db {q(target)}
read_ddc {q(shared/'synth/design.ddc')}
current_design SimdPE
link
read_sdc {q(shared/'synth/design.sdc')}
set_svf {q(out/'namespace.svf')}
rename_design [get_designs *] -prefix SIMD_NATIVE_ -dont_link_with_original_name
current_design SIMD_NATIVE_SimdPE
source {q(ROOT/'physical/tsmc7_synth_audit.tcl')}
simd_mapped_audit {manifest['sram']['native']}
write -format ddc -hierarchy -output {q(out/'mapped.ddc')}
write -format verilog -hierarchy -output {q(out/'mapped.v')}
set_svf -off
'''
    invoke('dc_shell',body,out,'namespace',[out/'mapped.ddc',out/'mapped.v',out/'namespace.svf'],timeout=1800)
    write_json(out/'binding.json',binding);return out


def mapped_exports(out,kind,macro):
    return f'''
source {q(ROOT/'physical/tsmc7_synth_audit.tcl')}
simd_mapped_audit {macro}
if {{![check_design]}} {{error "Mapped design check failed"}}
if {{[sizeof_collection [all_registers -level_sensitive]] != 0}} {{error "Unexpected latches"}}
set macros [get_cells -hierarchical -filter {{ref_name == {macro}}}]
if {{[sizeof_collection $macros] != {16 if kind=='gemm'else 0}}} {{error "Native SRAM instance count changed"}}
foreach_in_collection cell $macros {{puts "SIMD_NATIVE_MACRO [get_object_name $cell]"}}
change_names -rules verilog -hierarchy
write -format verilog -hierarchy -output {q(out/'synth.v')}
write -format ddc -hierarchy -output {q(out/'design.ddc')}
write_sdc {q(out/'design.sdc')}
redirect -file {q(out/'area.rpt')} {{report_area -hierarchy}}
redirect -file {q(out/'power.rpt')} {{report_power}}
redirect -file {q(out/'setup.rpt')} {{report_timing -delay_type max -max_paths 50}}
redirect -file {q(out/'hold.rpt')} {{report_timing -delay_type min -max_paths 50}}
redirect -file {q(out/'constraints.rpt')} {{report_constraint -all_violators}}
redirect -file {q(out/'references.rpt')} {{report_reference -hierarchy}}
set_svf -off
'''


def run_synthesis(manifest,refs,out,identity,body):
    required=[out/name for name in('synth.v','design.ddc','design.svf','design.sdc','area.rpt','setup.rpt','hold.rpt')]
    identity['library_identity']=refs['source_identity'];write_json(out/'build_identity.json',identity)
    result=invoke('dc_shell',body,out,'synthesis',required,timeout=43200)
    names=re.findall(r'^SIMD_NATIVE_MACRO (.+)$',(out/'synthesis.log').read_text(),re.M)
    counts={group:sum(bool(re.search(r'(?:^|/)'+group+r'/',name))for name in names)for group in('a','b','c','aggregates')}
    if identity['scope']=='gemm'and counts!=manifest['profile']['sram_instance_counts']:
        result.update(passed=False,failure='SRAM grouping differs from required 2/4/2/8',native_macro_counts=counts)
        write_json(out/'synthesis.json',result)
        raise RuntimeError('SRAM grouping differs from required 2/4/2/8: '+str(counts))
    identity.update(mapped_outputs=result['outputs'],native_macro_instances=names,native_macro_counts=counts,
                    library_identity=refs['source_identity'],physical_frequency_certified=False)
    write_json(out/'build_identity.json',identity);return identity


def synthesize(manifest,refs,out,kind,rows,jobs,streaming=False,streaming_pipeline='baseline'):
    if ARCH['process']!='tsmc7':raise RuntimeError('N7 flow requires the active N7 architecture')
    out.mkdir(parents=True,exist_ok=True)
    if (out/'build_identity.json').exists():
        attempts=out/'attempts';attempts.mkdir(exist_ok=True)
        previous=attempts/('source_'+str(len(list(attempts.glob('source_*')))+1).zfill(3));previous.mkdir()
        for name in('build_identity.json','design.svf'):
            if (out/name).exists():shutil.copy2(out/name,previous/name)
        for name in('inputs','generated'):
            if (out/name).exists():shutil.copytree(out/name,previous/name)
    identity=snapshot(kind,rows,out,streaming,streaming_pipeline);write_json(out/'build_identity.json',identity)
    inputs=out/'inputs';macro=manifest['sram']['native']
    native=Path(manifest['sram']['views']['verilog']['path']).name
    files=[p for p in sorted(inputs.glob('*.sv'))if p.name!=native]
    files=[inputs/'fpnew_pkg.sv']+[p for p in files if p.name!='fpnew_pkg.sv']
    target=authenticate(manifest['standard_cells']['corners']['tt25']['db'])
    sram=Path(refs['sram_db']['tt25'])
    top={'alu':'SimdAlu','pe':'SimdPE','array':'SystolicArray','gemm':'GemmSystem'}[kind]
    component='';component_before=''
    if kind in('gemm','array'):
        shared=out.parent.parent/'pe1_streaming'
        require_stage(shared/'synth/synthesis.json');require_equivalence(shared/'formal',shared/'synth')
        checkpoint=json.loads((shared/'synth/build_identity.json').read_text())
        if not checkpoint.get('streaming_pe')or checkpoint['architecture_sha256']!=ARCH['architecture_sha256']:
            raise RuntimeError('PE component is not the selected streaming architecture')
        if checkpoint.get('streaming_pe_pipeline','baseline')!=streaming_pipeline:
            raise RuntimeError('PE component uses a different streaming pipeline')
        if checkpoint['library_identity']!=refs['source_identity']:raise RuntimeError('Mapped PE uses different native libraries')
        relevant=['SimdPE.sv','SimdAlu.sv',*[p.name for p in (ROOT/'rtl').glob('*.sv')if p.name not in('Asap7SramMacro.sv','Asap7SramWrapper.sv','SimdFpHF.sv','SimdFpHF12.sv')],
                  *[p.name for p in (ROOT/'vendor').glob('*.sv')]]
        for name in relevant:
            if (inputs/name).is_file()and digest(inputs/name)!=digest(shared/'synth/inputs'/name):
                raise RuntimeError('Shared mapped PE source differs: '+name)
        for path in (inputs/'common_cells').glob('*.svh'):
            if digest(path)!=digest(shared/'synth/inputs/common_cells'/path.name):raise RuntimeError('Mapped PE header differs: '+path.name)
        namespace=namespaced_component(manifest,refs,shared)
        # Import structural logic after elaboration, with names absent from
        # the parent checkpoint. Reusing its old names lets link prefer a
        # stale parameterized template over the newly imported implementation.
        component=f'''
set pe_instances [get_cells -hierarchical -filter {{ref_name == SimdPE}}]
if {{[sizeof_collection $pe_instances] != {rows*rows}}} {{error "Shared PE instance count differs"}}
read_verilog {q(namespace/'mapped.v')}
current_design {top}
if {{![change_link $pe_instances SIMD_NATIVE_SimdPE -all_instances]}} {{error "Mapped PE binding failed"}}
if {{![link]}} {{error "Mapped component link failed"}}
current_design SIMD_NATIVE_SimdPE
source {q(ROOT/'physical/tsmc7_synth_audit.tcl')}
simd_mapped_audit {macro}
current_design {top}
set pe_instances [get_cells -hierarchical -filter {{ref_name == SIMD_NATIVE_SimdPE}}]
if {{[sizeof_collection $pe_instances] != {rows*rows}}} {{error "Mapped PE instance count changed"}}
set_dont_touch $pe_instances
'''
        identity['mapped_pe_checkpoint_sha256']=digest(shared/'synth/design.ddc')
        identity['component_svf']=dict(path=str(shared/'synth/design.svf'),sha256=digest(shared/'synth/design.svf'))
        identity['component_namespace_svf']=dict(path=str(namespace/'namespace.svf'),sha256=digest(namespace/'namespace.svf'))
    body=f'''set_host_options -max_cores {jobs}
set_app_var search_path [concat $search_path [list {q(inputs)} {q(inputs/'common_cells')}]]
set_app_var target_library [list {q(target)}]
set_app_var link_library [concat [list *] $target_library [list {q(sram)}]]
set_app_var verilogout_no_tri true
set_app_var compile_enable_constant_propagation_with_no_boundary_opt false
set_svf {q(out/'design.svf')}
define_design_lib WORK -path {q(out/'work')}
{component_before}
analyze -format sverilog -define SYNTHESIS [list {' '.join(q(p)for p in files)}]
elaborate {top}
current_design {top}
if {{![link]}} {{error "RTL link failed"}}
{component}
uniquify
set hierarchy [get_cells -hierarchical -filter {{is_hierarchical == true}}]
if {{[sizeof_collection $hierarchy] > 0}} {{set_ungroup $hierarchy false}}
source {q(ROOT/'physical/tsmc7_constraints.tcl')}
simd_constrain {int(kind=='gemm')}
redirect -file {q(out/'check_pre.rpt')} {{check_design}}
compile_ultra -no_autoungroup -no_boundary_optimization
write -format ddc -hierarchy -output {q(out/'mapped_checkpoint.ddc')}
puts "SIMD_MAPPED_CHECKPOINT_READY"
{'simd_gray_constraints'if kind=='gemm'else''}
{mapped_exports(out,kind,macro)}
'''
    return run_synthesis(manifest,refs,out,identity,body)


def recover_synthesis(manifest,refs,out,jobs):
    from build import verified_snapshot_paths
    identity=json.loads((out/'build_identity.json').read_text())
    if identity['scope']not in('gemm','array'):raise RuntimeError('Component recovery requires an array/GEMM checkpoint')
    if identity['architecture_sha256']!=ARCH['architecture_sha256']or identity['library_identity']!=refs['source_identity']:
        raise RuntimeError('Recovery architecture or native libraries differ')
    verified_snapshot_paths(out,identity)
    prior=json.loads((out/'synthesis.json').read_text());authenticate_stage(out/'synthesis.json',prior)
    if prior['passed']:raise RuntimeError('Recovery requires a failed synthesis attempt')
    checkpoint=out/'mapped_checkpoint.ddc'
    previous_svf=out/'mapped_checkpoint.svf'
    if previous_svf.exists():
        source=identity.get('recovery',{})
        if source.get('checkpoint_sha256')!=digest(checkpoint)or digest(previous_svf)!=identity.get('recovered_synthesis_svf',{}).get('sha256'):
            raise RuntimeError('Recovery checkpoint/source guidance changed')
        original=source['previous_stage']
        candidates=[p for p in (out/'attempts').glob('synthesis_*/synthesis.json')if json.loads(p.read_text())==original]
        if len(candidates)!=1:raise RuntimeError('Original mapping evidence is missing or ambiguous')
        authenticate_stage(candidates[0],original)
        if 'SIMD_MAPPED_CHECKPOINT_READY'not in candidates[0].with_suffix('.log').read_text():raise RuntimeError('Mapping checkpoint was not completed')
    else:
        if 'SIMD_MAPPED_CHECKPOINT_READY'not in (out/'synthesis.log').read_text():raise RuntimeError('Mapping checkpoint was not completed')
        shutil.copy2(out/'design.svf',previous_svf)
        identity['recovery']=dict(previous_stage=prior,checkpoint_sha256=digest(checkpoint))
    shared=out.parent.parent/'pe1_streaming';namespace=namespaced_component(manifest,refs,shared)
    for name in('SimdPE.sv','SimdAlu.sv'):
        if digest(out/'inputs'/name)!=digest(shared/'synth/inputs'/name):raise RuntimeError('Recovery PE differs: '+name)
    identity.update(component_svf=dict(path=str(shared/'synth/design.svf'),sha256=digest(shared/'synth/design.svf')),
        component_namespace_svf=dict(path=str(namespace/'namespace.svf'),sha256=digest(namespace/'namespace.svf')),
        recovered_synthesis_svf=dict(path=str(previous_svf),sha256=digest(previous_svf)))
    target=authenticate(manifest['standard_cells']['corners']['tt25']['db'])
    top='GemmSystem'if identity['scope']=='gemm'else'SystolicArray';rows=identity['rows']
    body=f'''set_host_options -max_cores {jobs}
set_app_var target_library [list {q(target)}]
set_app_var link_library [list * {q(target)} {q(refs['sram_db']['tt25'])}]
read_db {q(target)}
set_svf {q(out/'design.svf')}
read_ddc {q(checkpoint)}
current_design {top}
link
set pe_instances [get_cells -hierarchical -filter {{ref_name =~ SimdPE*}}]
if {{[sizeof_collection $pe_instances] != {rows*rows}}} {{error "Recovery PE instance count differs"}}
set_dont_touch $pe_instances false
read_verilog {q(namespace/'mapped.v')}
current_design {top}
if {{![change_link $pe_instances SIMD_NATIVE_SimdPE -all_instances]}} {{error "Recovery PE port binding failed"}}
if {{![link]}} {{error "Recovery link failed"}}
source {q(ROOT/'physical/tsmc7_constraints.tcl')}
simd_constrain {int(identity['scope']=='gemm')} 1
{mapped_exports(out,identity['scope'],manifest['sram']['native'])}
'''
    return run_synthesis(manifest,refs,out,identity,body)


def equivalent(manifest,refs,out,synth,implementation=None):
    require_stage(synth/'synthesis.json')
    identity=json.loads((synth/'build_identity.json').read_text())
    for name,expected in identity['source_files'].items():
        if digest(synth/name)!=expected:raise RuntimeError('RTL snapshot changed: '+name)
    top={'alu':'SimdAlu','pe':'SimdPE','array':'SystolicArray','gemm':'GemmSystem'}[identity['scope']]
    files=sorted((synth/'inputs').glob('*.sv'))
    native=Path(manifest['sram']['views']['verilog']['path']).name
    files=[synth/'inputs/fpnew_pkg.sv']+[p for p in files if p.name not in('fpnew_pkg.sv',native)]
    mapped=implementation or synth/'synth.v'
    svfs=[synth/'design.svf']
    if 'recovered_synthesis_svf'in identity:svfs.insert(-1,authenticate(identity['recovered_synthesis_svf']))
    if implementation:
        require_stage(implementation.parent/'place_route.json')
        physical_svf=implementation.parent/'physical.svf'
        if not physical_svf.is_file():raise RuntimeError('Physical equivalence guidance is missing')
        svfs.append(physical_svf)
    reference_component=None
    component_evidence=None
    if 'component_svf'in identity:
        component_svf=authenticate(identity['component_svf'])
        namespace_svf=authenticate(identity['component_namespace_svf'])
        namespace=namespace_svf.parent
        require_stage(namespace/'namespace.json')
        component=namespace/'mapped.v'
        # Prove the exact imported PE against the parent RTL snapshot. The
        # component's synthesis guidance applies only to this verification.
        # Using it in the parent can rewrite similarly named auxiliary logic.
        child=out/'streaming_pe'
        verify_pair(manifest,refs,child,synth,files,'SimdPE','SIMD_NATIVE_SimdPE',
                    component,[component_svf,namespace_svf],expected_macros=0)
        raw,count=re.subn(r'^module SIMD_NATIVE_SimdPE(?=\s*\()', 'module SimdPE',
                          component.read_text(),flags=re.M)
        if count!=1:raise RuntimeError('Cannot bind verified PE to its original module name')
        reference_component=out/'pe_reference.v'
        reference_component.write_text(raw)
        files=[path for path in files if path.name!='SimdPE.sv']
        component_evidence=dict(proof=str(child/'equivalence.json'),
            proof_sha256=digest(child/'equivalence.json'),mapped=str(component),mapped_sha256=digest(component),
            bound_reference=str(reference_component),bound_reference_sha256=digest(reference_component))
    expected=16 if identity['scope']=='gemm'else 0
    result,boxes,pairs=verify_pair(manifest,refs,out,synth,files,top,top,mapped,svfs,
                                  expected_macros=expected,reference_component=reference_component)
    write_json(out/'evidence.json',dict(**result,rtl_sha256=identity['rtl_sha256'],
        implementation_sha256=digest(mapped),black_box_report_sha256=digest(out/'black_boxes.rpt'),
        black_box_objects=boxes,black_box_matches=pairs,component_equivalence=component_evidence,
        physical_frequency_certified=False))
    return result


def verify_pair(manifest,refs,out,synth,files,ref_top,impl_top,mapped,svfs,expected_macros,
                reference_component=None):
    libraries=[authenticate(manifest['standard_cells']['corners']['tt25']['db']),Path(refs['sram_db']['tt25'])]
    load_component=f'read_verilog -r {q(reference_component)}'if reference_component else''
    body=f'''set_host_options -max_cores 8
set synopsys_auto_setup true
set verification_timeout_limit 12:00:00
set hdlin_unresolved_modules error
set search_path [concat $search_path [list {q(synth/'inputs')} {q(synth/'inputs/common_cells')}]]
set_svf -ordered [list {' '.join(q(p)for p in svfs)}]
read_db -r -technology_library [list {' '.join(q(p)for p in libraries)}]
read_sverilog -r -vcs {q('-sverilog +define+SYNTHESIS +incdir+'+str(synth/'inputs'))} [list {' '.join(q(p)for p in files)}]
{load_component}
set_top r:/WORK/{ref_top}
read_db -i -technology_library [list {' '.join(q(p)for p in libraries)}]
read_verilog -i {q(mapped)}
set_top i:/WORK/{impl_top}
match
redirect -file {q(out/'unmatched.rpt')} {{report_unmatched_points}}
if {{![verify]}} {{
  save_session -replace {q(out/'failed_session')}
  redirect -file {q(out/'failing.rpt')} {{report_failing_points}}
  redirect -file {q(out/'aborted.rpt')} {{report_aborted_points}}
  redirect -file {q(out/'unverified.rpt')} {{report_unverified_points}}
  redirect -file {q(out/'status.rpt')} {{report_status}}
  error "Formality did not prove equivalence; inspect status.rpt and the saved session"
}}
redirect -file {q(out/'black_boxes.rpt')} {{report_black_boxes [list r:/WORK/{ref_top} i:/WORK/{impl_top}]}}
foreach pair [report_matched_points -point_type bbox -list] {{
  if {{[llength $pair] != 2}} {{error "Unexpected black box match record"}}
  puts "SIMD_FORMAL_MACRO_MATCH [lindex $pair 0] [lindex $pair 1]"
}}
report_status
save_session -replace {q(out/'verified')}
'''
    # Let Formality handle its timeout and finish writing the session and
    # reports before Python evaluates the stage result.
    result=invoke('fm_shell',body,out,'equivalence',[out/'black_boxes.rpt',out/'unmatched.rpt'],timeout=None)
    # Black boxes must be the native SRAM instances, never arithmetic or control.
    raw=(out/'black_boxes.rpt').read_text()
    boxes=re.findall(r'^\s*((?:r:/WORK/'+re.escape(ref_top)+r'|i:/WORK/'+re.escape(impl_top)+r')/\S+)\s*$',raw,re.M)
    pairs=re.findall(r'^SIMD_FORMAL_MACRO_MATCH (r:/\S+) (i:/\S+)$',(out/'equivalence.log').read_text(),re.M)
    reference={box for box in boxes if box.startswith('r:')};mapped_boxes={box for box in boxes if box.startswith('i:')}
    if (len(reference)!=expected_macros or len(mapped_boxes)!=expected_macros or
        len(pairs)!=expected_macros or len(set(pairs))!=expected_macros or
        {r for r,i in pairs}!=reference or {i for r,i in pairs}!=mapped_boxes):
        result.update(passed=False,failure='Native SRAM black boxes are not matched one by one')
        write_json(out/'equivalence.json',result)
        raise RuntimeError('Native SRAM black box inventory/matching failed: '+str(out))
    return result,boxes,pairs


def authenticate_stage(path,data):
    locations=path.parent/'locations.json'
    relocated=json.loads(locations.read_text())if locations.exists()else{}
    for suffix,key in (('.log','log_sha256'),('.tcl','script_sha256')):
        if key in data and digest(path.with_suffix(suffix))!=data[key]:raise RuntimeError('stage evidence changed: '+str(path))
    for name,expected in data.get('flow_inputs_sha256',{}).items():
        if digest(relocated.get(name,name))!=expected:raise RuntimeError('stage Tcl input changed: '+name)
    for name,expected in data.get('outputs',{}).items():
        if not Path(name).is_file()or digest(name)!=expected:raise RuntimeError('stage output changed: '+name)


def require_stage(path):
    data=json.loads(path.read_text())
    if data.get('passed')is not True:raise RuntimeError('prerequisite failed: '+str(path))
    authenticate_stage(path,data)
    return data


def require_equivalence(formal,synth,implementation=None):
    result=require_stage(formal/'equivalence.json')
    evidence=json.loads((formal/'evidence.json').read_text())
    identity=json.loads((synth/'build_identity.json').read_text())
    mapped=implementation or synth/'synth.v'
    if evidence['rtl_sha256']!=identity['rtl_sha256']or evidence['implementation_sha256']!=digest(mapped):
        raise RuntimeError('Equivalence proof belongs to another RTL/netlist: '+str(formal))
    component=evidence.get('component_equivalence')
    if 'component_svf'in identity and not component:
        raise RuntimeError('The separate PE equivalence proof is missing: '+str(formal))
    if component:
        for key in ('proof','mapped','bound_reference'):
            if digest(component[key])!=component[key+'_sha256']:
                raise RuntimeError('PE equivalence evidence changed: '+key)
        require_stage(Path(component['proof']))
    return result


def audit_constraints(manifest,refs,out,synth):
    """Apply the current CDC policy to a mapped checkpoint without remapping."""
    require_stage(synth/'synthesis.json')
    identity=json.loads((synth/'build_identity.json').read_text())
    top={'alu':'SimdAlu','pe':'SimdPE','array':'SystolicArray','gemm':'GemmSystem'}[identity['scope']]
    binding=dict(checkpoint_sha256=digest(synth/'design.ddc'),sdc_sha256=digest(synth/'design.sdc'),
        constraints_sha256=digest(ROOT/'physical/tsmc7_constraints.tcl'),
        mapping_audit_sha256=digest(ROOT/'physical/tsmc7_synth_audit.tcl'))
    policy=out/'binding.json'
    if policy.exists()and json.loads(policy.read_text())==binding:
        require_stage(out/'constraints.json');return out/'implementation.sdc'
    target=authenticate(manifest['standard_cells']['corners']['tt25']['db'])
    body=f'''set_app_var link_library [list * {q(target)} {q(refs['sram_db']['tt25'])}]
read_db {q(target)}
read_db {q(refs['sram_db']['tt25'])}
read_ddc {q(synth/'design.ddc')}
current_design {top}
if {{![link]}} {{error "Mapped checkpoint link failed"}}
read_sdc {q(synth/'design.sdc')}
source {q(ROOT/'physical/tsmc7_constraints.tcl')}
source {q(ROOT/'physical/tsmc7_synth_audit.tcl')}
simd_mapped_audit {manifest['sram']['native']}
simd_constrain {int(identity['scope']=='gemm')} 1
write_sdc {q(out/'implementation.sdc')}
redirect -file {q(out/'clocks.rpt')} {{report_clock}}
redirect -file {q(out/'exceptions.rpt')} {{report_timing -delay_type max -max_paths 10}}
'''
    invoke('dc_shell',body,out,'constraints',[out/'implementation.sdc',out/'clocks.rpt',out/'exceptions.rpt'],timeout=1800)
    write_json(policy,binding);return out/'implementation.sdc'


def routing_technology(manifest,profile):
    tech=authenticate(manifest['technology']['technology'])
    # The ICC2 technology file supplies pitches and DRC rules. The
    # corresponding TSMC technology LEF declares the routing directions.
    root=Path(manifest['pdk_root'])/'techfile/APR_Tech_File/Cadence'
    name=tech.stem.replace('PRTF_ICC2_', 'PRTF_Innovus_',1)+'.tlef'
    matches=sorted(p for p in root.rglob(name)if p.parent.parts[-2:]==('Standard','VHV'))
    if len(matches)!=1 or digest(matches[0])!=profile['routing_tech_lef_sha256']:
        raise RuntimeError('Missing or changed matching N7 routing technology LEF: '+name)
    lef=matches[0];directions={}
    for match in re.finditer(r'^LAYER (M\d+|AP)\s*\n(.*?)^END \1\s*$',lef.read_text(),re.M|re.S):
        direction=re.findall(r'^\s*DIRECTION (HORIZONTAL|VERTICAL)\s*;',match[2],re.M)
        if len(direction)!=1:raise RuntimeError('Ambiguous routing direction: '+match[1])
        directions[match[1]]=direction[0].lower()
    if set(directions)!={*(f'M{i}'for i in range(16)),'AP'}:
        raise RuntimeError('Incomplete N7 routing directions')
    return tech,lef,directions


def qualify_sram_pg_abstract(manifest,policy,out,jobs):
    """Check the original macro GDS before classifying its ICC2 abstract markers."""
    sram=manifest['sram']
    if sram['native']!=policy['native']:
        raise RuntimeError('SRAM PG marker policy does not describe the selected macro')
    lef=authenticate(sram['views']['lef'])
    gds=authenticate(sram['views']['gdsii'])
    if digest(lef)!=policy['lef_sha256'] or digest(gds)!=policy['gds_sha256']:
        raise RuntimeError('SRAM PG marker policy does not describe these views')
    deck=authenticate(dict(path=Path(manifest['pdk_root'])/policy['deck'],sha256=policy['deck_sha256']))
    checks_path=ROOT/'configs/tsmc7_sram_m3_checks.json'
    checks=json.loads(checks_path.read_text())
    if len(set(checks))!=104 or len(checks)!=104 or not all(re.fullmatch(r'[A-Za-z0-9.:]+',name)for name in checks):
        raise RuntimeError('Invalid SRAM M3 rule inventory')
    out.mkdir(parents=True,exist_ok=True)
    rule=out/'macro_m3.svrf'
    raw=deck.read_bytes()
    for old,new in ((b'LAYOUT PATH "GDSFILENAME"',f'LAYOUT PATH "{gds}"'.encode()),
                    (b'LAYOUT PRIMARY "TOPCELLNAME"',f'LAYOUT PRIMARY "{sram["native"]}"'.encode())):
        if raw.count(old)!=1:raise RuntimeError('Unexpected native Calibre deck input placeholders')
        raw=raw.replace(old,new)
    rule.write_bytes(raw+('\nDRC SELECT CHECK '+' '.join('"'+name+'"'for name in checks)+'\n').encode())
    command=['/opt/eda/bin/calibre','-drc','-hier','-turbo',str(jobs),str(rule)]
    log=out/'calibre.log'
    with log.open('w')as stream:
        run=subprocess.run(command,cwd=out,stdout=stream,stderr=subprocess.STDOUT,timeout=900)
    report=log.read_text(errors='replace')
    results=re.findall(r'^DRC RuleCheck (\S+) COMPLETED\. Number of Results = (\d+) \((\d+)\)',report,re.M)
    zero=(sorted(results)==sorted((name,'0','0')for name in checks) and
          re.findall(r'^--- TOTAL RESULTS GENERATED = (\d+ \(\d+\))$',report,re.M)==['0 (0)'])
    passed=not run.returncode and zero and '--- CALIBRE::DRC-H COMPLETED' in report
    receipt=out/'qualification.json'
    write_json(receipt,dict(passed=bool(passed),command=command,rule_count=len(results),
        sram_native=sram['native'],gds_sha256=digest(gds),lef_sha256=digest(lef),
        deck_sha256=digest(deck),checks_sha256=digest(checks_path),rule_sha256=digest(rule),
        log_sha256=digest(log),marker_sha256=policy['marker_sha256']))
    if not passed:raise RuntimeError('Native SRAM GDS M3 spacing qualification failed: '+str(receipt))
    return receipt


def verify_sram_pg_qualification(path):
    data=json.loads(path.read_text())
    if (data.get('passed')is not True or
        digest(path.parent/'calibre.log')!=data['log_sha256'] or
        digest(path.parent/'macro_m3.svrf')!=data['rule_sha256']):
        raise RuntimeError('Native SRAM M3 qualification changed: '+str(path))
    return data


PNR_CHECKPOINTS=('floorplan','initial_place','initial_drc','initial_opto','final_place','final_opto',
                 'placed','cts','routed_initial','route_eco_ssn40_ffn40','route_eco_ss0_ff0',
                 'route_eco_ss125_ff125','route_eco_tt25_tt85','route_optimized')
ROUTE_OPTIMIZERS=('route_opt','pt_eco')


def checkpoint_attempt(out,checkpoint):
    reports=[out/'place_route.json',*sorted((out/'attempts').glob('place_route_*/place_route.json'),reverse=True)]
    for report in reports:
        if not report.is_file():continue
        log=report.with_suffix('.log').read_text(errors='replace')
        if f'SIMD_CHECKPOINT {checkpoint}' in log.splitlines():
            prior=json.loads(report.read_text())
            authenticate_stage(report,prior)
            return report,prior,log
    raise RuntimeError('Requested checkpoint was not saved by an authenticated attempt: '+checkpoint)


def place_route(manifest,refs,out,synth,formal,jobs,resume_from=None,*,previous_recipe_sha256=None,
                previous_policy_sha256=None,route_optimizer='route_opt'):
    if route_optimizer not in ROUTE_OPTIMIZERS:
        raise ValueError('Unknown post-route optimizer: '+route_optimizer)
    if resume_from and resume_from.startswith('route_eco_') and route_optimizer!='pt_eco':
        raise ValueError('ECO pair checkpoints require the pt_eco optimizer')
    require_stage(synth/'synthesis.json');require_equivalence(formal,synth)
    identity=json.loads((synth/'build_identity.json').read_text())
    profile=json.loads((ROOT/'configs/tsmc7_physical.json').read_text())
    if not resume_from and (out/'design.ndm').exists():
        raise RuntimeError('Existing implementation: select --resume-from or a new output directory')
    tech,routing_lef,directions=routing_technology(manifest,profile)
    count=manifest['profile']['metal_stack'].split('_',1)[0]
    version=tech.stem.rsplit('.',1)[-1]
    antenna=authenticate(dict(path=tech.parents[3]/'SCM'/f'PRTF_ICC2_N7_{count}_Antenna.{version}.tcl',
                              sha256=profile['antenna_rules_sha256']))
    macro_policy=profile['sram_pg_abstract']if identity['scope']=='gemm'else None
    qualification=None
    if macro_policy:
        qualification=out/'sram_m3_qualification/qualification.json'
        if resume_from:
            verify_sram_pg_qualification(qualification)
        else:
            qualification=qualify_sram_pg_abstract(manifest,macro_policy,qualification.parent,jobs)
    constraint_file=audit_constraints(manifest,refs,out.parent/'constraints',synth)
    source=dict(rtl_sha256=identity['rtl_sha256'],netlist_sha256=digest(synth/'synth.v'),
        sdc_sha256=digest(constraint_file),library_identity=refs['source_identity'],
        reference_libraries=refs['ndm'],reference_files=refs['files'],
        routing_technology_lef_sha256=digest(routing_lef),
        antenna_rules_sha256=digest(antenna),
        pg_audit_sha256=digest(ROOT/'physical/pg_audit.py'),
        macro_pg_qualification_sha256=digest(qualification)if qualification else None,
        implementation_tcl_sha256=digest(ROOT/'physical/tsmc7_pnr.tcl'),
        physical_policy_sha256=digest(ROOT/'configs/tsmc7_physical.json'))
    if route_optimizer!='route_opt':source['route_optimizer']=route_optimizer
    out.mkdir(parents=True,exist_ok=True)
    binding=out/'implementation_source.json'
    append_svf=False
    if resume_from:
        if resume_from not in PNR_CHECKPOINTS:raise ValueError('Unknown implementation checkpoint: '+resume_from)
        previous_source=json.loads(binding.read_text())
        expected=source.copy()
        # A routed_initial checkpoint predates either optimizer. Changing
        # the optimizer is safe here, but never on its optimized output.
        if resume_from=='routed_initial':
            expected.pop('route_optimizer',None)
            if 'route_optimizer' in previous_source:
                expected['route_optimizer']=previous_source['route_optimizer']
        if previous_recipe_sha256:
            if resume_from not in ('floorplan','initial_drc','initial_opto','final_place','routed_initial'):
                raise ValueError('Recipe updates require an authorized placement or initial routing checkpoint')
            expected['implementation_tcl_sha256']=previous_recipe_sha256
        if previous_policy_sha256:
            if resume_from!='final_place' or not previous_recipe_sha256:
                raise ValueError('Pin-grid policy updates require the final_place checkpoint and its recipe identity')
            expected['physical_policy_sha256']=previous_policy_sha256
        if previous_source!=expected:raise RuntimeError('Checkpoint source or physical policy changed')
        old,prior,previous_log=checkpoint_attempt(out,resume_from)
        old_helpers=[value for path,value in prior['flow_inputs_sha256'].items() if Path(path).name=='tsmc7_pnr.tcl']
        if old_helpers!=[expected['implementation_tcl_sha256']]:
            raise RuntimeError('Checkpoint was saved by a different implementation script')
        database=out/'design.ndm'
        if not database.exists():raise RuntimeError('Checkpoint database is missing')
        guidance=out/'checkpoints'/(resume_from+'.svf')
        guidance_hashes=re.findall(r'^SIMD_CHECKPOINT_SVF '+resume_from+r' ([0-9a-f]{64})$',previous_log,re.M)
        if guidance_hashes:
            if guidance_hashes!=[digest(guidance)]:raise RuntimeError('Checkpoint SVF changed: '+str(guidance))
            shutil.copy2(guidance,out/'physical.svf')
            append_svf=True
        elif resume_from!='floorplan' or not previous_recipe_sha256:
            raise RuntimeError('Checkpoint has no authenticated SVF: '+resume_from)
        files=[database]if database.is_file()else sorted(p for p in database.rglob('*')if p.is_file())
        write_json(out/('resume_'+resume_from+'.json'),dict(source=source,previous_stage=prior,
            previous_source=previous_source,previous_stage_report=str(old),
            checkpoint_svf_sha256=digest(guidance)if append_svf else None,
            checkpoint=resume_from,database_files={str(p.relative_to(out)):digest(p)for p in files}))
    write_json(binding,source)
    top={'alu':'SimdAlu','pe':'SimdPE','array':'SystolicArray','gemm':'GemmSystem'}[identity['scope']]
    maps=[authenticate(v)for k,v in manifest['technology'].items()if k.startswith('stream_map')and
          '15M_1X_h_1Xa_v_1Ya_h_5Y_vhvhv_2Yy2Yx2R' in Path(v['path']).name and
          Path(v['path']).parent.name=='GdsOutMap_ICC2']
    if not maps or len({digest(p)for p in maps})!=1:raise RuntimeError('ambiguous native stream map')
    rules=[authenticate(v)for k,v in manifest['standard_cells']['views']['ndm'].items()if k.endswith('_par_icc2.tcl')]
    if len(rules)!=1:raise RuntimeError('missing vendor placement rule file')
    gds=[authenticate(v)for k,v in manifest['standard_cells']['views']['gds'].items()if k.endswith('.gds')]
    gds.append(authenticate(manifest['sram']['views']['gdsii']))
    variables=dict(out=out,tech_file=tech,reference_libraries=refs['ndm'],design_library=out/'design.ndm',
        top=top,netlist=synth/'synth.v',sdc=constraint_file,jobs=jobs,
        expected_macros=16 if identity['scope']=='gemm'else 0,sram_native=manifest['sram']['native'],
        core_offset=profile['core_offset_um'],macro_channel=profile['macro_channel_um'],
        initial_utilization=profile['initial_standard_cell_utilization'],
        routing_directions=[value for item in directions.items()for value in item],
        tap_pitch=profile['tap_pitch_um'],tap=profile['tap'],left_boundary=profile['left_boundary'],
        right_boundary=profile['right_boundary'],tie_high=profile['tie_high'],tie_low=profile['tie_low'],
        clock_cells=['*/'+v for v in profile['clock_cells']],fillers=['*/'+v for v in profile['fillers']],
        min_layer=profile['signal_min_layer'],max_layer=profile['signal_max_layer'],
        pg_h=profile['pg_horizontal_layer'],pg_v=profile['pg_vertical_layer'],
        pg_width=profile['pg_width_um'],pg_pitch=profile['pg_pitch_um'],
        sram_pg_pin_layer=profile['sram_pg_pin_layer'],sram_pg_strap_layer=profile['sram_pg_strap_layer'],
        sram_pg_strap_width=profile['sram_pg_strap_width_um'],sram_pg_strap_pitch=profile['sram_pg_strap_pitch_um'],
        macro_pg_marker_count=macro_policy['markers_per_macro']if macro_policy else 0,
        macro_pg_marker_sha256=macro_policy['marker_sha256']if macro_policy else '',
        pg_audit_script=ROOT/'physical/pg_audit.py',python_executable=sys.executable,
        placement_rules=rules[0],antenna_rules=antenna,stream_map=maps[0],gds_files=gds,resume_from=resume_from or'',
        append_svf=int(append_svf),route_optimizer=route_optimizer,pt_executable=TOOLS['pt_shell'],
        cdc_helper=ROOT/'physical/tsmc7_constraints.tcl')
    body=''
    for name,value in variables.items():
        rendered='[list '+' '.join(q(v)for v in value)+']'if isinstance(value,list)else q(value)
        body+=f'set {name} {rendered}\n'
    tracks=[]
    for track in profile['colored_tracks']:
        layer=track['layer']
        axis={'vertical':'X','horizontal':'Y'}[directions[layer]]
        masks='[list '+' '.join(q(mask)for mask in track['masks'])+']'
        signal_masks='[list '+' '.join(q(mask)for mask in track.get('signal_route_masks',track['masks']))+']'
        tracks.append('[list '+' '.join(q(value)for value in
            (layer,axis,track['pitch_um'],track['offset_um']))+' '+masks+' '+signal_masks+']')
    body+='set colored_tracks [list '+' '.join(tracks)+']\n'
    body+='set rc_specs [list '+' '.join('[list '+q(k.removeprefix('TLU+_'))+' '+q(authenticate(v))+']'
        for k,v in manifest['technology'].items()if k.startswith('TLU+_'))+']\n'
    body+='set pvt_points [list '+' '.join('[list '+q(c['name'])+' '+q(c['voltage'].replace('p','.'))+' '+
        q(c['temperature'].removesuffix('c').replace('m','-'))+']'for c in manifest['profile']['corners'])+']\n'
    body+=f'source {q(ROOT/"physical/tsmc7_pnr.tcl")}\n'
    required=[out/n for n in('routed.v','routed.def','routed.gds','routed.sdc','physical.svf','route_check.rpt',
        'connectivity_check.rpt','pg_check.rpt','pg_connections.rpt','legality.rpt',
        *(['final_pg_audit.json','final_pg_details.rpt']if macro_policy else []))]
    checkpoint=out/'design.ndm'/top/'design_label.routed'/'design.ndm'
    result=invoke('icc2_shell',body,out,'place_route',[*required,checkpoint],timeout=None)
    # Tool completion is distinct from acceptance. Reports are retained even
    # when violations remain; STA and routed equivalence are separate gates.
    matches=re.findall(r'^SIMD_ROUTE_AUDIT (\d+) (\d+) (\d+)$',(out/'place_route.log').read_text(),re.M)
    route_checks=route_report_counts(out/'route_check.rpt')
    connectivity=route_connectivity_counts(out/'connectivity_check.rpt')
    power_problems=pg_connection_problems(out)
    clean=(matches==[('0','0','0')] and all(values and not any(values)for values in route_checks.values())
           and all(values==[0]for values in connectivity.values())
           and not power_problems)
    write_json(out/'implementation.json',dict(**result,rtl_sha256=identity['rtl_sha256'],
        route_optimizer=route_optimizer,
        physical_policy_sha256=digest(ROOT/'configs/tsmc7_physical.json'),
        implementation_script_sha256=digest(ROOT/'physical/tsmc7_pnr.tcl'),
        physical_frequency_certified=False,route_clean_certified=clean,
        route_audit_counts=matches,route_report_counts=route_checks,
        connectivity_report_counts=connectivity,power_connection_problems=power_problems))
    if not clean:raise RuntimeError('Post-route DRC, connectivity or placement audit failed; inspect '+str(out/'implementation.json'))
    return result


def route_report_counts(path):
    # Open nets are only reported in text, not in ICC2's DRC collections.
    raw=path.read_text()
    return {label:[int(value)for value in re.findall(r'^Total number of '+label+r' = (\d+)\b',raw,re.M)]
            for label in ('open nets','DRCs','antenna violations','excluded ports')}


def route_connectivity_counts(path):
    raw=path.read_text()
    return {label:[int(value)for value in re.findall(r'^Total number of '+label+r' is (\d+)\.$',raw,re.M)]
            for label in ('short violations','open nets','floating route violations')}


def pg_connection_problems(pnr):
    raw=(pnr/'pg_check.rpt').read_text()
    details=(pnr/'pg_connections.rpt').read_text()
    problems=[]
    for net in ('VDD','VSS'):
        terminals=re.findall(r'^Number of '+net+r' Terminals: (\d+)\s*$',raw,re.M)
        if len(terminals)!=1 or int(terminals[0])<1:problems.append(net+' supply terminal missing')
    disjoint=re.findall(r'^\s*Number of disjoint networks: (\d+)\s*$',details,re.M)
    if disjoint!=['1','1']:problems.append('VDD/VSS do not each form a single connected network')
    floating=re.findall(r'^\s*Number of floating [^:\n]+: (\d+)\s*$',raw,re.M)
    if not floating or any(int(count) for count in floating):problems.append('Floating supply geometry or pin')
    open_pins=re.findall(r'^\s*Number of .* with unconnected port: (\d+)\s*$',details,re.M)
    if not open_pins or any(int(count) for count in open_pins):problems.append('Unconnected supply port')
    return problems


def require_clean_route(pnr):
    require_stage(pnr/'place_route.json')
    matches=re.findall(r'^SIMD_ROUTE_AUDIT (\d+) (\d+) (\d+)$',(pnr/'place_route.log').read_text(),re.M)
    counts=route_report_counts(pnr/'route_check.rpt')
    connectivity=route_connectivity_counts(pnr/'connectivity_check.rpt')
    policy=json.loads((pnr/'implementation_source.json').read_text())
    qualification=policy.get('macro_pg_qualification_sha256')
    if qualification:
        receipt=pnr/'sram_m3_qualification/qualification.json'
        if digest(receipt)!=qualification:raise RuntimeError('SRAM M3 qualification binding changed')
        verify_sram_pg_qualification(receipt)
    if (matches!=[('0','0','0')]or any(not values or any(values)for values in counts.values())or
        any(values!=[0]for values in connectivity.values())or pg_connection_problems(pnr)):
        raise RuntimeError('A clean routed implementation is required: '+str(pnr))


def extract(manifest,out,pnr,jobs):
    require_clean_route(pnr)
    identity=json.loads((pnr.parent/'synth/build_identity.json').read_text())
    top={'alu':'SimdAlu','pe':'SimdPE','array':'SystolicArray','gemm':'GemmSystem'}[identity['scope']]
    checkpoint=pnr/'design.ndm'/top/'design_label.routed'/'design.ndm'
    implementation=require_stage(pnr/'place_route.json')
    if str(checkpoint)not in implementation['outputs']:
        raise RuntimeError('The final routed checkpoint was not authenticated: '+str(checkpoint))
    mapping=authenticate(manifest['technology']['starrc_map0'])
    out.mkdir(parents=True,exist_ok=True);reports=[]
    temperatures=sorted({int(c['temperature'].removesuffix('c').replace('m','-'))for c in manifest['profile']['corners']})
    specifications=[(name,item,temp)for name,item in manifest['technology'].items()if name.startswith('StarRC_')for temp in temperatures]
    for name,item,temperature in specifications:
        corner=name.removeprefix('StarRC_');work=out/(corner+'_'+str(temperature)+'c');work.mkdir(exist_ok=True)
        command_file=work/'extraction.cmd';spef=work/'design.spef';log=work/'extraction.log'
        command_file.write_text(f'''BLOCK: {top}/routed
NDM_DATABASE: {pnr/'design.ndm'}
NDM_USE_FRAME_PINS: YES
TCAD_GRD_FILE: {authenticate(item)}
MAPPING_FILE: {mapping}
EXTRACTION: RC
DPT: YES
NON_COLOR_POLYGON_HANDLING: ERROR
TEMPERATURE_SENSITIVITY: NO
OPERATING_TEMPERATURE: {temperature}
COUPLE_TO_GROUND: NO
SKIP_CELLS: *
POWER_NETS: VDD VSS
NUM_CORES: {jobs}
STAR_DIRECTORY: {work/'star'}
NETLIST_FORMAT: SPEF
NETLIST_INSTANCE_SECTION: YES
NETLIST_NODE_SECTION: YES
# Preserve the physical RC network rather than reducing short clock nets
# to a single capacitance node before the multi-corner timing audit.
REDUCTION: NO
NETLIST_FILE: {spef}
NETLIST_CAPACITANCE_UNIT: 1e-12
NETLIST_TIME_UNIT: 1e-9
''')
        result=dict(passed=False,rc_corner=corner,temperature_C=temperature,command_sha256=digest(command_file),
                    nxtgrd_sha256=item['sha256'],mapping_sha256=digest(mapping),
                    extracted_block=top+'/routed')
        try:
            with log.open('w')as stream:
                run=subprocess.run(['bash','-c','source /opt/synopsys/synopsys_env.sh; exec "$@"',
                    'simd-starrc','/opt/synopsys/starrc/X-2025.06-SP1/bin/StarXtract',str(command_file)],
                    cwd=work,stdout=stream,stderr=subprocess.STDOUT,timeout=7200)
            raw=log.read_text(errors='replace')
            if run.returncode or re.search(r'(?mi)^\s*(error|fatal)\b',raw)or not spef.is_file():
                raise RuntimeError('StarRC extraction failed: '+str(log))
            problems=starrc_warning_problems(raw)
            if problems:raise RuntimeError('; '.join(problems))
            with spef.open()as stream:header=stream.read(20000)
            if re.findall(r'^\*DESIGN "([^"]+)"$',header,re.M)!=[top]:
                raise RuntimeError('SPEF design differs from the routed top: '+str(spef))
            problems=spef_header_problems(header,temperature)
            if problems:raise RuntimeError('; '.join(problems))
            with spef.open()as stream:network=spef_network_counts(stream)
            if not all(network.values()):raise RuntimeError('SPEF lacks the required resistive network or pin connections')
            result.update(passed=True,spef=str(spef),spef_sha256=digest(spef),network_counts=network)
        except Exception as error:
            result['failure']=str(error);raise
        finally:
            if log.exists():result['log_sha256']=digest(log)
            write_json(work/'extraction.json',result)
        reports.append(result)
    write_json(out/'extraction.json',dict(passed=True,corners=reports,routed_netlist_sha256=digest(pnr/'routed.v'),
        routed_checkpoint_sha256=implementation['outputs'][str(checkpoint)]))


def timing(manifest,refs,out,scope):
    pnr=scope/'pnr';extraction=scope/'extraction'
    require_clean_route(pnr);require_equivalence(scope/'routed_formal',scope/'synth',pnr/'routed.v')
    rc=json.loads((extraction/'extraction.json').read_text())
    identity=json.loads((scope/'synth/build_identity.json').read_text())
    top={'alu':'SimdAlu','pe':'SimdPE','array':'SystolicArray','gemm':'GemmSystem'}[identity['scope']]
    checkpoint=pnr/'design.ndm'/top/'design_label.routed'/'design.ndm'
    if (rc.get('passed')is not True or rc['routed_netlist_sha256']!=digest(pnr/'routed.v')or
        rc.get('routed_checkpoint_sha256')!=digest(checkpoint)):
        raise RuntimeError('StarRC extraction does not match the routed implementation')
    required_rc={name.removeprefix('StarRC_'):item['sha256']for name,item in manifest['technology'].items()if name.startswith('StarRC_')}
    temperatures={int(c['temperature'].removesuffix('c').replace('m','-'))for c in manifest['profile']['corners']}
    expected={(name,temp)for name in required_rc for temp in temperatures}
    observed=[(item['rc_corner'],item['temperature_C'])for item in rc['corners']]
    if len(observed)!=len(expected)or set(observed)!=expected:
        raise RuntimeError('Incomplete or duplicated native RC/temperature extraction inventory')
    for item in rc['corners']:
        work=extraction/(item['rc_corner']+'_'+str(item['temperature_C'])+'c')
        if (not item['passed']or item.get('extracted_block')!=top+'/routed'or
            item['nxtgrd_sha256']!=required_rc[item['rc_corner']]or
            json.loads((work/'extraction.json').read_text())!=item or
            digest(work/'extraction.cmd')!=item['command_sha256']or digest(work/'extraction.log')!=item['log_sha256']):
            raise RuntimeError('Extraction provenance changed: '+str(work))
    results=[];out.mkdir(parents=True,exist_ok=True)
    for corner in manifest['profile']['corners']:
        name=corner['name']
        temperature=int(corner['temperature'].removesuffix('c').replace('m','-'))
        libraries=[authenticate(manifest['standard_cells']['corners'][name]['db']),Path(refs['sram_db'][name])]
        for extracted in rc['corners']:
            if extracted['temperature_C']!=temperature:continue
            spef=Path(extracted['spef'])
            if not extracted['passed']or digest(spef)!=extracted['spef_sha256']:raise RuntimeError('SPEF changed after extraction')
            label=name+'_'+extracted['rc_corner'];work=out/label
            variables=dict(out=work,library_dirs=sorted({str(p.parent)for p in libraries}),
                timing_libraries=libraries,netlist=pnr/'routed.v',sdc=pnr/'routed.sdc',spef=spef,top=top,
                dual_clock=int(identity['scope']=='gemm'),cdc_helper=ROOT/'physical/tsmc7_constraints.tcl')
            body=''
            for key,value in variables.items():
                rendered='[list '+' '.join(q(v)for v in value)+']'if isinstance(value,list)else q(value)
                body+=f'set {key} {rendered}\n'
            body+=f'source {q(ROOT/"physical/tsmc7_sta.tcl")}\n'
            invoke('pt_shell',body,work,'timing',[work/n for n in('coverage.rpt','annotation.rpt',
                'check_timing.rpt','input_slew.rpt','global_timing.rpt','electrical.rpt','reset_pulse_pins.rpt','design.sdf')])
            raw=(work/'timing.log').read_text()
            paths=re.findall(r'^SIMD_TIMING (max|min) ([-+\d.eE]+) (\d+)$',raw,re.M)
            totals=timing_violation_totals((work/'global_timing.rpt').read_text())
            if len(paths)!=2 or set(totals)!={'max','min'}:raise RuntimeError('missing setup/hold measurements')
            reasons=[]
            for delay,slack,violated in paths:
                if float(slack)<0 or int(violated)or totals[delay]!=(0.0,0):reasons.append(delay+' timing violation')
            electrical=(work/'electrical.rpt').read_text()
            if '(VIOLATED)'in electrical:reasons.append('electrical violation')
            checked=(work/'check_timing.rpt').read_text()
            fixed_slew=set(re.findall(r'^SIMD_FIXED_INPUT_SLEW (\S+)$',(work/'input_slew.rpt').read_text(),re.M))
            timing_problems,fixed_input_ports=check_timing_problems(checked,fixed_slew)
            reasons+=timing_problems
            coverage=(work/'coverage.rpt').read_text()
            gray=(work/'gray_skew.rpt').read_text()if identity['scope']=='gemm'else''
            async_holds=set(re.findall(r'^SIMD_ASYNC_HOLD_PIN (\S+)$',gray,re.M))
            reset_assertions=set(re.findall(r'^SIMD_RESET_ASSERTION_PIN (\S+)$',gray,re.M))
            reset_pulses=set(re.findall(r'^SIMD_RESET_PULSE_PIN (\S+)$',(work/'reset_pulse_pins.rpt').read_text(),re.M))
            coverage_errors,explained=coverage_problems(coverage,async_holds,reset_assertions,reset_pulses);reasons+=coverage_errors
            if identity['scope']=='gemm':
                checks=re.findall(r'^SIMD_GRAY_SKEW (\S+) (wg|rg) (\d+) ([-+\d.eE]+) ([-+\d.eE]+)$',gray,re.M)
                if len(checks)!=16 or 'SIMD_GRAY_SKEW_VIOLATIONS 0'not in gray:
                    reasons.append('Gray bus skew audit is missing or failed')
                if len(re.findall(r'^SIMD_TOGGLE_SYNC \S+ [-+\d.eE]+$',gray,re.M))!=1:
                    reasons.append('Tile toggle synchronizer audit is missing')
                if any(float(span)>float(budget)for _,_,_,span,budget in checks):reasons.append('Gray bus arrival skew exceeds budget')
            annotation=(work/'annotation.rpt').read_text()
            reasons+=annotation_problems(annotation)
            result=dict(pvt=name,rc=extracted['rc_corner'],passed=not reasons,problems=reasons,
                explained_untested_checks=explained,
                fixed_input_slew_ports=fixed_input_ports,
                timing={delay:dict(wns_ns=float(slack),tns_ns=totals[delay][0],violated_endpoints=totals[delay][1])
                        for delay,slack,_ in paths},
                spef_sha256=extracted['spef_sha256'],log_sha256=digest(work/'timing.log'))
            write_json(work/'acceptance.json',result);results.append(result)
    required_scenarios=len(manifest['profile']['corners'])*len(required_rc)
    report=dict(passed=len(results)==required_scenarios and all(r['passed']for r in results),scenarios=results,
        required_scenarios=required_scenarios,
        physical_frequency_certified=False,rtl_sha256=identity['rtl_sha256'],routed_netlist_sha256=digest(pnr/'routed.v'))
    write_json(out/'acceptance.json',report)
    if not report['passed']:raise RuntimeError('Multi-corner STA failed; inspect '+str(out/'acceptance.json'))
    return report


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['libraries','synth','recover-synth','constraints','equiv','pnr','routed-equiv','extract','sta'],default='libraries')
    parser.add_argument('--out',type=Path,default=ROOT/'.build/tsmc7')
    parser.add_argument('--target',choices=['alu','pe','array','gemm'],default='gemm')
    parser.add_argument('--rows',type=int,choices=[1,2,8],default=8)
    parser.add_argument('--jobs',type=int,default=8)
    parser.add_argument('--streaming',action='store_true',help='map the actual array PE as a reusable component')
    parser.add_argument('--streaming-pe-pipeline',choices=STREAMING_PE_PIPELINES,default='baseline')
    parser.add_argument('--resume-from',choices=PNR_CHECKPOINTS,help='resume an authenticated saved PnR checkpoint')
    parser.add_argument('--route-optimizer',choices=ROUTE_OPTIMIZERS,default='route_opt',
                        help='post-route timing and electrical optimization engine')
    args=parser.parse_args();out=args.out.resolve();manifest=local_manifest()
    refs=libraries(manifest,out/'libraries')
    if args.streaming and(args.target!='pe'or args.rows!=1):raise ValueError('--streaming requires --target pe --rows 1')
    scope=out/(args.target+str(args.rows)+('_streaming'if args.streaming else''))
    if args.stage=='synth':
        synthesize(manifest,refs,scope/'synth',args.target,args.rows,args.jobs,args.streaming,args.streaming_pe_pipeline)
    elif (scope/'synth/build_identity.json').is_file():
        identity=json.loads((scope/'synth/build_identity.json').read_text())
        if identity.get('streaming_pe_pipeline','baseline')!=args.streaming_pe_pipeline:
            raise ValueError('physical checkpoint uses a different streaming PE pipeline')
    if args.stage=='recover-synth':recover_synthesis(manifest,refs,scope/'synth',args.jobs)
    if args.stage=='constraints':audit_constraints(manifest,refs,scope/'constraints',scope/'synth')
    if args.stage=='equiv':equivalent(manifest,refs,scope/'formal',scope/'synth')
    if args.resume_from and args.stage!='pnr':raise ValueError('--resume-from requires --stage pnr')
    if args.route_optimizer!='route_opt' and args.stage!='pnr':
        raise ValueError('--route-optimizer requires --stage pnr')
    if args.stage=='pnr':place_route(manifest,refs,scope/'pnr',scope/'synth',scope/'formal',args.jobs,args.resume_from,
                                    route_optimizer=args.route_optimizer)
    if args.stage=='extract':extract(manifest,scope/'extraction',scope/'pnr',args.jobs)
    if args.stage=='routed-equiv':equivalent(manifest,refs,scope/'routed_formal',scope/'synth',scope/'pnr/routed.v')
    if args.stage=='sta':timing(manifest,refs,scope/'sta',scope)
    print(json.dumps(dict(passed=True,stage=args.stage,ndm=refs['ndm'])))


if __name__=='__main__':main()
