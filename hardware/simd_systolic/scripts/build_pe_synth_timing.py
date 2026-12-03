#!/usr/bin/env python3
"""Generate linked pre-layout N7 timing views from the synthesized streaming PE."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import re
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'physical'),str(ROOT/'python')]
from synopsys import require_stage, write_json
from simd_eval.technology import authenticate, digest, local_manifest
from pe_timing import sta, sim, structure, diagram_evidence, shared
from pe_timing.measure import Wave, analyze, parse_violations, verify_pin_transitions, verify_pair_report
from pe_timing.probes import index, resolve


def audit_sdf(directory, source, wave, cases, column):
    log = directory/'annotation.log'
    annotation = log.read_text()
    if ('SDF annotation completed' not in annotation or 'Total errors: 0' not in annotation
            or 'SDF annotation aborted' in annotation):
        raise ValueError(f'SDF annotation failed: {log}')
    warnings = Counter(re.findall(r'Warning-\[([^\]]+)\]',annotation))
    if set(warnings) - {'SDFCOM_SWC','SDFCOM_NL'}:
        raise ValueError(f'Unreviewed SDF warnings: {warnings}')
    reported = re.search(r'Total warnings:\s*(\d+)',annotation)
    if int(reported[1]) != sum(warnings.values()):
        raise ValueError('SDF warning inventory is incomplete')
    # Positive control: match a known FF arc, plus its explicitly annotated
    # zero-delay Q-to-D net. Detect an accidentally delay-free simulation.
    selected = False
    wire = None
    expected = None
    with source.open() as stream:
        for line in stream:
            if '(INTERCONNECT alu/valid_0_reg/Q alu/valid_1_reg/D ' in line:
                wire = line.strip()
            elif '(INSTANCE alu/valid_0_reg)' in line:
                selected = True
            elif selected and 'C==1\'b0' in line and 'IOPATH (posedge CP) Q' in line:
                triplet = re.search(r'\(IOPATH \(posedge CP\) Q \(([^)]+)\)',line)[1].split(':')
                expected = float(triplet[-1 if column=='MAXIMUM' else 0])*1000
                break
    first = wave.edges[cases[0]['transactions'][0]['accept']-1]
    actual = next(t for t,v in wave.changes('valid0_Q',first,first+100000) if v=='1')/1000-first/1000
    arrivals = wave.changes('valid1_D',first,first+100000)
    if expected is None or wire is None or abs(expected-actual)>1 or actual <= 0:
        raise ValueError('Known register clock-to-Q does not match the SDF')
    if not any(v=='1' and t==first+round(actual*1000) for t,v in arrivals):
        raise ValueError('Known zero-wire SDF arc did not match the receiver arrival')
    return dict(annotation_errors=0, annotation_warnings=dict(warnings), annotation_sha256=digest(log),
                calibrated_arc='alu/valid_0_reg CP → Q', sdf_clock_to_q_ps=expected,
                observed_clock_to_q_ps=actual, interconnect_sdf=wire)


def arithmetic_summary(report):
    transactions = [t for case in report for t in case['transactions']]
    gates = [row for t in transactions for row in t['rows'] if row['kind']=='gate_window'
             and 'masked_lane' not in row['flags']]
    return dict(product_checks=dict(Counter(t['product_check']['status'] for t in transactions)),
                gates_measured=sorted({r['id'] for r in gates if r['delay_ps'] is not None}),
                gate_samples=dict(Counter(str(r['gate_match']) for r in gates)))


def covers_format_endpoints(path, families):
    if not path.is_file():
        return False
    sections = set(path.read_text().splitlines())
    return all(f'{fmt} S{stage} D' in sections for fmt in families for stage in (1,2))


def package(out, cases, taps, families, groups, corners, stages, netlist_path, model, source_root):
    func = out/'waveforms_cycle'/'functional'/'wave.vcd'
    reference_wave = Wave(func,taps)
    reference = analyze(reference_wave,families,cases,1000,[],groups)
    baseline = arithmetic_summary(reference)
    if (any(not t['numeric_match'] for c in reference for t in c['transactions'])
        or any(not c['state_match'] for c in reference)
        or baseline['product_checks'].get('mismatch')
        or set(baseline['gate_samples']) != {'True'}):
        raise ValueError(f'Functional gate-level arithmetic reference failed: {baseline}')
    directory = out/'deliverables'
    directory.mkdir(parents=True,exist_ok=True)
    runs = []
    for corner,column,role in stages:
        workspace = out/'waveforms_cycle'/corner
        build = out/'vcs_builds_cycle'/corner
        timing = next(t for t in corners if t['corner']==corner)
        sdf = Path(timing['sdf'])
        path = out/'sta'/corner/'module_paths.rpt'
        require_stage(path.parent/'probe_paths.json')
        if not covers_format_endpoints(path,families):
            raise ValueError(f'PrimeTime endpoint report needs regeneration: {path}')
        if any(digest(p)!=timing[key] for p,key in [(sdf,'sdf_sha256'),(netlist_path,'netlist_sha256')]):
            raise ValueError('STA source or SDF changed')
        wavepath = workspace/'wave.vcd'
        wave = Wave(wavepath,taps)
        log = workspace/'run.log'
        if 'PE_TIMING_COMPLETE' not in log.read_text():
            raise ValueError('VCS run did not complete')
        violations = parse_violations(log.read_text())
        if any(x['time_ps'] is None for x in violations):
            raise ValueError('A timing violation lacked a trace timestamp')
        proof=audit_sdf(build,sdf,wave,cases,column)
        report=analyze(wave,families,cases,timing['period_ps'],violations,groups,reference_wave,taps)
        output = dict(
            schema_version=3,evidence_level='prelayout_sdf',process='tsmc7',wire_model='ZeroWireload',
            variant='streaming_pe', **timing, role=role, delay_column=column, cases=report,
            waveform=f'../waveforms_cycle/{corner}/wave.vcd', module_paths=f'../sta/{corner}/module_paths.rpt',
            json=f'{corner}.json', dynamic_violation_count=len(violations), timing_violations=violations,
            model_sha256=digest(model), waveform_sha256=digest(wavepath), module_paths_sha256=digest(path),
            run_log_sha256=digest(log), simulator_sha256=digest(build/'simv'),
            stimulus_sha256=digest(out/'vectors.txt'), **proof)
        output['arithmetic'] = {**arithmetic_summary(report),
                                **verify_pin_transitions(wave,report,groups,require_positive=True)}
        output['dual_injection'] = verify_pair_report(report,timing['period_ps'])
        write_json(directory/f'{corner}.json',output)
        runs.append({k:v for k,v in output.items() if k not in ('timing_violations',)})
        checks=[t for c in report for t in c['transactions']]
        print(corner, 'numeric',sum(t['numeric_match'] for t in checks),'/',len(checks),
              'state',sum(c['state_match'] for c in report),'/',len(report),
              'timing violations',len(violations),flush=True)
    template=ROOT/'scripts/pe_timing/viewer.html'
    diagram = diagram_evidence.snapshot(source_root,netlist_path,model,groups)
    page=template.read_text().replace('__DATA__',json.dumps(dict(runs=runs,probes=taps,groups=groups,diagram=diagram),ensure_ascii=False)
                                       .replace('<','\\u003c')).replace('__SCRIPT__',template.with_suffix('.js').read_text())
    (directory/'index.html').write_text(page)
    write_json(directory/'module_probes.json',dict(taps=taps,by_format=families))
    write_json(directory/'architecture_evidence.json',diagram)
    write_json(directory/'arithmetic_structure.json',dict(
        schema_version=1, lane=0, netlist_sha256=digest(netlist_path), model_sha256=digest(model),
        groups=groups))
    write_json(directory/'verification.json',dict(
        netlist_sha256=digest(netlist_path), evidence_level='prelayout_sdf', physical_signoff=False,
        sta_corners=corners,slow_period_policy='retain_1ns_when_any_hold_violation',
        functional_arithmetic={**baseline, 'waveform_sha256':digest(func)},
        invalid_net_and_pin_rejected=True,
        runs=[{**{k:r[k] for k in ('corner','setup_ps','hold_ps','delay_column','dynamic_violation_count',
                                     'annotation_errors','annotation_warnings','observed_clock_to_q_ps','arithmetic','dual_injection')},
               'transactions':sum(len(c['transactions']) for c in r['cases']),
               'numeric_matches':sum(t['numeric_match'] for c in r['cases'] for t in c['transactions']),
               'state_matches':sum(c['state_match'] for c in r['cases'])} for r in runs]))
    return directory


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot',type=Path,default=ROOT/'.build/tsmc7/pe1_streaming/synth')
    parser.add_argument('--array-inputs',type=Path,default=ROOT/'.build/gemm_2_8x8_timeline_stage_pe_vcd/inputs')
    parser.add_argument('--out',type=Path,default=ROOT/'artifacts/pe_synth_timing')
    parser.add_argument('--jobs',type=int,default=3)
    parser.add_argument('--source-root',type=Path,default=ROOT,
                        help='legacy source snapshot for the independent-path waveform viewer')
    parser.add_argument('--reuse-sta',action='store_true')
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument('--render-only',action='store_true')
    phase.add_argument('--replay-only',action='store_true')
    args=parser.parse_args()
    snapshot,out=args.snapshot.resolve(),args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    identity=sta.qualify(snapshot,args.array_inputs)
    if (snapshot/'inputs/SharedArithmetic.sv').is_file():
        if args.replay_only:
            raise ValueError('Use the GEMM gate-level flow for shared arithmetic SDF replay')
        print(shared.report(snapshot,out,identity,args.jobs,args.reuse_sta or args.render_only))
        return
    netlist=snapshot/'synth.v'
    manifest=local_manifest()
    model=authenticate(manifest['standard_cells']['views']['vlg'][manifest['profile']['family']+'.v'])
    indexed = index(netlist)
    taps,families=resolve(netlist, indexed)
    source_root=args.source_root.resolve()
    groups = structure.extract(source_root, indexed, model, taps)
    structure.rtl_details(source_root, groups, indexed, families, taps)
    sta_output=out/'sta'
    if args.reuse_sta or args.render_only:
        corners=json.loads((sta_output/'summary.json').read_text())
    else:
        corners=sta.sweep(snapshot,sta_output,args.jobs)
        write_json(sta_output/'summary.json',corners)
    for corner in corners:
        sdf=Path(corner['sdf'])
        if (corner['netlist_sha256']!=digest(netlist) or corner['constraints_sha256']!=digest(snapshot/'design.sdc')
                or digest(sdf)!=corner['sdf_sha256']):
            raise ValueError('Saved STA evidence no longer matches the authenticated netlist')
    stages = [('tt25','MAXIMUM','typical'),
              (min(corners,key=lambda c:c['setup_ps'])['corner'],'MAXIMUM','worst_setup'),
              (min(corners,key=lambda c:c['hold_ps'])['corner'],'MINIMUM','worst_hold')]
    if len({x[0] for x in stages}) != 3:
        raise ValueError('Corner roles overlap; assign unique scenario names before replay')
    vectors,cases=sim.write_stimulus(out)
    write_json(out/'cases.json',cases)
    write_json(out/'identity.json',dict(rtl_sha256=identity['rtl_sha256'],
                                       architecture_sha256=identity['architecture_sha256']))
    if not args.render_only:
        def replay(item):
            corner,column,role=item
            work=sta_output/corner
            if (not args.reuse_sta or not (work/'probe_paths.json').is_file()
                    or not covers_format_endpoints(work/'module_paths.rpt',families)):
                sta.targeted_paths(snapshot,work,corner,taps,families)
            runner=sim.build(out/'vcs_builds_cycle'/corner,netlist,model,taps,work/'design.sdf',column)
            sim.run(runner,out/'waveforms_cycle'/corner,vectors,1000)
            if role == 'typical':
                sim.run(runner,out/'waveforms_cycle'/'functional',vectors,1000,baseline=True)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(replay,stages))
    if not args.replay_only:
        print(package(out,cases,taps,families,groups,corners,stages,netlist,model,source_root))


if __name__=='__main__':
    main()
