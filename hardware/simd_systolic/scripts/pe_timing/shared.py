"""Map the shared arithmetic register cuts to physical pins."""
import html
import json
import re

from . import sta
from .probes import index, retimed_fp_register
from simd_eval.technology import digest


def resolve(netlist, formats):
    _, instances = index(netlist)
    alu_ref = instances['SimdPE']['alu'][0]
    alu = instances[alu_ref]
    products = {name:ref for name,(ref,_) in alu.items() if ref.startswith('SimdSharedProduct')}
    sums = {name:ref for name,(ref,_) in alu.items() if ref.startswith('SimdSharedAccumulate')}
    floats = {name:ref for name,(ref,_) in alu.items() if ref.startswith('SimdSharedFp32')}
    count = 18 if 'I64' in formats else 16
    if (len(products),len(sums),len(floats))!=(count,16,16):
        raise ValueError('Mapped shared-arithmetic inventory disagrees with the compute formats')
    if any('SimdFpF2' in ref for ref,_ in alu.values()):
        raise ValueError('Unexpected independent floating-point arithmetic')

    def registers(scope, ref, predicate):
        return [f'{scope}{cell}/D' for cell,(_,pins) in instances[ref].items()
                if {'D','Q','CP'} <= pins.keys() and predicate(cell)]

    endpoints = {
        'S1_shared': [pin for cell,ref in sums.items()
                      for pin in registers(f'alu/{cell}/',ref,lambda _: True)],
        'S1_fp_metadata': [pin for cell,ref in floats.items()
                           for pin in registers(f'alu/{cell}/',ref,lambda name: '_q_reg' in name)],
        'S2_int': registers('alu/',alu_ref,lambda name: re.match(r'lanes_(?:\d+_)?1_reg(?:_|$)',name)),
        'S2_fp': [pin for cell,ref in floats.items()
                  for pin in registers(f'alu/{cell}/',ref,lambda name: name.startswith(('result_reg','flags_reg'))
                                       or retimed_fp_register(name))],
        'E2_writeback': registers('', 'SimdPE', lambda name: re.match(r'(accum|flags)_\d+_reg', name)),
        'status_ports': [f'io_out_bits_{port}[{bit}]' for port,width in (('flags',5),('overflow',16))
                         for bit in range(width)],
    }
    if any(not pins for pins in endpoints.values()):
        raise ValueError('Could not resolve every shared arithmetic cut to mapped registers')
    e2_metadata = registers('alu/', alu_ref, lambda name: re.match(
        r'(q_(acc|ctx|fmt|mask)|valid_1|fpFlagEnable|integerFormat|integer|illegal|convert)_reg(?:_|$)', name))
    def launch(pins):
        return [pin.removesuffix('/D') for pin in pins]

    e2_cells = launch(endpoints['S2_int']+endpoints['S2_fp']+e2_metadata)
    e3 = registers('alu/',alu_ref,lambda name: name.startswith(('e3Result_', 'e3WriteSelect_','valid_2_reg')))
    if e3:
        state=endpoints.pop('E2_writeback')
        s1=endpoints['S1_shared']+endpoints['S1_fp_metadata']
        state_launch=registers('', 'SimdPE',lambda name: re.match(r'(accum|initialized|pending)_\d+_reg',name))
        endpoints.update(S3_fp=e3,S3_int=e3,S3_control=e3,S4_writeback=state,E4_feedback=s1)
        return dict(products=products,accumulators=sums,fp=floats,endpoints=endpoints,
                    startpoints=dict(
                        S3_fp=launch(endpoints['S2_fp']),S3_int=launch(endpoints['S2_int']),
                        S3_control=launch(e2_metadata),S4_writeback=launch(e3),
                        E4_feedback=launch(state_launch)))
    return dict(products=products,accumulators=sums,fp=floats,endpoints=endpoints,
                startpoints={'E2_writeback': e2_cells})


def report(snapshot, out, identity, jobs, reuse_sta):
    netlist = snapshot/'synth.v'
    probes = resolve(netlist, identity['formats'])
    sta_out = out/'sta'
    summary = sta_out/'summary.json'
    if reuse_sta:
        corners = json.loads(summary.read_text())
        if any(corner['netlist_sha256']!=digest(netlist) or set(corner['stages'])!=set(probes['endpoints'])
               for corner in corners):
            raise ValueError('Stage reports belong to another mapped PE')
    else:
        corners = sta.sweep(snapshot,sta_out,jobs,probes['endpoints'],probes['startpoints'])
        summary.write_text(json.dumps(corners,indent=2)+'\n')
    data = dict(evidence_level='prelayout_sta',physical_frequency_certified=False,
                rtl_sha256=identity['rtl_sha256'],netlist_sha256=digest(netlist),
                compute_formats=identity['formats'],probes=probes,corners=corners)
    (out/'shared_timing.json').write_text(json.dumps(data,indent=2)+'\n')
    rows = []
    for corner in corners:
        name = corner['corner']
        for stage,mode in corner['stages'].items():
            path = f'sta/{name}/{stage}.rpt'
            values = [mode[check][field] for check in ('setup','hold') for field in ('wns_ps','tns_ps')]
            rows.append(f'<tr><td>{html.escape(name)}</td><td><a href="{path}">{stage}</a></td>'+
                        ''.join(f'<td>{value:.2f}</td>' for value in values)+'</tr>')
    formats = html.escape(', '.join(data['compute_formats']))
    (out/'index.html').write_text(
        '<!doctype html><meta charset="utf-8"><title>Shared PE timing</title>'
        '<style>body{font:16px system-ui;margin:2rem}table{border-collapse:collapse}'
        'th,td{padding:.45rem .85rem;border-bottom:1px solid #ccc;text-align:right}'
        'td:first-child,td:nth-child(2){text-align:left}</style>'
        '<h1>Shared INT/FP PE timing</h1>'
        f'<p>{formats}. N7 pre-layout STA, 1 ns clock, ZeroWireload. All slack values are in ps.</p>'
        '<table><thead><tr><th>Corner<th>Register group<th>Setup WNS<th>Setup TNS'
        '<th>Hold WNS<th>Hold TNS</tr></thead><tbody>'+''.join(rows)+'</tbody></table>'
        '<p><a href="shared_timing.json">Mapped probes and report data</a></p>')
    return out/'index.html'
