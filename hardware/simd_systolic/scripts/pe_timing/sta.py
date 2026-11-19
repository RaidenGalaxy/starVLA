"""Pre-layout PrimeTime and SDF export for the authenticated streaming PE."""
from concurrent.futures import ThreadPoolExecutor
import json
import re

from synopsys import invoke, q, require_equivalence, require_stage
from simd_eval.technology import authenticate, digest, local_manifest


def qualify(snapshot, array_inputs):
    require_stage(snapshot / 'synthesis.json')
    require_equivalence(snapshot.parent / 'formal', snapshot)
    identity = json.loads((snapshot / 'build_identity.json').read_text())
    if identity['scope'] != 'pe' or not identity.get('streaming_pe'):
        raise ValueError('A synthesized streaming PE is required')
    for name in ('SimdPE.sv', 'SimdAlu.sv', 'SimdFpF2.sv', 'SimdFpF2Core.sv'):
        if digest(snapshot / 'inputs' / name) != digest(array_inputs / name):
            raise ValueError(f'Streaming PE differs from the array RTL: {name}')
    return identity


def run_corner(snapshot, directory, corner, library, period_ps=1000):
    netlist, constraints = snapshot / 'synth.v', snapshot / 'design.sdc'
    sdf, paths = directory / 'design.sdf', directory / 'paths.rpt'
    clock_override = ''
    if period_ps != 1000:
        # Re-creating the clock can drop clock-related constraints. Build an
        # equivalent SDC with only its period and waveform changed.
        source = constraints.read_text()
        source, count = re.subn(r'(-name core\s+-period\s+)1\s+-waveform\s+\{0 0\.5\}',
                               rf'\g<1>{period_ps/1000:g} -waveform {{0 {period_ps/2000:g}}}', source)
        if count != 1:
            raise ValueError('Could not uniquely replace the core clock')
        directory.mkdir(parents=True, exist_ok=True)
        constraints = directory / 'diagnostic.sdc'
        constraints.write_text(source)
    tcl = f'''
set_app_var link_path [list * {q(library)}]
read_verilog {q(netlist)}
if {{![link_design SimdPE]}} {{error "Could not link streaming PE"}}
set_units -time ns -capacitance pF
read_sdc {q(constraints)}
{clock_override}
set_wire_load_model -name ZeroWireload [current_design]
update_timing -full
redirect -file {q(paths)} {{
  report_timing -delay_type max -max_paths 20 -nets -input_pins -significant_digits 6
  report_timing -delay_type min -max_paths 20 -nets -input_pins -significant_digits 6
}}
redirect -file {q(directory / 'timing_checks.rpt')} {{check_timing -verbose}}
redirect -file {q(directory / 'global_timing.rpt')} {{report_global_timing -significant_digits 6}}
foreach mode {{max min}} {{
  set path [get_timing_paths -delay_type $mode -max_paths 1]
  if {{[sizeof_collection $path] != 1}} {{error "Missing timing path"}}
  puts "PE_SLACK $mode [get_attribute $path slack]"
}}
write_sdf -significant_digits 6 {q(sdf)}
'''
    invoke('pt_shell', tcl, directory, 'sta', [sdf, paths, directory / 'global_timing.rpt'])
    slack = dict(re.findall(r'^PE_SLACK (max|min) (\S+)', (directory / 'sta.log').read_text(), re.M))
    return dict(corner=corner, period_ps=period_ps, setup_ps=float(slack['max'])*1000,
                hold_ps=float(slack['min'])*1000, library_sha256=digest(library),
                sdf_sha256=digest(sdf), netlist_sha256=digest(netlist),
                constraints_sha256=digest(constraints), paths_sha256=digest(paths),
                sdf=str(sdf), paths=str(paths))


def sweep(snapshot, out, jobs):
    manifest = local_manifest()
    corners = [(c['name'], authenticate(manifest['standard_cells']['corners'][c['name']]['db']))
               for c in manifest['profile']['corners']]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(lambda c: run_corner(snapshot, out / c[0], *c), corners))


def targeted_paths(snapshot, directory, corner, probes, by_format):
    """Report ordered pin paths to the same lane-0 endpoints shown in the viewer."""
    manifest = local_manifest()
    library = authenticate(manifest['standard_cells']['corners'][corner]['db'])
    report = directory / 'module_paths.rpt'
    sections = []
    for fmt, branches in by_format.items():
        for stage in ('s1','s2'):
            endpoints = []
            for _, alias in branches[stage+'_d']['bits']:
                pin = probes[alias]
                endpoints.append((pin['scope']+'.'+pin['expression']).removeprefix('tb.dut.').replace('.','/'))
            sections.append((f'{fmt} {stage.upper()} D', endpoints))
    for label, aliases in [('S1 control D',['valid0_D']), ('S2 control D',['valid1_D']),
                           ('Context 0 write D',['write0_D']), ('Context 0 pending D',['pending0_D'])]:
        pins = [probes[a] for a in aliases]
        sections.append((label,[(pin['scope']+'.'+pin['expression']).removeprefix('tb.dut.').replace('.','/')
                                for pin in pins]))
    query = ''
    for title, pins in sections:
        collection = '[list '+ ' '.join(q(pin) for pin in pins)+']'
        query += f'''
set pins [get_pins {collection}]
if {{[sizeof_collection $pins] != {len(pins)}}} {{error "Mapped probe pins did not resolve"}}
puts {q(title)}
report_timing -to $pins -delay_type max -max_paths 3 -nets -input_pins -significant_digits 6
report_timing -to $pins -delay_type min -max_paths 3 -nets -input_pins -significant_digits 6
'''
    tcl = f'''
set_app_var link_path [list * {q(library)}]
read_verilog {q(snapshot/'synth.v')}
if {{![link_design SimdPE]}} {{error "Cannot link mapped PE"}}
set_units -time ns -capacitance pF
read_sdc {q(snapshot/'design.sdc')}
set_wire_load_model -name ZeroWireload [current_design]
update_timing -full
redirect -file {q(report)} {{
{query}
}}
'''
    invoke('pt_shell', tcl, directory, 'probe_paths', [report])
    return report
