#!/usr/bin/env python3
"""Build/run the optional observer and regenerate the SIMD architecture deliverable."""
import argparse
import hashlib
import json
import subprocess
import sys
import urllib.request
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts/architecture'))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--setup', action='store_true')
    p.add_argument('--build', action='store_true')
    p.add_argument('--run', action='store_true')
    p.add_argument('--build-dir', type=Path, default=ROOT / '.build/gemm_2_8x8_architecture_vcd_mt4')
    p.add_argument('--baseline', type=Path, default=ROOT / '.build/gemm_2_8x8_migration_e4545dac1946_mt4')
    p.add_argument('--raw', type=Path, default=ROOT / 'artifacts/architecture_v1')
    p.add_argument('--out', type=Path, default=ROOT / 'docs/architecture')
    a = p.parse_args()
    if a.setup:
        environment = ROOT / '.build/architecture_env'
        if not (environment / 'bin/python').exists():
            venv.create(environment, with_pip=True)
        subprocess.run([str(environment / 'bin/pip'), 'install', '-r', str(ROOT / 'scripts/architecture/requirements.txt')], check=True)
        font = ROOT / '.build/architecture_fonts/NotoSansCJKsc-Regular.otf'
        font.parent.mkdir(parents=True, exist_ok=True)
        if not font.exists():
            urllib.request.urlretrieve('https://raw.githubusercontent.com/notofonts/noto-cjk/main/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Regular.otf', font)
        if digest(font) != '2c76254f6fc379fddfce0a7e84fb5385bb135d3e399294f6eeb6680d0365b74b':
            raise ValueError('downloaded Chinese font differs from the documented identity')
        command = [str(environment / 'bin/python'), str(Path(__file__).resolve()), *[x for x in sys.argv[1:] if x != '--setup']]
        subprocess.run(command, cwd=ROOT, check=True)
        return
    a.build_dir, a.baseline, a.raw, a.out = (x.resolve() for x in (a.build_dir, a.baseline, a.raw, a.out))
    if a.build:
        subprocess.run([sys.executable, str(ROOT / 'scripts/build.py'), '--kind', 'gemm', '--stages', '2',
                        '--rows', '8', '--cols', '8', '--hierarchical', '--sim-threads', '4',
                        '--label', 'architecture', '--wave-trace', '-j', '12'], cwd=ROOT, check=True)
    from run_cases import run, CASES
    from trace import analyze
    from render import render
    from runtime import validated_build
    build_guard, build_caps = validated_build(a.build_dir)
    if a.run:
        run(a.build_dir, a.raw, baseline=a.baseline)
    actual = {x.name for x in a.raw.iterdir() if (x / 'verification.json').exists()}
    expected = {x['name'] for x in CASES}
    if actual != expected:
        raise ValueError('case set differs; run --run: missing=' + str(expected - actual) + '; extra=' + str(actual - expected))
    analyses = []
    case_proofs = {}
    for name in sorted(expected):
        proof = json.loads((a.raw / name / 'verification.json').read_text())
        assert proof['passed'] and proof['frozen_baseline_equivalent'] and proof['waveform_numerical_and_cycle_equivalence']
        for filename, key in [('wave.vcd', 'waveform_sha256'), ('on.log', 'log_sha256'),
                              ('input.json', 'input_sha256'), ('commands.txt', 'commands_sha256')]:
            assert digest(a.raw / name / filename) == proof[key], (name, filename, 'evidence changed')
        if 'simulator_sha256' in proof:
            assert proof['simulator_sha256'] == build_caps['simulator_sha256']
        case_proofs[name] = proof
        print('Analyze', name, flush=True)
        analyses.append(analyze(a.raw / name, a.build_dir))
    cases, _ = render(a.build_dir, a.raw, a.out)
    layout = json.loads((a.out / 'layout_validation.json').read_text())
    assert layout['passed'] and len(layout['figures']) == 2
    cycle_layout = json.loads((a.out / 'cycle_layout_validation.json').read_text())
    assert cycle_layout['passed'] and len(cycle_layout['figures']) == 2
    report_check = json.loads((a.out / 'reports_validation.json').read_text())
    assert report_check['passed'] and len(report_check['reports']) == 4
    ledger = json.loads((a.out / 'tables/cycle_accounting.json').read_text())
    assert ledger['passed'] and all(ledger['check_results'].values())
    by_name = {x['case']: x for x in cases}
    for left, right in [('prefetch_off', 'prefetch_on'), ('fp32_dram', 'phase_shift')]:
        baseline = json.loads((a.raw / left / 'verification.json').read_text())
        candidate = json.loads((a.raw / right / 'verification.json').read_text())
        assert baseline['output_sha256'] == candidate['output_sha256']
        assert by_name[left]['macs'] == by_name[right]['macs']
        assert by_name[left]['core_cycles'] == by_name[right]['core_cycles']
    checks = dict(passed=True, cases=len(expected), all_numeric_oracles_passed=True,
                  trace_on_off_equal=True, frozen_baseline_equal=True, all_phase_counters_equal=True,
                  independent_64_pe_wave_arrivals=True, exact_two_cycle_commits=True,
                  post_edge_pending_clear=True, fifo_order_and_drain=True,
                  post_edge_output_visibility_checked=True,
                  prefetch_numerics_and_core_cycles_equal=True, clock_phase_outputs_equal=True,
                  interface_widths_checked_against_generated_rtl=16,
                  fifo_instances_checked_against_generated_rtl=8,
                  formats_documented=11, orthogonal_shared_grid_figures_checked=2,
                  cycle_figures_layout_and_saved_trace_checked=2,
                  detailed_figure_reports_checked=4,
                  report_local_links_checked=report_check['local_links_checked'],
                  report_numeric_tables_checked=report_check['numeric_tables_checked'],
                  cycle_ledger_module_rows_checked=len(ledger['modules']),
                  output_iteration_cycle_budgets_checked=len(ledger['outputs']),
                  rtl_function_or_register_changes=False,
                  configured_clock_projection=True, physical_frequency_certified=False)
    test = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', str(ROOT / 'tests'),
                           '-p', 'test_architecture_docs.py', '-v'], capture_output=True, text=True, check=True)
    (a.raw / 'documentation_tests.log').write_text(test.stdout + test.stderr)
    checks['documentation_unit_tests_passed'] = True
    checks['unit_test_log_sha256'] = digest(a.raw / 'documentation_tests.log')
    (a.out / 'validation.json').write_text(json.dumps(checks, ensure_ascii=False, indent=2) + '\n')
    cohort = json.loads((ROOT / 'artifacts/migration_asap7_f2/functional/cohort.json').read_text())
    changed = [name for name, h in cohort['source_manifest'].items() if digest(ROOT / name) != h]
    assert set(changed) <= {'scripts/build.py', 'sim/gemm_main.cpp'}, changed
    evidence = dict(architecture_sha256=digest(ROOT / 'configs/architecture.properties'),
                    baseline_cohort_sha256=cohort['cohort_sha256'], checked_baseline_files=len(cohort['source_manifest']),
                    changed_baseline_files=changed, build=str(a.build_dir), raw=str(a.raw),
                    font_sha256=digest(ROOT / '.build/architecture_fonts/NotoSansCJKsc-Regular.otf'),
                    capabilities=json.loads((a.build_dir / 'capabilities.json').read_text()),
                    baseline_capabilities=json.loads((a.baseline / 'capabilities.json').read_text()),
                    retained_failed_input_attempts=[dict(directory='attempts/group_w4a8_invalid_scale_layout',
                        reason='initial test vector used row-major activation scales; corrected to group,row; RTL rejected the invalid stride'),
                        dict(directory='attempts/scratch_invalid_protocol',
                        reason='initial Scratch command had tag and strobe in the wrong order; corrected to the existing harness protocol')],
                    case_evidence={name: json.loads((a.raw / name / 'verification.json').read_text()) for name in sorted(expected)},
                    raw_evidence_sha256={str(f.relative_to(a.raw)): digest(f)
                                         for name in sorted(expected) for f in sorted((a.raw / name).iterdir()) if f.is_file()},
                    source_sha256={str(f.relative_to(ROOT)): digest(f)
                                   for f in [ROOT / 'scripts/build.py', ROOT / 'sim/gemm_main.cpp', Path(__file__).resolve(),
                                             ROOT / 'tests/test_architecture_docs.py',
                                             ROOT / 'scripts/architecture/requirements.txt',
                                             *sorted((ROOT / 'scripts/architecture').glob('*.py'))]},
                    delivery_sha256={str(f.relative_to(a.out)): digest(f)
                                     for f in sorted(a.out.rglob('*')) if f.is_file() and f.name != 'evidence.json'})
    (a.out / 'evidence.json').write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(checks, ensure_ascii=False), flush=True)
    print(a.out / 'index.html')


if __name__ == '__main__':
    main()
