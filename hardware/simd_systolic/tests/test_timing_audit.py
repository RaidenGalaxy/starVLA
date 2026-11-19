"""Reject incomplete coverage evidence and broad timing exceptions."""
import sys
import unittest
from decimal import Decimal
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'physical'))
from timing_audit import (annotation_problems,check_timing_problems,coverage_problems,
                          spef_header_problems,starrc_warning_problems,spef_network_counts,
                          timing_violation_totals)
from pg_audit import audit,marker_sha256,signatures


class MacroPowerAuditTests(unittest.TestCase):
    def test_only_the_verified_macro_geometry_is_explained(self):
        report="""Error type:      insufficient space between two same-net metal-shapes
Violated rule:   Color-Based-Span-Spacing-Rules
Layer:           M3
Minimal spacing: 0.9
Actual  spacing: 0.1(west - east)
Spacing box:     {20.2 30.2} {20.3 30.8}
Shape #1:        box = {20.1 30.2} {20.2 30.8}
                 net = VDD
Shape #2:        box = {20.3 30.2} {20.4 30.8}
                 net = VDD
"""
        macro = dict(bank=tuple(map(Decimal, ('20','30','21','31'))))
        _, signatures_by_macro = signatures(report, macro)
        digest = marker_sha256(signatures_by_macro['bank'])
        self.assertEqual(audit(report, macro, 1, 1, digest)['unexplained_count'], 0)
        for changed in (report.replace('0.9','0.8'), report.replace('M3','M4'),
                        report.replace('20.4','21.4')):
            self.assertEqual(audit(changed, macro, 1, 1, digest)['unexplained_count'], 1)
        self.assertEqual(audit(report, macro, 2, 1, digest)['unexplained_count'], 1)


class ExtractionIdentityTests(unittest.TestCase):
    def test_primetime_reports_unannotated_nets_in_the_table(self):
        internal='  - Pin to pin nets | 3 | 0 | 0 | 3 | 0 |\n'
        boundary='  - Pin to pin nets | 2 | 0 | 0 | 2 | 0 |\n'
        self.assertEqual(annotation_problems(internal+boundary),[])
        self.assertTrue(annotation_problems(internal+boundary.replace('2 | 0 |\n','1 | 1 |\n')))
        self.assertTrue(annotation_problems(internal))

    def test_capacitance_only_export_does_not_qualify_as_a_resistive_network(self):
        raw='*D_NET *1 0.01\n*CAP\n1 *1:0 0.01\n*END\n'
        self.assertFalse(all(spef_network_counts(raw.splitlines()).values()))
        raw='*D_NET *1 0.01\n*CONN\n*N *1:0 *C 1 2\n*P clk I\n*I u/CP I\n*CAP\n1 *1:0 0.01\n*RES\n1 clk u/CP 1.25\n*END\n'
        self.assertEqual(spef_network_counts(raw.splitlines()),dict(nets=1,resistors=1,pin_connections=2))

    def test_equivalent_capacitance_units_and_actual_temperature(self):
        raw='*SPEF "IEEE 1481-1999"\n*T_UNIT 1.0 NS\n*C_UNIT 1000.0 FF\n// OPERATING_TEMPERATURE -40\n// GLOBAL_TEMPERATURE 25\n'
        self.assertEqual(spef_header_problems(raw,-40),[])
        self.assertEqual(spef_header_problems(raw.replace('1000.0 FF','1 PF'),-40),[])
        for changed in (raw.replace('1000.0 FF','1 FF'),raw.replace('1.0 NS','1.0 PS'),raw.replace('TEMPERATURE -40','TEMPERATURE 25'),raw.replace('// OPERATING_TEMPERATURE -40\n','')):
            self.assertTrue(spef_header_problems(changed,-40))

    def test_ignored_settings_geometry_and_unknown_warnings_fail(self):
        advisory="WARNING: Running in single corner mode\n         affects runtime. (SX-3552)\nDone\n"
        self.assertEqual(starrc_warning_problems(advisory),[])
        mask='WARNING: Layer "M2_mask1" has no connections. (SX-1851)\n'
        self.assertEqual(starrc_warning_problems(advisory+mask),[])
        self.assertTrue(starrc_warning_problems(advisory+mask.replace('M2_mask1','M2')))
        for warning in ('WARNING: Ignoring operating_temperature\n         use corner file. (SX-0362)\n',
                        'WARNING: Polygon without MASK info (SX-3931)\n',
                        'WARNING: Found vias with no connection (SX-0959)\n',
                        'WARNING: Unrecognized extraction assumption\n'):
            self.assertTrue(starrc_warning_problems(advisory+warning))


class TimingCoverageTests(unittest.TestCase):
    def test_only_ports_with_explicit_slew_explain_the_driver_warning(self):
        raw=('Warning: There are 2 ports with parasitics but with no driving cell.\n\n'
             'Ports\n------\nclock\ndata[0]\n\nInformation: Checking \'no_clock\'.\n')
        ports={'clock','data[0]'}
        self.assertEqual(check_timing_problems(raw,ports),([],['clock','data[0]']))
        self.assertTrue(check_timing_problems(raw,{'clock'})[0])
        self.assertTrue(check_timing_problems(raw+'Warning: missing clocks\n',ports)[0])

    def test_tns_uses_the_measured_global_totals(self):
        raw='No setup violations found.\n\nHold violations\n-------\nWNS  -0.025 -0.025\nTNS  -1.53 -1.53\nNUM  118 118\n-------\n\n'
        self.assertEqual(timing_violation_totals(raw),{'max':(0.0,0),'min':(-1.53,118)})

    def report(self,detail,total=1,met=0,violated=0,untested=1):
        return f'setup {total} {met} (0%) {violated} (0%) {untested} (100%)\n'+detail

    def test_missing_details_or_changed_denominator_fails(self):
        for raw in('',self.report(''),self.report('ff/D CP setup untested constant_disabled',total=2)):
            self.assertTrue(coverage_problems(raw)[0])

    def test_both_primetime_column_formats_preserve_explanations(self):
        for detail in('ff/D CP setup untested constant_disabled','ff/D CP(rise) core setup untested constant_disabled'):
            problems,explained=coverage_problems(self.report(detail))
            self.assertEqual(problems,[])
            self.assertEqual(explained,[dict(pin='ff/D',check='setup',reason='constant_disabled')])

    def test_false_path_exceptions_do_not_hide_functional_paths(self):
        for pin,kind,allowed in(('fifo/wg1_reg[0]/D','hold',True),
                                 ('fifo/wg1_reg[0]/D','setup',False),
                                 ('resetSync/first_reg/RN','recovery',True),
                                 ('resetSync/first_reg/RN(fall)','recovery',True),
                                 ('resetSync/first_reg/D','setup',False),
                                 ('controller/state_reg/D','hold',False)):
            raw=self.report(f'{pin} CP {kind} untested false_paths').replace('setup 1',kind+' 1')
            problems,_=coverage_problems(raw,
                async_holds={'fifo/wg1_reg[0]/D'},reset_assertions={'resetSync/first_reg/RN'})
            self.assertEqual(not problems,allowed,(pin,kind))
        self.assertTrue(coverage_problems(self.report('fifo/wg1_reg[0]/D CP hold untested false_paths').replace('setup 1','hold 1'))[0])

    def test_violated_checks_and_unknown_reasons_fail(self):
        self.assertTrue(coverage_problems(self.report('ff/D CP setup untested no_clock'))[0])
        self.assertTrue(coverage_problems(self.report('',met=0,violated=1,untested=0))[0])

    def test_conditional_checks_keep_their_type_and_require_explicit_reset_pins(self):
        raw='min_pulse_width 1 0 (0%) 0 (0%) 1 (100%)\nff/CD(high) - - min_pulse_width sdf_cond(CP_D_SDFCHK) untested no_clock\n'
        self.assertTrue(coverage_problems(raw)[0])
        problems,explained=coverage_problems(raw,reset_pulses={'ff/CD'})
        self.assertEqual(problems,[])
        self.assertEqual(explained[0]['required_dynamic_check'],'reset_pulse_width_sdf')
        self.assertTrue(coverage_problems(raw.replace('ff/CD(high)','ff/CP(high)'),reset_pulses={'ff/CD'})[0])


if __name__=='__main__':unittest.main()
