"""Check real core PG connection and rejection of changed signal wiring."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'physical'))
from asap7_platform import profile
from run import tool
from prepare_core_power import signal_verilog
from reroute_checkpoint import checkpoint_exports_match


class CorePowerTest(unittest.TestCase):
    def run_case(self,mutate):
        tech=profile('TT')
        with tempfile.TemporaryDirectory()as directory:
            out=Path(directory)
            (out/'probe.v').write_text('''module CorePowerProbe(input clk,d,output [3:0] q);
DFFHQNx1_ASAP7_75t_R f0(.CLK(clk),.D(d),.QN(q[0]));
DFFHQNx1_ASAP7_75t_R f1(.CLK(clk),.D(d),.QN(q[1]));
DFFHQNx1_ASAP7_75t_R f2(.CLK(clk),.D(d),.QN(q[2]));
DFFHQNx1_ASAP7_75t_R f3(.CLK(clk),.D(d),.QN(q[3]));
endmodule
''')
            strategy=tech['root']/'openRoad/pdn/grid_strategy-M1-M2-M5-M6.tcl'
            (out/'pdn.tcl').write_text(strategy.read_text().split('define_pdn_grid -name {CORE_macro_grid_1}',1)[0])
            mutation='''rename pdngen original_pdngen
proc pdngen {args} {
 original_pdngen {*}$args
 set block [ord::get_db_block]
 [[$block findInst f1] findITerm D] connect [$block findNet clk]
}
'''if mutate else''
            (out/'probe.tcl').write_text(f'''read_lef {{{tech['tech_lef']}}}
read_lef {{{tech['cell_lef']}}}
read_liberty {{{tech['liberty']}}}
read_verilog {{{out/'probe.v'}}}
link_design CorePowerProbe
initialize_floorplan -die_area {{0 0 20 20}} -core_area {{2 2 18 18}} -site asap7sc7p5t
set block [ord::get_db_block]
set row [lindex [$block getRows] 0]
lassign [$row getOrigin] x y
foreach inst [$block getInsts] {{
 $inst setOrient [$row getOrient]
 $inst setLocation $x $y
 $inst setPlacementStatus PLACED
 incr x [[$inst getMaster] getWidth]
}}
set_dont_touch [get_cells f0]
write_verilog {{{out/'before.v'}}}
source {{{ROOT/'physical/core_power.tcl'}}}
{mutation}
simd_prepare_core_power {{{out/'pdn.tcl'}}} {{{ROOT/'physical/protected_power.tcl'}}} {{{out}}}
write_verilog {{{out/'after.v'}}}
if {{![[$block findInst f0] isDoNotTouch]}} {{error "protection lost"}}
foreach inst [$block getInsts] {{
 foreach pin [$inst getITerms] {{
  if {{[[$pin getMTerm] getSigType] in {{POWER GROUND}} && [$pin getNet] eq "NULL"}} {{error "disconnected supply"}}
 }}
}}
''')
            local=ROOT/'.deps/tools/openroad'
            env={**os.environ,'LD_LIBRARY_PATH':':'.join([str(local/'opt/or-tools/lib'),str(local/'usr/lib/x86_64-linux-gnu')])}
            result=subprocess.run([tool('openroad'),'-exit',str(out/'probe.tcl')],env=env,
                capture_output=True,text=True,timeout=90)
            text=result.stdout+result.stderr
            if mutate:
                self.assertNotEqual(result.returncode,0,text)
                self.assertIn('Core PG generation changed signal wiring, cells, placement or protection',text)
                self.assertNotIn('SIMD_CORE_GRID_CONNECTED_SIGNALS_PRESERVED',text)
            else:
                self.assertEqual(result.returncode,0,text)
                self.assertIn('SIMD_CORE_GRID_CONNECTED_SIGNALS_PRESERVED',text)
                self.assertIn('SIMD_PROTECTED_SUPPLY_PINS_CONNECTED 2',text)
                before=(out/'before.v').read_text();after=(out/'after.v').read_text()
                self.assertEqual(signal_verilog(before),signal_verilog(after))
                self.assertNotEqual(signal_verilog(before),signal_verilog(after.replace('.D(d)','.D(clk)',1)))
                self.assertFalse(checkpoint_exports_match(out/'before.v',out/'after.v'))
                self.assertTrue(checkpoint_exports_match(out/'before.v',out/'after.v',True))
                changed=out/'changed.v';changed.write_text(after.replace('.D(d)','.D(clk)',1))
                self.assertFalse(checkpoint_exports_match(out/'before.v',changed,True))

    def test_actual_grid_connects_protected_standard_cells(self):self.run_case(False)
    def test_signal_mutation_during_grid_generation_is_rejected(self):self.run_case(True)


if __name__=='__main__':unittest.main()
