"""A route recovery snapshot must retain clocks, data, placement and PG."""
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


class CheckpointStateTest(unittest.TestCase):
    def test_actual_database_mutations_are_visible_and_wire_objects_are_separate(self):
        tech=profile('TT')
        with tempfile.TemporaryDirectory()as directory:
            out=Path(directory)
            (out/'probe.v').write_text('''module StateProbe(input clk,d,output q);
wire internal;
DFFHQNx1_ASAP7_75t_R f0(.CLK(clk),.D(d),.QN(internal));
DFFHQNx1_ASAP7_75t_R f1(.CLK(clk),.D(internal),.QN(q));
endmodule
''')
            (out/'probe.tcl').write_text(f'''read_lef {{{tech['tech_lef']}}}
read_lef {{{tech['cell_lef']}}}
read_liberty {{{tech['liberty']}}}
read_verilog {{{out/'probe.v'}}}
link_design StateProbe
initialize_floorplan -die_area {{0 0 20 20}} -core_area {{2 2 18 18}} -site asap7sc7p5t
source {{{ROOT/'physical/checkpoint_state.tcl'}}}
set block [ord::get_db_block]
set inst [$block findInst f1]
simd_write_checkpoint_state {{{out/'before.state'}}}
set wire [odb::dbWire_create [$block findNet internal]]
simd_write_checkpoint_state {{{out/'wire.state'}}}
[$inst findITerm D] connect [$block findNet d]
simd_write_checkpoint_state {{{out/'data.state'}}}
[$inst findITerm D] connect [$block findNet internal]
[$inst findITerm CLK] connect [$block findNet d]
simd_write_checkpoint_state {{{out/'clock.state'}}}
[$inst findITerm CLK] connect [$block findNet clk]
$inst setLocation 100 200
simd_write_checkpoint_state {{{out/'position.state'}}}
$inst setLocation 0 0
set power [odb::dbNet_create $block VDD]
$power setSigType POWER
[$inst findITerm VDD] connect $power
simd_write_checkpoint_state {{{out/'power.state'}}}
''')
            local=ROOT/'.deps/tools/openroad'
            env={**os.environ,'LD_LIBRARY_PATH':str(local/'opt/or-tools/lib')+':'+str(local/'usr/lib/x86_64-linux-gnu')}
            result=subprocess.run([tool('openroad'),'-exit',str(out/'probe.tcl')],env=env,capture_output=True,text=True,timeout=60)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            original=(out/'before.state').read_bytes()
            self.assertEqual(original,(out/'wire.state').read_bytes())
            for name in('data','clock','position','power'):
                self.assertNotEqual(original,(out/(name+'.state')).read_bytes(),name)


if __name__=='__main__':unittest.main()
