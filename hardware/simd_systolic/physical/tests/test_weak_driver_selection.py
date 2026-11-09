"""Exercise selection on real clock, signal, tie and multi-driver nets."""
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


class WeakDriverSelectionTest(unittest.TestCase):
    def test_actual_candidates_exclude_clocks_ties_strong_and_ambiguous_drivers(self):
        technology=profile('TT')
        with tempfile.TemporaryDirectory()as directory:
            out=Path(directory)
            text='''module WeakProbe(input clk,d,output [167:0] q);
wire weak,weak2,strong,gclock,tied,ambiguous;
INVx1_ASAP7_75t_R weak_driver(.A(d),.Y(weak));
NAND2x1_ASAP7_75t_R weak_driver2(.A(d),.B(clk),.Y(weak2));
INVx8_ASAP7_75t_R strong_driver(.A(d),.Y(strong));
INVx1_ASAP7_75t_R clock_driver(.A(clk),.Y(gclock));
TIEHIx1_ASAP7_75t_R tie_driver(.H(tied));
INVx1_ASAP7_75t_R ambiguous0(.A(d),.Y(ambiguous));
INVx1_ASAP7_75t_R ambiguous1(.A(clk),.Y(ambiguous));
'''
            sources=['weak']*40+['weak2']*32+['strong']*32+['tied']*32+['ambiguous']*32
            for i,source in enumerate(sources):
                text+=f'DFFHQNx1_ASAP7_75t_R f{i}(.CLK(gclock),.D({source}),.QN(q[{i}]));\n'
            (out/'probe.v').write_text(text+'endmodule\n')
            (out/'probe.tcl').write_text(f'''read_lef {{{technology['tech_lef']}}}
read_lef {{{technology['cell_lef']}}}
read_liberty {{{technology['liberty']}}}
read_verilog {{{out/'probe.v'}}}
link_design WeakProbe
write_verilog {{{out/'before.v'}}}
source {{{ROOT/'physical/weak_driver_selection.tcl'}}}
simd_select_weak_drivers 16 64 {{{out/'all.tsv'}}}
simd_select_weak_drivers 16 1 {{{out/'one.tsv'}}}
simd_select_weak_drivers 41 64 {{{out/'empty.tsv'}}}
write_verilog {{{out/'after.v'}}}
''')
            local=ROOT/'.deps/tools/openroad'
            env={**os.environ,'LD_LIBRARY_PATH':':'.join([str(local/'opt/or-tools/lib'),str(local/'usr/lib/x86_64-linux-gnu')])}
            result=subprocess.run([tool('openroad'),'-exit',str(out/'probe.tcl')],env=env,
                capture_output=True,text=True,timeout=60)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            rows=(out/'all.tsv').read_text().splitlines()[1:]
            self.assertEqual([r.split('\t')[:3]for r in rows],[['weak','40','weak_driver'],['weak2','32','weak_driver2']])
            self.assertEqual((out/'one.tsv').read_text().splitlines()[1:],rows[:1])
            self.assertEqual((out/'empty.tsv').read_text().splitlines()[1:],[])
            self.assertEqual((out/'before.v').read_bytes(),(out/'after.v').read_bytes())


if __name__=='__main__':unittest.main()
