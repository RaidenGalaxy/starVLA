import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'physical'))
from signed_product_pair import baugh_rtl,compressor42_rtl


class ProductCompressionTest(unittest.TestCase):
    def test_arbitrary_rows_and_every_remainder_preserve_modular_sum(self):
        # Arbitrary rows exercise the compressor independently of sparse
        # multiplier partial products. Cover both base cases and N % 4.
        with tempfile.TemporaryDirectory()as directory:
            out=Path(directory);rtl=out/'compress.sv'
            rtl.write_text(compressor42_rtl(baugh_rtl()))
            for rows in range(1,8):
                with self.subTest(rows=rows):
                    miter=out/'miter.sv';script=out/'proof.ys'
                    reference='+'.join(f'terms[{3*i}+:3]'for i in range(rows))
                    miter.write_text(f'''module Miter(input [{3*rows-1}:0] terms,output equivalent);
wire [2:0] left,right,reference;
SimdF2PairReduce #(.R(3),.N({rows})) dut(.terms(terms),.term0(left),.term1(right));
assign reference={reference};
assign equivalent=((left+right)==reference);
endmodule
''')
                    script.write_text(f'read_verilog -sv {rtl} {miter}\nhierarchy -check -top Miter\nproc\nflatten\nopt_clean\nsat -prove equivalent 1 -verify\n')
                    result=subprocess.run(['yosys','-Q','-T','-s',str(script)],
                        capture_output=True,text=True,timeout=60)
                    self.assertEqual(result.returncode,0,result.stdout+result.stderr)


if __name__=='__main__':unittest.main()
