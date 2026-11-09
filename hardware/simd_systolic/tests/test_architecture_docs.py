"""Timing evidence must preserve edge semantics and reject corrupted contracts."""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts/architecture'))
from trace import samples
from model import ports
from run_cases import make_case


class ArchitectureEvidenceTests(unittest.TestCase):
    def test_unchanged_pre_edge_dump_is_reconstructed_before_post_change(self):
        text = '''$timescale 1fs $end
$scope module TOP $end
$var wire 1 ! clock $end
$var wire 1 # valid $end
$var wire 1 # valid_alias $end
$upscope $end
$enddefinitions $end
#0
0!
0#
#1
1!
#500001
0!
#1000000
1#
#1000001
1!
0#
#1500001
0!
'''
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'wave.vcd'
            path.write_text(text)
            observed = {t: dict(v) for t, v in samples(path, ['TOP.clock', 'TOP.valid', 'TOP.valid_alias'])}
        self.assertEqual(observed[500000]['TOP.clock'], 1)
        self.assertEqual(observed[1000000]['TOP.clock'], 0)
        self.assertEqual(observed[1000000]['TOP.valid'], 1)
        self.assertEqual(observed[1000001]['TOP.valid'], 0)
        self.assertEqual(observed[1500000]['TOP.clock'], 1)
        self.assertEqual(observed[1000000]['TOP.valid_alias'], 1)

    def test_absent_observables_fail_instead_of_becoming_zero(self):
        text = '$scope module TOP $end\n$var wire 1 ! clock $end\n$upscope $end\n$enddefinitions $end\n#0\n0!\n'
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'wave.vcd'
            path.write_text(text)
            with self.assertRaisesRegex(ValueError, 'lacks required'):
                list(samples(path, ['TOP.missing']))

    def test_unknown_values_remain_unknown(self):
        text = '$scope module TOP $end\n$var wire 4 ! ctx $end\n$upscope $end\n$enddefinitions $end\n#0\nbxxxx !\n'
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'wave.vcd'
            path.write_text(text)
            value = list(samples(path, ['TOP.ctx']))[-1][1]['TOP.ctx']
        self.assertIsNone(value)

    def test_emitted_port_widths_include_shared_declarations(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'test.sv'
            path.write_text('module Test(input [63:0] io_a, io_b, input io_ready, output [4:0] io_flags); endmodule')
            self.assertEqual(ports(path), {'io_a': 64, 'io_b': 64, 'io_ready': 1, 'io_flags': 5})

    def test_group_scale_memory_is_group_major_with_row_stride(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            make_case(dict(name='scale_contract', fmt='I8', m=8, n=4, k=16, grouped=True, weight4=True), path)
            memory = {}
            descriptor = None
            for line in (path / 'commands.txt').read_text().splitlines():
                f = line.split()
                if f[0] == 'L':
                    address, value = int(f[1]), int(f[2], 16)
                    memory.update({address + i: value >> (8 * i) & 255 for i in range(16)})
                elif f[0] == 'G':
                    descriptor = list(map(int, f[1:]))
            # Descriptor activation scale base/stride are the final two fields.
            base, stride = descriptor[-2:]
            self.assertGreaterEqual(stride, 8 * 4)
            for group, expected in [(0, 0x3f000000), (1, 0x3e800000)]:
                for row in range(8):
                    address = base + group * stride + row * 4
                    actual = sum(memory[address + i] << (8 * i) for i in range(4))
                    self.assertEqual(actual, expected)

    def test_scratch_vectors_follow_existing_harness_wire_protocol(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            data, _ = make_case(dict(name='scratch', scratch=True), path)
            storage = 0
            for line in (path / 'commands.txt').read_text().splitlines():
                kind, bank, address, write, strobe, payload, tag = line.split()
                self.assertEqual((kind, bank, address), ('C', '0', '3'))
                strobe, payload = int(strobe, 16), int(payload, 16)
                if int(write):
                    for i in range(16):
                        if strobe >> i & 1:
                            storage = (storage & ~(255 << (8 * i))) | ((payload >> (8 * i) & 255) << (8 * i))
                else:
                    self.assertEqual(int(tag), 3)
                    self.assertEqual(storage, data['expected_scratch'])


if __name__ == '__main__':
    unittest.main()
