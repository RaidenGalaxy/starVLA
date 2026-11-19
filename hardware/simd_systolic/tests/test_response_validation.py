import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from check_alu import validate_output


class ResponseValidationTest(unittest.TestCase):
    good='0 123 0 0 0 0 2\n1 456 1 0 0 1 3\n'
    expected=[(0x123,0,0),(0x456,1,0)]

    def test_valid_and_backpressured_responses(self):
        validate_output(self.good,self.expected)
        validate_output(self.good.replace('1 3','1 8'),self.expected,stall=True)

    def test_corrupted_traces_are_rejected(self):
        bad=[self.good+self.good.splitlines()[0]+'\n',self.good.splitlines()[0],
             self.good.replace('123','12x'),self.good.replace('123','zzz'),
             self.good.replace('1 456','-1 456'),self.good.replace('1 456','2 456'),
             self.good.replace('0 0 2','0 0 1'),self.good.replace('0 0 2','0 0 3'),
             self.good.replace('123','124'),self.good.replace('0 0 0 0 2','0 0 1 0 2')]
        for trace in bad:
            with self.subTest(trace=trace),self.assertRaises(AssertionError):
                validate_output(trace,self.expected)
        with self.assertRaises(AssertionError):
            validate_output(self.good.replace('0 0 2','0 0 1'),self.expected,stall=True)
