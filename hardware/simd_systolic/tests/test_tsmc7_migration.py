import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'python')]
import freeze_verification
import generate_fp2
from build import rtl_digest,verified_snapshot_paths
from simd_eval import technology
from vcs_backend import ports
from compare_simulators import compare


class NativeMigrationTests(unittest.TestCase):
    def test_legacy_checkpoint_without_schema_still_authenticates_every_source(self):
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory);inputs=root/'inputs';inputs.mkdir();(inputs/'common_cells').mkdir()
            sv=inputs/'Top.sv';native=inputs/'native.v'
            sv.write_text('module Top; endmodule');native.write_text('module Native; endmodule')
            files=[sv,native]
            identity=dict(rtl_sha256=rtl_digest(files,inputs/'common_cells'),
                source_files={str(p.relative_to(root)):technology.digest(p)for p in files})
            self.assertEqual(set(verified_snapshot_paths(root,identity)),set(files))
            identity['rtl_sha256']=rtl_digest([sv],inputs/'common_cells')
            self.assertEqual(verified_snapshot_paths(root,identity),[sv])
            native.write_text('changed unused native model')
            with self.assertRaisesRegex(RuntimeError,'source changed'):verified_snapshot_paths(root,identity)

    def test_f2_derivative_reproduces_from_pinned_sources(self):
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory);(root/'vendor').mkdir();(root/'rtl').mkdir()
            for name in('fpnew_fma.sv','fpnew_rounding.sv'):
                (root/'vendor'/name).write_bytes((ROOT/'vendor'/name).read_bytes())
            with patch.object(generate_fp2,'ROOT',root):generate_fp2.generate()
            for name in ('SimdFpF2Core.sv','SimdSharedFp32.sv'):
                self.assertEqual((root/'rtl'/name).read_bytes(),(ROOT/'rtl'/name).read_bytes())

    def test_source_cohort_excludes_mutable_build_products(self):
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory)
            for name in('build.sbt','Makefile','dependencies.lock.json','rtl/Array.sv','project/build.properties','project/target/generated.class','python/__pycache__/cache.pyc'):
                p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(name)
            with patch.object(freeze_verification,'ROOT',root):manifest=freeze_verification.source_manifest()
            self.assertIn('project/build.properties',manifest)
            self.assertIn('rtl/Array.sv',manifest)
            self.assertFalse(any('target/'in name or '__pycache__'in name for name in manifest))

    def test_collateral_tampering_or_relabeling_fails(self):
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory);(root/'configs').mkdir();(root/'.deps/tsmc7').mkdir(parents=True)
            profile=root/'configs/tsmc7.json';profile.write_text('{"process":"tsmc7"}')
            manifest=root/'.deps/tsmc7/manifest.json'
            record=dict(ready=True,profile_sha256=technology.digest(profile),profile=dict(process='asap7'))
            manifest.write_text(json.dumps(record))
            with patch.object(technology,'ROOT',root),self.assertRaisesRegex(RuntimeError,'profile changed'):
                technology.local_manifest()
            cell=root/'native.lib';cell.write_text('vendor-original')
            view=dict(path=str(cell),sha256=technology.digest(cell));cell.write_text('modified')
            with self.assertRaisesRegex(RuntimeError,'view changed'):technology.authenticate(view)

    def test_dpi_ports_preserve_shared_and_wide_declarations(self):
        with tempfile.TemporaryDirectory()as directory:
            p=Path(directory)/'Top.sv'
            p.write_text('module Top(input clock, input [63:0] a,b, output [511:0] data, output valid); endmodule')
            self.assertEqual(ports(p,'Top'),[('input','clock',1),('input','a',64),('input','b',64),('output','data',512),('output','valid',1)])
            p.write_text('module Top(input clock, input clock); endmodule')
            with self.assertRaisesRegex(ValueError,'duplicate'):ports(p,'Top')

    def test_cross_simulator_checker_rejects_changed_cycles_and_duplicate_events(self):
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory);left=root/'vcs';right=root/'verilator';left.mkdir();right.mkdir()
            report=dict(passed=True,process='tsmc7',architecture_sha256='a',rtl_sha256='r',simulator_sha256='s',
                trace_sha256='t',dram_config_sha256='d',rows=8,cols=8,stages=2,formats=['I4'],sram_read_latency=1,
                core_frequency_hz=1e9,memory_frequency_hz=5e8,macs=1,output_sha256='o',verified_output_bytes=1)
            for p in(left,right):
                (p/'metrics.json').write_text(json.dumps(report));(p/'simulation.log').write_text('J 1000 2000 1000 0 0\nD 0 0 2 1\nW 16 0\n')
            self.assertTrue(compare(left,right,root/'comparison.json')['passed'])
            for raw in('D 0 0 3 1','D 0 0 2 1\nD 0 0 2 1'):
                (right/'simulation.log').write_text('J 1000 2000 1000 0 0\n'+raw+'\nW 16 0\n')
                with self.assertRaisesRegex(AssertionError,'cycle mismatch'):compare(left,right,root/'bad.json')


if __name__=='__main__':unittest.main()
