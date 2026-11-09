import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'physical'),str(ROOT/'scripts')]
import cohort_evidence as cohort


class HistoricalCohortTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.snapshot=self.root/'retained'
        (self.snapshot/'rtl').mkdir(parents=True);(self.snapshot/'physical').mkdir()
        (self.snapshot/'rtl/design.sv').write_text('module design; endmodule\n')
        (self.snapshot/'physical/policy.py').write_text('policy=1\n')
        (self.root/'.deps/pdk').mkdir(parents=True);(self.root/'.deps/pdk/cells.lib').write_text('actual cell model\n')
        manifest={'rtl/design.sv':cohort.sha(self.snapshot/'rtl/design.sv')}
        self.original=manifest
        self.record=dict(cohort_sha256=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest(),
            source_manifest=manifest,physical_reference_manifest={'physical/policy.py':cohort.sha(self.snapshot/'physical/policy.py')},
            source_snapshot_directory=str(self.snapshot),pdk_manifest={'pdk/cells.lib':cohort.sha(self.root/'.deps/pdk/cells.lib')})
        self.path=self.root/'cohort.json';self.path.write_text(json.dumps(self.record))

    def load(self,current=None):
        with patch.object(cohort,'ROOT',self.root),patch.object(cohort,'source_manifest',return_value=self.original if current is None else current):
            return cohort.load_cohort(self.path,True)

    def test_retained_source_and_dependencies_are_authenticated(self):
        result=self.load();self.assertTrue(result['current_workspace_matches_cohort'])
        self.assertEqual(result['evidence_scope'],'authenticated_frozen_snapshot_only')

    def test_changed_current_workspace_is_explicit_and_not_relabeled(self):
        current={'rtl/design.sv':'new digest','sim/wave.cpp':'new file'}
        result=self.load(current);self.assertFalse(result['current_workspace_matches_cohort'])
        self.assertEqual(result['cohort_sha256'],self.record['cohort_sha256'])
        self.assertEqual(result['current_workspace_differences'],['rtl/design.sv','sim/wave.cpp'])

    def test_modified_retained_source_is_rejected(self):
        (self.snapshot/'rtl/design.sv').write_text('changed\n')
        with self.assertRaisesRegex(ValueError,'frozen source evidence changed'):self.load()

    def test_modified_physical_reference_is_rejected(self):
        (self.snapshot/'physical/policy.py').write_text('policy=2\n')
        with self.assertRaisesRegex(ValueError,'frozen source evidence changed'):self.load()

    def test_modified_dependency_is_rejected(self):
        (self.root/'.deps/pdk/cells.lib').write_text('changed cells\n')
        with self.assertRaisesRegex(ValueError,'PDK resource changed'):self.load()

    def test_modified_manifest_identity_is_rejected(self):
        self.record['source_manifest']['rtl/design.sv']='forged'
        self.path.write_text(json.dumps(self.record))
        with self.assertRaisesRegex(ValueError,'manifest identity changed'):self.load()

    def test_default_verification_stays_strict(self):
        with patch.object(cohort,'verify',side_effect=ValueError('source cohort changed'))as strict:
            with self.assertRaisesRegex(ValueError,'source cohort changed'):cohort.load_cohort(self.path)
            strict.assert_called_once_with(self.path)
