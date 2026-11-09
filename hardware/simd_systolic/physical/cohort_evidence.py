"""Authenticate retained cohorts without relabeling a changed working tree."""
import hashlib
import json
from pathlib import Path

from freeze_verification import ROOT,sha,source_manifest,verify


def load_cohort(path,historical=False):
    path=Path(path)
    if not historical:
        frozen=verify(path)
        return {**frozen,'evidence_scope':'current_workspace_and_frozen_snapshot',
            'current_workspace_matches_cohort':True,'current_workspace_differences':[]}
    frozen=json.loads(path.read_text());manifest=frozen['source_manifest']
    actual_id=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    if actual_id!=frozen['cohort_sha256']:raise ValueError('frozen cohort manifest identity changed')
    snapshot=Path(frozen.get('source_snapshot_directory',path.parent/'sources'))
    if not snapshot.is_dir():raise ValueError('frozen source snapshot is missing')
    for collection in('source_manifest','physical_reference_manifest'):
        for relative,digest in frozen.get(collection,{}).items():
            name=Path(relative)
            if name.is_absolute()or '..'in name.parts:raise ValueError('invalid frozen source relative path')
            if sha(snapshot/name)!=digest:raise ValueError('frozen source evidence changed: '+relative)
    for name,digest in frozen['pdk_manifest'].items():
        relative=Path(name)
        if relative.is_absolute()or '..'in relative.parts:raise ValueError('invalid dependency relative path')
        if sha(ROOT/'.deps'/relative)!=digest:raise ValueError('frozen PDK resource changed: '+name)
    current=source_manifest()
    differences=sorted(n for n in set(current)|set(manifest)if current.get(n)!=manifest.get(n))
    return {**frozen,'evidence_scope':'authenticated_frozen_snapshot_only',
        'current_workspace_matches_cohort':not differences,'current_workspace_differences':differences}
