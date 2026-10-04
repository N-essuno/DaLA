"""Independent on-disk verification of the two-task, five-partition v2 package."""
from contextlib import ExitStack
import gzip
import hashlib
import json
from pathlib import Path

from .audit_v2 import accepted
from .composition_v2 import validate_rule_edits
from .coverage_v2 import digest, policy, summarize


def validate_export(root):
    from scripts.hf_package_runtime import chat_row
    root=Path(root);manifest=json.loads((root/'metadata/manifest.json').read_text())
    if manifest.get('additional_version'):
        from .additional_release_v2 import validate_additional_export
        return validate_additional_export(root)
    book=json.loads((root/'metadata/rules.json').read_text())
    config=json.loads((root/'metadata/config.json').read_text())
    if json.loads((root/'metadata/policy.json').read_text())!=policy():raise ValueError('Unsupported export policy')
    for name,expected in manifest['files'].items():
        p=root/name
        if not p.resolve().is_relative_to(root.resolve()) or p.is_symlink():raise ValueError('Unsafe export path')
        with p.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
        if actual!=expected:raise ValueError('Artifact checksum mismatch: '+name)
    docs={};texts=set();ids=set();total=0;partitions=set()
    def canonical():
        nonlocal total
        for path in sorted((root/'provenance').glob('*.pairs.jsonl.gz')):
            name=path.name.removesuffix('.pairs.jsonl.gz');partitions.add(name)
            with ExitStack() as stack:
                pairs=stack.enter_context(gzip.open(path,'rt'))
                handles={task:stack.enter_context(gzip.open(root/'data'/task/(name+'.jsonl.gz'),'rt')) for task in ['acceptability','correction']}
                for line in pairs:
                    pair=json.loads(line)
                    validate_rule_edits(pair,book)
                    if not accepted(pair):raise ValueError('Audit no longer matches')
                    if pair.get('document_lineage')=='unknown':raise ValueError('Unknown document lineage')
                    key=(pair['split'],pair['view'])
                    if pair['document_id'] in docs and docs[pair['document_id']]!=key:raise ValueError('Document leakage')
                    docs[pair['document_id']]=key
                    if pair['pair_id'] in ids:raise ValueError('Duplicate pair')
                    ids.add(pair['pair_id'])
                    for text in (pair['original'],pair['corrupted']):
                        h=digest(text)
                        if h in texts:raise ValueError('Duplicate sentence')
                        texts.add(h)
                    for task,handle in handles.items():
                        for clean in (True,False):
                            row=json.loads(next(handle));expected=chat_row(pair,clean,dict(config,task=task))
                            expected['metadata'].update(evaluation_view=pair['view'],coverage_version=policy()['version'])
                            if row!=expected:raise ValueError('Task row differs from canonical pair')
                    total+=1;yield pair
                for handle in handles.values():
                    if next(handle,None) is not None:raise ValueError('Extra task rows')
    coverage=summarize(canonical())
    if partitions!={'train','validation_representative','validation_challenge','test_representative','test_challenge'}:
        raise ValueError('Missing evaluation partition')
    if any(g['violations'] for g in coverage.values()):raise ValueError('Export violates coverage policy')
    if total!=manifest['canonical_pairs'] or total*2!=manifest['rows_per_task']:raise ValueError('Wrong row counts')
    # JSON has string keys for error counts; normalize both sides before comparing.
    if json.loads(json.dumps(coverage))!=manifest['coverage']:raise ValueError('Coverage receipt mismatch')
    return dict(status='passed',pairs=total,rows_per_task=2*total,clean_fraction=.5,
                partitions=sorted(partitions),artifact_hashes=True,exact_task_recreation=True,
                document_split_isolation=True,independent_coverage_recount=True,human_validation=False)
