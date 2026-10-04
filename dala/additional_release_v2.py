"""Additional-only release packaging with independent, nonduplicated controls."""
from collections import Counter,defaultdict
import gzip
import json
from pathlib import Path
import shutil

from .additional_v2 import PriorIndex,VERSION,text_key,pair_key
from .audit_v2 import accepted
from .clean_audit_v2 import accepted_control
from .composition_v2 import validate_rule_edits
from .coverage_v2 import policy,summarize,taxonomy,digest

PARTITIONS={'train','validation_representative','validation_challenge','test_representative','test_challenge'}


def partition(p):
    return p['split'] if p['split']=='train' else p['split']+'_'+p['view']


def task_row(p,clean,config):
    from scripts.hf_package_runtime import chat_row
    result=chat_row(p,clean,config)
    result['metadata'].update(evaluation_view=p['view'],coverage_version=policy()['version'],additional_version=VERSION)
    return result


def select_controls(pairs,extra,prior):
    """Audited originals or independent clean audits, once per release/task."""
    limits=Counter(partition(p) for p in pairs);result=defaultdict(list);seen=set();scopes={};documents={}
    for p in pairs:
        scope=partition(p);documents[p['document_id']]=scope
        for text in (p['original'],p['corrupted']):scopes[text_key(text)]=scope
    pool=[]
    for p in pairs:
        c=dict(p,control_id=text_key(p['original']),clean_evidence=dict(accepted_pair_id=p['pair_id']))
        pool.append(c)
    for c in extra:
        if accepted_control(c):pool.append(dict(c,clean_evidence=dict(independent_clean_audit=True)))
    for c in sorted(pool,key=lambda c:(c.get('source_tier')!='fresh',text_key(c['original']))):
        key=text_key(c['original']);scope=partition(c)
        if len(result[scope])>=limits[scope] or key in seen or prior.has_clean(c['original']):continue
        if c.get('document_lineage')=='unknown':continue
        if prior.conflict(c['original'],c['original'],c['document_id'],c['split']):continue
        if scopes.get(key,scope)!=scope or documents.get(c['document_id'],scope)!=scope:continue
        c=dict(c,pair_id='clean:'+key,edits=[],corrupted=c['original'],control_id=key)
        result[scope].append(c);seen.add(key);scopes[key]=scope;documents[c['document_id']]=scope
    return result


def export_additional(args):
    from scripts.dala_v2 import rows,entries,check_sources,book_for,source_exclusions,write,file_hash
    from scripts.hf_package_runtime import compressed_writer,encode
    pairs=list(rows(args.input))
    if not pairs:raise ValueError('Empty additional release')
    langs={p['language'] for p in pairs}
    if len(langs)!=1:raise ValueError('Export one language at a time')
    lang=next(iter(langs));entry=entries(args.inventory,[lang])[0];check_sources(entry)
    book=book_for(entry,candidate=True);excluded=source_exclusions(entry)
    prior_spec=entry['prior_release']
    if file_hash(prior_spec['path'])!=prior_spec['sha256']:raise ValueError('Changed v1 index')
    prior=PriorIndex(prior_spec['path'])
    try:
        groups=defaultdict(list)
        for p in pairs:
            if not accepted(p):raise ValueError('Unaudited pair')
            validate_rule_edits(p,book)
            import hashlib
            if hashlib.sha256(p['original'].encode()).hexdigest() in excluded:raise ValueError('Excluded source')
            if p.get('document_lineage')=='unknown':raise ValueError('Unknown document lineage')
            if prior.has_pair(p['original'],p['corrupted']):raise ValueError('Existing v1 pair')
            groups[partition(p)].append(p)
        if set(groups)!=PARTITIONS:raise ValueError('Missing additional-release partition')
        coverage=summarize(pairs)
        if any(g['violations'] for g in coverage.values()):raise ValueError('Noncompliant error coverage')
        extra=list(rows(args.controls)) if getattr(args,'controls',None) else []
        controls=select_controls(pairs,extra,prior)
    finally:prior.close()
    if args.output.exists():raise FileExistsError(args.output)
    building=args.output.with_name(args.output.name+'.building');building.mkdir(parents=True,exist_ok=False)
    config=dict(prompts=entry['profile']['prompts'],sample_source_judgments={})
    (building/'provenance').mkdir();(building/'metadata').mkdir()
    for task in ('acceptability','correction'):(building/'data'/task).mkdir(parents=True)
    counts={}
    for name,group in sorted(groups.items()):
        clean=controls[name];counts[name]=dict(pairs=len(group),clean=len(clean),rows_per_task=len(group)+len(clean),clean_fraction=len(clean)/(len(group)+len(clean)))
        for suffix,data in [('pairs',group),('controls',clean)]:
            with compressed_writer(building/'provenance'/f'{name}.{suffix}.jsonl.gz') as f:
                for row in data:f.write(encode(row))
        for task in ('acceptability','correction'):
            with compressed_writer(building/'data'/task/f'{name}.jsonl.gz') as f:
                for p in group:f.write(encode(task_row(p,False,dict(config,task=task))))
                for c in clean:f.write(encode(task_row(c,True,dict(config,task=task))))
    shutil.copyfile(prior_spec['path'],building/'metadata/prior.sqlite')
    write(building/'metadata/prior.json',prior_spec)
    for name,value in [('policy',policy()),('config',config),('rules',book),('coverage',coverage),('generation-profile',entry['profile'])]:write(building/'metadata'/f'{name}.json',value)
    (building/'README.md').write_text('# DaLA '+lang+' v2 additional pairs\n\n'
        'Append to v1. Only new correct–incorrect pairs; originals may be reused. Clean controls are unique across releases. '
        '50% clean is a target; shortages do not stop pair generation. See metadata/manifest.json for actual per-split ratios. '
        'Train only on train; representative and challenge splits are document-disjoint. Automated acceptance, not human linguistic validation.\n')
    files={str(p.relative_to(building)):file_hash(p) for p in sorted(building.rglob('*')) if p.is_file()}
    write(building/'metadata/manifest.json',dict(additional_version=VERSION,language=lang,files=files,canonical_pairs=len(pairs),
        rows_per_task=sum(c['rows_per_task'] for c in counts.values()),clean_controls=sum(c['clean'] for c in counts.values()),
        partitions=counts,coverage=coverage,prior_index_sha256=prior_spec['sha256'],inventory_sha256=file_hash(args.inventory),
        selection_sha256=file_hash(args.input),human_validation=False,publication_performed=False))
    write(building/'metadata/validation.json',validate_additional_export(building));building.rename(args.output)


def validate_additional_export(root):
    from scripts.dala_v2 import read_json,rows,file_hash
    root=Path(root);m=read_json(root/'metadata/manifest.json');book=read_json(root/'metadata/rules.json');config=read_json(root/'metadata/config.json')
    if m['additional_version']!=VERSION or read_json(root/'metadata/policy.json')!=policy():raise ValueError('Unsupported release policy')
    for name,h in m['files'].items():
        p=root/name
        if not p.resolve().is_relative_to(root.resolve()) or p.is_symlink() or file_hash(p)!=h:raise ValueError('Changed/unsafe artifact')
    if file_hash(root/'metadata/prior.sqlite')!=m['prior_index_sha256']:raise ValueError('Changed prior index')
    prior=PriorIndex(root/'metadata/prior.sqlite');documents={};texts={};pair_ids=set();pair_keys=set();bad_texts=set();originals=set();clean_keys=set();all_pairs=[];counts={}
    def register(p):
        if p['language']!=m['language'] or p.get('document_lineage')=='unknown':raise ValueError('Invalid language/lineage')
        scope=partition(p)
        if documents.setdefault(p['document_id'],scope)!=scope:raise ValueError('Document leakage')
        for text in (p['original'],p['corrupted']):
            if texts.setdefault(text_key(text),scope)!=scope:raise ValueError('Text leakage')
        if prior.conflict(p['original'],p['corrupted'],p['document_id'],p['split']):raise ValueError('Cross-release split leakage')
    try:
        for path in sorted((root/'provenance').glob('*.pairs.jsonl.gz')):
            name=path.name.removesuffix('.pairs.jsonl.gz');ps=list(rows(path));cs=list(rows(root/'provenance'/f'{name}.controls.jsonl.gz'));by_id={p['pair_id']:p for p in ps}
            for p in ps:
                register(p);validate_rule_edits(p,book)
                if not accepted(p) or prior.has_pair(p['original'],p['corrupted']):raise ValueError('Unaccepted or existing pair')
                key=pair_key(p['original'],p['corrupted']);bad=text_key(p['corrupted'])
                if key in pair_keys or p['pair_id'] in pair_ids or bad in bad_texts:raise ValueError('Duplicate new pair/input')
                pair_keys.add(key);pair_ids.add(p['pair_id']);bad_texts.add(bad);originals.add(text_key(p['original']))
            for c in cs:
                register(c);key=text_key(c['original']);evidence=c['clean_evidence']
                if key in clean_keys or prior.has_clean(c['original']):raise ValueError('Duplicate clean control')
                if evidence.get('accepted_pair_id'):
                    p=by_id[evidence['accepted_pair_id']]
                    if c['original']!=p['original'] or c['document_id']!=p['document_id']:raise ValueError('Unbound clean original')
                elif not accepted_control(c):raise ValueError('Missing clean audit')
                if c['corrupted']!=c['original'] or c['edits']:raise ValueError('Invalid clean control')
                clean_keys.add(key)
            if len(cs)>len(ps):raise ValueError('Clean controls exceed 50% target')
            for task in ('acceptability','correction'):
                actual=iter(rows(root/'data'/task/f'{name}.jsonl.gz'))
                for group,clean in [(ps,False),(cs,True)]:
                    for p in group:
                        if next(actual,None)!=task_row(p,clean,dict(config,task=task)):raise ValueError('Task row differs')
                if next(actual,None) is not None:raise ValueError('Extra task row')
            counts[name]=dict(pairs=len(ps),clean=len(cs),rows_per_task=len(ps)+len(cs),clean_fraction=len(cs)/(len(ps)+len(cs)))
            all_pairs.extend(ps)
        if set(counts)!=PARTITIONS or counts!=m['partitions']:raise ValueError('Wrong partition counts')
        if bad_texts & (originals | clean_keys):raise ValueError('Contradictory correct/incorrect text')
        coverage=summarize(all_pairs)
        if any(g['violations'] for g in coverage.values()) or json.loads(json.dumps(coverage))!=m['coverage']:raise ValueError('Coverage mismatch')
        if len(all_pairs)!=m['canonical_pairs'] or len(clean_keys)!=m['clean_controls'] or len(all_pairs)+len(clean_keys)!=m['rows_per_task']:raise ValueError('Wrong release totals')
        return dict(status='passed',additional_pairs=len(all_pairs),unique_clean_controls=len(clean_keys),partitions=counts,
                    no_v1_pairs=True,no_repeated_clean_controls=True,cross_release_split_checks=True,human_validation=False)
    finally:prior.close()
