"""Normalize pinned spelling resources without mining learner evaluation splits."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

from scripts.dala_v2 import read_json,write,file_hash

ROOT=Path('la_output/resources/linguistic-expansion')
LOCK=Path('config/linguistic-expansion/spelling-sources.json')


def prepare_observed():
    lock=read_json(LOCK)
    raw=ROOT/'iceec-allErrors.tsv';groups=defaultdict(set);locations=defaultdict(list)
    assignment={}
    with raw.open() as f:
        for row in csv.DictReader(f,delimiter='\t'):
            # Essay names identify a writer before the final -tN text suffix.
            import re
            doc=row['teifile'];group=re.sub(r'-t\d+\.xml$','',doc)
            split='train' if int(hashlib.sha256(('dala-spelling-evidence-v1\0'+group).encode()).hexdigest()[:8],16)%5 else 'heldout'
            assignment[group]=split
            if split!='train' or row['Main_category']!='orthography' or row['Subcategory'] not in {'typo','nonword'}:continue
            key=row['corrected'],row['original'];groups[key].add(doc)
            locations[key].append(dict(document=doc,revision_id=row['rev_id'],category=row['errorCode']))
    candidates=[dict(correct=c,incorrect=w,distinct_document_support=len(docs),source_locations=locations[c,w])
                for (c,w),docs in sorted(groups.items()) if len(docs)>=2]
    path=ROOT/'is-observed-pairs.json';write(path,candidates);write(ROOT/'iceec-partitions.json',assignment)
    source=dict(language='is',format='json_pairs',path=str(path.resolve()),sha256=file_hash(path),raw_path=str(raw.resolve()),raw_sha256=file_hash(raw),
        revision='85279da197ede40ab3d49e44b37d159964d30bad',url='https://github.com/antonkarl/iceErrorCorpus/blob/85279da197ede40ab3d49e44b37d159964d30bad/allErrors.tsv',
        license='CC-BY-4.0',evidence_kind='observed_spelling_train_partition',scope='Orthography typo/nonword only; >=2 distinct training documents; writer-grouped deterministic 80/20 evidence partition, assigned before inspecting errors; not an upstream official split',partition_path=str((ROOT/'iceec-partitions.json').resolve()),partition_sha256=file_hash(ROOT/'iceec-partitions.json'))
    lock['files']=[x for x in lock['files'] if x['language']!='is'];lock['files'].append(source)
    # Mine exact attested spellings, including single-document examples. Such
    # examples stay explicitly low-support; they are not generalized patterns.
    from scripts.mine_multilingual_evidence import annotated_patterns
    recipe=read_json('config/european-expansion/evidence/uk.json')
    if recipe['split']!='train':raise ValueError('Non-training Ukrainian recipe')
    recipe['min_support']=1
    data=annotated_patterns(recipe)
    raw=ROOT/'uk-training-patterns.json';write(raw,data)
    entries=[]
    for r in data['patterns']:
        if r.get('error_type')!='Spelling':continue
        if not all('/gec-only/train/' in x['file'] for x in r['evidence_locations']):raise ValueError('Non-training Ukrainian evidence')
        entries.append(dict(r,correct=r['observed_correction'],incorrect=r['observed_error']))
    path=ROOT/'uk-observed-pairs.json';write(path,entries)
    lock['files']=[x for x in lock['files'] if x['language']!='uk']
    lock['files'].append(dict(language='uk',format='json_pairs',path=str(path.resolve()),sha256=file_hash(path),raw_path=str(raw.resolve()),raw_sha256=file_hash(raw),
        url='https://github.com/grammarly/ua-gec',license='CC-BY-4.0',revision=recipe['revision'],evidence_kind='observed_spelling_official_train',scope='Pinned UA-GEC; official gec-only/train spelling annotations; exact lexical edits can have one document, support retained; no fluency or test data'))
    write(LOCK,lock)
    print('Icelandic repeated training corrections:',len(candidates),'Ukrainian:',len(entries))

if __name__=='__main__':prepare_observed()
