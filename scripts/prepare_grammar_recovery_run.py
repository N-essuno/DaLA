"""Exclude both prior releases and existing v2 pools from additive recovery."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import shutil

from dala.additional_v2 import PriorIndex
from scripts.dala_v2 import file_hash, write


def prepare(inventory, existing, goals, output):
    data=json.loads(inventory.read_text());entry=data['languages'][0]
    spec=json.loads(goals.read_text())
    if spec['language']!=entry['language']:raise ValueError('Goal language mismatch')
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True)
    parent=entry['prior_release']
    if file_hash(parent['path'])!=parent['sha256']:raise ValueError('Parent exclusion index changed')
    target=output/'prior.sqlite';shutil.copyfile(parent['path'],target)
    index=PriorIndex(target,writable=True);index.db.execute('pragma cache_size=-524288')
    counts=Counter();files={}
    for name,clean in [('pairs.for-audit.jsonl.gz',False),('controls.for-audit.jsonl.gz',True)]:
        path=existing/name;files[str(path.resolve())]=file_hash(path)
        with gzip.open(path,'rt') as f:
            for n,line in enumerate(f,1):
                row=json.loads(line)
                if row['language']!=entry['language']:raise ValueError('Foreign existing output')
                index.add_row(row['original'],row.get('corrupted',row['original']),row['split'],clean=clean,document=row['document_id'])
                counts['controls' if clean else 'pairs']+=1
                if n%10000==0:index.db.commit()
        index.db.commit()
    index.close()
    entry['prior_release']=dict(parent,path=str(target.resolve()),sha256=file_hash(target),
        recovery_parent_sha256=parent['sha256'],existing_v2_files=files,existing_v2_counts=dict(counts),
        purpose='Deduplicate additive recovery against v1 and all preserved exported v2 pairs/controls')
    scopes={'train/representative':.8,'validation/representative':.05,'validation/challenge':.05,'test/representative':.05,'test/challenge':.05}
    entry['family_recovery_targets']={s:{f:int(n*fraction) for f,n in spec['additional_family_targets'].items()} for s,fraction in scopes.items()}
    entry['recovery_parent_output']=str(existing.resolve())
    write(output/'inventory.json',data)
    write(output/'preparation.json',dict(language=entry['language'],prior_index=entry['prior_release'],
        goals=spec,quality='New CPU candidates only; existing output preserved; GPU audit required'))
    print(entry['language'],dict(counts),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ['inventory','existing','goals','output']:p.add_argument('--'+flag,type=Path,required=True)
    a=p.parse_args();prepare(a.inventory,a.existing,a.goals,a.output)
