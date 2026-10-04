"""Measure pure-category supply; mixed pairs do not fill pure-category needs."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
from pathlib import Path
from scripts.dala_v2 import write


def count(item):
    language,folder=item;counts=Counter()
    with gzip.open(Path(folder)/'pairs.for-audit.jsonl.gz','rt') as stream:
        for line in stream:
            row=json.loads(line)
            if row['language']!=language:raise ValueError('Language mismatch')
            categories={e['taxonomy']['category'] for e in row['edits']}
            if not categories or not categories<={'grammar','spelling'}:raise ValueError('Unexpected taxonomy')
            key='mixed' if len(categories)==2 else next(iter(categories))+'_only'
            counts[key]+=1
    ceiling=(3*min(counts['grammar_only'],counts['spelling_only']))//32*32
    return language,dict(output=folder,counts=dict(counts),pure_category_size_ceiling=ceiling,
                         note='Necessary pre-audit upper bound only; family caps, geometry, splits and audit rejections can reduce it further.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--completion',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=2)
    a=p.parse_args();source=json.loads(a.completion.read_text())
    result=dict(source=str(a.completion),languages={},complete=False)
    with ProcessPoolExecutor(a.workers) as pool:
        jobs=[pool.submit(count,(l,r['output'])) for l,r in source['languages'].items()]
        for job in as_completed(jobs):
            l,record=job.result();result['languages'][l]=record;write(a.output,result)
            print(l,record['counts'],record['pure_category_size_ceiling'],flush=True)
    result['complete']=True;write(a.output,result)


if __name__=='__main__':main()
