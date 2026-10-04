"""Measure real-parser Latvian applicability using shared screening/generation."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path

from dala.language_packs.morphology import MorphologyPack
from dala.parsing import load_parser
from dala.profiles import load_profile
from dala.edits import apply_edits
from scripts.prepare_latvian_v2 import OUT,sha

_STATE=None

def init(profile):
    global _STATE
    adapter=MorphologyPack(profile);book=adapter.load_rulebook(profile['rulebook']);parser=load_parser(profile)
    _STATE=adapter,book,parser

def process(task):
    document,paragraph=task;adapter,book,parser=_STATE
    result=dict(counts=Counter(),families={},rejected=Counter())
    parsed=parser(paragraph)
    if parsed is None:result['rejected']['parse_none']+=1;return result
    for sent in parsed.sents:
        result['counts']['sentences']+=1
        reason=adapter.sentence_rejection(sent,set())
        if reason:result['rejected'][reason]+=1;continue
        result['counts']['screened_sentences']+=1
        edits=adapter.candidates(sent,book)
        for e in edits:
            family=e.corruption_type
            for key in [family,'rule:'+e.rule_id]:
                r=result['families'].setdefault(key,dict(originals=set(),documents=set(),lemmas=set(),governors=set(),rules=set(),edits=0,samples=[]))
                token=next((t for t in sent if t.idx-sent.start_char==e.start),None)
                r['originals'].add(hashlib.sha256(sent.text.encode()).hexdigest());r['documents'].add(document);r['rules'].add(e.rule_id);r['edits']+=1
                if token is not None:
                    r['lemmas'].add(token.lemma_)
                    if family=='verb_governed_case':r['governors'].add(token.head.lemma_)
                if len(r['samples'])<2:
                    r['samples'].append(dict(document=document,original=sent.text,corrupted=apply_edits(sent.text,[e]),edit=asdict(e),lemma=token.lemma_ if token else None))
    return result

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--kind',choices=['uniform','targeted'],required=True);ap.add_argument('--workers',type=int,default=8);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    root=OUT/('pilot-'+args.kind)/'lv';profile=load_profile(str(root/'profile.json'));rows=[json.loads(l) for l in (root/'documents.jsonl').open()]
    jobs=[(r['source_document_id'],p) for r in rows for p in r['text'].splitlines()]
    counts=Counter();rejected=Counter();families={}
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=get_context('spawn'),initializer=init,initargs=(profile,)) as pool:
        for i,out in enumerate(pool.map(process,jobs,chunksize=8),1):
            counts.update(out['counts']);rejected.update(out['rejected'])
            for family,r in out['families'].items():
                target=families.setdefault(family,dict(originals=set(),documents=set(),lemmas=set(),governors=set(),rules=set(),edits=0,samples=[]))
                for field in ['originals','documents','lemmas','governors','rules']:target[field].update(r[field])
                target['edits']+=r['edits']
                if len(target['samples'])<12:target['samples']+=r['samples'][:12-len(target['samples'])]
            if i%100==0:print(args.kind,i,len(jobs),dict(counts),flush=True)
    samples={f:r.pop('samples') for f,r in families.items()}
    for r in families.values():
        for field in ['originals','documents','lemmas','governors','rules']:
            values=r[field];r[field]=dict(count=len(values),values=sorted(values) if field in {'lemmas','governors','rules'} else None)
    rule_support={f[5:]:families.pop(f) for f in list(families) if f.startswith('rule:')}
    report=dict(rule_support=rule_support,kind=args.kind,paragraphs=len(jobs),documents=len(rows),counts=counts,rejections=rejected,families=families,profile_path=str(root/'profile.json'),profile_sha256=sha(root/'profile.json'),rulebook_sha256=sha(profile['rulebook']),source_sha256=sha(root/'documents.jsonl'),CPU_workers=args.workers,GPU=False,audit=False,quality='rule and dictionary screened candidates, no independent grammaticality audit')
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'support.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');(args.output/'samples.json').write_text(json.dumps(samples,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(kind=args.kind,counts=counts,families={f:{k:v[k]['count'] for k in ['originals','documents','lemmas']} for f,v in families.items()}),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
