"""Before/after CPU grammar yields on the same existing clean-control sample."""
import argparse
import atexit
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import gzip
import hashlib
import json
import os
from pathlib import Path
import random

from dala.additional_v2 import local_checker
from dala.parsing import load_parser
from dala.pair_pipeline import load_adapter
from dala.edits import apply_edits
from scripts.dala_v2 import write

W={}


def init(old,new,out):
    os.environ['CUDA_VISIBLE_DEVICES']=''
    stack=ExitStack();atexit.register(stack.close)
    W['stack']=stack;W['versions']={}
    for label,path in [('before',old),('after',new)]:
        entry=json.loads(Path(path).read_text())['languages']
        lang=json.loads(Path(new).read_text())['languages'][0]['language']
        e=next(x for x in entry if x['language']==lang)
        p=e['profile'];p['parser_threads']=1
        adapter=load_adapter(p);book=adapter.load_rulebook(Path(e['candidate_rulebook_path']))
        # Candidate grammar only; productive spelling would consume work unrelated
        # to this diagnostic. Original sentence checks are still performed.
        book['rules']=[r for r in book['rules'] if r['family']!='spelling']
        W['versions'][label]=(adapter,book,stack.enter_context(local_checker(p,Path(out)/'workers'/str(os.getpid())/label,adapter)))
    W['parser']=load_parser(p)


def probe(rows):
    counts=Counter();support=defaultdict(set);forms=defaultdict(set);examples=defaultdict(list)
    for original in rows:
        doc=W['parser'](original)
        if doc is None:counts['parse_failed']+=1;continue
        for sent in doc.sents:
            for label,(adapter,book,checker) in W['versions'].items():
                why=adapter.sentence_rejection(sent,set())
                if why:counts[label+':source_guard:'+why]+=1;continue
                counts[label+':eligible_sentences']+=1
                for edit in adapter.candidates(sent,book):
                    if edit.corruption_type=='spelling':continue
                    family=edit.corruption_type
                    counts[label+':proposed:'+family]+=1
                    record=edit.record();record.update(corrupted_start=edit.start,corrupted_end=edit.start+len(edit.replacement))
                    corrupted=apply_edits(sent.text,[edit])
                    evidence,why=checker.screen(sent.text,corrupted,[record])
                    if why:counts[label+':rejected:'+family+':'+why]+=1;continue
                    counts[label+':screened:'+family]+=1
                    key=label+':'+family
                    support[key].add(hashlib.sha256(sent.text.encode()).hexdigest());forms[key].add(edit.original.lower())
                    if len(examples[key])<3:examples[key].append(dict(original=sent.text,corrupted=corrupted,edit=record,evidence=evidence))
    diagnostics={label:dict(getattr(adapter,'context_diagnostics',{})) for label,(adapter,_,_) in W['versions'].items()}
    for adapter,_,_ in W['versions'].values():
        if hasattr(adapter,'context_diagnostics'):adapter.context_diagnostics.clear()
    return dict(counts=dict(counts),support={k:sorted(v) for k,v in support.items()},forms={k:sorted(v) for k,v in forms.items()},examples=dict(examples),diagnostics=diagnostics)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['before','after','controls','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--sentences',type=int,default=2000);p.add_argument('--workers',type=int,default=8)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    rows=[];rng=random.Random(4242)
    with gzip.open(a.controls,'rt') as f:
        for i,line in enumerate(f):
            row=json.loads(line);text=row.get('original',row.get('text'))
            if len(rows)<a.sentences:rows.append(text)
            else:
                j=rng.randrange(i+1)
                if j<a.sentences:rows[j]=text
    write(a.output/'sample.json',rows)
    counts=Counter();support=defaultdict(set);forms=defaultdict(set);examples=defaultdict(list);diagnostics=defaultdict(Counter)
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(a.before,a.after,a.output)) as pool:
        for n,r in enumerate(pool.map(probe,[rows[i:i+32] for i in range(0,len(rows),32)]),1):
            counts.update(r['counts'])
            for k,v in r['support'].items():support[k].update(v)
            for k,v in r['forms'].items():forms[k].update(v)
            for k,v in r['examples'].items():examples[k].extend(v[:max(0,20-len(examples[k]))])
            for k,v in r['diagnostics'].items():diagnostics[k].update(v)
            report=dict(sample_sentences=len(rows),completed_batches=n,counts=dict(counts),
                families={k:dict(unique_originals=len(v),forms=len(forms[k]),examples=examples[k]) for k,v in support.items()},
                context_rejections={k:dict(v) for k,v in diagnostics.items()},
                quality='Same-source automatic yield comparison and agent-inspectable examples; no GPU/human validation')
            write(a.output/'report.json',report)
            print(n,dict(counts),flush=True)


if __name__=='__main__':main()
