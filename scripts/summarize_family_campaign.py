"""Merge candidate support across pilots, deduplicating repeated source sentences."""
import argparse
from collections import defaultdict, Counter
import json
from pathlib import Path
import sqlite3
from scripts.dala_v2 import write, file_hash


def summarize(roots):
    groups=defaultdict(lambda:dict(sentences=set(),documents=set(),edits=set(),rules=set()))
    receipts=[];rows=Counter();pairs=defaultdict(set)
    for root in roots:
        for receipt in sorted(root.glob('*.receipt.json')):
            r=json.loads(receipt.read_text());lang=r['language']
            if r['exit_code']:raise ValueError(f'Failed pilot: {receipt}')
            receipts.append(dict(path=str(receipt),sha256=file_hash(receipt),generation_sha256=file_hash(root/lang/'generation.json')))
            db=sqlite3.connect(f'file:{root/lang/"candidates.sqlite"}?mode=ro',uri=True)
            for (payload,) in db.execute('select payload from candidates'):
                p=json.loads(payload);rows[lang]+=1;pairs[lang].add(p['pair_id'])
                for e in p['edits']:
                    key=(lang,p['split'],e['taxonomy']['family']);g=groups[key]
                    g['sentences'].add(p['original']);g['documents'].add(p['document_id'])
                    g['edits'].add((e['original'].lower(),e['replacement'].lower()));g['rules'].add(e['rule_id'])
            db.close()
    languages=[]
    for lang in sorted(rows):
        fs=sorted({f for l,s,f in groups if l==lang});records=[]
        for f in fs:
            splits={s:{k:len(v) for k,v in groups[lang,s,f].items()} for s in ['train','validation','test']}
            records.append(dict(family=f,splits=splits,min_distinct_sentences=min(x['sentences'] for x in splits.values())))
        languages.append(dict(language=lang,distinct_candidate_pairs=len(pairs[lang]),families=records,
            grammar_families=sum(f.startswith('grammar.') for f in fs),spelling_families=sum(f.startswith('spelling.') for f in fs),
            grammar_families_five_sources_each_split=sum(x['family'].startswith('grammar.') and x['min_distinct_sentences']>=5 for x in records),
            spelling_families_five_sources_each_split=sum(x['family'].startswith('spelling.') and x['min_distinct_sentences']>=5 for x in records)))
    return dict(status='unaudited_union_of_uniform_and_challenge_pilots_not_representative_frequency',receipts=receipts,
                languages=languages,human_validation=False,threshold_note='Five distinct source sentences per inherited split is a pilot diagnostic, not a production adequacy threshold.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();write(a.output,summarize(a.inputs))

if __name__=='__main__':main()
