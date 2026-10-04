"""Report observed candidate diversity without confusing compositions with support."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sqlite3
from scripts.dala_v2 import write, file_hash


def report(root):
    reports=[]
    for receipt in sorted(root.glob('*.receipt.json')):
        r=json.loads(receipt.read_text());lang=r['language']
        if r['exit_code']:
            reports.append(dict(language=lang,status='failed'));continue
        path=root/lang/'candidates.sqlite'
        groups=defaultdict(lambda:dict(sentences=set(),documents=set(),edits=set(),rules=set()))
        db=sqlite3.connect(f'file:{path}?mode=ro',uri=True)
        rows=0
        for (payload,) in db.execute('select payload from candidates'):
            p=json.loads(payload);rows+=1
            for e in p['edits']:
                key=(p['split'],p['view'],e['taxonomy']['family'])
                g=groups[key];g['sentences'].add(p['original']);g['documents'].add(p['document_id'])
                g['edits'].add((e['original'].lower(),e['replacement'].lower()));g['rules'].add(e['rule_id'])
        db.close()
        reports.append(dict(language=lang,status='unaudited_candidates',candidate_rows=rows,
            generation_sha256=file_hash(root/lang/'generation.json'),families=[dict(split=s,view=v,family=f,
                distinct_sentences=len(x['sentences']),distinct_documents=len(x['documents']),
                distinct_edits=len(x['edits']),rules=sorted(x['rules'])) for (s,v,f),x in sorted(groups.items())]))
    return dict(status='candidate_support_not_linguistic_validation',source=str(root.resolve()),reports=reports)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();write(a.output,report(a.input))

if __name__=='__main__':main()
