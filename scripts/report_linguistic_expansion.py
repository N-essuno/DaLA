"""Report distinct source support for expanded rules, never acceptance counts."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sqlite3
from scripts.dala_v2 import read_json,write,file_hash


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();reports=[]
    for receipt in sorted(args.input.glob('*.receipt.json')):
        r=read_json(receipt);lang=r['language'];path=args.input/lang/'candidates.sqlite'
        if r['exit_code'] or not path.exists():
            reports.append(dict(language=lang,status='failed',receipt=r));continue
        db=sqlite3.connect(f'file:{path}?mode=ro',uri=True)
        groups=defaultdict(lambda:dict(originals=set(),documents=set(),edits=set()))
        total=db.execute('select count(*) from candidates').fetchone()[0]
        for (payload,) in db.execute('select payload from candidates'):
            pair=json.loads(payload)
            for edit in pair['edits']:
                if not any(v in edit['rule_id'] for v in ['_v2_','_v3_']):continue
                key=(pair['split'],edit['rule_id'],edit['taxonomy']['family'])
                g=groups[key];g['originals'].add((pair['document_id'],pair['original']));g['documents'].add(pair['document_id']);g['edits'].add((edit['original'].lower(),edit['replacement'].lower()))
        db.close()
        reports.append(dict(language=lang,status='unaudited_candidate_support',candidate_rows=total,
            generation_sha256=file_hash(args.input/lang/'generation.json'),rules=[dict(split=s,rule_id=r,family=f,
            distinct_originals=len(v['originals']),distinct_documents=len(v['documents']),distinct_edits=len(v['edits'])) for (s,r,f),v in sorted(groups.items())]))
    write(args.output,dict(status='candidate_yield_not_accepted_or_native_validated',reports=reports,
         completed_languages=len(reports),source=str(args.input.resolve()),human_validation=False))

if __name__=='__main__':main()
