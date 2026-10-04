"""Report exact replay completion by immutable source split/view."""
import argparse,collections,json,sqlite3,time
from pathlib import Path
from dala.coverage_v2 import digest,evaluation_view
from dala.pair_pipeline import split_for
from scripts.dala_v2 import read_json,write,file_hash


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inventory',type=Path,required=True);p.add_argument('--retrieval',type=Path,required=True);p.add_argument('--database',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    receipt=read_json(a.retrieval/'retrieval.json');entry=next(x for x in read_json(a.inventory)['languages'] if x['language']==receipt['language'])
    path=a.retrieval/'priority.jsonl';sha=file_hash(path)
    if sha!=receipt['priority_sha256'] or file_hash(a.inventory)!=receipt['inventory_sha256']:raise ValueError('Changed retrieval/input identity')
    db=sqlite3.connect(a.database.resolve().as_uri()+'?mode=ro',uri=True)
    completed={k for (k,) in db.execute("select key from completed where stage='fresh'")};db.close();counts=collections.Counter()
    with path.open() as stream:
        for line in stream:
            row=json.loads(line);key=digest([row.get('_task_key',row['document_id']),'targeted-family-replay',sha]);split=row.get('split') or split_for(row['document_id'],4242,entry['profile'].get('splits'));scope=split+'/'+evaluation_view(row['document_id'],split)
            counts[scope+'|'+('completed' if key in completed else 'not_completed')]+=1
    report=dict(language=receipt['language'],at=time.time(),priority_sha256=sha,counts=dict(counts),note='Not-completed rows can include intentionally skipped satisfied scopes; interpret with matching status/family counts.')
    write(a.output,report);print(report,flush=True)


if __name__=='__main__':main()
