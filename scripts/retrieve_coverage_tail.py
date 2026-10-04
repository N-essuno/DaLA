"""Find same-source coverage opportunities using language-owned search patterns.

Patterns are retrieval hints only. The unchanged production parser, grammar
licensing, lexical checks, v1 exclusion and split rules still decide admission.
"""
import argparse,json,re,sqlite3,time
from pathlib import Path
from collections import Counter
from scripts.run_additional_v2 import source_documents
from dala.coverage_v2 import evaluation_view
from dala.pair_pipeline import split_for


def main():
 p=argparse.ArgumentParser();p.add_argument('--inventory',type=Path,required=True);p.add_argument('--language',required=True);p.add_argument('--selectors',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--per-cell',type=int,default=100);p.add_argument('--seconds',type=float,default=120);a=p.parse_args()
 entry=next(e for e in json.loads(a.inventory.read_text())['languages'] if e['language']==a.language)
 spec=json.loads(a.selectors.read_text());assert spec['language']==a.language
 patterns={f:re.compile(pattern,re.I) for f,pattern in spec['patterns'].items()}
 status=json.loads((a.checkpoint/'status.json').read_text());need={(s,f) for s,fs in status['families'].items() for f,n in fs.items() if n<(1000 if s.startswith('train/') else 100) and f in patterns}
 db=sqlite3.connect((a.checkpoint/'candidates.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
 a.output.mkdir(parents=True,exist_ok=False);start=time.time();scanned=Counter();selected=Counter();written=set();counts=Counter();reason='source_exhausted'
 with (a.output/'documents.jsonl').open('w') as out:
  for d in source_documents(entry):
   counts['chunks_scanned']+=1
   if time.time()-start>a.seconds:reason='time_budget';break
   split=d.get('split') or split_for(d['document_id'],4242,entry['profile'].get('splits'));scope=split+'/'+evaluation_view(d['document_id'],split)
   matched=[f for f,pat in patterns.items() if (scope,f) in need and pat.search(d['text'])]
   for f in matched:scanned[scope+'|'+f]+=1
   if not any(selected[scope+'|'+f]<a.per_cell for f in matched):continue
   key=d.get('_task_key',d['document_id'])
   if db.execute('select 1 from completed where stage=? and key=?',('fresh',key)).fetchone():counts['already_processed']+=1;continue
   if key in written:continue
   out.write(json.dumps(d,ensure_ascii=False)+'\n');written.add(key)
   for f in matched:selected[scope+'|'+f]+=1
   if all(selected[s+'|'+f]>=a.per_cell for s,f in need):reason='retrieval_budget_filled';break
 report=dict(language=a.language,seconds=time.time()-start,stop_reason=reason,counts=dict(counts),matching_chunks=dict(scanned),selected_chunks=dict(selected),unique_selected_chunks=len(written),per_cell_budget=a.per_cell,quality='Unmodified source chunks; retrieval hints only, not grammatical validation')
 (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n');db.close();print(json.dumps(report),flush=True)

if __name__=='__main__':main()
