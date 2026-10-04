"""Retrieve real source paragraphs for a sparse family; no synthetic training rows."""
import argparse,json,re,time
from pathlib import Path
from collections import Counter
from scripts.dala_v2 import read_json,write,book_for
from scripts.run_additional_v2 import initialize,process,source_documents,WORKER

def main():
 p=argparse.ArgumentParser();p.add_argument('--inventory',type=Path,required=True);p.add_argument('--language',required=True);p.add_argument('--family',required=True);p.add_argument('--pattern',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=80);a=p.parse_args()
 e=next(x for x in read_json(a.inventory)['languages'] if x['language']==a.language);a.output.mkdir(parents=True,exist_ok=False)
 e['profile']['prior_index_sha256']=e['prior_release']['sha256'];initialize(e,a.output)
 pattern=re.compile(a.pattern,re.I);counts=Counter();samples=[];documents=[];started=time.time()
 for document in source_documents(e):
  counts['chunks_scanned']+=1
  if not pattern.search(document['text']):continue
  for text,offset in WORKER['adapter'].paragraphs(document):
   if not pattern.search(text):continue
   parsed=WORKER['nlp'](text)
   if parsed is None:continue
   for sent in parsed.sents:
    if not pattern.search(sent.text):continue
    reason=WORKER['adapter'].sentence_rejection(sent,WORKER['misspellings']);counts['source:'+str(reason)]+=1
    edits=[edit for edit in WORKER['adapter'].candidates(sent,WORKER['book']) if edit.corruption_type==a.family or (a.family=='duplicate_consonant' and edit.rule_id in {'cs_v2_curated_spelling_77c23fa0b423','cs_v2_curated_spelling_2456f3709fc5'})]
    counts['raw_edits']+=len(edits)
    samples.append(dict(text=sent.text,document_id=document['document_id'],source_rejection=reason,edits=[dict(rule_id=x.rule_id,original=x.original,replacement=x.replacement) for x in edits],tokens=[dict(text=t.text,lemma=t.lemma_,pos=t.pos_,dep=t.dep_,head=t.head.text,morph=str(t.morph)) for t in sent]))
    if edits and not reason:documents.append(document)
    if len(samples)>=a.limit:break
   if len(samples)>=a.limit:break
  if len(samples)>=a.limit:break
 write(a.output/'report.json',dict(language=a.language,family=a.family,counts=dict(counts),context_diagnostics=dict(getattr(WORKER['adapter'],'context_diagnostics',{})),samples=samples,seconds=time.time()-started))
 seen=set()
 with (a.output/'documents.jsonl').open('w') as out:
  for d in documents:
   if d['_task_key'] not in seen:out.write(json.dumps(d,ensure_ascii=False)+'\n');seen.add(d['_task_key'])
 print(a.language,dict(counts),'licensed source chunks',len(seen),flush=True)
 WORKER['stack'].close()

if __name__=='__main__':main()
