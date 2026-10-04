"""CPU targeted corpus support diagnostic using unchanged shared generation."""
import json,gzip,re,hashlib,argparse
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from dala.profiles import load_profile
from dala.parsing import load_parser
from dala.language_packs.morphology import MorphologyPack
from dala.morphology_check import MorphologyCheck
from dala.edits import apply_edits
from dala.pair_pipeline import split_for
ROOT=Path(__file__).resolve().parents[1]
PROFILE=ROOT/'la_output/resources/lithuanian-extension-v7/lt/profile.json'
OUT=ROOT/'wiki/artifacts/lithuanian-extension-v7'
W={}

def init():
    p=load_profile(PROFILE);pack=MorphologyPack(p);book=pack.load_rulebook(p['rulebook'])
    W.update(pack=pack,book=book,nlp=load_parser(p),checker=MorphologyCheck(p))

def process(item):
    pack=W['pack'];rows=[];counts=Counter()
    doc=W['nlp'](item['text'])
    if doc is None:return [],{'parse_rejected':1}
    for sent in doc.sents:
        reason=pack.sentence_rejection(sent,set())
        if reason:counts['source_'+reason]+=1;continue
        counts['eligible_sentences']+=1
        for e in pack.candidates(sent,W['book']):
            if e.corruption_type not in {'verb_person_agreement','verb_number_agreement','verb_governed_case'} and not e.rule_id.startswith('lt_observed'):continue
            corrupted=apply_edits(sent.text,[e]);record=e.record();record.update(corrupted_start=e.start,corrupted_end=e.start+len(e.replacement))
            checked,reason=W['checker'].screen(sent.text,corrupted,[record])
            if reason:counts['checker_'+reason]+=1;continue
            token=next(t for t in sent if t.idx-sent.start_char==e.start)
            rows.append(dict(source=item['source'],document_id=item['document_id'],split=item['split'],original=sent.text,corrupted=corrupted,edit=record,lemma=token.lemma_,controller_lemma=token.head.lemma_,checker=checked))
    return rows,dict(counts)

def main():
    global OUT
    cli=argparse.ArgumentParser();cli.add_argument('--government-only',action='store_true');cli.add_argument('--limit',type=int,default=350);args=cli.parse_args()
    if args.government_only:OUT=OUT/'government-retrieval'
    OUT.mkdir(parents=True,exist_ok=True)
    p=load_profile(PROFILE);m=json.loads((Path(p['resource_directory'])/'morphology.json').read_text())
    governors={'ieškoti','norėti','laukti','mokytis','pasakyti','paskirti','nupirkti','padėti','priklausyti','vadovauti'}
    govforms={f for e in m if e['lemma'] in governors and e['features'].get('VerbForm')=='Fin' for f in e['forms']}
    with gzip.open(p['rulebook'],'rt') as f:book=json.load(f)
    observed={w for r in book['rules'] if r['operator']=='observed_nonword' for w in r['mappings']}
    buckets=defaultdict(list)
    for source in json.loads(Path(p['sources_config']).read_text())['sources']:
        for line in Path(source['path']).open():
            row=json.loads(line);doc=hashlib.sha256((source['dataset']+'\0'+row['source_document_id']).encode()).hexdigest()
            for paragraph in row['text'].splitlines():
                if not 35<=len(paragraph)<=800:continue
                words=set(re.findall(r'[^\W\d_]+',paragraph.lower()))
                groups=[]
                if {'aš','tu','mes','jūs'} & words:groups.append('first_second')
                if {'jis','ji','jie','jos'} & words:groups.append('third_person')
                if govforms & words:groups.append('government')
                if args.government_only:
                    if not govforms & words:continue
                    groups=['government']
                if not args.government_only and observed & words:groups.append('observed')
                item=dict(text=paragraph,document_id=doc,split=split_for(doc,4242),source=source['name'])
                for group in groups:buckets[group].append(item)
    chosen={}
    for group,items in buckets.items():
        counts=Counter();total=0
        for item in sorted(items,key=lambda r:hashlib.sha256((r['document_id']+r['text']).encode()).digest()):
            if counts[item['document_id']]>=3:continue
            key=item['document_id']+'\0'+item['text'];chosen[key]=item;counts[item['document_id']]+=1;total+=1
            if total>=args.limit:break
    counts=Counter();allrows=[]
    with ProcessPoolExecutor(max_workers=8,initializer=init) as pool:
        for i,(rows,rejections) in enumerate(pool.map(process,chosen.values(),chunksize=8),1):
            allrows.extend(rows);counts.update(rejections)
            if i%100==0:print(i,'paragraphs',len(allrows),'edits',flush=True)
    unique={(r['document_id'],r['original'],r['corrupted']):r for r in allrows};rows=list(unique.values())
    (OUT/'support-pairs.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    families={}
    for family in sorted({r['edit']['corruption_type'] for r in rows}):
        group=[r for r in rows if r['edit']['corruption_type']==family]
        families[family]=dict(pairs=len(group),sentences=len({r['original'] for r in group}),documents=len({r['document_id'] for r in group}),lemmas=sorted({r['lemma'] for r in group}),controllers=sorted({r['controller_lemma'] for r in group}),splits={s:len({r['original'] for r in group if r['split']==s}) for s in ['train','validation','test']})
    report=dict(status='targeted CPU corpus diagnostic; not representative production proportions or model audited',selected_paragraphs=len(chosen),retrievable_paragraphs={k:len(v) for k,v in buckets.items()},counts=counts,families=families)
    (OUT/'support.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(report,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
