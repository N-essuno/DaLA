import argparse,json,sys
from pathlib import Path
from scripts.dala_v2 import read_json
from dala.parsing import load_parser
from dala.pair_pipeline import load_adapter
from dala.profiles import resource
cli=argparse.ArgumentParser(description='Agent-authored parser probes; not human validation or corpus yield.')
cli.add_argument('--language',required=True);cli.add_argument('--input',type=Path,required=True)
cli.add_argument('--examples',type=Path,default=Path('config/linguistic-expansion/parser-probes.json'))
a=cli.parse_args();lang=a.language;root=a.input/lang
profile=read_json(root/'profile.json');adapter=load_adapter(profile)
book=read_json(profile['rulebook']) if lang=='da' else adapter.load_rulebook(resource(profile,'rulebook'))
examples=read_json(a.examples)[lang]
if profile.get('parser_backend')=='conllu':
 (root/'parser-probes.json').write_text(json.dumps(dict(status='not_applicable',reason='Annotated source adapter cannot parse authored examples')))
 sys.exit(0)
nlp=load_parser(profile);out=[]
for text in examples:
 doc=nlp(text)
 for sent in doc.sents if doc is not None else []:
  rejection=adapter.sentence_rejection(sent,{r['incorrect'] for r in book['rules'] if r.get('family')=='spelling' and 'incorrect' in r})
  edits=[e for e in adapter.candidates(sent,book) if any(v in e.rule_id for v in ['_v2_','_v3_'])] if not rejection else []
  out.append(dict(text=sent.text,source_rejection=rejection,context_diagnostics=dict(getattr(adapter,'context_diagnostics',{})),edits=[dict(rule_id=e.rule_id,original=e.original,replacement=e.replacement) for e in edits],tokens=[dict(text=t.text,pos=t.pos_,dep=t.dep_,head=t.head.text,morph=str(t.morph)) for t in sent]))
(root/'parser-probes.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
print(lang,sum(len(r['edits']) for r in out),flush=True)
