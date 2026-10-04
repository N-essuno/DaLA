"""Convert an explicitly selected native Apertium variant into lexical evidence.

The recipe supplies tags, POS and feature semantics. Unknown tags remain veto
evidence; dictionary filtering never promotes generated forms to clean words.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from spylls.hunspell import Dictionary


def analysis(line, recipe):
    fields=line.rstrip().split(':')
    if len(fields)==2:form,tagged=fields;direction='both'
    elif len(fields)==3 and fields[1] in {'<','>'}:form,direction,tagged=fields
    else:return None
    lemma=tagged.split('<',1)[0]
    if not form.isalpha() or not lemma.isalpha():return None
    tags=re.findall(r'<([^>]+)>',tagged)
    if not tags or tags[0] not in recipe['pos']:return None
    pos=recipe['pos'][tags[0]]
    for override in recipe.get('pos_overrides',[]):
        if set(override['tags'])<=set(tags):pos=override['pos']
    features={};unknown=[];conflicting=False
    for tag in tags[1:]:
        if tag not in recipe['tags']:unknown.append(tag);continue
        for key,value in recipe['tags'][tag].items():
            if key in features and features[key]!=value:
                features[key]=','.join(sorted(set(features[key].split(','))|set(value.split(','))))
                conflicting=True
            else:features[key]=value
    return dict(lemma=lemma.lower(),pos=pos,features=features,forms=[form.lower()],
                generation_eligible=not unknown and not conflicting and direction!='>',raw_tags=tags,
                unknown_tags=unknown,evidence_kind='lexicon_descriptive_paradigm')


def prepare(recipe_path, source, output):
    recipe=json.loads(recipe_path.read_text())
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    if digest!=recipe['source_sha256']:raise ValueError('Lexicon checksum mismatch')
    if not recipe.get('variant') or not recipe.get('variant_source'):raise ValueError('Explicit native variant required')
    if output.exists():raise FileExistsError(output)
    dictionary=Dictionary.from_files(recipe['dictionary_prefix'])
    recognized={};grouped=defaultdict(set);counts=Counter();unknown=Counter()
    for line in source.open():
        counts['input_rows']+=1;row=analysis(line,recipe)
        if row is None:counts['unsupported_record']+=1;continue
        lemma=row['lemma']
        if lemma not in recognized:recognized[lemma]=dictionary.lookup(lemma)
        if not recognized[lemma]:counts['lemma_outside_native_dictionary']+=1;continue
        key=(lemma,row['pos'],tuple(sorted(row['features'].items())),row['generation_eligible'])
        grouped[key].update(row['forms']);unknown.update(row['unknown_tags'])
        counts['eligible_rows' if row['generation_eligible'] else 'veto_only_rows']+=1
    rows=[dict(lemma=l,pos=p,features=dict(f),forms=sorted(words),generation_eligible=eligible,
               evidence_kind='lexicon_descriptive_paradigm') for (l,p,f,eligible),words in sorted(grouped.items())]
    output.mkdir(parents=True);dest=output/'analyses.json';dest.write_text(json.dumps(rows,ensure_ascii=False)+'\n')
    receipt=dict(language=recipe['language'],surface_normalization='unicode_lower',source_url=recipe['variant_source'],
        source_sha256=digest,recipe=recipe,recipe_sha256=hashlib.sha256(recipe_path.read_bytes()).hexdigest(),
        sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),counts=dict(counts),analyses=len(rows),unknown_tags=dict(unknown),
        status='Native-variant descriptive paradigms with native dictionary lemma filter; no parser or human linguistic validation')
    (output/'receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    print(recipe['language'],len(rows),dict(counts),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--recipe',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();prepare(a.recipe,a.source,a.output)


if __name__=='__main__':main()
