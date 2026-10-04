"""Convert explicitly selected native XML paradigms using a declarative recipe."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from dala.common_pile import sha256_file
from scripts.prepare_european_sources import write


def entries(item,recipe,counts):
    ns=recipe.get('namespaces',{})
    lemma=item.findtext(recipe['lemma_path'],namespaces=ns)
    if not lemma or not lemma.strip().isalpha():
        counts['nonword_lemma']+=1;return
    lemma=lemma.strip().lower()
    for group in recipe['groups']:
        condition=group.get('condition')
        if condition:
            node=item.find(condition['path'],ns)
            if node is None or node.get(condition['attribute']) not in condition['values']:continue
        shared={}
        for feature,selector in group.get('item_features',{}).items():
            node=item.find(selector['path'],ns)
            value=selector['values'].get(node.get(selector['attribute'])) if node is not None else None
            if value:shared[feature]=value
        for field in group['forms']:
            features=dict(shared,**field['features'])
            for node in item.findall(field['path'],ns):
                for form in re.split(recipe.get('variant_separator',r'\s*/\s*'),node.text or ''):
                    form=form.strip()
                    if not form.isalpha():
                        counts['nonword_or_multiword_form']+=1;continue
                    counts['forms']+=1
                    yield dict(lemma=lemma,pos=group['pos'],features=features,forms=[form.lower()],
                        evidence_kind='lexicon_descriptive_paradigm',generation_eligible=True,
                        source_entry_id=item.find(recipe['id_path'],ns).get(recipe['id_attribute']))


def prepare(recipe,source,output):
    if output.exists():raise FileExistsError(output)
    if sha256_file(source)!=recipe['source_sha256']:raise ValueError('Source checksum mismatch')
    grouped=defaultdict(set);ids=defaultdict(set);counts=Counter()
    for _,item in ET.iterparse(source,events=['end']):
        if item.tag!=recipe['item_tag']:continue
        counts['items']+=1
        for entry in entries(item,recipe,counts):
            key=(entry['lemma'],entry['pos'],tuple(sorted(entry['features'].items())))
            grouped[key].update(entry['forms']);ids[key].add(entry['source_entry_id'])
        item.clear()
    analyses=[dict(lemma=l,pos=p,features=dict(f),forms=sorted(forms),
        evidence_kind='lexicon_descriptive_paradigm',generation_eligible=True,
        source_entry_ids=sorted(ids[(l,p,f)])) for (l,p,f),forms in sorted(grouped.items())]
    write(output/'analyses.json',analyses)
    write(output/'receipt.json',dict(language=recipe['language'],source_url=recipe['source_url'],
        source_sha256=recipe['source_sha256'],license=recipe['license'],recipe=recipe,
        sha256=sha256_file(output/'analyses.json'),surface_normalization='unicode_lower',
        counts=dict(counts),analyses=len(analyses),quality='Native dictionary paradigms only; not observed mistake frequencies or parser validation'))
    print(recipe['language'],dict(counts),'analyses',len(analyses),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--recipe',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();prepare(json.loads(a.recipe.read_text()),a.source,a.output)


if __name__=='__main__':main()
