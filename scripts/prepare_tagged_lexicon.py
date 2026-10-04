"""Convert a pinned tagged lexicon through an explicit language-owned recipe.

Only native training lemmas/POS are retained. Unrecognized tags stay veto-only;
this input never changes the normative dictionary. Recipes, rather than this
shared converter, define tag positions and lexical feature conventions.
"""
import argparse, collections, json, lzma, re
from pathlib import Path
from dala.common_pile import sha256_file


def convert_tag(tag, recipe):
    matches=[]
    for rule in recipe['patterns']:
        match=re.fullmatch(rule['pattern'],tag)
        if not match:continue
        features=dict(rule.get('features',{}))
        for group, mapping in rule.get('groups',{}).items():
            features.update(mapping[match[group]])
        matches.append((rule['pos'],features))
    if len(matches)>1:raise ValueError('Overlapping lexical tag recipes: '+tag)
    return matches[0] if matches else None


def prepare(recipe_path,source_directory,morphology_path,output):
    recipe=json.loads(recipe_path.read_text());receipt=json.loads((source_directory/'receipt.json').read_text())
    if receipt['language']!=recipe['language']:raise ValueError('Lexical source language mismatch')
    path=source_directory/recipe['file']
    if sha256_file(path)!=receipt['sha256']:raise ValueError('Lexical source checksum mismatch')
    if output.exists():raise FileExistsError(output)
    training=json.loads(morphology_path.read_text());known=collections.defaultdict(set);lexical_features=collections.defaultdict(lambda:collections.defaultdict(set))
    for row in training:
        known[row['lemma']].add(row['pos'])
        for feature in recipe.get('lemma_features',{}).get(row['pos'],[]):
            lexical_features[(row['lemma'],row['pos'])][feature].add(row['features'].get(feature))
    rows=[];counts=collections.Counter();unmapped=collections.Counter()
    with (lzma.open(path,'rt') if path.suffix=='.xz' else path.open()) as source:
        for line in source:
            fields=line.split()
            if len(fields)!=3:counts['nonrecord']+=1;continue
            lemma,form,tag=fields;lemma=lemma.lower();form=form.lower()
            if lemma not in known:counts['outside_native_training']+=1;continue
            if not lemma.isalpha() or not form.isalpha():counts['nonword']+=1;continue
            result=convert_tag(tag,recipe)
            positions,features=result if result else (recipe['unknown_pos_by_prefix'].get(tag[0],[]),{})
            for pos in set(positions)&known[lemma]:
                feats=dict(features)
                for key,values in lexical_features[(lemma,pos)].items():
                    if len(values)==1 and None not in values:feats[key]=next(iter(values))
                rows.append(dict(lemma=lemma,pos=pos,features=feats,forms=[form],raw_tags=tag,
                    generation_eligible=result is not None,evidence_kind='lexicon_descriptive_paradigm'))
                counts['eligible' if result else 'veto_only']+=1
                if result is None:unmapped[tag]+=1
    output.mkdir(parents=True)
    dest=output/'analyses.json';dest.write_text(json.dumps(rows,ensure_ascii=False)+'\n')
    report=dict(language=recipe['language'],surface_normalization='unicode_lower',source_url=receipt['source_url'],
        source=receipt,recipe=recipe,recipe_sha256=sha256_file(recipe_path),training_morphology_sha256=sha256_file(morphology_path),
        sha256=sha256_file(dest),counts=dict(counts),unmapped_tags=dict(unmapped),status='descriptive, dictionary-screened at runtime; not native human validated')
    (output/'receipt.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(recipe['language'],dict(counts),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--recipe',type=Path,required=True);p.add_argument('--source-directory',type=Path,required=True);p.add_argument('--morphology',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    prepare(a.recipe,a.source_directory,a.morphology,a.output)

if __name__=='__main__':main()
