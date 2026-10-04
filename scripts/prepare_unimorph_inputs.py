"""Convert explicitly configured lexical tags without silently dropping unknowns.

UniMorph supplies descriptive lexical evidence, not a normative dictionary. Only
UD training lemmas are expanded. All retained ambiguous/incomplete analyses remain
available to the compiler's syncretism veto, even when not usable for generation.
"""
import argparse
from collections import Counter, defaultdict
import json
import unicodedata
from pathlib import Path

from dala.common_pile import sha256_file
from dala.lexical_resources import is_lexical_word


def convert(lemma, form, tags, recipe):
    tags = tags.split(';')
    features, positions, unknown = {}, set(), []
    for tag in tags:
        values = recipe['tags'].get(tag)
        if values is None:
            unknown.append(tag)
            continue
        for key, value in values.items():
            if key == 'pos': positions.add(value)
            elif key in features and features[key] != value:
                features[key] = ','.join(sorted(set(features[key].split(',')) | set(value.split(','))))
            else: features[key] = value
    if len(positions) != 1: return None
    pos = next(iter(positions))
    for condition in recipe.get('conditions', []):
        if set(condition.get('all', [])) <= set(tags) and not set(condition.get('none', [])) & set(tags):
            for key in condition.get('remove', []): features.pop(key, None)
            features.update(condition.get('set', {}))
    for key, value in recipe.get('defaults', {}).get(pos, {}).items():
        features.setdefault(key, value)
    for rewrite in recipe.get('form_rewrites',[]):
        if rewrite.get('language')!=recipe['language'] or not rewrite.get('source'):
            raise ValueError('Form notation rewrite requires language-owned evidence')
        if pos in rewrite['pos'] and all(features.get(k) in values for k,values in rewrite['features'].items()):
            import re
            form=re.sub(rewrite['pattern'],rewrite['replacement'],form,count=1)
    return dict(lemma=lemma.casefold(), pos=pos, features=features, forms=[form.lower()],
                evidence_kind='unimorph_descriptive_paradigm', generation_eligible=not unknown,
                unmapped_tags=sorted(set(unknown)), raw_tags=';'.join(tags))


def normalize_surface(value, recipe):
    """Apply only explicitly reviewed source-notation normalization."""
    marks = recipe.get('source_notation_marks', [])
    if any(len(mark) != 1 or not unicodedata.combining(mark) for mark in marks):
        raise ValueError('Source notation removals must be combining marks')
    if marks and not recipe.get('source_notation_evidence'):
        raise ValueError('Source notation normalization requires evidence')
    return unicodedata.normalize('NFC', ''.join(
        c for c in unicodedata.normalize('NFD', value) if c not in marks))


def prepare(recipe, base, morphology_root=None, upstream_root=None):
    language = recipe['language']
    old = (morphology_root or base.parent / 'european') / language
    original = json.loads((old / 'morphology.json').read_text())
    lemmas = {a['lemma'] for a in original}
    verb_lemmas={a['lemma'] for a in original if a['pos'] in {'VERB','AUX'}}
    folder = (upstream_root / language if upstream_root else base / 'unimorph' / recipe['resource'])
    receipt = json.loads((folder / 'receipt.json').read_text())
    rows, stats, unknown = [], Counter(), Counter()
    for record in receipt['files']:
        if record['file'] not in recipe['files']: continue
        path = folder / record['file']
        if sha256_file(path) != record['sha256']: raise ValueError('UniMorph checksum mismatch')
        for line in path.open():
            fields = line.rstrip('\n').split('\t')
            if len(fields) != 3: stats['blank_or_nonrecord_lines'] += 1; continue
            lemma, form, tags = fields
            raw_lemma,raw_form=lemma,form
            lemma, form = normalize_surface(lemma, recipe), normalize_surface(form, recipe)
            stats['rows'] += 1
            if 'V' in tags.split(';') and ' ' in lemma and recipe.get('compound_light_verbs'):
                prefix,head=lemma.rsplit(' ',1)
                if head in recipe['compound_light_verbs'] and form.startswith(prefix+' '):
                    lemma=head;form=form[len(prefix)+1:];stats['compound_light_verb_projection']+=1
            suffix=recipe.get('verb_infinitive_suffix')
            if suffix and 'V' in tags.split(';') and lemma.endswith(suffix) and lemma[:-len(suffix)] in verb_lemmas:
                lemma=lemma[:-len(suffix)];stats['native_verb_lemma_alignment']+=1
            if lemma.casefold() not in lemmas: stats['outside_training_lemma_inventory'] += 1; continue
            if not is_lexical_word(lemma,recipe.get('word_internal_characters',())) or not is_lexical_word(form,recipe.get('word_internal_characters',())): stats['not_single_alphabetic_word'] += 1; continue
            entry = convert(lemma, form, tags, recipe)
            if entry is None: stats['ambiguous_or_unknown_pos'] += 1; continue
            if (lemma,entry['forms'][0])!=(raw_lemma,raw_form):entry.update(raw_lemma=raw_lemma,raw_form=raw_form)
            rows.append(entry);unknown.update(entry['unmapped_tags'])
            stats['generation_eligible' if entry['generation_eligible'] else 'veto_only_unknown_tags'] += 1
    # Projected light-verb paradigms can recur under many compound prefixes.
    # Collapse identical analyses while retaining every distinct source spelling.
    unique={}
    for row in rows:
        core={k:v for k,v in row.items() if k not in {'raw_lemma','raw_form'}}
        key=json.dumps(core,ensure_ascii=False,sort_keys=True)
        if key not in unique:unique[key]=dict(core,source_spellings=[])
        if 'raw_lemma' in row:
            origin={'lemma':row['raw_lemma'],'form':row['raw_form']}
            if origin not in unique[key]['source_spellings']:unique[key]['source_spellings'].append(origin)
    stats['duplicate_analyses_collapsed']=len(rows)-len(unique)
    rows=list(unique.values())
    for row in rows:
        if not row['source_spellings']:row.pop('source_spellings')
    output = base / 'converted' / language
    output.mkdir(parents=True, exist_ok=True)
    (output / 'lexical-analyses.json').write_text(json.dumps(rows, ensure_ascii=False) + '\n')
    report = dict(language=language, surface_normalization='unicode_lower', recipe=recipe, upstream=receipt, counts=dict(stats),
                  unmapped_tags=dict(unknown), distinct_lemmas=len({a['lemma'] for a in rows}),
                  sha256=sha256_file(output / 'lexical-analyses.json'),
                  status='descriptive lexical evidence; not normative or human validated')
    (output / 'receipt.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(language, report['distinct_lemmas'], dict(stats), flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,default=Path('la_output/resources/european-expansion'))
    parser.add_argument('--recipes',type=Path,default=Path('config/european-expansion/morphology'))
    parser.add_argument('--morphology-root',type=Path)
    parser.add_argument('--upstream-root',type=Path)
    args=parser.parse_args()
    for path in sorted(args.recipes.glob('*.json')):
        recipe=json.loads(path.read_text())
        if path.stem != recipe['language']: raise ValueError('Lexical recipe language mismatch')
        prepare(recipe,args.base,args.morphology_root,args.upstream_root)


if __name__=='__main__':main()
