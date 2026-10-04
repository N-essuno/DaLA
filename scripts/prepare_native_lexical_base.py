"""Bootstrap descriptive native resources for the existing expansion assembler.

No training annotations are invented. The empty reference source must be
replaced by an explicitly reviewed evaluation route before coverage admission.
"""
import argparse
import gzip
import json
from pathlib import Path
from dala.common_pile import sha256_file
from scripts.prepare_european_sources import write


def prepare(spec_path, lexical, dictionary, parser_profile, root):
    spec=json.loads(spec_path.read_text());language=spec['language']
    if spec_path.stem!=language:raise ValueError('Language specification mismatch')
    lr=json.loads((lexical/'receipt.json').read_text())
    dr=json.loads((dictionary/'receipt.json').read_text())
    if lr['language']!=language or dr['language']!=language:raise ValueError('Foreign native input')
    if sha256_file(lexical/'analyses.json')!=lr['sha256']:raise ValueError('Native lexicon changed')
    version=spec['resource_version'];base=root/'la_output/resources/european'/f'{language}-{version}'
    converted=root/'la_output/resources/wave4/native-converted-v1'/language
    profile_path=root/'config/languages'/f'{language}.json'
    if base.exists() or converted.exists() or profile_path.exists():raise FileExistsError('Native bootstrap output exists')
    base.mkdir(parents=True);converted.mkdir(parents=True)
    files=[]
    for item in dr['files']:
        source=dictionary/Path(item['path']).name
        if sha256_file(source)!=item['sha256']:raise ValueError('Dictionary changed')
        dest=base/source.name;dest.symlink_to(source.resolve())
        files.append(dict(item,path=str(dest)))
    write(base/'morphology.json',[])
    receipt=dict(language=language,surface_normalization='unicode_lower',files=files,
                 morphology_sha256=sha256_file(base/'morphology.json'),morphology_analyses=0,
                 morphology_scope='No mined training annotations; descriptive native lexicon supplied separately')
    write(base/'receipt.json',receipt)
    morphology=json.loads((lexical/'analyses.json').read_text())
    pp=json.loads(parser_profile.read_text());settings=pp['parser_settings']
    syntax=json.loads(Path(settings['specification']).read_text())
    if pp['language']!=language or syntax['language']!=language:raise ValueError('Foreign syntax input')
    for form,rows in syntax['closed_forms'].items():
        morphology.extend(dict(row,forms=[form]) for row in rows)
    write(converted/'lexical-analyses.json',morphology)
    write(converted/'receipt.json',dict(lr,sha256=sha256_file(converted/'lexical-analyses.json'),
        upstream_analyses_sha256=lr['sha256'],closed_forms_specification=settings['specification'],
        closed_forms_sha256=sha256_file(Path(settings['specification'])),
        scope='Native descriptive paradigms and separately sourced native closed classes; no gold parse or normative promotion'))
    rules=[dict(r,id=language+'_spelling_'+r['operation'],language=language,family='spelling',operator='character_edit',
                requires_lexical_screen=True,sources=['dictionary'],active=True,
                evidence_kind='synthetic_nonword_generator_not_observed_substitution') for r in spec['spelling']]
    book=dict(schema_version=1,language=language,surface_normalization='unicode_lower',
        edit_validator='dala.language_packs.morphology:permits',sources={'morphology':receipt,
        'dictionary':dict(language=language,receipt=dr),'ud_syntax':dict(language=language,
        description='Compatibility source key; native language-owned bounded grammar, not UD training annotations',specification=str(spec_path),sha256=sha256_file(spec_path))},rules=rules)
    with gzip.open(base/'rules.json.gz','wt') as f:json.dump(book,f,ensure_ascii=False)
    write(base/'reference-sources.json',{'sources':[]});write(base/'exclusions.json',[])
    profile=dict(pp,schema_version=1,name='DaLA '+spec['name']+' native lexical diagnostic',mode='pairs',
        parser_backend='bounded_native',parser='bounded-native-'+language,parser_threads=1,
        sources={'adapter':'canonical_jsonl'},sources_config=str(base/'reference-sources.json'),
        exclusions=str(base/'exclusions.json'),rulebook=str(base/'rules.json.gz'),resource_directory=str(base),
        adapter='dala.language_packs.morphology:MorphologyPack',checker={'mode':'morphology','workers':1},
        selection={'strategy':'hash_rotate_grammar_then_spelling','max_errors':1,'priority':[r['family'] for r in spec['grammar']]},
        prompts=spec['prompts'],morphology_options=spec.get('morphology_options',{}),
        lexical_backend=spec.get('lexical_backend',{}),dictionary_case_variants=spec.get('dictionary_case_variants',False),
        capitalized_corruption_pos=spec.get('capitalized_corruption_pos',[]),
        curation=dict(min_words=7,max_words=35,max_sentence_chars=320,max_paragraph_chars=6000,
                      source_risk_patterns=spec.get('source_risk_patterns',[])),
        release_policy={'status':'diagnostic_only_missing_reference_validation','gpu_audit_required':True})
    write(profile_path,profile)
    print(language,'native bootstrap only; not admitted',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ['spec','lexical','dictionary','parser-profile']:p.add_argument('--'+flag,type=Path,required=True)
    a=p.parse_args();prepare(a.spec.resolve(),a.lexical.resolve(),a.dictionary.resolve(),a.parser_profile.resolve(),Path(__file__).resolve().parents[1])


if __name__=='__main__':main()
