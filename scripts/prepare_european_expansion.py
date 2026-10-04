"""Assemble versioned lexical/evidence inputs for the existing shared pipeline."""
import argparse
import gzip
import json
from pathlib import Path

from dala.common_pile import sha256_file
from dala.rule_compiler import compile_inflections
from scripts.prepare_european_sources import write

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'la_output/resources/european-expansion'


def prepare(language,run_id,source_run,*,base=BASE,spec_root=None,profile_root=None,attested_only=False,converted_root=None):
    spec_root=spec_root or ROOT/'config/european'
    spec=json.loads((spec_root/f'{language}.json').read_text())
    if spec['language'] != language:raise ValueError('Specification language mismatch')
    profile_path=profile_root/f'{language}.json' if profile_root else base/source_run/language/'profile.json'
    profile=json.loads(profile_path.read_text())
    if profile['language'] != language:raise ValueError('Profile language mismatch')
    resource_version=spec.get('resource_version')
    old=ROOT/'la_output/resources/european'/(language+('-'+resource_version if resource_version else ''))
    converted=(converted_root or base/'converted')/language
    output=base/run_id/language
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True)
    for path in old.iterdir():
        if path.name not in {'morphology.json','receipt.json','rules.json.gz'}:
            (output/path.name).symlink_to(path.resolve(),target_is_directory=path.is_dir())
    receipt=json.loads((old/'receipt.json').read_text())
    lexical_receipt=(dict(language=language,surface_normalization='unicode_lower',
                          mode='attested_only',description='No supplementary descriptive lexicon supplied.')
                     if attested_only else json.loads((converted/'receipt.json').read_text()))
    if receipt.get('surface_normalization') != 'unicode_lower' or lexical_receipt.get('surface_normalization') != 'unicode_lower':
        raise ValueError('Rebuild base and lexical resources with orthography-preserving preparation')
    if lexical_receipt['language']!=language:raise ValueError('Lexical language mismatch')
    if not attested_only and sha256_file(converted/'lexical-analyses.json')!=lexical_receipt['sha256']:raise ValueError('Lexical analysis checksum mismatch')
    attested=json.loads((old/'morphology.json').read_text())
    if spec.get('morphology_options',{}).get('annotation_feature_defaults'):
        from dala.feature_defaults import apply_feature_defaults
        for entry in attested:
            entry['features']=apply_feature_defaults(entry['pos'],entry['features'],spec['morphology_options']['annotation_feature_defaults'])
    lexical=[] if attested_only else json.loads((converted/'lexical-analyses.json').read_text())
    # Unknown tags are retained for ambiguity vetoes, never as generators.
    # No lexical form is promoted into the normative spell-check wordlist.
    morphology=attested+lexical
    supplemental=base/'nominal-converted'/language/'analyses.json'
    if supplemental.exists():
        supplemental_receipt=json.loads(supplemental.with_name('receipt.json').read_text())
        if supplemental_receipt.get('surface_normalization') != 'unicode_lower':
            raise ValueError('Rebuild supplemental morphology with orthography-preserving preparation')
        if supplemental_receipt['language']!=language or sha256_file(supplemental)!=supplemental_receipt['sha256']:
            raise ValueError('Supplemental morphology mismatch')
        morphology+=json.loads(supplemental.read_text())
        write(output/'nominal-evidence.json',supplemental_receipt)
        receipt['files'].append(dict(path=str(output/'nominal-evidence.json'),sha256=sha256_file(output/'nominal-evidence.json'),url=supplemental_receipt['source_url']))
    if spec.get('paradigm_extensions'):
        from dala.paradigm_extensions import extend
        from dala.lexical_resources import load_dictionary
        dictionary=load_dictionary(old,spec.get('lexical_backend',{}))
        added=extend(language,morphology,spec['paradigm_extensions'],dictionary.lookup)
        morphology+=added
        write(output/'paradigm-extension-evidence.json',dict(language=language,
            specifications=spec['paradigm_extensions'],added_analyses=len(added),
            quality='Native attestation plus explicit paradigm and dictionary screening; not independently observed inflections'))
        receipt['files'].append(dict(path=str(output/'paradigm-extension-evidence.json'),sha256=sha256_file(output/'paradigm-extension-evidence.json')))
    write(output/'morphology.json',morphology)
    write(output/'lexical-evidence.json',lexical_receipt)
    lexical_source=dict(path=str(output/'lexical-evidence.json'),sha256=sha256_file(output/'lexical-evidence.json'))
    if not attested_only:
        lexical_source['url']=lexical_receipt.get('source_url') or 'https://github.com/unimorph/'+lexical_receipt['recipe']['resource']
    receipt['files'].append(lexical_source)
    receipt.update(morphology_sha256=sha256_file(output/'morphology.json'),morphology_analyses=len(morphology),
                   morphology_scope=(receipt.get('morphology_scope','Native training attestations') + ('; no supplementary lexicon' if attested_only else '; pinned descriptive lexical paradigms; not normative')),lexical_analyses=len(lexical))
    write(output/'receipt.json',receipt)
    override_path=spec_root/'grammar'/f'{language}.json' if spec_root != ROOT/'config/european' else ROOT/'config/european-expansion/grammar'/f'{language}.json'
    if override_path.exists():
        overrides=json.loads(override_path.read_text())
        if overrides['language']!=language:raise ValueError('Grammar input language mismatch')
        for definition in spec['grammar']:
            definition.update(overrides['rule_overrides'].get(definition['family'],{}))
    options=dict(spec['compiler_options'],allow_lexical_evidence=True,lexical_evidence_kinds=['unimorph_descriptive_paradigm','lexicon_descriptive_paradigm'])
    for constraint in options.get('form_constraints', []):
        if constraint.get('language') != language or not constraint.get('source'):
            raise ValueError('Form constraints require language-owned source evidence')
    rules=compile_inflections(language,morphology,spec['grammar'],options)
    with gzip.open(old/'rules.json.gz','rt') as f:book=json.load(f)
    rules.extend(r for r in book['rules'] if r['operator']=='character_edit')
    for rule in rules:
        rule['language']=language
        if rule['operator']=='dictionary_inflection':
            rule['evidence_kind']=('grammar_constraint_with_attested_forms' if attested_only else 'grammar_constraint_with_attested_and_descriptive_lexical_forms')
    book['sources']['morphology']=receipt
    for source_id,source in spec.get('grammar_sources',{}).items():
        if source.get('language')!=language:raise ValueError('Grammar source language mismatch')
        book['sources'][source_id]=source
    for definition in spec.get('spelling_generators',[]):
        if definition.get('language')!=language or not definition.get('sources'):
            raise ValueError('Spelling generators require native provenance')
        if any(s not in book['sources'] for s in definition['sources']):
            raise ValueError('Unknown spelling generator source')
        rules.append(dict(definition,id=language+'_spelling_'+definition.get('suffix',definition['operation']),
            family='spelling',operator='character_edit',active=True,requires_lexical_screen=True,
            evidence_kind='native_pattern_generalization_nonword_generator_not_observed_substitution'))
    for rule in rules:
        for source_id in rule.get('additional_sources',[]):
            if source_id not in book['sources']:raise ValueError('Unknown grammar source')
            rule['sources'].append(source_id)
    if options.get('form_constraints'):
        book['sources']['form_constraints']=dict(language=language,
            specification_sha256=sha256_file(spec_root/f'{language}.json'),
            constraints=options['form_constraints'])
        for rule in rules:
            if rule['operator']=='dictionary_inflection':rule['sources'].append('form_constraints')
    if spec.get('contextual_rules'):
        from dala.contextual_mappings import validate_rule
        for source_id,source in spec['contextual_sources'].items():
            if source.get('language')!=language:raise ValueError('Contextual source language mismatch')
            book['sources'][source_id]=source
        for rule in spec['contextual_rules']:
            validate_rule(rule,language)
            if any(s not in book['sources'] for s in rule['sources']):raise ValueError('Unknown contextual source')
            rules.append(rule)
    review_path=spec_root/'spelling'/f'{language}.json' if spec_root != ROOT/'config/european' else ROOT/'config/european-expansion/spelling'/f'{language}.json'
    if review_path.exists():
        review=json.loads(review_path.read_text())
        if review['language']!=language:raise ValueError('Spelling review language mismatch')
        evidence_path=base/'mined-evidence'/language/'spelling-candidates.json'
        if sha256_file(evidence_path)!=review['candidates_sha256']:raise ValueError('Spelling evidence checksum mismatch')
        candidates=json.loads(evidence_path.read_text())['candidates']
        index={(r['correct'],r['incorrect']):r for r in candidates}
        evidence={}
        for item in review['accepted']:
            key=(item['correct'],item['incorrect'])
            if key not in index:raise ValueError('Reviewed mapping absent from observed evidence')
            correct,incorrect=key
            if not correct.isalpha() or not incorrect.isalpha() or correct.lower()==incorrect.lower():raise ValueError('Invalid nonword mapping')
            evidence[correct+'→'+incorrect]=index[key]
            rules.append(dict(id=f'{language}_observed_spelling_{len(evidence):03}',language=language,family='spelling',operator='observed_nonword',
                              pos=['NOUN','ADJ','VERB','ADV'],mappings={correct.lower():[incorrect.lower()]},
                              correct=correct,incorrect=incorrect,requires_lexical_screen=True,sources=['observed_spelling'],
                              evidence_kind=review.get('evidence_kind','observed_correction_agent_reviewed_nonword'),audit_status='agent_provisional_not_native_validated',active=True))
        book['sources']['observed_spelling']=dict(language=language,review=review,evidence=evidence)
    if override_path.exists():
        book['sources']['grammar_extensions']=dict(language=language,sha256=sha256_file(override_path),input=overrides)
        for rule in rules:
            if rule['operator']=='dictionary_inflection':rule['sources'].append('grammar_extensions')
    book['rules']=rules
    book['surface_normalization']='unicode_lower'
    with gzip.GzipFile(filename=str(output/'rules.json.gz'),mode='wb',mtime=0) as f:f.write(json.dumps(book,ensure_ascii=False).encode())
    profile.update(resource_directory=str(output),rulebook=str(output/'rules.json.gz'),parser_skip_unalignable_sentences=True,
                   description='CPU expansion candidate; separate language inputs, descriptive lexical evidence, screened sources. No human linguistic validation.')
    if spec.get('morphology_options'):profile['morphology_options'].update(spec['morphology_options'])
    if spec.get('lexical_backend'):profile['lexical_backend']=spec['lexical_backend']
    if 'source_risk_patterns' in spec:profile['curation']['source_risk_patterns']=spec['source_risk_patterns']
    profile['curation'].update(spec.get('curation_options',{}))
    if override_path.exists():profile.update(overrides.get('profile_overrides', {}))
    profile['selection']['operator_priority']={'observed_nonword':-1}
    write(output/'profile.json',profile)
    write(output/'coverage.json',dict(language=language,analyses=len(morphology),rules=[dict(id=r['id'],family=r['family'],active=r['active'],mappings=sum(len(v) for v in r.get('mappings',{}).values())) for r in rules]))
    print(language,len(morphology),sum(sum(len(v) for v in r.get('mappings',{}).values()) for r in rules),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',default='lexical_v1');p.add_argument('--source-run',default='sources_v1');p.add_argument('--languages',nargs='+')
    p.add_argument('--base',type=Path,default=BASE);p.add_argument('--spec-root',type=Path);p.add_argument('--profile-root',type=Path)
    p.add_argument('--converted-root',type=Path,help='Versioned descriptive morphology input directory')
    p.add_argument('--attested-only',action='store_true',help='Explicitly compile without a supplementary lexical resource; never infer missing input.')
    args=p.parse_args()
    languages=args.languages or [p.name for p in sorted((args.base/'converted').iterdir()) if p.is_dir()]
    for language in languages:prepare(language,args.run_id,args.source_run,base=args.base.resolve(),spec_root=args.spec_root.resolve() if args.spec_root else None,profile_root=args.profile_root.resolve() if args.profile_root else None,attested_only=args.attested_only,converted_root=args.converted_root.resolve() if args.converted_root else None)


if __name__=='__main__':main()
