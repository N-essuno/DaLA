"""Versioned Dutch/Persian grammar recovery inputs; preserve earlier outputs."""
import argparse
import copy
import gzip
import json
from pathlib import Path

from dala.profiles import resource
from dala.rule_compiler import compile_inflections
from scripts.dala_v2 import book_for, file_hash, write


def prepare(inventory, language, output):
    root=Path(__file__).resolve().parents[1]
    entry=copy.deepcopy(next(e for e in json.loads(inventory.read_text())['languages'] if e['language']==language))
    profile=entry['profile']; book=book_for(entry,candidate=True)
    # Moving the profile must not rebase its inherited resource paths.
    for key in ['sources_config','exclusions','lexicon','morphology','resource_directory']:
        if profile.get(key):profile[key]=str(resource(profile,key).resolve())
    recipe=root/'config/grammar-recovery'/f'{language}.json'
    spec=json.loads(recipe.read_text())
    if spec['language']!=language or any(s['language']!=language for s in spec['sources'].values()):
        raise ValueError('Foreign grammar input')
    if output.exists():raise FileExistsError(output)
    parent=entry['candidate_rulebook_path']
    book['sources']['grammar_recovery']=dict(language=language,path=str(recipe),sha256=file_hash(recipe),specification=spec)
    additions=[]
    if language=='nl':
        profile['grammar'].update(spec.get('grammar_options',{}))
        singular=next(r for r in book['rules'] if r['id']=='subject_verb_agreement:dictionary:singular')
        additions.append(dict(id='nl_v2_nominal_number',language=language,family='subject_verb_agreement',
            operator='contextual_mapping',context='explicit_subject_mapping',pos=['VERB','AUX'],subjects=[],
            nominal_subject_pos=['NOUN'],nominal_subject_number='Sing',
            nominal_subject_excluded_lemmas=spec['nominal_subject_excluded_lemmas'],
            mappings={a:[b] for a,b in singular['mappings'].items()},sources=['grammar_recovery'],
            active=True,audit_status='pending',evidence_kind='native_grammar_with_pinned_attested_inflections'))
        allowed=set(profile['checker'].get('grammar_rule_ids_pending_gpu_audit',[]))
        allowed.update(r['id'] for r in book['rules']+additions if r['family'] in spec['generator_audit_families'])
        profile['checker']['grammar_rule_ids_pending_gpu_audit']=sorted(allowed)
    elif language=='fa':
        profile['morphology_options']['annotation_feature_defaults'].extend(spec.get('annotation_feature_defaults',[]))
        morphology=json.loads((resource(profile,'resource_directory')/'morphology.json').read_text())
        native=json.loads((root/'config/wave4/fa.json').read_text())
        definitions=[]
        for original in native['grammar']:
            if original['context']=='subordinate_mood' and spec.get('modal_controllers'):
                modal=copy.deepcopy(original)
                for key in ['clause_relations','marker_phrases','matrix_controllers','restriction']:
                    modal.pop(key,None)
                modal.update(context='modal_mood',suffix='explicit_modal',controllers=spec['modal_controllers'],
                    controller_relations=['aux'],controller_pos=['AUX'],
                    restriction='Explicit native obligation modal; present subjunctive to present indicative only. Never change licensed past indicative.')
                definitions.append(modal)
            if original['context']=='counted_noun_number':
                r=copy.deepcopy(original);r['numerals']=spec['numerals'];definitions.append(r)
            elif original.get('suffix')=='nonhuman_singular_subject':
                r=copy.deepcopy(original)
                # A possessor does not change the nonhuman head's number. The
                # closed head list, lexical-number veto and coordination guards stay.
                if spec['nominal_number_allow_nmod']:r['subject_policy']['reject_dependents'].remove('nmod')
                definitions.append(r)
        # Reuse the frozen compiler output, including its descriptive lexical
        # evidence. morphology.json alone contains only the training subset.
        replacements=[]
        existing={r['id']:r for r in book['rules']}
        for definition in definitions:
            rid=language+'_'+definition['family']+'_'+definition.get('suffix','ud')
            parent_id='fa_subordinate_mood_ud' if definition['context']=='modal_mood' else rid
            compiled=copy.deepcopy(existing[parent_id]);compiled.update(definition,id=rid)
            replacements.append(compiled)
        replaced={r['id'] for r in replacements}
        book['rules']=[r for r in book['rules'] if r['id'] not in replaced]
        for r in replacements:
            r['sources'].append('grammar_recovery')
        additions.extend(replacements)
        for r in book['rules']+additions:
            if r.get('family')!='subordinate_mood':continue
            # The Seraji lemma can collapse active/passive stems. Native surface
            # subparadigms must agree as well as the annotated lemma/features.
            prefixes=spec['mood_surface_prefixes']
            for word in list(r['mappings']):
                licensed={prefixes['indicative']+word[len(prefix):]
                          for prefix in prefixes['subjunctive'] if word.startswith(prefix)}
                r['mappings'][word]=[v for v in r['mappings'][word] if v in licensed]
                r['pairs'][word]=[p for p in r['pairs'][word] if p['replacement'] in r['mappings'][word]]
                if not r['mappings'][word]:
                    del r['mappings'][word];del r['pairs'][word]
            r['active']=bool(r['mappings'])
        # Both endpoints must occur as native verb forms with the same lemma.
        analyses={}
        for row in morphology:
            if row['pos'] not in {'VERB','AUX'}:continue
            for form in row['forms']:analyses.setdefault(form,[]).append(row)
        mappings={}
        for participle,stem in spec['participle_stems'].items():
            left={r['lemma'] for r in analyses.get(participle,[]) if r['features'].get('VerbForm')=='Part'}
            right={r['lemma'] for r in analyses.get(stem,[]) if r['features'].get('VerbForm')=='Fin'}
            if left & right:mappings[participle]=[stem]
        additions.append(dict(id='fa_v2_perfect_participle',language=language,family='perfect_participle',
            operator='contextual_mapping',context='auxiliary_complement_mapping',pos=['VERB'],
            required_features={'VerbForm':['Part']},auxiliary_forms=spec['past_copulas']+spec.get('present_copulas',[]),
            auxiliary_position='after',mappings=mappings,sources=['grammar_recovery','morphology'],
            active=True,audit_status='pending',evidence_kind='native_grammar_with_attested_endpoints'))
        if spec.get('future_auxiliaries'):
            additions.append(dict(id='fa_v2_future_complement',language=language,family='governed_infinitive',
                operator='contextual_mapping',context='auxiliary_complement_mapping',pos=['VERB'],
                required_features={'VerbForm':['Fin'],'Tense':['Past']},auxiliary_forms=spec['future_auxiliaries'],
                auxiliary_position='before',mappings={stems[0]:[part] for part,stems in mappings.items()},
                sources=['grammar_recovery','morphology'],active=True,audit_status='pending',
                evidence_kind='native_grammar_with_attested_endpoints',
                parser_note='Seraji tags the formal future past-stem complement as finite past; exact auxiliary and stem evidence license this context, not an assertion of past tense.'))
        nouns=sorted({form for row in morphology if row['pos']=='NOUN' for form in row['forms'] if form.isalpha()})
        additions.append(dict(id='fa_v2_demonstrative_object_marker',language=language,family='object_marking',
            operator='contextual_mapping',context='demonstrative_object_marker',pos=['NOUN'],
            demonstratives=spec['demonstratives'],markers=['را'],marker_pos=['PART','ADP'],
            mappings={noun+' را':[noun] for noun in nouns},sources=['grammar_recovery','morphology'],
            active=True,audit_status='pending',evidence_kind='native_grammar_constraint'))
    else:raise ValueError('Missing language recipe')
    book['rules'].extend(additions)
    ids=[r['id'] for r in book['rules']]
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate rule')
    output.mkdir(parents=True)
    if spec.get('source_quarantines'):
        exclusions=json.loads(Path(profile['exclusions']).read_text())
        if language=='nl':
            exclusions.extend(spec['source_quarantines'])
        else:exclusions=sorted(set(exclusions)|{r['sentence_sha256'] for r in spec['source_quarantines']})
        write(output/'source-exclusions.json',exclusions)
        profile['exclusions']=str((output/'source-exclusions.json').resolve())
    rulepath=(output/('rules.json' if language=='nl' else 'rules.json.gz')).resolve()
    if rulepath.suffix=='.gz':
        with gzip.GzipFile(filename=str(rulepath),mode='wb',mtime=0) as f:f.write(json.dumps(book,ensure_ascii=False).encode())
    else:write(rulepath,book)
    profile['rulebook']=str(rulepath)
    profile['selection']['priority']=list(dict.fromkeys(profile['selection']['priority']+[r['family'] for r in additions]))
    profile['_path']=str((output/'profile.json').resolve())
    write(output/'profile.json',profile)
    for k in ['rulebook_path','candidate_rulebook_path']:entry[k]=str(rulepath)
    for k in ['rulebook_sha256','candidate_rulebook_sha256']:entry[k]=file_hash(rulepath)
    write(output/'inventory.json',dict(languages=[entry]))
    write(output/'preparation.json',dict(language=language,parent_inventory=str(inventory),parent_rulebook=parent,
        recipe_sha256=file_hash(recipe),rules=[dict(id=r['id'],family=r['family'],source_forms=len(r['mappings'])) for r in additions],
        checker=profile['checker'],status='prepared_requires_live_probe_and_gpu_audit'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inventory',type=Path,required=True);p.add_argument('--language',required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();prepare(a.inventory,a.language,a.output)
