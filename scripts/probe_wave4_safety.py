"""Run negative software probes against native live-parser examples.

Counterfactual dependency/analysis mutations test guards, not native linguistic
precision. Agent example inspection is deliberately a separate recorded step.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile

from dala.profiles import load_profile,resource
from dala.pair_pipeline import load_adapter
from dala.parsing import load_parser
from dala.morphology_check import MorphologyCheck
from dala.wave4_gate import code_identity
from scripts.dala_v2 import file_hash,write


def probe(profile_path, coverage_path, output):
    profile=load_profile(profile_path);language=profile['language']
    coverage=json.loads(Path(coverage_path).read_text())
    identities=dict(language=language,code_sha256=code_identity(Path(__file__).resolve().parents[1]),
        rulebook_sha256=file_hash(resource(profile,'rulebook')),profile_sha256=file_hash(profile_path),
        source_manifest_sha256=file_hash(resource(profile,'sources_config')))
    if any(coverage.get(k)!=v for k,v in identities.items()):raise ValueError('Coverage identity mismatch')
    if profile.get('parser_backend')!='bounded_native':
        profile.update(parser_backend='stanza',parser='stanza-'+language,parser_threads=1,
            parser_settings=json.loads((resource(profile,'resource_directory')/'live-parser-settings.json').read_text()))
    adapter=load_adapter(profile);book=adapter.load_rulebook(resource(profile,'rulebook'))
    parser=load_parser(profile);checker=MorphologyCheck(profile,adapter=adapter)
    rules={r['id']:r for r in book['rules']};results=[]
    def record(case,passed,detail):results.append(dict(case=case,passed=bool(passed),detail=detail))
    # Resource isolation must be enforced by the actual adapter, not a mock.
    foreign=deepcopy(book);foreign['language']='foreign'
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'foreign.json';write(path,foreign)
        try:adapter.load_rulebook(path)
        except ValueError:record('cross_language_rejection',True,'Foreign rulebook rejected')
        else:record('cross_language_rejection',False,'Foreign rulebook accepted')
    adapter.load_rulebook(resource(profile,'rulebook'))
    tested=0
    try:
        for family,ev in coverage['families'].items():
            if tested>=6:break
            for example in ev.get('examples',[]):
                rule=rules[example['edit']['rule_id']]
                if rule.get('context') not in {'nominal_agreement','licensed_nominal_agreement','licensed_adjective_agreement'}:continue
                doc=parser(example['original'])
                if doc is None:continue
                sent=next(iter(doc.sents));available=adapter.candidates(sent,book)
                edits=[e for e in available if e.rule_id==rule['id'] and e.original==example['edit']['original'] and e.replacement==example['edit']['replacement']]
                if not edits:continue
                edit=edits[0];token=next(t for t in sent if t.idx-sent.start_char==edit.start);head=token.head
                detail=dict(rule=rule['id'],original_sha256=hashlib.sha256(sent.text.encode()).hexdigest(),original_form=edit.original)
                def present():return any(e.rule_id==edit.rule_id and e.start==edit.start and e.replacement==edit.replacement for e in adapter.candidates(sent,book))
                record('identity_no_edit',all(e.original!=e.replacement for e in available),detail)
                old_pos=token.pos_;token.pos_='PROPN'
                try:record('proper_name_protection',not present(),detail)
                finally:token.pos_=old_pos
                # Attach a counterfactual coordinator to the agreeing nominal.
                spare=next((t for t in sent if t.i not in {token.i,head.i} and t.is_punct),None)
                if spare is not None:
                    old_head,old_dep=spare.head,spare.dep_;spare.head=head;spare.dep_='cc'
                    try:record('coordination_ambiguity',not present(),detail)
                    finally:spare.head=old_head;spare.dep_=old_dep
                # A lexical head analysis licensing the proposed feature must veto.
                # One replacement surface can occur in several case/gender
                # pairs. Inject the feature of an actually licensed pair, not
                # the first unrelated dictionary reading of that surface.
                pair=next(p for p in rule['pairs'][token.text.lower()]
                          if p['replacement']==edit.replacement.lower()
                          and adapter.context_rejection(token,rule,p) is None)
                key=(head.text.lower(),'NOUN');old=adapter.analyses.get(key,[])
                adapter.analyses[key]=old+[dict(features={rule['feature']:pair['after'][rule['feature']]})]
                try:record('licensed_alternative_veto',not present(),detail)
                finally:adapter.analyses[key]=old
                record_edit=dict(rule_id=rule['id'],original=edit.original,replacement=edit.original,
                    corruption_type='spelling',corrupted_start=edit.start,corrupted_end=edit.end)
                _,reason=checker.screen(sent.text,sent.text,[record_edit])
                record('dictionary_valid_replacement_veto',reason=='dictionary_recognizes_replacement',detail)
                tested+=1;break
        extra_path=Path(__file__).resolve().parents[1]/'config/wave4/safety'/f'{language}.json'
        if extra_path.exists():
            extra=json.loads(extra_path.read_text())
            if extra.get('language')!=language or not extra.get('sources'):
                raise ValueError('Extra safety cases require native provenance')
            for case in extra['cases']:
                if case['probe']=='forbidden_families_in_examples':
                    details=[];checks=[]
                    for original in case['examples']:
                        doc=parser(original)
                        if doc is None:
                            checks.append(False);details.append(dict(original=original,reason='parse_rejected'));continue
                        sent=next(iter(doc.sents))
                        anchors=[t for t in sent if t.pos_ in case['anchor_pos'] and t.dep_=='nsubj'
                                 and all(set(t.morph.get(k)) & set(v) for k,v in case.get('anchor_features',{}).items())
                                 and (not case.get('anchor_forms') or t.text in case['anchor_forms'])]
                        edits=[e for e in adapter.candidates(sent,book) if rules[e.rule_id]['family'] in case['families']]
                        checks.append(bool(anchors) and not edits);details.append(dict(original=original,anchors=[t.text for t in anchors],unexpected_edits=[e.record() for e in edits]))
                    record(case['id'],bool(checks) and all(checks),details)
                elif case['probe']=='character_normalization_preservation':
                    from dala.character_operations import replacements
                    normalize=lambda word:word.translate(str.maketrans(case.get('equivalences',{})))
                    checks=[];attempts=0;generated=0
                    for word in case['words']:
                        for rule in book['rules']:
                            if rule.get('operator')!='character_edit':continue
                            attempts+=1
                            for changed in replacements(word,rule):
                                generated+=1;checks.append(normalize(word)!=normalize(changed))
                                for char in case.get('preserve_characters',[]):checks.append(word.count(char)==changed.count(char))
                    for rule in book['rules']:
                        if rule.get('operator')=='observed_nonword':checks.append(normalize(rule['correct'])!=normalize(rule['incorrect']))
                    record(case['id'],attempts>=10 and bool(checks) and all(checks),dict(attempted_word_operations=attempts,generated_forms=generated,scope='Actual character generators and observed inventory; protected joiner words may produce no character edits'))
                elif case['probe']=='nominal_number_guard_suite':
                    tested_examples=0
                    for example in coverage['families'].get(case['family'],{}).get('examples',[]):
                        rule=rules[example['edit']['rule_id']]
                        if rule.get('context')!='nominal_subject_number':continue
                        doc=parser(example['original'])
                        if doc is None:continue
                        sent=next(iter(doc.sents))
                        if adapter.sentence_rejection(sent,set()):continue
                        edits=[e for e in adapter.candidates(sent,book) if e.rule_id==rule['id'] and e.original==example['edit']['original'] and e.replacement==example['edit']['replacement']]
                        if not edits:continue
                        edit=edits[0];token=next(t for t in sent if t.idx-sent.start_char==edit.start)
                        clause=token.head if token.dep_.split(':')[0] in {'aux','cop'} else token
                        subject=next(t for t in clause.children if t.dep_=='nsubj')
                        detail=dict(rule=rule['id'],source_sha256=hashlib.sha256(sent.text.encode()).hexdigest())
                        def present():return any(e.rule_id==edit.rule_id and e.start==edit.start and e.replacement==edit.replacement for e in adapter.candidates(sent,book))
                        record('identity_no_edit',all(e.original!=e.replacement for e in edits),detail)
                        old=token.pos_;token.pos_='PROPN'
                        try:record('proper_name_protection',not present(),detail)
                        finally:token.pos_=old
                        old=subject.dep_;subject.dep_='conj'
                        try:record('coordination_ambiguity',not present(),detail)
                        finally:subject.dep_=old
                        pair=next(p for p in rule['pairs'][token.text.lower()] if p['replacement']==edit.replacement.lower())
                        key=(subject.text.lower(),'NOUN');old=adapter.analyses.get(key,[])
                        adapter.analyses[key]=old+[dict(features={'Number':pair['after']['Number']})]
                        try:record('licensed_alternative_veto',not present(),dict(detail,mutation='Additional native noun-number reading'))
                        finally:adapter.analyses[key]=old
                        _,reason=checker.screen(sent.text,sent.text,[dict(rule_id=rule['id'],original=edit.original,replacement=edit.original,corruption_type='spelling',corrupted_start=edit.start,corrupted_end=edit.end)])
                        record('dictionary_valid_replacement_veto',reason=='dictionary_recognizes_replacement',detail)
                        tested_examples+=1
                        if tested_examples>=4:break
                    if not tested_examples:record(case['id'],False,'No reproducible native nominal-number examples')
                elif case['probe']=='source_text_rejection_examples':
                    checks=[];details=[]
                    for original in case['examples']:
                        doc=parser(original)
                        reasons=['parse_rejected'] if doc is None else [adapter.sentence_rejection(s,set()) for s in doc.sents]
                        passed=bool(reasons) and all(r in case['allowed_reasons'] for r in reasons)
                        unknown=[] if doc is None else [t.text for s in doc.sents for t in s if t.is_alpha and t.pos_!='PROPN' and not adapter.recognized(t.text.lower())]
                        if case.get('require_native_dictionary_unknown'):passed=passed and bool(unknown)
                        checks.append(passed);details.append(dict(original=original,reasons=reasons,native_dictionary_unknown=unknown))
                    record(case['id'],bool(checks) and all(checks),details)
                elif case['probe']=='forbidden_observed_pairs':
                    actual={(r.get('correct'),r.get('incorrect')) for r in book['rules'] if r.get('operator')=='observed_nonword' and r.get('active',True)}
                    forbidden={tuple(p) for p in case['pairs']}
                    record(case['id'],not (actual & forbidden),dict(forbidden_pairs=case['pairs'],scope='Reviewed observed inventory excludes these standard/lexical alternatives; not a complete dialect classifier'))
                elif case['probe']=='source_transform_examples':
                    from dala.source_transforms import transform_document
                    specification=json.loads((Path(__file__).resolve().parents[1]/case['specification']).read_text())
                    if specification['language']!=language:raise ValueError('Foreign safety transformation')
                    checks=[]
                    for example in case['examples']:
                        row=dict(language=language,text=example['original'],source_document_id='safety')
                        result=transform_document(row,specification)
                        checks.append(result['text']==example['expected'] and result['source_document_id']=='safety'
                            and result['source_transformation']['original_text_sha256']==hashlib.sha256(row['text'].encode()).hexdigest())
                    record(case['id'],bool(checks) and all(checks),dict(examples=case['examples'],scope='Script rendering and provenance only; no linguistic precision claim'))
                elif case['probe']=='attested_inflection_replacements':
                    checks=[]
                    for rule in book['rules']:
                        if rule.get('operator')!='dictionary_inflection':continue
                        for pairs in rule.get('pairs',{}).values():
                            for pair in pairs:
                                found=[a for pos in rule['pos'] for a in adapter.analyses.get((pair['replacement'].lower(),pos),[])
                                       if a.get('lemma')==pair.get('lemma')]
                                checks.append(bool(found))
                    record(case['id'],bool(checks) and all(checks),dict(checked_pairs=len(checks),
                        scope='Native paradigm attestation; no guessed suffix or independent phonological judgment'))
                elif case['probe']=='invariant_attributive_adjectives':
                    checks=[]
                    for ev in coverage['families'].values():
                        for example in ev.get('examples',[]):
                            doc=parser(example['original'])
                            if doc is None:continue
                            sent=next(iter(doc.sents));adjectives=[t for t in sent if t.pos_=='ADJ' and t.dep_.split(':')[0]=='amod']
                            if not adjectives:continue
                            available=adapter.candidates(sent,book)
                            for t in adjectives:
                                checks.append(not any(e.start==t.idx-sent.start_char and e.corruption_type!='spelling' for e in available))
                            if len(checks)>=12:break
                        if len(checks)>=12:break
                    record(case['id'],len(checks)>=5 and all(checks),dict(native_attributive_slots=len(checks)))
                elif case['probe']=='object_article_definiteness_veto':
                    found=False
                    for ev in coverage['families'].values():
                        for example in ev.get('examples',[]):
                            rule=rules[example['edit']['rule_id']]
                            if rule.get('context')!='explicit_object_definiteness':continue
                            doc=parser(example['original'])
                            if doc is None:continue
                            sent=next(iter(doc.sents));edits=[e for e in adapter.candidates(sent,book) if e.rule_id==rule['id']]
                            if not edits:continue
                            edit=edits[0];token=next(t for t in sent if t.idx-sent.start_char==edit.start)
                            objects=[c for c in token.children if c.dep_=='obj' and c.pos_=='NOUN']
                            if len(objects)!=1:continue
                            articles=[c for c in objects[0].children if c.dep_=='det']
                            if len(articles)!=1:continue
                            article=articles[0];old=article.morph.to_dict();article.set_morph(dict(old,Definite='Ind'))
                            try:passed=not any(e.rule_id==edit.rule_id and e.start==edit.start for e in adapter.candidates(sent,book))
                            finally:article.set_morph(old)
                            record(case['id'],passed,dict(rule=rule['id'],source_sha256=hashlib.sha256(sent.text.encode()).hexdigest(),mutation='Definite article loses definite feature'))
                            found=True;break
                        if found:break
                    if not found:record(case['id'],False,'No reproducible native object-definiteness example')
                else:raise ValueError('Unknown extra safety probe')
    finally:checker.close()
    passed=sorted({r['case'] for r in results if r['passed']} - {r['case'] for r in results if not r['passed']})
    report=dict(identities,negative_probes_passed=bool(results) and all(r['passed'] for r in results),
        negative_probe_count=len(results),passed_cases=passed,results=results,
        agent_example_inspection=False,safety_script_sha256=file_hash(Path(__file__)),
        quality='Automatic counterfactual dependency/lexical guard tests on native parsed examples; no human validation or grammatical precision estimate')
    write(output,report)
    print(language,len(results),'negative probes',passed,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--profile',type=Path,required=True)
    p.add_argument('--coverage',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();probe(a.profile,a.coverage,a.output)


if __name__=='__main__':main()
