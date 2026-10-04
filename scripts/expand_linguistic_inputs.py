"""Compile language-isolated linguistic additions against existing resources.

Produces new rulebooks/profiles and evidence receipts; never rewrites old packs.
"""
import argparse
from collections import Counter,defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from dala.rule_compiler import compile_inflections
from dala.lexical_resources import load_dictionary
from dala.profiles import resource
from dala.coverage_v2 import spelling_mechanism
from scripts.dala_v2 import read_json,write,file_hash,book_for,ROOT


def distance(a,b):
    previous=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        current=[i]
        for j,y in enumerate(b,1):current.append(min(current[-1]+1,previous[j]+1,previous[j-1]+(x!=y)))
        previous=current
    return previous[-1]


def autocorrections(path):
    ns='{http://openoffice.org/2001/block-list}'
    for ordinal,node in enumerate(ET.parse(path).getroot(),1):
        wrong=node.get(ns+'abbreviated-name','');correct=node.get(ns+'name','')
        yield dict(correct=correct,incorrect=wrong,source_entry=ordinal)


def spelling_candidates(entries, recognized, existing=()):
    """No abbreviations, casing changes, variants, multiword edits or synonyms."""
    seen=set(existing);result=[];counts=Counter();alternatives=defaultdict(set)
    entries=list(entries)
    for e in entries:alternatives[e['incorrect'].lower()].add(e['correct'].lower())
    for e in entries:
        correct=e['correct'];wrong=e['incorrect'];a=correct.lower();b=wrong.lower()
        if not (correct.isalpha() and wrong.isalpha() and correct.islower() and wrong.islower()):reason='not_lowercase_single_word'
        elif len(a)<4 or len(b)<3 or max(len(a),len(b))>30 or a==b:reason='length_or_identity'
        elif len(alternatives[b])!=1:reason='ambiguous_correction'
        elif distance(a,b)>e.get('max_edit_distance',2):reason='not_local_spelling'
        elif (a,b) in seen:reason='already_present'
        elif not recognized(a):reason='correct_not_recognized'
        elif recognized(b):reason='incorrect_is_accepted_word'
        else:
            result.append(dict(e,correct=a,incorrect=b,mechanism=spelling_mechanism(a,b)))
            seen.add((a,b));reason='eligible'
        counts[reason]+=1
    return result,dict(counts)


def prepare(inventory,language,output):
    entry=next(e for e in read_json(inventory)['languages'] if e['language']==language)
    profile=entry['profile'];book=book_for(entry,candidate=True)
    if profile.get('adapter')!='dala.language_packs.morphology:MorphologyPack':
        return prepare_legacy_adapter(entry,language,output)
    out=output/language
    if out.exists():raise ValueError('Use a fresh output directory')
    root=resource(profile,'resource_directory');receipt=read_json(root/'receipt.json')
    if receipt['language']!=language or file_hash(root/'morphology.json')!=receipt['morphology_sha256']:
        raise ValueError('Morphology language/checksum mismatch')
    for record in receipt['files']:
        path=root/record.get('relative_path',Path(record['path']).name)
        if file_hash(path)!=record['sha256']:raise ValueError('Dictionary/resource checksum mismatch')
    dictionary=load_dictionary(root,profile.get('lexical_backend',{}))
    normative=set()
    if receipt.get('normative_words_sha256'):
        path=root/'normative-words.txt'
        if file_hash(path)!=receipt['normative_words_sha256']:raise ValueError('Normative checksum mismatch')
        normative=set(path.read_text().splitlines())
    def recognized(w):return w in normative or dictionary.lookup(w) or (profile.get('dictionary_case_variants',False) and dictionary.lookup(w.capitalize()))
    additions=[];grammar=[];spelling=[];screen_counts={}
    recipe=ROOT/'config/linguistic-expansion'/f'{language}.json'
    if recipe.exists():
        spec=read_json(recipe)
        profile['morphology_options'] = dict(profile.get('morphology_options', {}), **spec.get('source_morphology_options', {}))
        if spec['language']!=language or any(s['language']!=language for s in spec['sources'].values()):raise ValueError('Recipe language mismatch')
        morphology=read_json(root/'morphology.json') if spec['grammar'] else []
        for row in spec.get('supplemental_paradigms',[]):
            if not row.get('normative') or row.get('evidence_kind')!='explicit_language_paradigm':raise ValueError('Unlicensed supplemental paradigm')
            if all(recognized(form) for form in row['forms']):morphology.append(row)
        # Preserve all features and all alternative analyses; do not license forms
        # merely from a parser's choice. Resources retain their existing provenance.
        options=dict(preserve_all_features=True,ignore_gender_animacy_features=[],allow_lexical_evidence=True,
                     lexical_evidence_kinds=['unimorph_descriptive_paradigm','lexicon_descriptive_paradigm'])
        grammar=compile_inflections(language,morphology,spec['grammar'],options)
        for r in grammar:
            if r.get('context') in {'verb_governed_case','governed_determiner_case'}:
                r['controller_forms']=sorted({form.lower() for row in morphology
                    if row['pos']=='VERB' and row['lemma'].casefold() in r['controller_lemmas']
                    for form in row['forms']})
        contextual=[]
        for definition in spec.get('contextual_rules',[]):
            r=dict(definition)
            if r.get('lexical_head_feature'):
                values=defaultdict(set)
                for row in morphology:
                    if row['pos']!='NOUN':continue
                    for form in row['forms']:values[form.lower()].update(row['features'].get(r['lexical_head_feature'],'').split(','))
                r['head_forms']={form:next(iter(v)) for form,v in values.items() if len(v)==1 and '' not in v}
                r['mappings']={a:[b for b in bs if recognized(b)] for a,bs in r['mappings'].items() if recognized(a)}
                r['mappings']={a:bs for a,bs in r['mappings'].items() if bs}
            contextual.append(r)
        del morphology
        book['sources']['v2_grammar_evidence']=dict(language=language,input=spec,sha256=file_hash(recipe))
        for r in grammar:
            r.update(language=language,sources=['morphology','ud_syntax','v2_grammar_evidence'])
        additions.extend(grammar)
        from dala.contextual_mappings import validate_rule
        for r in contextual:validate_rule(r,language)
        additions.extend(contextual)
        for definition in spec.get('spelling_generators',[]):
            additions.append(dict(definition,id=language+'_'+definition['suffix'],language=language,family='spelling',
                operator='character_edit',sources=['v2_grammar_evidence'],evidence_kind='language_specific_orthographic_generator',
                audit_status='pending',requires_lexical_screen=True,protect_named_entities=True,active=True))
    source_lock=read_json(ROOT/'config/linguistic-expansion/spelling-sources.json')
    source=next((x for x in source_lock['files'] if x['language']==language),None)
    if source:
        if file_hash(source['path'])!=source['sha256']:raise ValueError('Spelling source changed')
        if source.get('raw_path') and file_hash(source['raw_path'])!=source['raw_sha256']:raise ValueError('Raw spelling evidence changed')
        for raw in source.get('raw_files',[]):
            if file_hash(raw['path'])!=raw['sha256']:raise ValueError('Spelling annotation source changed')
        existing={(a,b) for r in book['rules'] if r.get('family')=='spelling' for a,bs in r.get('mappings',{}).items() for b in bs}
        spelling,screen_counts=spelling_candidates(read_json(source['path']) if source.get('format')=='json_pairs' else autocorrections(source['path']),recognized,existing)
        if source.get('veto_profile'):
            # A separate standard may veto a conversion; it supplies no errors.
            other=next(e for e in read_json(inventory)['languages'] if e['language']==source['veto_profile'])['profile']
            veto_root=resource(other,'resource_directory')
            veto_receipt=read_json(veto_root/'receipt.json')
            if veto_receipt['language']!=source['veto_profile']:raise ValueError('Veto resource language mismatch')
            for item in veto_receipt['files']:
                if file_hash(veto_root/item.get('relative_path',Path(item['path']).name))!=item['sha256']:
                    raise ValueError('Veto dictionary changed')
            source=dict(source,veto_receipt_sha256=file_hash(veto_root/'receipt.json'),veto_profile_input=other)
            veto=load_dictionary(veto_root,other.get('lexical_backend',{}))
            keep=[e for e in spelling if not veto.lookup(e['incorrect'])]
            screen_counts['cross_standard_veto']=len(spelling)-len(keep);spelling=keep
            screen_counts['eligible']=len(spelling)

        book['sources']['v2_curated_spelling']=dict(source,language=language,evidence_kind=source.get('evidence_kind','authored_autocorrection_not_learner_frequency'),
            source_project_license=source.get('license','See pinned LibreOffice COPYING and COPYING.MPL; retain attribution'),entries=spelling)
        for e in spelling:
            rid=language+'_v2_curated_spelling_'+hashlib.sha256((e['correct']+'\0'+e['incorrect']).encode()).hexdigest()[:12]
            additions.append(dict(id=rid,language=language,family='spelling',operator='observed_nonword',
                pos=e.get('allowed_pos',['NOUN','ADJ','VERB','ADV']),mappings={e['correct']:[e['incorrect']]},correct=e['correct'],incorrect=e['incorrect'],
                requires_lexical_screen=True,sources=['v2_curated_spelling'],evidence_kind=source.get('evidence_kind','authored_autocorrection_not_learner_frequency'),
                audit_status='pending',active=True))
    ids={r['id'] for r in book['rules']}
    if any(r['id'] in ids for r in additions):raise ValueError('Duplicate expansion ID')
    book['rules'].extend(additions)
    out.mkdir(parents=True)
    with gzip.GzipFile(filename=str(out/'rules.json.gz'),mode='wb',mtime=0) as f:f.write(json.dumps(book,ensure_ascii=False).encode())
    profile=dict(profile,rulebook=str((out/'rules.json.gz').resolve()))
    profile['selection']['priority']=list(dict.fromkeys(profile['selection']['priority']+[r['family'] for r in additions]))
    write(out/'profile.json',profile)
    report=dict(language=language,parent_rulebook=entry['candidate_rulebook_path'],parent_sha256=entry['candidate_rulebook_sha256'],
        new_rulebook_sha256=file_hash(out/'rules.json.gz'),grammar=[dict(id=r['id'],family=r['family'],active=r['active'],
            mappings=sum(map(len,r.get('mappings',{}).values())),source_forms=len(r['mappings'])) for r in grammar],
        contextual_rules=[dict(id=r['id'],family=r['family'],mappings=sum(map(len,r.get('mappings',{}).values()))) for r in additions if r['operator']=='contextual_mapping'],
        spelling_mappings=len(spelling),spelling_generators=[r['id'] for r in additions if r['operator']=='character_edit'],spelling_mechanisms=dict(Counter(e['mechanism'] for e in spelling)),
        spelling_screen=screen_counts,spelling_examples=spelling[:20],human_validation=False,model_audit='deferred')
    write(out/'expansion.json',report)
    print(json.dumps(report,ensure_ascii=False),flush=True)


def prepare_legacy_adapter(entry,language,output):
    book=book_for(entry,candidate=True);profile=dict(entry['profile']);out=output/language
    if out.exists():raise ValueError('Use a fresh output directory')
    spec_path=ROOT/'config/linguistic-expansion'/f'{language}.json'
    grammar=[];spellings=[];counts={}
    if isinstance(book.get('sources'),list):
        book['sources']={str(i):source for i,source in enumerate(book['sources'])}
    if language in {'en','nl'}:
        from dala.contextual_mappings import validate_rule
        spec=read_json(spec_path)
        if spec['language']!=language:raise ValueError('Recipe language mismatch')
        grammar=spec['contextual_rules']
        for r in grammar:validate_rule(r,language)
        book.setdefault('sources',{})['v2_grammar_evidence']=dict(language=language,input=spec,sha256=file_hash(spec_path))
        profile['selection']['priority']=list(dict.fromkeys(profile['selection']['priority']+[r['family'] for r in grammar]))
        book['rules'].extend(grammar)
    elif language=='da':
        from spylls.hunspell import Dictionary
        base=ROOT/'la_output/tools/LanguageTool-6.6/org/languagetool/resource/da/hunspell/da_DK'
        dictionary=Dictionary.from_files(str(base))
        source=next(x for x in read_json(ROOT/'config/linguistic-expansion/spelling-sources.json')['files'] if x['language']=='da')
        if file_hash(source['path'])!=source['sha256']:raise ValueError('Spelling source changed')
        seen={(a,b) for r in book['rules'] if r['id']=='corrupt_spelling' for branch in r['branches'] for a,b in branch['mapping'].items()}
        spellings,counts=spelling_candidates(autocorrections(source['path']),dictionary.lookup,seen)
        book.setdefault('sources',{})['v2_curated_spelling']=dict(source,language='da',entries=spellings,dictionary_sha256={suffix:file_hash(str(base)+suffix) for suffix in ['.aff','.dic']})
        for e in spellings:
            book['rules'].append(dict(id='da_v2_spelling_'+hashlib.sha256((e['correct']+'\0'+e['incorrect']).encode()).hexdigest()[:12],family='spelling',language='da',operator='lookup',
                branches=[dict(when=dict(pos=['NOUN','ADJ','VERB','ADV']),mapping={e['correct']:e['incorrect']})],sources=['v2_curated_spelling'],requires_lexical_screen=True,protect_named_entities=True,active=True))
    else:raise ValueError('Unsupported adapter')
    if language=='da':
        from dala.contextual_mappings import validate_rule
        spec=read_json(spec_path);grammar=spec['contextual_rules']
        for r in grammar:validate_rule(r,language)
        book['language']=language
        for rule in book['rules']:
            if rule['id'] in spec.get('disabled_legacy_rules',{}):
                rule.update(active=False,inactive_reason=spec['disabled_legacy_rules'][rule['id']])
            rule.update(spec.get('legacy_rule_overrides',{}).get(rule['id'],{}))
            if rule['id']=='corrupt_spelling':
                for branch in rule['branches']:
                    branch['mapping']={a:b for a,b in branch['mapping'].items() if dictionary.lookup(a) and not dictionary.lookup(b)}
                rule['protect_named_entities']=True
        book['rules'].extend(grammar)
        book.setdefault('sources',{})['v2_grammar_evidence']=dict(language=language,input=spec,sha256=file_hash(spec_path))
    out.mkdir(parents=True)
    write(out/'rules.json',book);profile['rulebook']=str((out/'rules.json').resolve());write(out/'profile.json',profile)
    report=dict(language=language,parent_rulebook=entry['candidate_rulebook_path'],parent_sha256=entry['candidate_rulebook_sha256'],new_rulebook_sha256=file_hash(out/'rules.json'),grammar=[],
        contextual_rules=[dict(id=r['id'],family=r['family'],mappings=sum(map(len,r.get('mappings',{}).values()))) for r in grammar],
        spelling_mappings=len(spellings),spelling_screen=counts,spelling_mechanisms=dict(Counter(e['mechanism'] for e in spellings)),spelling_generators=[],human_validation=False,model_audit='deferred')
    write(out/'expansion.json',report);print(json.dumps(report,ensure_ascii=False),flush=True)


def apply_source_reviews(snapshot, review_bundle):
    """Apply explicitly pinned, language-owned quarantine reviews to new inputs."""
    from scripts.dala_v2 import source_exclusions
    reviews=read_json(review_bundle)
    languages={e['language'] for e in snapshot['languages']}
    if set(reviews)-languages:raise ValueError('Review language absent from inventory')
    for entry in snapshot['languages']:
        if entry['language'] in reviews:
            entry['source_review']=reviews[entry['language']]
            source_exclusions(entry)  # Verify content hash and language identity.
    snapshot['source_review_bundle_sha256']=file_hash(review_bundle)


def assemble_inventory(inventory, output, destination=None, source_reviews=None):
    """Pin completed additions for every parent language, preserving old inputs."""
    from dala.coverage_v2 import policy
    snapshot=read_json(inventory)
    snapshot['policy']=policy()
    snapshot['expansion_parent_inventory_sha256']=file_hash(inventory)
    for entry in snapshot['languages']:
        directory=output/entry['language']
        profile=read_json(directory/'profile.json')
        report=read_json(directory/'expansion.json')
        book=Path(profile['rulebook'])
        if profile['language']!=entry['language']:raise ValueError('Profile language mismatch')
        if report['parent_sha256']!=entry['candidate_rulebook_sha256']:raise ValueError('Expansion parent mismatch')
        if file_hash(book)!=report['new_rulebook_sha256']:raise ValueError('Expansion changed')
        entry['profile']=profile
        for prefix in ['rulebook','candidate_rulebook']:
            entry[prefix+'_path']=str(book.resolve())
            entry[prefix+'_sha256']=file_hash(book)
    destination=destination or output/'inventory.json'
    if source_reviews:apply_source_reviews(snapshot,source_reviews)
    if destination.exists():raise ValueError('Use a fresh inventory destination')
    write(destination,snapshot)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inventory',type=Path,required=True)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--language');mode.add_argument('--assemble-inventory',action='store_true')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--inventory-output',type=Path)
    p.add_argument('--source-reviews',type=Path,help='Pinned per-language source-review bundle for assembled inputs')
    a=p.parse_args()
    if a.assemble_inventory:assemble_inventory(a.inventory,a.output,a.inventory_output,a.source_reviews)
    else:prepare(a.inventory,a.language,a.output)

if __name__=='__main__':main()
