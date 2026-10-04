"""Lithuanian evidence isolation and conservative morphological endpoints."""
import json
from pathlib import Path

from dala.rule_compiler import compile_inflections
from scripts.prepare_unimorph_inputs import convert

ROOT=Path(__file__).resolve().parents[1]
SPEC=json.loads((ROOT/'config/european/lt.json').read_text())
RECIPE=json.loads((ROOT/'config/european-expansion/morphology/lt.json').read_text())


def test_lithuanian_resources_are_language_isolated():
    assert SPEC['language']==SPEC['dictionary']==RECIPE['language']=='lt'
    assert SPEC['treebank']=='Lithuanian-ALKSNIS'
    assert RECIPE['resource']=='lit'
    assert all('Lithuanian' in v for v in SPEC['prompts'].values())


def test_number_agreement_excludes_third_person_syncretism():
    definition=next(r for r in SPEC['grammar'] if r['family']=='verb_number_agreement')
    assert definition['subjects']==['aš','tu','mes','jūs']
    assert definition['required_features']['Person']==['1','2']
    entries=[convert('dirbti',form,tags,RECIPE) for form,tags in [
        ('dirbu','V;1;SG;PRS;IND'),('dirbame','V;1;PL;PRS;IND'),
        ('dirba','V;3;SG;PRS;IND'),('dirba','V;3;PL;PRS;IND')]]
    rule=compile_inflections('lt',entries,[definition],dict(SPEC['compiler_options'],allow_lexical_evidence=True))[0]
    assert rule['mappings']=={'dirbame':['dirbu'],'dirbu':['dirbame']}


def test_unknown_lithuanian_tags_remain_veto_only():
    entry=convert('dirbti','dirbdavau','V;1;SG;PST;FREQ;IND',RECIPE)
    assert not entry['generation_eligible']
    assert entry['unmapped_tags']==['FREQ']


def test_government_does_not_swap_valid_oblique_cases():
    rules=[r for r in SPEC['grammar'] if r['context']=='preposition_case']
    assert len(rules)==3
    assert all(r['to_values']==['Nom'] for r in rules)
    assert all(r['from_values']==r['required_features']['Case'] for r in rules)


def test_lithuanian_confusions_do_not_import_english_typo_statistics():
    rule=next(r for r in SPEC['spelling'] if r['operation']=='substitute_character')
    assert rule['substitutions']['ė']==['e','ę']
    assert rule['substitutions']['į']==['i','y']
    assert 'q' not in rule['substitutions']
    assert 'not imported' in SPEC['evidence']['note']


def test_observed_spelling_is_exact_primary_lithuanian_evidence():
    evidence=json.loads((ROOT/'config/lithuanian-observed-spelling.json').read_text())
    assert evidence['language']=='lt'
    assert evidence['evidence_kind']=='published_observed_student_errors'
    assert evidence['source']['page']==276
    assert len(evidence['pairs'])==12
    assert all(p['correct'].isalpha() and p['incorrect'].isalpha() for p in evidence['pairs'])


def test_production_source_has_pinned_lithuanian_document_identity():
    source=json.loads((ROOT/'config/lithuanian-production-source.json').read_text())
    assert source['language']=='lt'
    assert source['file'].startswith('20231101.lt/')
    assert len(source['parquet_sha256'])==64
    assert len(source['revision'])==40


def _lt_context_fixture(with_subject=True, case_marker=False, controller='ieškoti', case='Gen'):
    from types import SimpleNamespace
    from dala.language_packs.morphology import MorphologyPack
    class Morph:
        def __init__(self,**kw):self.values=kw
        def get(self,k):return [self.values[k]] if k in self.values else []
        def to_dict(self):return self.values
    def token(text,pos,dep,**features):
        return SimpleNamespace(text=text,pos_=pos,dep_=dep,lemma_=text,children=[],morph=Morph(**features))
    head=token(controller,'VERB','ROOT',VerbForm='Fin',Mood='Ind');head.head=head
    obj=token('knygos','NOUN','obj',Case=case,Number='Sing');obj.head=head;head.children.append(obj)
    if with_subject:
        subject=token('mokinys','NOUN','nsubj',Case='Nom',Number='Sing');subject.head=head;head.children.append(subject)
    if case_marker:
        marker=token('iš','ADP','case');marker.head=obj;obj.children.append(marker)
    pack=object.__new__(MorphologyPack);pack.profile={'morphology_options':{}}
    pair={'before':{'Case':case,'Number':'Sing'},'after':{'Case':'Nom','Number':'Sing'}}
    return pack,obj,pair,token


def test_lithuanian_government_requires_subject_and_no_adposition():
    rule=json.loads((ROOT/'config/lithuanian-v4.json').read_text())['grammar'][0]
    pack,obj,pair,_=_lt_context_fixture()
    assert pack.context_rejection(obj,rule,pair) is None
    pack,obj,pair,_=_lt_context_fixture(with_subject=False)
    assert pack.context_rejection(obj,rule,pair)=='verb_case_subject'
    pack,obj,pair,_=_lt_context_fixture(case_marker=True)
    assert pack.context_rejection(obj,rule,pair)=='verb_case_complex_object'


def test_lithuanian_dative_government_requires_accusative_theme():
    rule=json.loads((ROOT/'config/lithuanian-v4.json').read_text())['grammar'][1]
    pack,obj,pair,token=_lt_context_fixture(controller='paskirti',case='Dat')
    assert pack.context_rejection(obj,rule,pair)=='verb_case_missing_theme'
    theme=token('užduotį','NOUN','obj',Case='Acc');theme.head=obj.head;obj.head.children.append(theme)
    assert pack.context_rejection(obj,rule,pair) is None


def test_lithuanian_observed_extension_uses_contemporary_exact_forms():
    data=json.loads((ROOT/'config/lithuanian-observed-spelling-v4.json').read_text())
    assert len(data['pairs'])==21
    assert 'historical' in data['source']['scope']
    assert all(x['correct'].isalpha() and x['incorrect'].isalpha() for x in data['pairs'])


def test_lithuanian_new_spelling_operations_preserve_protected_graphemes():
    from dala.character_operations import replacements
    spec=json.loads((ROOT/'config/lithuanian-v4.json').read_text())
    rule=next(x for x in spec['spelling'] if x['operation']=='substitute_grapheme')
    assert 'duona' not in replacements('duona',rule)
    assert all(x[0]=='d' and x[-1]=='a' for x in replacements('duona',rule))
    assert 'uo' in rule['protected_graphemes']


def test_third_person_syncretism_only_licenses_person_mismatch():
    spec=json.loads((ROOT/'config/lithuanian-v6.json').read_text())
    definition=next(r for r in spec['grammar'] if r['suffix']=='v4_third_pronoun')
    entries=[convert('dirbti',form,tags,RECIPE) for form,tags in [('dirba','V;3;PRS;IND'),('dirbu','V;1;SG;PRS;IND'),('dirbame','V;1;PL;PRS;IND')]]
    rule=compile_inflections('lt',entries,[definition],dict(SPEC['compiler_options'],allow_lexical_evidence=True))[0]
    assert set(rule['mappings']['dirba'])=={'dirbu','dirbame'}
    assert definition['feature']=='Person'
    assert definition['subjects']==['jis','ji','jie','jos']
    assert all(p['before']['Person']=='3' and p['after']['Person'] in {'1','2'} for p in rule['pairs']['dirba'])
