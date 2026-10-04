from copy import deepcopy
from dala.wave4_gate import evaluate
from dala.source_screen import source_text_rejection


def fixture():
    policy={'min_sentences_per_family':25,'min_forms_per_family':5,'min_spelling_families':1,'min_observed_spelling_mappings':1,'min_negative_probes':12,'languages':{'xx':{'min_grammar_families':1,'required_grammar_families':['grammar.agreement'],'required_safety_cases':['valid_alternative']}}}
    hashes={'rulebook_sha256':'book','profile_sha256':'profile','source_manifest_sha256':'source'}
    book={'language':'xx','sources':{'train':{'language':'xx'}},'rules':[{'language':'xx','operator':'observed_nonword','correct':'right','incorrect':'wrong','sources':['train'],'evidence_kind':'observed_correction_agent_reviewed_nonword'}]}
    annotated=dict(language='xx',parser='annotated',**hashes)
    live=dict(language='xx',parser='live',families={f:{'unique_sentences':25,'unique_original_forms':5} for f in ['grammar.agreement','spelling.substitute_character']},**hashes)
    safety=dict(language='xx',negative_probes_passed=True,negative_probe_count=12,passed_cases=['valid_alternative'],agent_example_inspection=True,**hashes)
    return ['xx',policy,book,annotated,live,safety,hashes]


def test_configured_rules_without_observed_breadth_fail():
    args=fixture();args[4]['families']['grammar.agreement']['unique_sentences']=0
    assert not evaluate(*args)['admitted']


def test_stale_rulebook_or_other_language_fails():
    args=fixture();args[4]['rulebook_sha256']='old';assert not evaluate(*args)['admitted']
    args=fixture();args[2]['rules'][0]['language']='yy';assert not evaluate(*args)['admitted']


def test_sufficient_evidence_and_negative_probes_required():
    args=fixture();assert evaluate(*args)['admitted']
    args[5]['negative_probes_passed']=False;assert not evaluate(*args)['admitted']


def test_no_empty_or_waived_evidence_admission():
    args=fixture();args[4]={};args[5]={};assert not evaluate(*args)['admitted']


def test_synthetic_or_untraceable_lexical_mappings_do_not_count():
    args=fixture();args[2]['rules'][0]['evidence_kind']='synthetic';assert not evaluate(*args)['admitted']
    args=fixture();args[2]['sources']={};assert not evaluate(*args)['admitted']


def test_caseless_script_is_opt_in_and_does_not_accept_foreign_initial():
    text='این یک جمله برای بررسی زبان فارسی و نگارش آن است.'
    default={'max_sentence_chars':320}
    assert source_text_rejection(text,default)=='fragment_or_format'
    configured=dict(default,initial_letter_pattern='[آ-ی]')
    assert source_text_rejection(text,configured) is None
    assert source_text_rejection('a'+text[1:],configured)=='fragment_or_format'
    assert source_text_rejection('\u0651'+text[1:],configured)=='fragment_or_format'


def test_closed_paradigm_requires_every_sourced_form_and_full_sentence_support():
    args=fixture();target=args[1]['languages']['xx']
    target['closed_form_inventories']={'grammar.agreement':dict(language='xx',
        forms=['a','b'],source='native grammar',rationale='Complete two-form paradigm')}
    family=args[4]['families']['grammar.agreement']
    family.update(unique_original_forms=2,original_forms=['a'])
    assert not evaluate(*args)['admitted']
    family['original_forms']=['a','b'];assert evaluate(*args)['admitted']
    family['unique_sentences']=24;assert not evaluate(*args)['admitted']
    family['unique_sentences']=25
    target['closed_form_inventories']['grammar.agreement']['language']='yy'
    assert not evaluate(*args)['admitted']
