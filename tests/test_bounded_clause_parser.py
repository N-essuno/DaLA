from collections import defaultdict
import spacy
from dala.bounded_clause_parser import BoundedClauseParser


def parser():
    p = BoundedClauseParser.__new__(BoundedClauseParser)
    p.spec = {'closed_forms': {}, 'adverbs': ['haut'], 'case_invariant_nouns': False}
    p.lexicon = defaultdict(list)
    def add(form, pos, **features):
        p.lexicon[form.lower()].append({'lemma':form.lower(), 'pos':pos, 'features':features})
    add('De', 'DET', Gender='Masc', Number='Sing', Case='Nom')
    add('klengen', 'ADJ', Gender='Masc', Number='Sing', Case='Nom')
    add('Jong', 'NOUN', Gender='Masc', Number='Sing', Case='Nom')
    add('liest', 'VERB', VerbForm='Fin', Mood='Ind', Person='3', Number='Sing')
    add('e', 'DET', Gender='Neut', Number='Sing', Case='Acc')
    add('Buch', 'NOUN', Gender='Neut', Number='Sing', Case='Acc')
    return p


def recognize(text, p=None):
    return (p or parser()).recognize(list(spacy.blank('xx')(text)))


def test_complete_clause_edges_are_licensed_by_all_slots():
    rows = recognize('De klengen Jong liest e Buch haut.')
    assert rows[2]['dep'] == 'nsubj'
    assert rows[1]['head'] == 2 and rows[1]['dep'] == 'amod'
    assert rows[0]['head'] == 2 and rows[0]['dep'] == 'det'
    assert rows[5]['dep'] == 'obj'
    assert rows[3]['dep'] == 'ROOT'


def test_partial_clause_and_extra_finite_verb_fail_closed():
    assert recognize('De klengen Jong liest unknown e Buch.') is None
    assert recognize('De klengen Jong liest e Buch liest.') is None
    assert recognize('De klengen Jong liest e Buch, haut.') is None


def test_accusative_topic_cannot_be_invented_as_subject():
    assert recognize('e Buch liest De klengen Jong.') is None


def test_ambiguous_pronoun_cannot_supply_number():
    p = parser()
    p.lexicon['si'] = [dict(lemma='si', pos='PRON', features=dict(Case='Nom', Person='3', Number=n)) for n in ['Sing','Plur']]
    assert recognize('Si liest e Buch haut.', p) is None


def test_nominal_ambiguity_cannot_be_resolved_only_by_verb():
    p = parser()
    p.lexicon['jong'].append(dict(lemma='jong', pos='NOUN', features=dict(Case='Nom', Gender='Masc', Number='Plur')))
    assert recognize('De klengen Jong liest e Buch haut.', p) is None


def test_native_copula_complement_uses_nominative_and_is_not_an_object():
    p=parser();p.spec['copula_lemmas']=['be']
    p.lexicon['is']=[dict(lemma='be',pos='AUX',features=dict(VerbForm='Fin',Mood='Ind',Person='3',Number='Sing'))]
    rows=recognize('De klengen Jong is De klengen Jong.',p)
    assert rows[6]['dep']=='xcomp'
    assert recognize('De klengen Jong is e Buch.',p) is None


def test_native_pos_prefix_never_invents_tail_dependency_roles():
    p=parser();p.spec.update(clause_scope='native_pos_prefix',native_pos_tags={'N':['NOUN'],'V':['VERB'],'D':['DET'],'ADJ':['ADJ']})
    doc=spacy.blank('xx')('De klengen Jong liest e Buch liest.')
    for t,tag in zip(doc,['D','ADJ','N','V','D','N','V','']):t.tag_=tag
    rows=p.recognize(list(doc))
    assert rows[2]['dep']=='nsubj' and rows[1]['dep']=='amod'
    assert rows[5]['dep']=='dep' and rows[6]['dep']=='dep'
    assert [i for i,r in rows.items() if r['dep']=='nsubj']==[2]


def test_native_pos_prefix_requires_native_tags_and_unambiguous_head():
    p=parser();p.spec.update(clause_scope='native_pos_prefix',native_pos_tags={'N':['NOUN']})
    p.lexicon['jong'].append(dict(lemma='jong',pos='NOUN',features=dict(Case='Nom',Gender='Masc',Number='Plur')))
    assert recognize('De klengen Jong liest e Buch.',p) is None


def prefix_parser():
    p=parser();p.spec.update(clause_scope='native_pos_prefix',native_pos_tags={'':['DET','ADJ','NOUN','VERB','PRON','ADV','ADP']})
    return p


def test_prefix_nominal_determiner_and_expletive_exclusions():
    p=prefix_parser();p.spec['require_nominal_determiner']=True
    assert recognize('Jong liest e Buch.',p) is None
    assert recognize('De klengen Jong liest e Buch.',p)
    p.lexicon['et']=[dict(lemma='et',pos='PRON',features=dict(Case='Nom',Person='3',Number='Sing'))]
    p.spec['excluded_subject_forms']=['et']
    assert recognize('Et liest e Buch.',p) is None


def test_prefix_negator_only_immediately_after_finite_verb():
    p=prefix_parser();p.spec['postfinite_negators']=['net']
    p.lexicon['net']=[dict(lemma='net',pos='ADV',features={})]
    assert recognize('De klengen Jong liest net e Buch.',p)[4]['dep']=='advmod'
    assert recognize('De klengen Jong liest e Buch net.',p)[6]['dep']=='dep'


def test_prefix_simple_prepositional_pronoun_rejects_possessive_continuation():
    p=prefix_parser();p.spec.update(recognize_simple_adposition_pronouns=True,adposition_cases={'mat':'Dat'})
    p.lexicon['mat']=[dict(lemma='mat',pos='ADP',features={})]
    p.lexicon['mir']=[dict(lemma='ech',pos='PRON',features=dict(Case='Dat',Number='Sing',Person='1'))]
    # Native tag evidence disambiguates the following POS boundary.
    p.spec['native_pos_tags']={'D':['DET'],'N':['NOUN'],'A':['ADJ'],'V':['VERB'],'P':['PRON'],'AP':['ADP']}
    doc=spacy.blank('xx')('De klengen Jong liest mat mir.')
    for t,tag in zip(doc,['D','A','N','V','AP','P','']):t.tag_=tag
    rows=p.recognize(list(doc));assert rows[5]['dep']=='obl' and rows[4]['dep']=='case'
    doc=spacy.blank('xx')('De klengen Jong liest mat mir Buch.')
    for t,tag in zip(doc,['D','A','N','V','AP','P','N','']):t.tag_=tag
    assert p.recognize(list(doc))[5]['dep']=='dep'


def test_prefix_native_case_object_requires_explicit_frame_and_non_nominal_boundary():
    p=prefix_parser();p.spec['immediate_object_frames']={'liest':{'Case':'Acc'}}
    rows=recognize('De klengen Jong liest e Buch.',p)
    assert rows[5]['dep']=='obj'
    p.lexicon['buch'].append(dict(lemma='buch',pos='NOUN',features=dict(Case='Nom',Gender='Neut',Number='Sing')))
    assert recognize('De klengen Jong liest e Buch.',p)[5]['dep']=='dep'
    p.spec['immediate_object_frames']={}
    assert recognize('De klengen Jong liest e Buch.',p)[5]['dep']=='dep'


def test_prefix_prepositional_noun_requires_case_and_rejects_uncertain_extension():
    p=prefix_parser();p.spec.update(recognize_simple_adposition_nouns=True,adposition_cases={'bez':'Gen'})
    p.lexicon['bez']=[dict(lemma='bez',pos='ADP',features={})]
    p.lexicon['grada']=[dict(lemma='grad',pos='NOUN',features=dict(Case='Gen',Gender='Masc',Number='Sing'))]
    rows=recognize('De klengen Jong liest bez grada.',p)
    assert rows[5]['dep']=='obl' and rows[4]['dep']=='case'
    assert recognize('De klengen Jong liest bez grada unknown.',p)[5]['dep']=='dep'
    assert recognize('De klengen Jong liest bez Buch.',p)[5]['dep']=='dep'


def test_opaque_tail_requires_native_lexical_reading_and_stays_uneditable():
    p=prefix_parser()
    p.lexicon['known']=[dict(lemma='known',pos=pos,features={}) for pos in ['NOUN','ADV']]
    rows=recognize('De klengen Jong liest known unknown.',p)
    assert rows[4]['pos']=='X' and rows[4]['native_opaque_lexical']
    assert rows[5]['pos']=='X' and not rows[5]['native_opaque_lexical']
    assert rows[4]['dep']=='dep'


def test_modifier_animacy_requires_independent_unambiguous_head_evidence():
    p=parser();p.spec['head_licensed_features']=['Animacy']
    p.lexicon['jong'][0]['features']['Animacy']='Anim'
    adj=p.lexicon['klengen'][0]
    p.lexicon['klengen']=[dict(adj,features=dict(adj['features'],Animacy=a)) for a in ['Anim','Inan']]
    assert recognize('De klengen Jong liest e Buch.',p)[1]['features']['Animacy']=='Anim'
    p.lexicon['jong'].append(dict(p.lexicon['jong'][0],features=dict(p.lexicon['jong'][0]['features'],Animacy='Inan')))
    assert 'Animacy' not in recognize('De klengen Jong liest e Buch.',p)[1]['features']


def test_plural_modifier_inapplicability_does_not_invent_gender():
    p=parser();p.spec['modifier_feature_inapplicability']={'ADJ':{'Gender':{'Number':['Plur']}}}
    p.lexicon['children']=[dict(lemma='child',pos='NOUN',features=dict(Number='Plur',Gender='Neut',Case='Nom'))]
    p.lexicon['small']=[dict(lemma='small',pos='ADJ',features=dict(Number='Plur',Case='Nom'))]
    rows=p.noun_phrase(list(spacy.blank('xx')('small children')),'Nom')
    assert rows[1][0]['features']['Number']=='Plur'
    assert 'Gender' not in rows[1][0]['features']
    p.spec['modifier_feature_inapplicability']={}
    assert p.noun_phrase(list(spacy.blank('xx')('small children')),'Nom') is None
