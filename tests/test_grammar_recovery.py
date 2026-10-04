"""Counterexamples for native data-driven grammar recovery contexts."""
import copy
import spacy
from spacy.tokens import Doc
from dala.contextual_mappings import candidates, permits


def perfect():
    doc=Doc(spacy.blank('xx').vocab,words=['او','گفته','بود','.'],
        spaces=[True,True,False,False],heads=[1,1,1,1],deps=['nsubj','ROOT','aux','punct'],
        pos=['PRON','VERB','AUX','PUNCT'],morphs=['','VerbForm=Part','VerbForm=Fin',''])
    rule=dict(id='fa_test',language='fa',family='perfect_participle',operator='contextual_mapping',
        context='auxiliary_complement_mapping',pos=['VERB'],required_features={'VerbForm':['Part']},
        auxiliary_forms=['بود'],auxiliary_position='after',mappings={'گفته':['گفت']},sources=['native'])
    return doc,rule


def test_perfect_requires_native_auxiliary_and_participle_attachment():
    doc,rule=perfect();edits=candidates(doc[:],dict(rules=[rule]),'fa')
    assert len(edits)==1 and permits(rule,edits[0])
    assert {0,1,2} <= set(edits[0].protected_tokens)
    doc[2].dep_='conj'
    assert not candidates(doc[:],dict(rules=[rule]),'fa')
    doc,rule=perfect();doc[1].set_morph('VerbForm=Fin')
    assert not candidates(doc[:],dict(rules=[rule]),'fa')
    doc,rule=perfect();rule['auxiliary_forms']=['شد']
    assert not candidates(doc[:],dict(rules=[rule]),'fa')


def object_marker():
    doc=Doc(spacy.blank('xx').vocab,words=['او','این','کتاب','را','خواند','.'],
        spaces=[True]*4+[False,False],heads=[4,2,4,2,4,4],
        deps=['nsubj','det','obj','case','ROOT','punct'],pos=['PRON','DET','NOUN','PART','VERB','PUNCT'],
        morphs=['','','','','VerbForm=Fin',''])
    rule=dict(id='fa_test',language='fa',family='object_marking',operator='contextual_mapping',
        context='demonstrative_object_marker',pos=['NOUN'],demonstratives=['این','آن'],
        markers=['را'],marker_pos=['PART','ADP'],mappings={'کتاب را':['کتاب']},sources=['native'])
    return doc,rule


def test_object_marker_rejects_indefinite_intransitive_and_subjectless_readings():
    doc,rule=object_marker();edits=candidates(doc[:],dict(rules=[rule]),'fa')
    assert len(edits)==1 and edits[0].original=='کتاب را' and edits[0].replacement=='کتاب'
    assert permits(rule,edits[0])
    for index,dep in [(1,'amod'),(2,'nsubj'),(0,'obj'),(3,'advmod')]:
        doc,rule=object_marker();doc[index].dep_=dep
        assert not candidates(doc[:],dict(rules=[rule]),'fa')
    doc,rule=object_marker();rule['demonstratives']=['یک']
    assert not candidates(doc[:],dict(rules=[rule]),'fa')


def test_nominal_number_excludes_quantities_and_coordination():
    doc=Doc(spacy.blank('nl').vocab,words=['De','groep','werkt','.'],
        spaces=[True,True,False,False],heads=[1,2,2,2],deps=['det','nsubj','ROOT','punct'],
        pos=['DET','NOUN','VERB','PUNCT'],lemmas=['de','groep','werken','.'],
        morphs=['','Number=Sing','Number=Sing|Person=3|Tense=Pres|VerbForm=Fin',''])
    rule=dict(id='nl_test',language='nl',family='subject_verb_agreement',operator='contextual_mapping',
        context='explicit_subject_mapping',pos=['VERB'],subjects=[],nominal_subject_pos=['NOUN'],
        nominal_subject_number='Sing',nominal_subject_excluded_lemmas=['groep'],
        mappings={'werkt':['werken']},sources=['native'])
    assert not candidates(doc[:],dict(rules=[rule]),'nl')
    doc[1].lemma_='student'
    assert candidates(doc[:],dict(rules=[rule]),'nl')
    doc[0].dep_='cc'
    assert not candidates(doc[:],dict(rules=[rule]),'nl')


def test_modal_mood_never_changes_licensed_past_indicative():
    from dala.language_packs.morphology import MorphologyPack
    p=MorphologyPack.__new__(MorphologyPack);p.profile={};p.language='fa'
    doc=Doc(spacy.blank('xx').vocab,words=['باید','برود'],spaces=[True,False],
        heads=[1,1],deps=['aux','ROOT'],pos=['AUX','VERB'],
        morphs=['VerbForm=Inf','Mood=Sub|Number=Sing|Person=3|Tense=Pres|VerbForm=Fin'])
    rule=dict(context='modal_mood',pos=['VERB'],feature='Mood',controllers=['باید'],
        controller_relations=['aux'],controller_pos=['AUX'])
    pair=dict(before={'Mood':'Sub','Tense':'Pres'},after={'Mood':'Ind','Tense':'Pres'})
    assert p.context_rejection(doc[1],rule,pair) is None
    doc[1].set_morph('Mood=Ind|Number=Sing|Person=3|Tense=Past|VerbForm=Fin')
    assert p.context_rejection(doc[1],rule,pair) is not None
    doc[1].set_morph('Mood=Sub|Number=Sing|Person=3|Tense=Pres|VerbForm=Fin')
    doc[0].dep_='advmod'
    assert p.context_rejection(doc[1],rule,pair) is not None
