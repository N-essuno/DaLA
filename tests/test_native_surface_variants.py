import pytest
from scripts.derive_native_surface_variants import derive


def test_final_n_variants_are_native_scoped_and_finite_only():
    rows=[dict(lemma='x',pos=pos,features=features,forms=['hunn']) for pos,features in [
        ('VERB',{'VerbForm':'Fin'}),('AUX',{'VerbForm':'Inf'}),('NOUN',{'Number':'Sing'}),('ADJ',{}),('ADJ',{'Case':'Nom'})]]
    out,dropped=derive(rows,dict(language='lb',source='native-book',pos=['VERB','AUX','ADJ']))
    assert len(out)==7
    assert dropped=={'VERB':['hu'],'ADJ':['hu']}
    assert all(r['surface_source']=='native-book' for r in out[5:])
    with pytest.raises(ValueError):derive(rows,{'pos':['VERB']})


def test_final_n_replacement_guard_rejects_both_wrong_surface_contexts():
    import spacy
    from spacy.tokens import Doc
    from dala.language_packs.morphology import MorphologyPack
    p=MorphologyPack.__new__(MorphologyPack)
    p.language='lb'
    p.profile={'language':'lb','morphology_options':{'canonical_final_n':dict(language='lb',source='native-book',pos=['VERB'],keep_before_initials=['a','e','h','n','d','t','z'],dropped_forms={'VERB':['hu']})}}
    doc=Doc(spacy.blank('xx').vocab,words=['hunn','gutt'],pos=['VERB','ADJ'])
    assert p.context_rejection(doc[0],{},dict(replacement='hunn'))=='replacement_surface_context'
    doc=Doc(spacy.blank('xx').vocab,words=['hunn','alles'],pos=['VERB','PRON'])
    assert p.context_rejection(doc[0],{},dict(replacement='hu'))=='replacement_surface_context'


def test_nominal_v2_negation_swap_is_opt_in_and_requires_one_exact_subject_phrase():
    import spacy
    from spacy.tokens import Doc
    from dala.contextual_mappings import negation_swap
    doc=Doc(spacy.blank('xx').vocab,words=['De','Jong','liest','net','haut','.'],spaces=[True]*5+[False],heads=[1,2,2,2,2,2],deps=['det','nsubj','ROOT','advmod','dep','punct'],pos=['DET','NOUN','VERB','ADV','ADV','PUNCT'],morphs=['','','VerbForm=Fin','','',''])
    rule=dict(id='test',family='finite_verb_placement',subjects=['hien'],negators=['net'],verb_forms=['liest'])
    assert not negation_swap(doc[:],rule)
    edits=negation_swap(doc[:],dict(rule,allow_nominal_subject=True))
    assert len(edits)==1 and edits[0].replacement=='net liest'
    assert {0,1,2,3} <= set(edits[0].protected_tokens)
    doc[0].dep_='cc'
    assert not negation_swap(doc[:],dict(rule,allow_nominal_subject=True))


def test_nominal_subject_rule_configuration_fails_before_corpus_probe():
    from dala.rule_compiler import compile_inflections
    with pytest.raises(ValueError,match='subject policy'):
        compile_inflections('lb',[],[dict(context='nominal_subject_number')])


def test_bosnian_ije_je_generator_is_language_data_and_protects_digraphs():
    import json
    from pathlib import Path
    from dala.character_operations import replacements
    rule=json.loads(Path('config/wave4/bs.json').read_text())['spelling_generators'][0]
    assert 'djete' in replacements('dijete',rule)
    assert 'mijesto' in replacements('mjesto',rule)
    assert 'svjet' in replacements('svijet',rule)
    assert replacements('knjiga',rule)==()
    # These are raw proposals. Valid resulting words still require dictionary
    # and complete lexical-ambiguity vetoes in the shared spelling checker.


def test_prepositional_determiner_case_needs_native_head_and_marker():
    import spacy
    from spacy.tokens import Doc
    from dala.language_packs.morphology import MorphologyPack
    p=MorphologyPack.__new__(MorphologyPack);p.profile={};p.language='lb'
    p.analyses={('schoul','NOUN'):[dict(features=dict(Gender='Fem',Number='Sing'))]}
    doc=Doc(spacy.blank('xx').vocab,words=['mat','der','Schoul'],heads=[2,2,2],deps=['case','det','obl'],pos=['ADP','DET','NOUN'],morphs=['','Case=Dat|Gender=Fem|Number=Sing','Case=Dat|Gender=Fem|Number=Sing'])
    rule=dict(context='strict_adposition_determiner_case',pos=['DET'],feature='Case',controllers=['mat','bei'],marker_order='before')
    pair=dict(before=dict(Case='Dat',Gender='Fem',Number='Sing'),after=dict(Case='Nom',Gender='Fem',Number='Sing'))
    assert p.context_rejection(doc[1],rule,pair) is None
    p.analyses[('schoul','NOUN')].append(dict(features=dict(Gender='Fem',Number='Plur')))
    assert p.context_rejection(doc[1],rule,pair)=='adposition_determiner_head_ambiguity'
    p.analyses[('schoul','NOUN')].pop();doc[0].dep_='dep'
    assert p.context_rejection(doc[1],rule,pair)=='adposition_structure'


def test_native_article_replacements_can_exclude_apostrophe_contractions():
    from dala.rule_compiler import compile_inflections
    rows=[dict(lemma='article',pos='DET',features={'Case':case},forms=forms,normative=True)
          for case,forms in [('Dat',['der']),('Nom',['déi',"d’"])]]
    rule=dict(family='preposition_case',feature='Case',pos=['DET'],context='strict_adposition_determiner_case',from_values=['Dat'],to_values=['Nom'])
    assert compile_inflections('lb',rows,[rule])[0]['mappings']['der']==['déi','d’']
    assert compile_inflections('lb',rows,[dict(rule,alphabetic_replacements_only=True)])[0]['mappings']['der']==['déi']
