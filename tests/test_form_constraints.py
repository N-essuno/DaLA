from dala.rule_compiler import compile_inflections


def test_incomplete_annotations_cannot_cross_native_auxiliary_subparadigms():
    morphology = [dict(lemma='biti', pos='AUX', features=dict(VerbForm='Fin',
        Tense='Pres', Number='Sing', Person=person), forms=forms,
        attestations={w: 10 for w in forms}) for person, forms in
        [('3', ['je', 'nije', 'bude']), ('1', ['sam', 'nisam', 'budem'])]]
    definition=dict(family='person', context='finite_agreement', feature='Person', pos=['AUX'])
    groups=[['je','sam'],['nije','nisam'],['bude','budem']]
    options=dict(form_constraints=[dict(lemma='biti',pos=['AUX'],
        required_features={'VerbForm':['Fin'],'Tense':['Pres']},groups=groups)])
    rule=compile_inflections('xx',morphology,[definition],options)[0]
    assert rule['mappings']['je']==['sam']
    assert rule['mappings']['nije']==['nisam']
    assert rule['mappings']['bude']==['budem']
    assert 'nisam' in compile_inflections('xx',morphology,[definition])[0]['mappings']['je']


def test_form_constraints_are_closed_for_unknown_forms():
    morphology=[dict(lemma='be',pos='AUX',features=dict(VerbForm='Fin',Person=p),
                    forms=[f],attestations={f:10}) for p,f in [('3','is'),('1','am')]]
    definition=dict(family='person',context='finite_agreement',feature='Person',pos=['AUX'])
    options=dict(form_constraints=[dict(lemma='be',pos=['AUX'],groups=[['is']])])
    assert not compile_inflections('xx',morphology,[definition],options)[0]['active']
