import pytest
from dala.paradigm_extensions import extend


SPEC = dict(id='sq_masculine_definite_accusative', language='sq',
            source='https://files.eric.ed.gov/fulltext/ED195133.pdf', pos='NOUN',
            from_features=dict(Case='Nom', Gender='Masc', Number='Sing', Definite='Def'),
            to_features=dict(Case='Acc'), suffixes={'i':'in','u':'un'})


def test_attestation_paradigm_and_dictionary_are_all_required():
    row=dict(lemma='mur',pos='NOUN',features=dict(SPEC['from_features']),forms=['muri'])
    result=extend('sq',[row],[SPEC],lambda w:w in {'muri','murin'})
    assert result[0]['forms']==['murin']
    assert result[0]['features']['Case']=='Acc'
    assert row['features']['Case']=='Nom'
    assert extend('sq',[row],[SPEC],lambda w:w=='muri')==[]
    assert extend('sq',[dict(row,generation_eligible=False)],[SPEC],lambda w:True)==[]
    assert extend('sq',[dict(row,pos='PROPN')],[SPEC],lambda w:True)==[]


def test_foreign_specification_is_rejected():
    with pytest.raises(ValueError):extend('lb',[],[SPEC],lambda w:True)
