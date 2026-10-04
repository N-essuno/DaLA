import json
from pathlib import Path

from scripts.prepare_tagged_lexicon import convert_tag


def recipe():
    return json.loads(Path('config/wave4/tagged-lexicons/sk.json').read_text())


def test_native_slovak_case_and_animacy_are_preserved():
    pos, features=convert_tag('AAms4x',recipe())
    assert pos==['ADJ']
    assert features==dict(Gender='Masc',Animacy='Anim',Number='Sing',Case='Acc',Degree='Pos')
    assert convert_tag('AAis4x',recipe())[1]['Animacy']=='Inan'
    assert convert_tag('SSfs2',recipe())[1]==dict(Gender='Fem',Number='Sing',Case='Gen')


def test_native_slovak_finite_nonfinite_and_negation_are_separate():
    assert convert_tag('VKepb-',recipe())[1]==dict(VerbForm='Fin',Mood='Ind',Tense='Pres',Aspect='Imp',Number='Plur',Person='2',Polarity='Neg')
    assert convert_tag('VIe+',recipe())[1]==dict(VerbForm='Inf',Aspect='Imp',Polarity='Pos')
    assert convert_tag('VLdscm+',recipe())[1]['VerbForm']=='Part'
    assert 'Person' not in convert_tag('VLdscm+',recipe())[1]


def test_unknown_and_agglutinated_tags_cannot_generate():
    for tag in ['PFms2g','SSms1:r','AAfs1x:q','INVALID']:
        assert convert_tag(tag,recipe()) is None
