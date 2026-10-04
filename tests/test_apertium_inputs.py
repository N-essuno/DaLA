from scripts.prepare_apertium_inputs import analysis


RECIPE = {'pos': {'n': 'NOUN'}, 'tags': {
    'sg': {'Number': 'Sing'}, 'pl': {'Number': 'Plur'},
    'nom': {'Case': 'Nom'}, 'gen': {'Case': 'Gen'}}}


def test_analysis_only_variant_never_becomes_generator():
    row = analysis('riječi:>:riječ<n><sg><gen>', RECIPE)
    assert row['forms'] == ['riječi']
    assert not row['generation_eligible']
    assert analysis('riječi:riječ<n><sg><gen>', RECIPE)['generation_eligible']


def test_unknown_and_conflicting_readings_remain_veto_evidence():
    unknown = analysis('riječi:riječ<n><sg><unknown>', RECIPE)
    assert not unknown['generation_eligible']
    assert unknown['unknown_tags'] == ['unknown']
    conflict = analysis('riječi:riječ<n><sg><pl>', RECIPE)
    assert not conflict['generation_eligible']
    assert set(conflict['features']['Number'].split(',')) == {'Sing', 'Plur'}


def test_boundary_and_multiword_records_are_not_single_token_edits():
    assert analysis('kroz~:<:kroz<n><sg>', RECIPE) is None
    assert analysis('dvije riječi:riječ<n><pl>', RECIPE) is None
    assert analysis('ime:ime<np><sg>', RECIPE) is None
