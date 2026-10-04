import pytest
from scripts.retrieve_family_paragraphs import native_retrieval_groups


def test_native_mood_retrieval_requires_licenser_and_marker_and_matching_language():
    book={'rules':[{'family':'subordinate_mood'}]}
    group=dict(language='fa',family='subordinate_mood',source='native-reference',any_phrases=['خواست'],required_any_phrases=['که'])
    manifest={'sources':[{'preparation':{'retrieval_groups':[group]}}]}
    family,licenser,marker=native_retrieval_groups('fa',book,manifest,{'grammar.subordinate_mood'})[0]
    assert family=='grammar.subordinate_mood'
    assert licenser.search('او خواست که برود') and marker.search('او خواست که برود')
    assert not licenser.search('درخواست')
    assert not marker.search('او خواست برود')
    with pytest.raises(ValueError):native_retrieval_groups('sq',book,manifest,{'grammar.subordinate_mood'})
