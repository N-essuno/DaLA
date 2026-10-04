import re
from dala.literal_phrases import phrase_pattern


def test_prefix_compaction_preserves_whole_phrase_matches_and_case():
    phrases=['njësia e bukur','njësia e mirë','njësia','qendra e','école','a+b']
    reference=re.compile(r'(?<!\w)(?:'+'|'.join(re.escape(x) for x in phrases)+r')(?!\w)',re.I)
    compact=phrase_pattern(phrases)
    for text in ['Njësia e bukur punon.','njësia e mirë','njësiax','xnjësia','Qendra e qytetit','École ouverte','a+b','aaab','njësia e panjohur']:
        assert bool(compact.search(text))==bool(reference.search(text))
    assert compact.search('Njësia e bukur punon.')


def test_empty_inventory_never_matches():
    assert phrase_pattern([]).search('Anything') is None
