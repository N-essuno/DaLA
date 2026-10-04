from collections import Counter
import xml.etree.ElementTree as ET
from scripts.prepare_xml_lexicon import entries


def test_xml_recipe_keeps_explicit_variants_and_rejects_multiword_forms():
    item=ET.fromstring('<item><id value="x"/><lemma>verb</lemma><type value="V"/><form>one / two / goes away</form></item>')
    recipe=dict(lemma_path='lemma',id_path='id',id_attribute='value',groups=[dict(pos='VERB',
        condition=dict(path='type',attribute='value',values=['V']),
        forms=[dict(path='form',features={'Person':'1'})])])
    counts=Counter();result=list(entries(item,recipe,counts))
    assert [r['forms'] for r in result]==[['one'],['two']]
    assert all(r['features']=={'Person':'1'} and r['source_entry_id']=='x' for r in result)
    assert counts['nonword_or_multiword_form']==1


def test_xml_category_condition_prevents_promoting_numerals_to_adjectives():
    item=ET.fromstring('<item><id value="x"/><lemma>eight</lemma><type value="NUM"/><form>eighth</form></item>')
    recipe=dict(lemma_path='lemma',id_path='id',id_attribute='value',groups=[dict(pos='ADJ',
        condition=dict(path='type',attribute='value',values=['ADJ']),
        forms=[dict(path='form',features={'Degree':'Pos'})])])
    assert list(entries(item,recipe,Counter()))==[]


def test_optional_subtype_requires_exact_category_element():
    recipe=dict(lemma_path='lemma',id_path='id',id_attribute='value',groups=[dict(pos='ADJ',
        condition=dict(path='adjective',attribute='subtype',values=['ADJ',None]),
        forms=[dict(path='form',features={'Number':'Sing'})])])
    def converted(category):
        return list(entries(ET.fromstring('<item><id value="x"/><lemma>small</lemma>'+category+'<form>small</form></item>'),recipe,Counter()))
    assert len(converted('<adjective/>'))==1
    assert converted('<noun/>')==[]
    assert converted('<adjective subtype="NUM"/>')==[]
