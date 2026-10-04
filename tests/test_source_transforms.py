import json
from pathlib import Path
import pytest
from dala.source_transforms import transform_document


def test_native_script_conversion_preserves_case_foreign_words_and_identity():
    spec=json.loads(Path('config/wave4/source-transforms/sr-cyrillic-latin.json').read_text())
    row=dict(language='sr',source_document_id='sr:123',text='Љубав ЉУБАВ љубав Његош Џез Ђорђе Москва язык AБ mixed.')
    converted=transform_document(row,spec)
    assert converted['text']=='Ljubav LJUBAV ljubav Njegoš Džez Đorđe Moskva язык AБ mixed.'
    assert converted['source_document_id']==row['source_document_id']
    assert row['text'].startswith('Љубав')
    assert converted['source_transformation']['changed_words']==7
    assert len(converted['source_transformation']['original_text_sha256'])==64
    assert transform_document(converted,spec)['text']==converted['text']
    with pytest.raises(ValueError):transform_document(dict(row,language='hr'),spec)
