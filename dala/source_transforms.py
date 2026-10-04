"""Explicit, language-owned source script transformations with provenance."""
import hashlib
import json
import re


def transform_document(row, specification):
    if row['language'] != specification['language']:
        raise ValueError('Source transformation language mismatch')
    if specification['operation'] != 'alphabet_transliteration':
        raise ValueError('Unsupported source transformation')
    mapping=specification['lowercase_mapping']
    if any(len(k)!=1 or not k.islower() or not v.islower() for k,v in mapping.items()):
        raise ValueError('Expected a lowercase character mapping')
    changed=0
    def word(match):
        nonlocal changed
        original=match.group()
        # Never partially rewrite mixed-script or foreign-alphabet words.
        if any(c.lower() not in mapping for c in original):return original
        all_caps=original.isupper()
        converted=''.join(mapping[c.lower()].upper() if c.isupper() and all_caps
                          else mapping[c.lower()].title() if c.isupper()
                          else mapping[c.lower()] for c in original)
        if converted!=original:changed+=1
        return converted
    original=row['text'];text=re.sub(r'[^\W\d_]+',word,original)
    return dict(row,text=text,source_transformation=dict(
        id=specification['id'],source_script=specification['source_script'],
        output_script=specification['output_script'],changed_words=changed,
        original_text_sha256=hashlib.sha256(original.encode()).hexdigest(),
        specification_sha256=hashlib.sha256(json.dumps(specification,sort_keys=True,ensure_ascii=False).encode()).hexdigest()))
