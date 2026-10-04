"""Latvian inputs for the shared DaLA compiler, parser and candidate pipeline.

Only language resource preparation lives here. No private corruption engine.
UD train annotation mining never uses official development/test annotations.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

from dala.conllu_source import records
from dala.lexical_resources import load_dictionary
from scripts.prepare_european_pilots import ROOT, prepare, write
from scripts.expand_linguistic_inputs import spelling_candidates

OUT = ROOT / 'la_output/resources/latvian-extension'
WIKI_REVISION = 'b04c8d1ceb2f5cd4588862100d08de323dccfbaa'
WIKI_FILE = '20231101.lv/train-00000-of-00001.parquet'
WIKI_SHA256 = 'a36e9c565a71fbc25d129c8a3c8026da40e383ec0e36e584e84fd86a11d0b35d'


def extract_spelling(path):
    """Only explicit spelling corrections, alphabetic non-names; never real words."""
    result = []
    for record in records(path):
        for row in record['rows']:
            if not row[0].isdigit() or row[3] not in {'NOUN', 'ADJ', 'VERB', 'ADV'}:
                continue
            misc = dict(v.split('=', 1) for v in row[9].split('|') if '=' in v)
            if misc.get('CorrectionType') != 'Spelling' or not misc.get('CorrectForm'):
                continue
            if 'Typo=Yes' not in row[5] or 'Foreign=Yes' in row[5]:
                continue
            result.append(dict(correct=misc['CorrectForm'], incorrect=row[1],
                source_sentence=record['sentence_id'], source_token=row[0],
                allowed_pos=[row[3]], evidence_kind='ud_train_explicit_spelling_correction'))
    return result


def extend():
    root = ROOT / 'la_output/resources/european/lv'
    profile = json.loads((ROOT / 'config/languages/lv.json').read_text())
    dictionary = load_dictionary(root, {})
    entries, screening = spelling_candidates(extract_spelling(root / 'lv_lvtb-ud-train.conllu'), dictionary.lookup)
    with gzip.open(root / 'rules.json.gz', 'rt') as stream:
        book = json.load(stream)
    evidence = dict(language='lv', scope='official UD training only; no held-out annotations',
        path=str(root / 'lv_lvtb-ud-train.conllu'),
        sha256=hashlib.sha256((root / 'lv_lvtb-ud-train.conllu').read_bytes()).hexdigest(),
        revision=book['sources']['morphology']['pins']['ud'],
        url='https://github.com/UniversalDependencies/UD_Latvian-LVTB', entries=entries,
        license='CC BY-SA 4.0', screening=screening)
    book['sources']['lv_observed_spelling'] = evidence
    for entry in entries:
        rid = 'lv_observed_' + hashlib.sha256((entry['correct']+'\0'+entry['incorrect']).encode()).hexdigest()[:12]
        book['rules'].append(dict(id=rid, language='lv', family='spelling', operator='observed_nonword',
            pos=entry['allowed_pos'], mappings={entry['correct']:[entry['incorrect']]},
            sources=['lv_observed_spelling'], evidence_kind=entry['evidence_kind'],
            requires_lexical_screen=True, audit_status='pending', active=True))
    # Add explicit normative grammar provenance to the compiled resources.
    book['sources']['lv_grammar'] = dict(language='lv',
        url='https://dspace.lu.lv/dspace/bitstream/handle/7/54312/A_Kalnaca_I_Lokmane_Latvian_Grammar_2021.pdf',
        title='Kalnača and Lokmane, Latvian Grammar (2021)',
        scope='Nominal agreement; first/second-person indicative agreement; singular preposition government, section 2.7.1. Variable uz and plural government excluded.')
    for rule in book['rules']:
        if rule['operator']=='dictionary_inflection': rule['sources'].append('lv_grammar')
    output = OUT / 'lv'; output.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(filename=str(output/'rules.json.gz'),mode='wb',mtime=0) as stream:
        stream.write(json.dumps(book,ensure_ascii=False).encode())
    profile['rulebook'] = str(output/'rules.json.gz')
    write(output/'profile.json', profile)
    write(output/'observed-spelling.json', evidence)
    report = dict(language='lv', observed_spellings=len(entries), spelling_screening=screening,
        grammar=[dict(id=r['id'],family=r['family'],mappings=sum(map(len,r.get('mappings',{}).values())),active=r['active']) for r in book['rules'] if r['operator']=='dictionary_inflection'],
        spelling_generators=[r['operation'] for r in book['rules'] if r['operator']=='character_edit'],
        rulebook_sha256=hashlib.sha256((output/'rules.json.gz').read_bytes()).hexdigest(),
        status='unaudited_language_inputs')
    write(output/'receipt.json', report)
    print(json.dumps(report,ensure_ascii=False),flush=True)
    return profile


def production_sources(profile):
    """Pin full Wikipedia source and CPU parser; retain source document identity."""
    import requests
    import pyarrow.parquet as pq
    from scripts.prepare_multilingual_parsers import prepare_settings
    out = OUT/'production'/'lv'; out.mkdir(parents=True,exist_ok=True)
    parquet = OUT/'lv-wikipedia.parquet'
    url=f'https://huggingface.co/datasets/wikimedia/wikipedia/resolve/{WIKI_REVISION}/{WIKI_FILE}'
    if not parquet.exists():
        temporary=parquet.with_suffix('.download')
        with requests.get(url,stream=True,timeout=(30,180)) as response:
            response.raise_for_status()
            with temporary.open('wb') as stream:
                for block in response.iter_content(2**20):stream.write(block)
        temporary.rename(parquet)
    if hashlib.sha256(parquet.read_bytes()).hexdigest()!=WIKI_SHA256:raise ValueError('Wikipedia checksum mismatch')
    counts=Counter(); data=out/'documents.jsonl'
    with data.open('w') as stream:
        for batch in pq.ParquetFile(parquet).iter_batches(batch_size=1024):
            for row in batch.to_pylist():
                counts['scanned_documents']+=1
                if not 600<=len(row['text'])<=60000:
                    counts['outside_document_length']+=1;continue
                item=dict(source_document_id='lv:'+str(row['id']),text=row['text'],title=row['title'],url=row['url'],language='lv',source_file=WIKI_FILE)
                stream.write(json.dumps(item,ensure_ascii=False)+'\n');counts['selected_documents']+=1
                counts['selected_characters']+=len(row['text'])
    source=dict(name='Wikipedia_lv',dataset='wikimedia/wikipedia:lv',revision=WIKI_REVISION,language='lv',license='CC-BY-SA-3.0; GFDL',path=str(data),sha256=hashlib.sha256(data.read_bytes()).hexdigest(),candidate_source_not_clean_gold=True)
    write(out/'sources.json',dict(sources=[source]))
    spec=json.loads((ROOT/'config/european/lv.json').read_text())
    settings=prepare_settings('lv',spec['production_parser']['processors'],OUT/'stanza')
    write(out/'parser-settings.json',settings)
    profile=dict(profile,parser='stanza',parser_backend='stanza',parser_settings=settings,parser_threads=1,parser_expand_mwt=True,sources={'adapter':'canonical_jsonl'},sources_config=str(out/'sources.json'))
    write(out/'profile.json',profile)
    write(out/'source-receipt.json',dict(counts=counts,url=url,revision=WIKI_REVISION,parquet_sha256=WIKI_SHA256,status='candidate_source_requires_sentence_screening'))
    print(json.dumps(dict(counts),ensure_ascii=False),flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--prepare-base',action='store_true')
    cli.add_argument('--production-sources',action='store_true')
    args=cli.parse_args()
    if args.prepare_base:prepare(ROOT/'config/european/lv.json')
    profile=extend()
    if args.production_sources:production_sources(profile)

if __name__=='__main__':main()
