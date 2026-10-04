"""Versioned Latvian government, lexical and source expansion; shared generators."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import xml.etree.ElementTree as ET
import zipfile

from dala.conllu_source import records
from dala.rule_compiler import compile_inflections
from dala.lexical_resources import load_dictionary
from scripts.prepare_unimorph_inputs import convert
from scripts.expand_linguistic_inputs import spelling_candidates
from scripts.prepare_european_pilots import write

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'la_output/resources/latvian-extension-v2'
CONFIG=ROOT/'config/latvian-extension-v2'
OLD=ROOT/'la_output/resources/european/lv'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def observed(path):
    for r in records(path):
        for row in r['rows']:
            if row[3] not in {'NOUN','ADJ','VERB','AUX','ADV','DET','PRON','PART','ADP','SCONJ','CCONJ'}:continue
            misc=dict(x.split('=',1) for x in row[9].split('|') if '=' in x)
            if misc.get('CorrectionType')!='Spelling' or not misc.get('CorrectForm') or 'Typo=Yes' not in row[5] or 'Foreign=Yes' in row[5]:continue
            a,b=misc['CorrectForm'],row[1]
            if row[0]=='1' and a.istitle() and b.istitle():a,b=a.lower(),b.lower()
            yield dict(correct=a,incorrect=b,allowed_pos=[row[3]],source_sentence=r['sentence_id'],source_token=row[0],evidence_kind='ud_train_explicit_spelling_correction')

def lexical_analyses(original):
    recipe=json.loads((CONFIG/'unimorph.json').read_text());receipt=json.loads((OUT/'raw/unimorph-receipt.json').read_text())
    if sha(OUT/'raw/unimorph-lav')!=receipt['sha256']:raise ValueError('Unimorph changed')
    poses=defaultdict(set)
    for a in original:
        if a['pos'] in {'VERB','AUX'}:poses[a['lemma']].add(a['pos'])
    result=[];counts=Counter()
    for line in (OUT/'raw/unimorph-lav').read_text().splitlines():
        fs=line.split('\t')
        if len(fs)!=3:continue
        lemma,form,tags=fs
        if lemma not in poses or not form.isalpha() or not tags.startswith('V;'):continue
        entry=convert(lemma,form,tags,recipe)
        if entry is None:continue
        if lemma.endswith('ties'):entry['features']['Reflex']='Yes'
        # UD Latvian treats third-person number as underspecified. Keep BOTH
        # lexical numbers for vetoes, but never synthesize a third-person number error.
        for pos in poses[lemma]:
            item=dict(entry,pos=pos);result.append(item)
            counts['generation_eligible' if item['generation_eligible'] else 'veto_only']+=1
    receipt.update(language='lv',conversion_recipe=recipe,counts=counts,lemmas=len({e['lemma'] for e in result}))
    return result,receipt

def verify_resources():
    """Download only explicitly pinned inputs; changed advisory pages fail closed."""
    import requests
    manifest=json.loads((CONFIG/'resources.json').read_text())
    if manifest['language']!='lv':raise ValueError('Resource language mismatch')
    for record in manifest['files']:
        path=OUT/'raw'/record['path'];path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            response=requests.get(record['url'],timeout=(30,180));response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest()!=record['sha256']:raise ValueError('Downloaded resource changed: '+record['url'])
            path.write_bytes(response.content)
        if sha(path)!=record['sha256']:raise ValueError('Resource changed: '+str(path))
    write(OUT/'raw/unimorph-receipt.json',dict(language='lv',revision='0103e8ae2f0921378763c7d7875765a3ca3dc8df',url=manifest['files'][0]['url'],sha256=manifest['files'][0]['sha256']))
    return manifest


def prepare_inputs():
    resource_manifest=verify_resources()
    spec=json.loads((CONFIG/'lv.json').read_text());out=OUT/'lv';out.mkdir(exist_ok=True)
    resource=OUT/'lexical';resource.mkdir(exist_ok=True)
    receipt=json.loads((OLD/'receipt.json').read_text())
    for record in receipt['files']:
        src=OLD/record.get('relative_path',Path(record['path']).name);dst=resource/src.name
        if sha(src)!=record['sha256']:raise ValueError('Old resource changed')
        if not dst.exists():shutil.copyfile(src,dst)
        record['path']=str(dst)
    morphology=json.loads((OLD/'morphology.json').read_text())
    extra,lexreceipt=lexical_analyses(morphology);morphology+=extra
    write(resource/'morphology.json',morphology);receipt.update(morphology_sha256=sha(resource/'morphology.json'),morphology_analyses=len(morphology),v2_lexical=lexreceipt)
    write(resource/'receipt.json',receipt)
    rules=compile_inflections('lv',morphology,spec['grammar'],spec['compiler_options'])
    for rule in rules:rule.update(language='lv',sources=['morphology','lv_grammar','ud_syntax'])
    for definition in spec['spelling']:
        rules.append(dict(definition,id='lv_v2_'+definition.get('suffix',definition['operation']),language='lv',family='spelling',operator='character_edit',requires_lexical_screen=True,sources=['dictionary','lv_grammar'],evidence_kind='synthetic_nonword_generator_not_observed_frequency',audit_status='pending',active=True))
    dictionary=load_dictionary(resource,{})
    entries=list(observed(OLD/'lv_lvtb-ud-train.conllu'))+json.loads((CONFIG/'spelling-advice.json').read_text())
    entries,screening=spelling_candidates(entries,dictionary.lookup)
    for e in entries:
        rid='lv_v2_observed_'+hashlib.sha256((e['correct']+'\0'+e['incorrect']).encode()).hexdigest()[:12]
        rules.append(dict(id=rid,language='lv',family='spelling',operator='observed_nonword',pos=e['allowed_pos'],mappings={e['correct']:[e['incorrect']]},sources=['lv_spelling'],requires_lexical_screen=True,evidence_kind=e['evidence_kind'],active=True,audit_status='pending'))
    grammar=dict(language='lv',url='https://www.apgads.lu.lv/fileadmin/user_upload/lu_portal/apgads/izdevumi/2021/Latvian_Grammar-2021.pdf',scope='Person agreement pp226-229; third-person number underspecification licenses PERSON errors only with independent nominative noun-number evidence. Dative government pp113,122,407,488; nominative overt subject, indicative finite controller; no debitive experiencers. Other rules retain original singular-preposition and overt-pronoun constraints.')
    sources=dict(morphology=receipt,dictionary=dict(language='lv',receipt=str(resource/'receipt.json')),ud_syntax=dict(language='lv',url='https://universaldependencies.org/lv/index.html'),lv_grammar=grammar,lv_spelling=dict(language='lv',entries=entries,screening=screening,ud_train_sha256=sha(OLD/'lv_lvtb-ud-train.conllu'),advice_config_sha256=sha(CONFIG/'spelling-advice.json'),resource_manifest=resource_manifest))
    book=dict(schema_version=1,language='lv',surface_normalization='unicode_lower',edit_validator='dala.language_packs.morphology:permits',sources=sources,rules=rules)
    with gzip.GzipFile(filename=str(out/'rules.json.gz'),mode='wb',mtime=0) as f:f.write(json.dumps(book,ensure_ascii=False).encode())
    profile=json.loads((ROOT/'la_output/resources/latvian-extension/production/lv/profile.json').read_text())
    profile.update(rulebook=str(out/'rules.json.gz'),resource_directory=str(resource),description='Latvian v2 candidate inputs: pinned UD-training morphology plus descriptive UniMorph verb paradigms, independent Latvian lexical screening, conservative agreement and government, observed spelling and productive nonwords. Parliament sittings precede Wikipedia. No native validation or GPU audit.')
    profile['selection']['priority']=list(dict.fromkeys(r['family'] for r in rules))
    profile['morphology_options']=dict(profile.get('morphology_options',{}),source_pronoun_agreement=True)
    write(out/'profile.json',profile)
    report=dict(language='lv',grammar=[dict(id=r['id'],family=r['family'],active=r['active'],mappings=sum(map(len,r.get('mappings',{}).values()))) for r in rules if r['operator']=='dictionary_inflection'],observed_spellings=len(entries),spelling_screening=screening,spelling_evidence_kinds=Counter(e['evidence_kind'] for e in entries),lexical=lexreceipt,rulebook_sha256=sha(out/'rules.json.gz'))
    write(out/'input-receipt.json',report);print(json.dumps(report,ensure_ascii=False),flush=True)
    return profile,book

def prepare_sources(profile,book):
    groups=defaultdict(list);counts=Counter();archive=OUT/'raw/europarl-lv.zip'
    with zipfile.ZipFile(archive) as z:
        for name in sorted(z.namelist()):
            if not name.endswith('.xml'):continue
            match=re.search(r'ep-(\d\d-\d\d-\d\d)',name)
            if not match:raise ValueError('No sitting date')
            date=match[1];xml=ET.fromstring(z.read(name))
            for p in xml.iter('P'):
                text=' '.join(''.join(s.itertext()).strip() for s in p.findall('s'))
                if not text:continue
                groups[date].append((name,p.get('id'),text));counts['paragraphs']+=1
    out=OUT/'production/lv';out.mkdir(parents=True,exist_ok=True)
    data=out/'europarl-documents.jsonl'
    with data.open('w') as f:
        for date,paragraphs in sorted(groups.items(),key=lambda item:hashlib.sha256(item[0].encode()).hexdigest()):
            text='\n'.join(p[2] for p in paragraphs);counts['characters']+=len(text)
            f.write(json.dumps(dict(source_document_id=date,text=text,language='lv',url='https://www.statmt.org/europarl/',source_document_scope='all_chapters_grouped_by_sitting_date'),ensure_ascii=False)+'\n')
    source=dict(name='Europarl_lv',dataset='OPUS-Europarl-v8:lv',revision='v8-sha256:'+sha(archive),language='lv',license='Original European Parliament source terms; see OPUS archive LICENSE',path=str(data),sha256=sha(data),candidate_source_not_clean_gold=True)
    wiki=json.loads((ROOT/'la_output/resources/latvian-extension/production/lv/sources.json').read_text())['sources']
    write(out/'sources.json',dict(sources=[source,*wiki]))
    profile=deepcopy(profile);profile['sources_config']=str(out/'sources.json');write(out/'profile.json',profile)
    # A deterministic uniform paragraph diagnostic and a targeted retrieval
    # diagnostic keep complete paragraphs, dates and original source offsets.
    allpars=[(date,name,pid,text) for date,ps in groups.items() for name,pid,text in ps if 100<=len(text)<=2500]
    allpars.sort(key=lambda p:hashlib.sha256(('\0'.join(p[:3])+p[3]).encode()).hexdigest())
    forms={pair['replacement'] for r in book['rules'] if r.get('context')=='finite_agreement' for ps in r.get('pairs',{}).values() for pair in ps}
    govs=set(next(r['controller_lemmas'] for r in book['rules'] if r['family']=='verb_governed_case'))
    govforms={word for e in json.loads((OUT/'lexical/morphology.json').read_text()) if e['lemma'] in govs for word in e['forms']}
    for kind,selected in [('uniform',allpars[:800]),('targeted',[p for p in allpars if set(re.findall(r'[^\W\d_]+',p[3].lower())) & govforms][:600]+[p for p in allpars if re.search(r'\b(?:es|tu|mēs|jūs)\b',p[3],re.I)][:600])]:
        selected=list(dict.fromkeys(selected));bydate=defaultdict(list)
        for date,name,pid,text in selected:bydate[date].append(text)
        folder=OUT/f'pilot-{kind}'/'lv';folder.mkdir(parents=True,exist_ok=True);path=folder/'documents.jsonl'
        with path.open('w') as f:
            for date,texts in bydate.items():f.write(json.dumps(dict(source_document_id=date,text='\n'.join(texts),language='lv',url='https://www.statmt.org/europarl/',diagnostic_selection=kind),ensure_ascii=False)+'\n')
        recipe=dict(source,path=str(path),sha256=sha(path));write(folder/'sources.json',dict(sources=[recipe]))
        pilot=deepcopy(profile);pilot['sources_config']=str(folder/'sources.json');write(folder/'profile.json',pilot)
        write(folder/'retrieval.json',dict(selection=kind,complete_paragraphs=len(selected),sittings=len(bydate),claim='applicability diagnostic, no production-frequency inference from targeted subset'))
    counts['sittings']=len(groups)
    write(out/'source-receipt.json',dict(counts=counts,archive_sha256=sha(archive),archive_url='https://opus.nlpl.eu/legacy/download.php?f=Europarl/v8/raw/lv.zip',source_order=['Europarl_lv','Wikipedia_lv']))
    print(json.dumps(dict(counts)),flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--sources',action='store_true');args=parser.parse_args()
    profile,book=prepare_inputs()
    if args.sources:prepare_sources(profile,book)

if __name__=='__main__':main()
