"""Versioned Lithuanian gap expansion; shared compiler, source and lexical machinery."""
import gzip,json,re,shutil,hashlib,zipfile,argparse
from pathlib import Path
from collections import Counter,defaultdict
import xml.etree.ElementTree as ET
from dala.common_pile import sha256_file
from dala.rule_compiler import compile_inflections
from dala.profiles import load_profile
from dala.language_packs.morphology import MorphologyPack
from scripts.prepare_unimorph_inputs import convert
from scripts.prepare_european_sources import write
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'la_output/resources/lithuanian-extension-v4'


def main():
    cli=argparse.ArgumentParser();cli.add_argument('--version',default='v7');cli.add_argument('--definitions',type=Path,default=ROOT/'config/lithuanian-v7.json');args=cli.parse_args()
    out=ROOT/f'la_output/resources/lithuanian-extension-{args.version}/lt'
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    original=ROOT/'la_output/resources/european-expansion/lithuanian_extension_v3/lt'
    for path in original.iterdir():
        if path.name not in {'morphology.json','receipt.json','rules.json.gz','profile.json','coverage.json','live-profile.json','lexical-evidence.json'}:(out/path.name).symlink_to(path.resolve())
    receipt=json.loads((original/'receipt.json').read_text())
    morphology=json.loads((ROOT/'la_output/resources/european/lt/morphology.json').read_text())
    recipe=json.loads((ROOT/'config/european-expansion/morphology/lt.json').read_text())
    lexical=ROOT/'la_output/resources/european-expansion/unimorph/lit/lit'
    lexical_receipt=json.loads((lexical.parent/'receipt.json').read_text())
    assert sha256_file(lexical)==next(f['sha256'] for f in lexical_receipt['files'] if f['file']=='lit')
    counts=Counter()
    for line in lexical.read_text().splitlines():
        fields=line.split('\t')
        if len(fields)!=3:continue
        lemma,form,tags=fields
        if not lemma.isalpha() or not form.isalpha():continue
        entry=convert(lemma,form,tags,recipe)
        if entry:morphology.append(entry);counts['eligible' if entry['generation_eligible'] else 'veto_only']+=1
    # Lithuanian third-person finite forms are number-syncretic. Add an
    # explicitly number-unspecified analysis only when BOTH numbers attest the
    # same lemma/form and all other features; keep original analyses for vetoes.
    syncretic=defaultdict(dict)
    for entry in morphology:
        if entry['pos'] not in {'VERB','AUX'} or entry['features'].get('Person')!='3' or entry['features'].get('VerbForm')!='Fin':continue
        features={k:v for k,v in entry['features'].items() if k!='Number'}
        for form in entry['forms']:
            key=(entry['lemma'],entry['pos'],form,tuple(sorted(features.items())))
            syncretic[key][entry['features'].get('Number')]=entry
    for (lemma,pos,form,features),numbers in syncretic.items():
        if {'Sing','Plur'}<=set(numbers):
            entry=dict(numbers['Sing'],features=dict(features),forms=[form],evidence_kind='unimorph_descriptive_paradigm')
            entry['generation_eligible']=numbers['Sing'].get('generation_eligible',True) and numbers['Plur'].get('generation_eligible',True)
            morphology.append(entry)
    write(out/'morphology.json',morphology)
    receipt.update(morphology_sha256=sha256_file(out/'morphology.json'),morphology_analyses=len(morphology),morphology_scope='UD training plus full pinned Lithuanian descriptive paradigms; dictionary screened, unknown tags veto-only')
    lexical_evidence=dict(language='lt',upstream=lexical_receipt,recipe=recipe,scope='all alphabetic Lithuanian lexical rows; source dictionary checks remain mandatory',counts=dict(counts),syncretism='Number-unspecified third person requires identical attested singular/plural form')
    write(out/'lexical-evidence.json',lexical_evidence)
    receipt['lexical_analyses']=sum(counts.values())
    for record in receipt['files']:
        if Path(record['path']).name=='lexical-evidence.json':record.update(path=str(out/'lexical-evidence.json'),sha256=sha256_file(out/'lexical-evidence.json'))
    write(out/'receipt.json',receipt)
    spec=json.loads((ROOT/'config/european/lt.json').read_text());extra=json.loads(args.definitions.read_text())
    definitions=spec['grammar']+extra['grammar']
    rules=compile_inflections('lt',morphology,definitions,dict(spec['compiler_options'],allow_lexical_evidence=True))
    with gzip.open(original/'rules.json.gz','rt') as f:book=json.load(f)
    rules += [r for r in book['rules'] if r['operator']=='character_edit']
    for definition in extra['spelling']:
        rules.append(dict(definition,id='lt_spelling_'+definition['operation'],language='lt',family='spelling',operator='character_edit',requires_lexical_screen=True,sources=['lt_v4'],evidence_kind='synthetic_nonword_generator_not_observed_substitution',audit_status='pending',active=True))
    profile=load_profile(ROOT/'la_output/resources/lithuanian-extension/production-observed/lt/profile.json')
    pack=MorphologyPack(profile);oldbook=pack.load_rulebook(profile['rulebook'])
    rules += [r for r in oldbook['rules'] if r['operator']=='observed_nonword']
    observed=json.loads((ROOT/'config/lithuanian-observed-spelling-v4.json').read_text());accepted=[];rejected=[]
    for item in observed['pairs']:
        a,b=item['correct'],item['incorrect']
        if not pack.recognized(a) or pack.recognized(b):rejected.append(item);continue
        accepted.append(item)
        rules.append(dict(id=f'lt_observed_spelling_v4_{len(accepted):03}',language='lt',family='spelling',operator='observed_nonword',pos=['NOUN','ADJ','VERB','AUX','ADV','DET','PRON'],mappings={a:[b]},requires_lexical_screen=True,sources=['lt_observed_v4'],evidence_kind='published_observed_contemporary_email_nonword',audit_status='agent_provisional_not_native_validated',active=True))
    for rule in rules:rule['language']='lt'
    book['sources'].update(oldbook['sources']);book['sources']['morphology']=receipt
    book['sources'].update(lt_v4={'language':'lt','definitions':extra},lt_observed_v4={'language':'lt','evidence':observed})
    book['rules']=rules
    with gzip.GzipFile(filename=str(out/'rules.json.gz'),mode='wb',mtime=0) as f:f.write(json.dumps(book,ensure_ascii=False).encode())
    profile.pop('_path',None);profile.update(resource_directory=str(out),rulebook=str(out/'rules.json.gz'))
    # Preserve complete chapters and original sitting identity, even across files.
    archive=OUT/'Europarl-v8-lt.zip';assert sha256_file(archive)==extra['europarl']['sha256']
    groups=defaultdict(list)
    with zipfile.ZipFile(archive) as z:
        for name in sorted(z.namelist()):
            if not name.endswith('.xml'):continue
            date=re.search(r'ep-(\d\d-\d\d-\d\d)',name).group(1)
            root=ET.fromstring(z.read(name))
            paragraphs=[' '.join(''.join(s.itertext()).strip() for s in p.findall('s')) for p in root.iter('P')]
            groups[date].extend(p for p in paragraphs if p)
    data=out/'europarl-documents.jsonl'
    with data.open('w') as f:
        for date,texts in sorted(groups.items()):
            f.write(json.dumps(dict(source_document_id=date,text='\n'.join(texts),language='lt',url=extra['europarl']['url'],source_document_scope='complete_sitting_grouped_by_original_date'),ensure_ascii=False)+'\n')
    sources=json.loads(Path(profile['sources_config']).read_text())
    sources['sources'].insert(0,dict(name='Europarl_lt',dataset='OPUS-Europarl:lt',revision='v8',language='lt',license='Original European Parliament source terms; redistribution review pending',path=str(data),sha256=sha256_file(data),candidate_source_not_clean_gold=True))
    write(out/'sources.json',sources);profile['sources_config']=str(out/'sources.json');write(out/'profile.json',profile)
    write(out/'preparation.json',dict(lexical_counts=counts,observed_added=len(accepted),observed_rejected=rejected,source_order=['Europarl_lt','Wikipedia_lt'],source_order_reason='Explicit-person/government-rich speech receives CPU generation priority; source document identities and split hashes unchanged',source_sittings=len(groups),source_characters=sum(sum(map(len,t)) for t in groups.values()),rules=[dict(id=r['id'],active=r.get('active'),mappings=sum(map(len,r.get('mappings',{}).values()))) for r in rules]))
    print(out,counts,len(accepted),len(groups),flush=True)

if __name__=='__main__':main()
