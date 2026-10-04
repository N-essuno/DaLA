"""Prepare, compose, audit, select and export new coverage-controlled releases.

Run with python -m scripts.dala_v2 --help. Each stage is explicit; generation
never implies audit acceptance and old releases are never overwritten.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

from dala.coverage_v2 import digest, evaluation_view, policy, summarize, taxonomy, configured_families

ROOT = Path(__file__).resolve().parents[1]
LANGUAGES = ['da','en','nl','nb','nn','sv','is','fo','pl','de','fr','es','it','cs','pt-PT','fi','et','ca','el','ro','uk']


def read_json(path):
    path=Path(path)
    with (gzip.open(path,'rt') if path.suffix=='.gz' else path.open()) as f:return json.load(f)


def rows(path):
    path=Path(path)
    with (gzip.open(path,'rt') if path.suffix=='.gz' else path.open()) as f:
        for line in f:yield json.loads(line)


def write(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.part')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temporary.replace(path)


def file_hash(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def inventory(output):
    """Pin producer sources; earlier six are explicitly candidate, not accepted."""
    entries=[]
    for lang in LANGUAGES:
        if lang=='da':
            book_path=ROOT/'config/languages/da.json';book=read_json(book_path)
            profile=dict(book, mode='pairs', adapter='dala.declarative_candidates:DeclarativePack',
                parser_requirements=dict(components=['parser','morphologizer','lemmatizer','ner'], vectors=True))
            paths={s:f'/work/mimir/HRM-Text/data/provenance/dfm11_remote_20261002/raw/giannor_gec_dala_tv2r_it/{"val" if s=="validation" else s}.json' for s in ['train','validation','test']}
            status='legacy_originals_unknown_document_lineage'; adapter='danish_raw'
            profile['prompts']=dict(acceptability='Er denne danske sætning grammatisk korrekt og stavet rigtigt? Svar kun yes eller no.',correction='Ret grammatik- og stavefejl i denne danske sætning. Bevar betydningen, og gengiv korrekt input uændret. Svar kun med sætningen.')
        else:
            if lang in ['en','nl']:
                base=ROOT/'export-upload'/('dala-english-common-pile' if lang=='en' else 'dala-dutch-dynaword')
                profile=read_json(base/'metadata/generation-profile.json');book_path=base/'metadata/rules.json'
                paths={s:str(base/'provenance'/f'{s}.pairs.jsonl.gz') for s in ['train','validation','test']}
                status='historical_parent_not_full_v2_audit'
            elif lang in ['nb','nn','sv','is','fo','pl']:
                base=ROOT/'la_output/six_language_candidates_recovery_v1'/lang
                profile=read_json(base/'manifest.json')['profile'];book_path=base/'rules.json'
                paths={s:str(base/s/'pairs.jsonl') for s in ['train','validation','test']}
                status='candidate_parent_not_accepted_only'
            else:
                base=ROOT/'export-upload/european-audited-20260928'/f'dala-{lang.lower()}-audited'
                profile=read_json(base/'metadata/generation-manifest.json')['profile'];book_path=base/'metadata/generation-rules.json'
                paths={s:str(base/'provenance'/f'{s}.pairs.jsonl.gz') for s in ['train','validation','test']}
                status='v1_pair_audited_not_v2_composition_audited'
            adapter='canonical'
        profile['_path']=str(ROOT/'config/languages'/f'{lang}.json')
        # Captured profiles retain resource paths relative to the original
        # config/languages directory, or absolute generated-resource paths.
        candidate_book=book_path if lang=='da' else (Path(profile['_path']).parent/profile['rulebook']).resolve()
        entry=dict(language=lang,profile=profile,rulebook_path=str(book_path),rulebook_sha256=file_hash(book_path),
                   candidate_rulebook_path=str(candidate_book),candidate_rulebook_sha256=file_hash(candidate_book),
                   paths=paths,input_status=status,input_adapter=adapter,
                   target_pairs=88233 if lang=='fo' else 478930,
                   file_sha256={s:file_hash(p) for s,p in paths.items()})
        review=ROOT/'config/v2-source-review'/f'{lang}.json'
        entry['source_review']=dict(path=str(review),sha256=file_hash(review)) if review.exists() else None
        entries.append(entry)
        print(f'Pinned {lang}',flush=True)
    write(output,dict(policy=policy(),languages=entries,publication_performed=False))


def parents(entry, split):
    if entry['input_adapter']=='canonical':
        yield from rows(entry['paths'][split]);return
    # Preserve inherited splits and group unknown documents by source file.
    # This is a diagnostic source only; export refuses unknown document lineage.
    raw=read_json(entry['paths'][split]);seen=set()
    for i,s in enumerate(raw['samples']):
        text=s['response'].strip()
        if text in seen:continue
        seen.add(text)
        yield dict(language='da',split=split,original=text,corrupted=s['content'].strip(),edits=[],
            document_id='unknown-document:giannor:'+split,pair_id=f'{split}:{i}',source_name='giannor_tv2r',
            source_file=entry['paths'][split],source_line=i,document_lineage='unknown',
            legacy_corruption=s.get('corruption_type'),affected_token_1=s.get('affected_token_1'),affected_token_2=s.get('affected_token_2'))


def entries(path, languages=None):
    x=read_json(path)
    if x['policy']!=policy():raise ValueError('Inventory policy changed; prepare a new inventory')
    return [e for e in x['languages'] if not languages or e['language'] in languages]


def check_sources(entry):
    for split,path in entry['paths'].items():
        if file_hash(path)!=entry['file_sha256'][split]:raise ValueError('Source checksum changed: '+path)


def book_for(entry, candidate=False):
    prefix='candidate_rulebook' if candidate else 'rulebook'
    path=entry[prefix+'_path']
    if file_hash(path)!=entry[prefix+'_sha256']:raise ValueError('Rulebook changed: '+path)
    return read_json(path)


def source_exclusions(entry):
    review=entry.get('source_review')
    if not review:return set()
    if file_hash(review['path'])!=review['sha256']:raise ValueError('Source review changed; refresh inventory')
    data=read_json(review['path'])
    if data['language']!=entry['language']:raise ValueError('Source review language mismatch')
    return {r['sentence_sha256'] for r in data['reviews'] if r['judgment'] in {'reject','uncertain'}}


def baseline(args):
    for entry in entries(args.inventory,args.languages):
        check_sources(entry);rules={r['id']:r for r in book_for(entry)['rules']}
        def annotated():
            for split in ['train','validation','test']:
                for p in parents(entry,split):
                    if not p['edits']:continue
                    for e in p['edits']:e['taxonomy']=taxonomy(e,rules)
                    yield p
        if entry['input_adapter']=='danish_raw':
            splits={}
            for split,path in entry['paths'].items():
                counts=Counter();types=Counter()
                for row in read_json(path)['samples']:
                    if row['content'].strip()==row['response'].strip():counts['clean']+=1
                    else:
                        counts['corrupted']+=1;types[row.get('corruption_type') or 'unknown']+=1
                splits[split]=dict(counts=counts,declared_types=types)
            result=dict(status='needs_exact_edit_and_document_lineage_recovery',input_status=entry['input_status'],legacy_splits=splits)
        else: result=dict(status='parent_pool_baseline',input_status=entry['input_status'],coverage=summarize(annotated()))
        result['source_sha256']=entry['file_sha256']
        write(args.output/(entry['language']+'.json'),result)
        print(entry['language'],result['status'],flush=True)


def accepted_baseline(args):
    """Join the eight earlier accepted correction exports to producer edits."""
    for entry in entries(args.inventory,args.languages):
        lang=entry['language']
        if lang not in ['en','nl','nb','nn','sv','is','fo','pl']:continue
        root=Path('/work/mimir/HRM-Text/exports_dfm12')/('dfm12-dala-'+lang+('' if lang in ['en','nl'] else '-correction'))
        wanted=set();clean=0;files={}
        for path in sorted((root/'data').glob('train-*.jsonl.gz')):
            files[str(path)]=file_hash(path)
            for r in rows(path):
                if r['task']!='correction':continue
                target=r['messages'][-1]['content'];content=r['messages'][0]['content'].split('\n\n',1)[1]
                if target==content:clean+=1
                else:wanted.add(digest([target,content]))
        if not files:raise ValueError('Missing accepted export: '+str(root))
        rules={r['id']:r for r in book_for(entry)['rules']};matched=set()
        def joined():
            for p in parents(entry,'train'):
                key=digest([p['original'],p['corrupted']])
                if key not in wanted:continue
                if key in matched:raise ValueError('Ambiguous producer join')
                matched.add(key)
                for e in p['edits']:e['taxonomy']=taxonomy(e,rules)
                yield p
        coverage=summarize(joined())
        write(args.output/(lang+'.json'),dict(status='accepted_correction_training_exact_join',coverage=coverage,
            clean_rows=clean,corrupted_rows=len(wanted),matched=len(matched),unmatched=len(wanted-matched),source_sha256=files))
        print(lang,len(matched),'of',len(wanted),'matched',flush=True)


def retain_existing_pair(db, parent, input_status, book):
    """Retain the untouched record even when v2 cannot license its edits."""
    from dala.edits import Corruption
    from dala.composition_v2 import pair_from_edits, validate_rule_edits
    payload=json.dumps(parent,ensure_ascii=False)
    old=db.execute('select payload from retained_parent_pairs where id=?',(parent['pair_id'],)).fetchone()
    if old and old[0]!=payload:raise ValueError('Conflicting retained parent ID')
    db.execute('insert or ignore into retained_parent_pairs values(?,?,?,?)',
               (parent['pair_id'],parent['split'],input_status,payload))
    try:
        if not parent['edits']:raise ValueError('Exact edit annotations unavailable')
        rules={r['id']:r for r in book['rules']}
        edits=[Corruption(**{k:e[k] for k in Corruption.__dataclass_fields__}) for e in parent['edits']]
        retained=pair_from_edits(parent,edits,rules)
        if retained['corrupted']!=parent['corrupted']:raise ValueError('Existing pair changed during import')
        validate_rule_edits(retained,book)
    except (ValueError,KeyError,TypeError) as exc:
        status='retained_only';reason=str(exc)
    else:
        retained.update(candidate_origin='existing_pair',prior_admission=input_status,
                        prior_quality_status=parent.get('quality_status'),prior_audit=parent.get('audit'))
        db.execute('insert or ignore into candidates values(?,?,?,?,?)',
                   (retained['pair_id'],retained['split'],retained['view'],retained['original'],json.dumps(retained,ensure_ascii=False)))
        status='candidate_requires_v2_audit';reason=None
    db.execute('insert or replace into retention_status values(?,?,?)',(parent['pair_id'],status,reason))
    db.commit()
    return status


def generate(args):
    from dala.pair_pipeline import load_adapter
    from dala.parsing import load_parser
    from dala.composition_v2 import compose,pair_from_edits
    entry=entries(args.inventory,[args.language])[0];check_sources(entry)
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    identity=dict(inventory_sha256=file_hash(args.inventory),language=args.language,limit=args.limit,round=args.round,
                  policy=policy(),code={str(p.relative_to(ROOT)):file_hash(p) for p in sorted((ROOT/'dala').rglob('*.py'))},runner_sha256=file_hash(__file__))
    supports={}
    if args.priorities:
        priorities=read_json(args.priorities)
        if priorities['language']!=args.language:raise ValueError('Priority language mismatch')
        supports=priorities['family_support']
        if any(not isinstance(n,int) or n<0 for n in supports.values()):raise ValueError('Invalid family support')
        identity['priorities_sha256']=file_hash(args.priorities)
    identity_path=out/'identity.json'
    if identity_path.exists() and read_json(identity_path)!=identity:raise ValueError('Generation inputs/code changed; choose a new run')
    write(identity_path,identity)
    profile=entry['profile'];adapter=load_adapter(profile)
    # Existing adapters perform resource integrity checks when loading.
    pinned_book=book_for(entry,candidate=True)
    if args.language=='da':book=pinned_book
    else:
        from dala.profiles import resource
        book=adapter.load_rulebook(resource(profile,'rulebook'))
        if digest(book)!=digest(pinned_book):raise ValueError('Live rulebook differs from pinned candidate inventory')
    rules={r['id']:r for r in book['rules']}
    nlp=load_parser(profile)
    db=sqlite3.connect(out/'candidates.sqlite');db.execute('pragma journal_mode=WAL')
    db.execute('create table if not exists parents (key text primary key, split text, outcome text)')
    db.execute('create table if not exists candidates (id text primary key, split text, view text, original text, payload text)')
    db.execute('create table if not exists retained_parent_pairs (id text primary key, split text, input_status text, payload text)')
    db.execute('create table if not exists retention_status (id text primary key, status text, reason text)')
    counts=Counter();misspellings={r['incorrect'] for r in book['rules'] if r.get('family')=='spelling' and 'incorrect' in r}
    excluded=source_exclusions(entry)
    for split in ['train','validation','test']:
        def inputs():
            for ordinal,p in enumerate(parents(entry,split)):
                if args.limit and ordinal>=args.limit:break
                key=digest([p['document_id'],p['original']])
                retain_existing_pair(db,p,entry['input_status'],book)
                old=db.execute('select split from parents where key=?',(key,)).fetchone()
                if old:
                    if old[0]!=split:raise ValueError('Parent crosses splits')
                    continue
                yield p['original'],(key,p)
        for parsed,(key,parent) in nlp.pipe(inputs(),as_tuples=True,batch_size=32):
            sents=list(parsed.sents);reason=None;number=0
            if hashlib.sha256(parent['original'].encode()).hexdigest() in excluded:reason='source_agent_exclusion'
            elif len(sents)!=1 or sents[0].text!=parent['original']:reason='source_sentence_boundary'
            else:
                sent=sents[0];reason=adapter.sentence_rejection(sent,misspellings)
                if not reason:
                    from dala.additional_v2 import sentence_candidates
                    for p in sentence_candidates(sent,parent,adapter,book,round_number=args.round,supports=supports):
                        db.execute('insert or ignore into candidates values(?,?,?,?,?)',
                                   (p['pair_id'],split,p['view'],p['original'],json.dumps(p,ensure_ascii=False)))
                        number+=1
                    if not number:reason='no_independent_candidates'
            db.execute('insert into parents values(?,?,?)',(key,split,reason or 'generated'));db.commit()
            counts[reason or 'generated']+=1;counts['new_candidates']+=number
            if sum(counts[k] for k in counts if k!='new_candidates')%50==0:print(args.language,dict(counts),flush=True)
    coverage=summarize(json.loads(r[0]) for r in db.execute('select payload from candidates order by id'))
    expected=configured_families(book)
    for group in coverage.values():group['missing_configured_families']=sorted(set(expected)-group['families'].keys())
    write(out/'generation.json',dict(language=args.language,status='candidates_require_v2_audit',new_counts=dict(counts),coverage=coverage,
        context_diagnostics=dict(getattr(adapter,'context_diagnostics',{})),
        parent_outcomes=dict(db.execute('select outcome,count(*) from parents group by outcome')),
        retained_pairs=dict(db.execute('select status,count(*) from retention_status group by status')),policy=policy(),human_validation=False))
    db.close();print(args.language,dict(counts),flush=True)


def priorities(args):
    """Input may be accepted judgments or local-screened SQLite, never frequencies
    presented as natural errors. Use train only, not test diagnostics, to adapt.
    """
    source=args.input;support=Counter();errors=Counter();n=0
    if source.suffix=='.sqlite':
        if not read_json(source.parent/'status.json').get('complete'):raise ValueError('Use a completed screening snapshot for priorities')
        db=sqlite3.connect(f'file:{source.resolve()}?mode=ro',uri=True)
        stream=(json.loads(r[0]) for r in db.execute('select payload from screened where status="pass"'))
        evidence='local_screening_not_audit_acceptance'
    else:
        from dala.audit_v2 import accepted
        db=None;stream=(p for p in rows(source) if accepted(p));evidence='v2_audit_accepted'
    docs=defaultdict(set)
    for p in stream:
        if p['language']!=args.language:raise ValueError('Mixed priority languages')
        if p['split']!='train':continue
        n+=1;errors[len(p['edits'])]+=1
        for f in {e['taxonomy']['family'] for e in p['edits']}:docs[f].add(p['document_id'])
    support.update({f:len(v) for f,v in docs.items()})
    if db:db.close()
    write(args.output,dict(language=args.language,evidence=evidence,scope='train only; distinct supporting documents',
        family_support=support,error_count_candidates=errors,candidates=n,input_sha256=file_hash(source)))


def audit(args):
    from dala.audit_v2 import Auditor
    import requests
    # Verify endpoints before scheduling work; never launch or reconfigure GPUs.
    for endpoint in args.endpoints:
        r=requests.get(endpoint.rstrip('/')+'/models',timeout=10);r.raise_for_status()
        if args.model not in [x['id'] for x in r.json()['data']]:raise ValueError('Audit model unavailable')
    import itertools
    source=None
    if args.input.suffix=='.sqlite':
        source=sqlite3.connect(args.input)
        stream=(json.loads(r[0]) for r in source.execute('select payload from screened where status="pass" order by id'))
    else:stream=rows(args.input)
    if getattr(args,'clean_controls',False):
        from dala.clean_audit_v2 import CleanAuditor
        Auditor=CleanAuditor
    dest=args.output;dest.mkdir(parents=True,exist_ok=True)
    def work(row):
        index,p=row
        auditor=Auditor(dest/'audit.sqlite',args.endpoints[index%len(args.endpoints)],args.model,args.model_revision)
        try:return auditor.audit(p),None
        except Exception as exc:return p,str(exc)
        finally:auditor.close()
    counts=Counter()
    # bounded chunks avoid queuing an entire production database in memory.
    offset=0
    with (dest/'judgments.jsonl.part').open('w') as writer, ThreadPoolExecutor(args.workers) as pool:
        while batch:=list(itertools.islice(stream,args.workers*2)):
            failed=0
            for p,error in pool.map(work,[(offset+i,r) for i,r in enumerate(batch)]):
                if error:p=dict(p,quality_status='v2_audit_pending',audit_error=error);failed+=1
                writer.write(json.dumps(p,ensure_ascii=False)+'\n');counts[p['quality_status']]+=1
            writer.flush();offset+=len(batch)
            write(dest/'status.json',dict(counts=counts,complete=False))
            if failed==len(batch):raise RuntimeError('Audit outage: stopped clients; cached decisions preserved, failures remain pending')
    (dest/'judgments.jsonl.part').replace(dest/'judgments.jsonl')
    write(dest/'status.json',dict(counts=counts,complete=not counts['v2_audit_pending']))
    if source is not None:source.close()


def screen(args):
    """Reuse existing checkers for each isolated edit and the composition."""
    from contextlib import ExitStack
    from dala.audit_v2 import pair_signature
    from dala.composition_v2 import validate_structure
    entry=entries(args.inventory,[args.language])[0]
    profile=json.loads(json.dumps(entry['profile']))
    # Small local checks use bounded resources. No linguistic options change.
    profile.setdefault('checker',{}).update(instances=1,workers=args.workers)
    dest=args.output;dest.mkdir(parents=True,exist_ok=True)
    identity=dict(input=str(args.input.resolve()),candidate_identity=read_json(args.input.parent/'identity.json'),
                  inventory_sha256=file_hash(args.inventory),version='v2-isolated-and-composite-checks-1')
    if (dest/'identity.json').exists() and read_json(dest/'identity.json')!=identity:raise ValueError('Screening inputs changed')
    write(dest/'identity.json',identity)
    with ExitStack() as stack:
        if args.language in ['en','nl','da']:
            from dala.language_check import LanguageCheck,local_server
            url=stack.enter_context(local_server(instance='dala-v2-'+args.language,threads=args.workers,heap='2g'))
            checker=LanguageCheck(url,dest/'checker.sqlite',dialects=profile['checker'].get('dialects',[args.language]),
                                  lexical_carrier=profile['checker'].get('lexical_carrier','The word is '),
                                  hard_rule_ids=profile['checker'].get('hard_rule_ids',()),commit_batch_size=128)
            stack.callback(checker.close)
        else:
            from dala.morphology_check import MorphologyCheck
            checker=MorphologyCheck(profile);stack.callback(checker.close)
        source=sqlite3.connect(args.input);db=sqlite3.connect(dest/'screened.sqlite')
        db.execute('create table if not exists screened (id text primary key,status text,payload text)')
        counts=Counter()
        def check(row):
            pid,text=row
            p=json.loads(text);validate_structure(p);checks=[];reason=None
            try:
                for e in p['edits']:
                    isolated=dict(e,corrupted_start=e['start'],corrupted_end=e['start']+len(e['replacement']))
                    corrupted=p['original'][:e['start']]+e['replacement']+p['original'][e['end']:]
                    evidence,reason=checker.screen(p['original'],corrupted,[isolated],p.get('named_spans',[]))
                    if reason:break
                    checks.append(evidence)
                if not reason:
                    combined,reason=checker.screen(p['original'],p['corrupted'],p['edits'],p.get('named_spans',[]))
                if not reason:
                    p['screening_v2']=dict(status='pass',pair_sha256=pair_signature(p),isolated_checks=checks,combined=combined,
                        software=checker.software)
                status=reason or 'pass'
                return pid,status,json.dumps(p,ensure_ascii=False)
            except Exception as exc:
                # Preserve pending candidates; never turn checker transport or
                # native failures into permanent linguistic rejection.
                raise RuntimeError('Pending checker failure at '+pid) from exc
        cursor=source.execute('select id,payload from candidates order by id')
        try:
            with ThreadPoolExecutor(args.workers) as executor:
                while batch:=cursor.fetchmany(args.workers*2):
                    pending=[row for row in batch if not db.execute('select 1 from screened where id=?',(row[0],)).fetchone()]
                    for record in executor.map(check,pending):
                        db.execute('insert into screened values(?,?,?)',record);db.commit();counts[record[1]]+=1
                    write(dest/'status.json',dict(counts=dict(db.execute('select status,count(*) from screened group by status')),complete=False))
        except Exception as exc:
            write(dest/'interrupted.json',dict(error=str(exc),resume_supported=True));raise
        write(dest/'status.json',dict(counts=dict(db.execute('select status,count(*) from screened group by status')),
            complete=True,software=checker.software))
        source.close();db.close()


def select(args):
    from dala.audit_v2 import accepted
    from dala.selection_v2 import select_group
    groups=defaultdict(list);documents={};texts={};quarantine=Counter()
    inventory_entries={e['language']:e for e in entries(args.inventory)}
    exclusions={lang:source_exclusions(e) for lang,e in inventory_entries.items()}
    from dala.additional_v2 import PriorIndex
    prior_indexes={}
    for lang,e in inventory_entries.items():
        if e.get('prior_release'):
            prior=e['prior_release']
            if file_hash(prior['path'])!=prior['sha256']:raise ValueError('Changed v1 exclusion index')
            prior_indexes[lang]=PriorIndex(prior['path'])
    for p in rows(args.input):
        prior=prior_indexes.get(p['language'])
        if prior and (prior.has_pair(p['original'],p['corrupted']) or prior.conflict(p['original'],p['corrupted'],p['document_id'],p['split'])):
            quarantine['v1_overlap_or_split_conflict']+=1;continue
        if hashlib.sha256(p['original'].encode()).hexdigest() in exclusions[p['language']]:quarantine['source_agent_exclusion']+=1;continue
        if not accepted(p):quarantine['not_v2_accepted']+=1;continue
        if p.get('document_lineage')=='unknown':quarantine['unknown_document_lineage']+=1;continue
        scope=(p['language'],p['split'],p['view']);doc=(p['language'],p['document_id'])
        if doc in documents and documents[doc]!=scope:raise ValueError('Document crosses partitions')
        documents[doc]=scope
        for text in (p['original'],p['corrupted']):
            if text in texts and texts[text]!=scope:raise ValueError('Text crosses partitions')
            texts[text]=scope
        groups[scope].append(p)
    args.output.mkdir(parents=True,exist_ok=False);reports={};references={}
    with (args.output/'selected.jsonl').open('w') as f:
        for key,pairs in sorted(groups.items(),key=lambda item:(item[0][0],item[0][1]!='train',item[0][1:])):
            default=inventory_entries[key[0]]['target_pairs']
            target=(args.target_train if args.target_train is not None else default*8//10) if key[1]=='train' else (
                args.target_heldout_view if args.target_heldout_view is not None else default//20)
            reference=references.get(key[0]) if key[1]!='train' and key[2]=='representative' else None
            chosen,report=select_group(pairs,target,key[2]=='challenge',args.time_limit,reference=reference,additional=key[0] in prior_indexes)
            if key[1]=='train' and chosen:
                stats=next(iter(report['coverage'].values()))
                references[key[0]]={f:n/stats['pairs'] for f,n in stats['families'].items()}
            reports['/'.join(key)]=report
            for p in chosen:f.write(json.dumps(p,ensure_ascii=False)+'\n')
    for prior in prior_indexes.values():prior.close()
    write(args.output/'selection.json',dict(policy=policy(),inventory_sha256=file_hash(args.inventory),input_sha256=file_hash(args.input),groups=reports,quarantine=quarantine,
        status='selected_requires_export_validation',selected_sha256=file_hash(args.output/'selected.jsonl')))


def export(args):
    snapshot=read_json(args.inventory)
    if snapshot.get('additional_only'):
        from dala.additional_release_v2 import export_additional
        return export_additional(args)
    from dala.audit_v2 import accepted
    from dala.composition_v2 import validate_rule_edits
    from scripts.hf_package_runtime import chat_row,compressed_writer,encode
    data=list(rows(args.input));coverage=summarize(data)
    if not data or any(s['violations'] for s in coverage.values()):raise ValueError('Missing/noncompliant selection')
    if any(not accepted(p) or p.get('document_lineage')=='unknown' for p in data):raise ValueError('Unaccepted pair or unknown lineage')
    langs={p['language'] for p in data}
    if len(langs)!=1:raise ValueError('Export one language at a time')
    lang=next(iter(langs));entry=entries(args.inventory,[lang])[0]
    check_sources(entry)
    book=book_for(entry,candidate=True);rules={r['id']:r for r in book['rules']}
    excluded=source_exclusions(entry)
    for p in data:
        if hashlib.sha256(p['original'].encode()).hexdigest() in excluded:raise ValueError('Excluded source in selection')
        validate_rule_edits(p,book)
        for e in p['edits']:
            if e['taxonomy']!=taxonomy(e,rules):raise ValueError('Changed or unclassified edit taxonomy')
    expected={(lang,'train','representative'),*( (lang,s,v) for s in ('validation','test') for v in ('representative','challenge'))}
    groups=defaultdict(list);doc_splits={};texts=set()
    for p in data:
        key=(lang,p['split'],p['view']);groups[key].append(p)
        if p['document_id'] in doc_splits and doc_splits[p['document_id']]!=key:raise ValueError('Document leakage')
        doc_splits[p['document_id']]=key
        for t in (p['original'],p['corrupted']):
            if t in texts:raise ValueError('Repeated exported text')
            texts.add(t)
    if set(groups)!=expected:raise ValueError('Missing train or held-out view; incomplete candidate, not full release')
    if args.output.exists():raise FileExistsError(args.output)
    building=args.output.with_name(args.output.name+'.building');building.mkdir(parents=True,exist_ok=False)
    config=dict(prompts=entry['profile']['prompts'],sample_source_judgments={})
    (building/'provenance').mkdir()
    for task in ('acceptability','correction'):(building/'data'/task).mkdir(parents=True)
    for (lang,split,view),pairs in sorted(groups.items()):
        name=split if split=='train' else split+'_'+view
        with compressed_writer(building/'provenance'/f'{name}.pairs.jsonl.gz') as f:
            for p in pairs:f.write(encode(p))
        for task in ('acceptability','correction'):
            with compressed_writer(building/'data'/task/f'{name}.jsonl.gz') as f:
                for p in pairs:
                    for clean in (True,False):
                        row=chat_row(p,clean,dict(config,task=task))
                        row['metadata']['evaluation_view']=view
                        row['metadata']['coverage_version']=policy()['version']
                        f.write(encode(row))
    write(building/'metadata/policy.json',policy());write(building/'metadata/coverage.json',coverage)
    write(building/'metadata/rules.json',book)
    write(building/'metadata/config.json',config)
    expected=configured_families(book)
    write(building/'metadata/coverage-gaps.json',{k:dict(missing_configured_families=sorted(set(expected)-v['families'].keys()),
        sparse_families={f:n for f,n in v['families'].items() if n<(1000 if '/train/' in k else 100)}) for k,v in coverage.items()})
    write(building/'metadata/generation-profile.json',entry['profile'])
    front=dict(language=['pt' if lang=='pt-PT' else lang],license='other',license_name='source-specific',license_link='LICENSE.md',
        configs=[dict(config_name=task,data_files=[dict(split=(s if s=='train' else s+'_'+v),path=f'data/{task}/{s if s=="train" else s+"_"+v}.jsonl.gz')
                 for _,s,v in sorted(groups)]) for task in ['acceptability','correction']])
    if lang=='pt-PT':front['language_bcp47']=['pt-PT']
    (building/'README.md').write_text('---\n'+json.dumps(front,ensure_ascii=False,indent=2)+'\n---\n\n# DaLA '+lang+' v2\n\n'
        'Grammar and spelling correction/acceptability with 50% clean controls. '
        'Train only on the train split. Representative and challenge evaluation use disjoint held-out documents. '
        'Only messages are model inputs; metadata contains labels. See metadata/coverage.json for actual distributions and shortfalls. '
        'Acceptance is automated, not native-speaker certification. Original source licenses and attribution remain applicable.\n')
    (building/'LICENSE.md').write_text('# Source-specific licensing\n\nNo new blanket license is granted. Preserve each canonical pair’s source license, URL, attribution and revision.\n')
    files={str(p.relative_to(building)):file_hash(p) for p in sorted(building.rglob('*')) if p.is_file()}
    write(building/'metadata/manifest.json',dict(language=lang,quality_status='automated_v2_audit_and_coverage_pass',
        human_validation=False,publication_performed=False,files=files,canonical_pairs=len(data),rows_per_task=2*len(data),
        selection_sha256=file_hash(args.input),inventory_sha256=file_hash(args.inventory),coverage=coverage))
    from dala.release_v2 import validate_export
    write(building/'metadata/validation.json',validate_export(building))
    building.rename(args.output)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    s=sub.add_parser('inventory');s.add_argument('--output',type=Path,required=True)
    for name in ['baseline','accepted_baseline','generate','export','screen']:
        s=sub.add_parser(name);s.add_argument('--inventory',type=Path,required=True);s.add_argument('--output',type=Path,required=True)
        if name in ['baseline','accepted_baseline']:s.add_argument('--languages',nargs='+')
        if name=='generate':
            s.add_argument('--language',required=True,choices=[*LANGUAGES,'lv','lt']);s.add_argument('--limit',type=int,default=250,help='Originals per inherited split; 0 means all')
            s.add_argument('--round',type=int,default=0)
            s.add_argument('--priorities',type=Path)
        if name=='export':
            s.add_argument('--input',type=Path,required=True)
            s.add_argument('--controls',type=Path,help='Optional independently audited clean-control candidates')
        if name=='screen':s.add_argument('--input',type=Path,required=True);s.add_argument('--language',required=True,choices=[*LANGUAGES,'lv','lt']);s.add_argument('--workers',type=int,default=16)
    s=sub.add_parser('audit');s.add_argument('--input',type=Path,required=True);s.add_argument('--output',type=Path,required=True)
    s.add_argument('--clean-controls',action='store_true',help='Audit independent clean controls instead of corruption pairs')
    s.add_argument('--endpoints',nargs='+',required=True);s.add_argument('--model',required=True);s.add_argument('--model-revision',required=True);s.add_argument('--workers',type=int,default=16)
    s=sub.add_parser('select');s.add_argument('--input',type=Path,required=True);s.add_argument('--output',type=Path,required=True);s.add_argument('--inventory',type=Path,required=True)
    s.add_argument('--target-train',type=int);s.add_argument('--target-heldout-view',type=int);s.add_argument('--time-limit',type=int,default=120)
    s=sub.add_parser('priorities');s.add_argument('--input',type=Path,required=True);s.add_argument('--output',type=Path,required=True);s.add_argument('--language',required=True)
    s=sub.add_parser('validate');s.add_argument('root',type=Path)
    a=p.parse_args()
    if a.command=='inventory':inventory(a.output)
    elif a.command=='validate':
        from dala.release_v2 import validate_export
        print(json.dumps(validate_export(a.root),indent=2))
    else:globals()[a.command](a)


if __name__=='__main__':main()
