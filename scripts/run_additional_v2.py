"""Resumable fresh-first additional v2 CPU generation and local screening.

No model endpoint is used. Each language owns its database and process pool.
Existing adapters, parser guards, rules, composition and checkers are reused.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import ExitStack
import copy
import gzip
import hashlib
import json
import multiprocessing
import os
import re
from pathlib import Path
import sqlite3
import shutil
import tempfile
import subprocess
import sys
import time
from itertools import chain

from dala.additional_v2 import PriorIndex, VERSION, local_checker, sentence_candidates, screen_pair, text_key, pair_key
from dala.coverage_v2 import digest, evaluation_view, allocation, policy, configured_families
from scripts.dala_v2 import ROOT, read_json, write, file_hash, book_for, source_exclusions, parents

WORKER={}


def coverage_required(scope, targets, quotas, families, expected, waivers=(), family_targets=None):
    """None means volume work; otherwise only these families may be attempted."""
    if any(quotas.get((scope,k),0)<n for k,n in targets[scope].items()):return None
    floor=1000 if scope.startswith('train/') else 100
    return frozenset(f for f in expected if (scope,f) not in waivers and
                     families.get((scope,f),0)<(family_targets[scope].get(f,0) if family_targets is not None else floor))


def load_coverage_resolution(path, language, scopes, expected):
    if path is None:return []
    data=read_json(path)
    if data.get('language')!=language:raise ValueError('Coverage resolution language mismatch')
    records=data.get('waivers',[]);seen=set()
    for row in records:
        key=(row.get('scope'),row.get('family'))
        if key[0] not in scopes or key[1] not in expected or key in seen:
            raise ValueError('Unknown or duplicate coverage waiver')
        if row.get('status')!='waived' or not row.get('reason') or not row.get('evidence'):
            raise ValueError('Coverage waiver needs explicit status, reason and evidence')
        seen.add(key)
    return records


def worker_coverage_required(scope):
    """Refresh committed quotas so queued work cannot keep pursuing filled families."""
    w=WORKER
    if 'coverage_snapshot' in w:
        # Atomically published after each persisted result. Read for every sentence:
        # no TTL can allow a filled family to keep consuming coverage work.
        required=read_json(w['coverage_snapshot'])[scope]
        return None if required is None else frozenset(required)
    if 'coverage_db' not in w:return None  # Standalone diagnostic initialization.
    db=w['coverage_db']
    quotas={(scope,k):n for k,n in db.execute('select k,n from quotas where scope=?',(scope,))}
    families={(scope,f):n for f,n in db.execute('select family,n from families where scope=?',(scope,))}
    return coverage_required(scope,w['coverage_targets'],quotas,families,w['coverage_families'],w.get('coverage_waivers',()),w.get('family_targets'))


def bounded_results(pool, function, items, limit, stop=lambda: False):
    """Refill a bounded queue as tasks complete; drain submitted work on stop."""
    iterator=iter(items);pending=set();exhausted=False
    try:
        while pending or not exhausted:
            while not exhausted and len(pending)<limit:
                if stop():exhausted=True;break
                try:item=next(iterator)
                except StopIteration:exhausted=True;break
                pending.add(pool.submit(function,item))
            if not pending:break
            done,pending=wait(pending,return_when=FIRST_COMPLETED)
            for future in done:yield future.result()
    finally:
        for future in pending:future.cancel()


def check_resume_identity(path, identity, permitted_runner=None, migration=None):
    if not path.exists():return
    previous=read_json(path)
    if previous==identity:return
    if migration:
        receipt=read_json(migration)
        if receipt.get('previous')!=previous or receipt.get('current')!=identity:
            raise ValueError('Migration must match both exact identities')
        write(path.parent/('runtime-migration-'+digest(receipt)+'.json'),receipt)
        return
    adjusted=dict(previous,runner_sha256=identity['runner_sha256'])
    if not permitted_runner or previous['runner_sha256']!=permitted_runner or adjusted!=identity:
        raise ValueError('Inputs changed; choose a new output')
    write(path.parent/('runner-migration-'+permitted_runner+'.json'),
          dict(previous=previous,current=identity,reason='Explicit scheduler-only runner migration'))


def load_worker_book(entry,adapter):
    """Hash identical files once and keep one validated rulebook in memory."""
    from dala.profiles import resource
    if entry['language']=='da':return book_for(entry,candidate=True)
    candidate=Path(entry['candidate_rulebook_path']);expected=entry['candidate_rulebook_sha256']
    if file_hash(candidate)!=expected:raise ValueError('Rulebook changed: '+str(candidate))
    live_path=resource(entry['profile'],'rulebook')
    if live_path.resolve()==candidate.resolve() or file_hash(live_path)==expected:
        return adapter.load_rulebook(live_path)
    live=adapter.load_rulebook(live_path);book=book_for(entry,candidate=True)
    if digest(live)!=digest(book):raise ValueError('Live candidate rulebook differs from pinned input')
    return live


def initialize(entry, output):
    import torch
    torch.set_num_threads(1)
    from dala.parsing import load_parser
    from dala.pair_pipeline import load_adapter
    profile=entry['profile'];adapter=load_adapter(profile);book=load_worker_book(entry,adapter)
    stack=ExitStack()
    # ExitStack is retained throughout this worker. Child process exit also
    # closes its local HTTP sessions; server context registers parent cleanup.
    from multiprocessing.util import Finalize
    Finalize(None, stack.close, exitpriority=10)
    checker=stack.enter_context(local_checker(profile,Path(output)/'workers'/str(os.getpid()),adapter=adapter))
    WORKER.update(profile=profile,adapter=adapter,book=book,nlp=load_parser(profile),checker=checker,stack=stack,
                  prior=PriorIndex(entry.get('_prior_runtime_path',entry['prior_release']['path'])),excluded=source_exclusions(entry),
                  misspellings={r['incorrect'] for r in book['rules'] if r.get('family')=='spelling' and 'incorrect' in r})
    WORKER['surface_guard_enabled']=(entry.get('prior_release_policy')=='none_first_release_v2' and book.get('surface_normalization')=='unicode_lower')
    if '_coverage_targets' in entry:
        if '_coverage_snapshot' in entry:
            WORKER['coverage_snapshot']=entry['_coverage_snapshot']
        else:
            coverage_db=sqlite3.connect((Path(output)/'candidates.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
            stack.callback(coverage_db.close)
            WORKER.update(coverage_db=coverage_db,coverage_targets=entry['_coverage_targets'],coverage_families=configured_families(book),coverage_waivers=set(map(tuple,entry.get('_coverage_waivers',[]))),family_targets=entry.get('family_recovery_targets'))


def coverage_surface_possible(text, required, worker):
    """Lossless coarse rejection for new-language coverage-only work.

    A dictionary edit needs one of its literal source forms. Substring matching
    deliberately over-retrieves token-boundary ambiguities. Unknown operators
    remain parseable; legacy sources retain all prior-overlap discovery checks.
    """
    if required is None:return True
    if not required:return False
    if not worker.get('surface_guard_enabled'):return True
    cache=worker.setdefault('coverage_surface_patterns',{})
    lowered=text.lower()
    for family in required:
        if family not in cache:
            forms=set();found=False;bounded=True
            for rule in worker['book']['rules']:
                if family not in configured_families({'rules':[rule]}):continue
                found=True
                if rule.get('operator')=='dictionary_inflection':forms.update(rule.get('mappings',{}))
                elif rule.get('operator')=='observed_nonword':forms.add(rule['correct'])
                else:bounded=False;break
            cache[family]=(re.compile('|'.join(re.escape(x.lower()) for x in sorted(forms))) if forms else re.compile(r'(?!)')) if found and bounded else None
        pattern=cache[family]
        if pattern is None or pattern.search(lowered):return True
    return False


def named_spans(sent):
    return [(max(e.start_char,sent.start_char)-sent.start_char,min(e.end_char,sent.end_char)-sent.start_char)
            for e in sent.doc.ents if e.start<sent.end and e.end>sent.start]


def process(item):
    stage,document=item
    from dala.pair_pipeline import split_for
    w=WORKER;prior=w['prior'];adapter=w['adapter'];counts=Counter();output=[];controls=[];fallback=[];pending=[];observed_prior_splits=set()
    split=document.get('split') or split_for(document['document_id'],4242,w['profile'].get('splits'))
    item_key=document.get('pair_id') if stage=='fallback' else document.get('_task_key',document['document_id'])
    scope=split+'/'+evaluation_view(document['document_id'],split)
    if worker_coverage_required(scope)==frozenset():
        return dict(key=item_key,counts={'coverage_skip_complete_scope':1},pairs=[],controls=[],fallback=[],pending=[],document_id=document['document_id'],quarantine_document=False)
    if document.get('document_lineage')!='unknown' and prior.document_splits(document['document_id']) - {split}:
        return dict(key=item_key,counts={'prior_document_split_conflict':1},pairs=[],controls=[],fallback=[],pending=[],document_id=document['document_id'],quarantine_document=True)
    if stage=='fallback' or document.get('_single_sentence'):
        paragraphs=[(document['original'],document.get('sentence_start',0))]
    elif hasattr(adapter,'paragraphs'):
        paragraphs=adapter.paragraphs(document)
    else:
        from dala.curation import paragraphs as default_paragraphs
        paragraphs=default_paragraphs(document)
    def handle(sent,offset):
        required=worker_coverage_required(scope)
        if required==frozenset():counts['coverage_skip_complete_sentence']+=1;return
        original=sent.text
        counts['sentences']+=1
        observed_prior_splits.update(prior.text_splits(original))
        if hashlib.sha256(original.encode()).hexdigest() in w['excluded']:
            counts['source_agent_exclusion']+=1;return
        if prior.text_splits(original)-{split}:
            counts['prior_text_split_conflict']+=1;return
        reason=adapter.sentence_rejection(sent,w['misspellings'])
        if reason:counts['source_'+reason]+=1;return
        parent={k:v for k,v in document.items() if k not in {'text','edits','corrupted','audit','checker','screening_v2','_family_support'}}
        parent.update(original=original,language=w['profile']['language'],split=split,
                      sentence_start=offset+sent.start_char,sentence_end=offset+sent.end_char,
                      view=evaluation_view(document['document_id'],split),source_tier=stage,
                      quality_status='v2_candidate_requires_audit',named_spans=named_spans(sent))
        parent['pair_id']='source:'+digest([parent['language'],parent['document_id'],parent['sentence_start'],original])[:32]
        if stage=='fresh' and prior.text_splits(original):
            fallback.append(parent);counts['deferred_old_original']+=1;return
        candidates=sentence_candidates(sent,parent,adapter,w['book'],supports=document.get('_family_support'),diagnostics=counts,required_families=required)
        if required is not None:
            first=next(candidates,None)
            if first is None:counts['coverage_no_required_edit']+=1;return
            candidates=chain((first,),candidates)
        try:
            evidence,reason=w['checker'].screen(original,original,[],parent['named_spans'])
        except Exception as exc:
            pending.append(dict(kind='source',parent=parent,error=str(exc)[:1000]));counts['pending_checker_source']+=1;return
        if reason:counts[reason]+=1;return
        if not prior.has_clean(original):
            control=dict(parent,control_id=text_key(original),screening_clean_v2=dict(status='pass',text_sha256=text_key(original),
                         evidence=evidence,software=w['checker'].software))
            controls.append(control)
        for pair in candidates:
            pair_families={e['taxonomy']['family'] for e in pair['edits']}
            current=worker_coverage_required(scope)
            if current is not None and not pair_families.issubset(current):
                counts['coverage_skip_obsolete_candidate']+=1;continue
            counts['generated']+=1
            counts.update('generated_family:'+f for f in pair_families)
            if prior.has_pair(original,pair['corrupted']):counts['excluded_v1_pair']+=1;continue
            if prior.text_splits(pair['corrupted']) or prior.text_splits(original)-{split}:counts['prior_pair_split_conflict']+=1;continue
            pair['additional_v2']=dict(version=VERSION,prior_index_sha256=w['profile']['prior_index_sha256'],source_tier=stage)
            try:reason=screen_pair(pair,w['checker'])
            except Exception as exc:
                pending.append(dict(kind='pair',pair=pair,error=str(exc)[:1000]));counts['pending_checker_pair']+=1;continue
            if reason:
                counts[reason]+=1
                counts.update('rejected_family:'+f+':'+reason for f in pair_families)
                continue
            counts.update('screened_family:'+f for f in pair_families)
            output.append(pair);counts['local_pass']+=1
    for text,offset in paragraphs:
        if not coverage_surface_possible(text,worker_coverage_required(scope),w):
            counts['coverage_no_required_surface']+=1;continue
        parsed=w['nlp'](text)
        if parsed is None:counts['parser_no_aligned_sentence']+=1;continue
        for sent in parsed.sents:handle(sent,offset+(document.get('_chunk_start',0) if stage=='fresh' and not document.get('_single_sentence') else 0))
    return dict(key=item_key,
                counts=dict(counts),pairs=output,controls=controls,fallback=fallback,pending=pending,
                document_id=document['document_id'],quarantine_document=bool(observed_prior_splits-{split}))


def retry_pending(record):
    key,pending=record
    if pending['kind']=='source':
        parent=pending['parent']
        result=process((parent.get('source_tier','fresh'),dict(parent,text=parent['original'],_single_sentence=True,_task_key=parent['pair_id'])))
    else:
        pair=pending['pair'];counts=Counter();pairs=[];again=[]
        required=worker_coverage_required(pair['split']+'/'+pair['view'])
        if required is not None and not {e['taxonomy']['family'] for e in pair['edits']}.issubset(required):
            return dict(key=key,pairs=[],controls=[],fallback=[],pending=[],counts={'coverage_skip_obsolete_retry':1},document_id=pair['document_id'])
        try:
            reason=screen_pair(pair,WORKER['checker'])
            if reason:counts[reason]+=1
            else:pairs.append(pair);counts['retry_local_pass']+=1
        except Exception as exc:
            again.append(dict(kind='pair',pair=pair,error=str(exc)[:1000]));counts['retry_pending']+=1
        result=dict(pairs=pairs,controls=[],fallback=[],pending=again,counts=counts,document_id=pair['document_id'])
    result['key']=key
    return result


def pending_key(p):
    source=p.get('pair',p.get('parent'))
    return digest([p['kind'],source['language'],source['document_id'],source['original'],source.get('corrupted')])


def source_documents(entry):
    from dala.pair_pipeline import source_functions
    from dala.profiles import resource
    profile=entry['profile']
    if entry['profile']['sources']['adapter']=='ud_pos':
        # No invented document provenance for legacy Danish originals. Preserve
        # unknown lineage explicitly; these candidates cannot yet be released.
        for split in ('train','validation','test'):
            for p in parents(entry,split):
                yield dict(p,text=p['original'],_legacy_sentence=True)
        return
    snapshots,documents=source_functions(profile)
    cached=snapshots(resource(profile,'sources_config'),ROOT/'la_output/cache',offline=True)
    for document in documents(cached):
        yield from document_chunks(document)


def with_priority_documents(entry, path=None, preferred=None):
    """Replay a pinned retrieval before normal traversal, retaining source identity."""
    seen=set()
    if path:
        receipt=file_hash(path)
        with Path(path).open() as handle:
            for line in handle:
                document=json.loads(line);key=document.get('_task_key',document['document_id'])
                if key in seen:continue
                seen.add(key)
                document=dict(document,_task_key=digest([key,'targeted-family-replay',receipt]))
                yield document
    for document in prioritized_documents(entry,preferred):
        if document.get('_task_key',document['document_id']) not in seen:yield document


def prioritized_documents(entry, preferred=None):
    """Reorder source traversal only; never relabel or discard held-out documents."""
    from dala.pair_pipeline import split_for
    if preferred is None:
        yield from source_documents(entry)
        return
    for preferred_pass in (True,False):
        for document in source_documents(entry):
            split=document.get('split') or split_for(document['document_id'],4242,entry['profile'].get('splits'))
            if (split==preferred)==preferred_pass:yield document


def document_chunks(document, max_chars=30000):
    """Bound worker memory while preserving source document identity/offsets."""
    import re
    text=document['text'];start=0
    while start<len(text):
        end=min(start+max_chars,len(text))
        if end<len(text):
            window=text[start:end]
            boundary=window.rfind('\n')
            if boundary<max_chars//2:
                candidates=list(re.finditer(r'[.!?]\s+',window))
                boundary=candidates[-1].end() if candidates else -1
            if boundary>0:end=start+boundary
            else:
                # No safe boundary: let the existing paragraph filter reject
                # the complete long paragraph, never create a false sentence.
                after=text.find('\n',end)
                end=after if after>=0 else len(text)
        yield dict(document,text=text[start:end],_chunk_start=start,
                   _task_key=digest([document['document_id'],start,end]))
        start=end
        while start<len(text) and text[start] in '\r\n':start+=1


def source_receipts(entry):
    from dala.pair_pipeline import source_functions
    from dala.profiles import resource
    if entry['profile']['sources']['adapter']=='ud_pos':return entry['file_sha256']
    profile=entry['profile'];snapshots,_=source_functions(profile)
    path=resource(profile,'sources_config')
    cached=snapshots(path,ROOT/'la_output/cache',offline=True)
    return dict(config_sha256=file_hash(path),snapshots=[r for _,_,r in cached])


def commit_progress(db, counts, quotas, families):
    """Commit candidate writes and their resume counters in one transaction."""
    db.executemany('insert or replace into metrics values(?,?)',counts.items())
    db.executemany('insert or replace into quotas values(?,?,?)',((s,k,n) for (s,k),n in quotas.items()))
    db.executemany('insert or replace into families values(?,?,?)',((s,f,n) for (s,f),n in families.items()))
    db.commit()


def run_language(args):
    inventory=read_json(args.inventory);entry=copy.deepcopy(next(e for e in inventory['languages'] if e['language']==args.language))
    prior=entry['prior_release']
    if file_hash(prior['path'])!=prior['sha256']:raise ValueError('Prior index checksum changed')
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    entry['profile']['prior_index_sha256']=prior['sha256']
    identity=dict(version=VERSION,inventory_sha256=file_hash(args.inventory),prior_index_sha256=prior['sha256'],
        language=args.language,sources=source_receipts(entry),pool_factor=args.pool_factor,
        policy=policy(),code={str(p.relative_to(ROOT)):file_hash(p) for p in sorted((ROOT/'dala').rglob('*.py'))},
        runner_sha256=file_hash(__file__),max_documents=args.max_documents)
    if getattr(args,'priority_documents',None):identity['priority_documents_sha256']=file_hash(args.priority_documents)
    if getattr(args,'coverage_resolution',None):identity['coverage_resolution_sha256']=file_hash(args.coverage_resolution)
    check_resume_identity(out/'identity.json',identity,getattr(args,'resume_runner_sha256',None),getattr(args,'resume_migration',None))
    write(out/'identity.json',identity)
    db=sqlite3.connect(out/'candidates.sqlite');db.execute('pragma journal_mode=WAL')
    # Keep frequently updated key/index pages local; the network-backed default
    # 2MiB cache otherwise spills throughout each short transaction.
    db.execute('pragma cache_size=-524288')
    db.executescript('''
        create table if not exists candidates(id text primary key,split text,view text,original text,payload text);
        create table if not exists pair_keys(key text primary key);
        create table if not exists controls(id text primary key,split text,view text,payload text);
        create table if not exists source_scopes(key text primary key,scope text);
        create table if not exists fallback(id text primary key,payload text);
        create table if not exists completed(stage text,key text,primary key(stage,key));
        create table if not exists quarantined_documents(id text primary key,reason text);
        create table if not exists pending(id text primary key,payload text);
        create table if not exists metrics(key text primary key,value integer);
        create table if not exists quotas(scope text,k integer,n integer,primary key(scope,k));
        create table if not exists families(scope text,family text,n integer,primary key(scope,family));
    ''')
    counts=Counter(dict(db.execute('select key,value from metrics')))
    quotas=Counter({(s,k):n for s,k,n in db.execute('select * from quotas')})
    families=Counter({(s,f):n for s,f,n in db.execute('select * from families')})
    target=entry['target_pairs'];targets={'train/representative':allocation(int(target*.8*args.pool_factor))}
    for split in ('validation','test'):
        for view in ('representative','challenge'):targets[split+'/'+view]=allocation(int(target*.05*args.pool_factor))
    expected=set(configured_families(book_for(entry,candidate=True)))
    family_targets=entry.get('family_recovery_targets')
    if family_targets is not None:
        if set(family_targets)!=set(targets):raise ValueError('Recovery targets must specify every split/view')
        if any(f not in expected or not isinstance(n,int) or isinstance(n,bool) or n<0
               for rows in family_targets.values() for f,n in rows.items()):
            raise ValueError('Invalid recovery family target')
        expected={f for rows in family_targets.values() for f,n in rows.items() if n>0}
        if not expected:raise ValueError('Empty recovery target')
        # Recovery is driven only by explicitly requested families. Generic
        # volume and unrelated spelling must never consume this work budget.
        targets={s:{k:0 for k in range(1,7)} for s in targets}
    entry['_coverage_targets']=targets
    resolution=load_coverage_resolution(getattr(args,'coverage_resolution',None),args.language,targets,expected)
    waived={(r['scope'],r['family']) for r in resolution}
    entry['_coverage_waivers']=sorted(waived)
    # Local operational copies avoid network-filesystem reader lock contention.
    # Candidates/checkpoints stay in the durable output database. This directory
    # is disposable and reconstructed on every restart from verified inputs.
    local_runtime=tempfile.TemporaryDirectory(prefix='dala-runtime-'+args.language+'-')
    local=Path(local_runtime.name)
    prior_path=Path(prior['path'])
    if prior_path.with_name(prior_path.name+'-wal').exists() and prior_path.with_name(prior_path.name+'-wal').stat().st_size:
        raise ValueError('Pinned prior index must be checkpointed before local copying')
    shutil.copyfile(prior_path,local/'prior.sqlite')
    if file_hash(local/'prior.sqlite')!=prior['sha256']:raise ValueError('Local prior copy checksum mismatch')
    entry['_prior_runtime_path']=str(local/'prior.sqlite')
    entry['_coverage_snapshot']=str(local/'coverage.json')
    started=time.time()
    def publish_coverage():
        values={}
        for scope in targets:
            required=coverage_required(scope,targets,quotas,families,expected,waived,family_targets)
            values[scope]=None if required is None else sorted(required)
        write(local/'coverage.json',values)
    def satisfied():
        return all(coverage_required(s,targets,quotas,families,expected,waived,family_targets)==frozenset() for s in targets)
    def register(text,scope):
        key=text_key(text);old=db.execute('select scope from source_scopes where key=?',(key,)).fetchone()
        if old and old[0]!=scope:return False
        db.execute('insert or ignore into source_scopes values(?,?)',(key,scope));return True
    def status(stage,complete=False):
        publish_coverage()
        write(out/'status.json',dict(language=args.language,stage=stage,complete=complete,elapsed_seconds=time.time()-started,
              workers=args.workers,counts=counts,pair_targets=targets,retained_by_error_count={s:{str(k):quotas[(s,k)] for k in range(1,7)} for s in targets},
              families={s:{f:families[(s,f)] for f in sorted(expected)} for s in targets},
              coverage_waivers=resolution,coverage_requirements_met=satisfied(),
              family_recovery_targets=family_targets,
              observed_family_floors_met=all(families[(s,f)]>=(1000 if s.startswith('train/') else 100) for s in targets for f in expected),
              gpu_audit='not_started',quality='local_screening_only_not_accepted',prior_index_sha256=prior['sha256']))
    last_checkpoint=time.monotonic()
    checkpoint_results=0
    def checkpoint(stage):
        nonlocal last_checkpoint,checkpoint_results
        commit_progress(db,counts,quotas,families)
        status(stage)
        last_checkpoint=time.monotonic();checkpoint_results=0
    def persist(result,stage):
        nonlocal checkpoint_results
        counts.update(result['counts'])
        if result.get('quarantine_document'):
            db.execute('insert or ignore into quarantined_documents values(?,?)',(result['document_id'],'prior_sentence_split_conflict'))
            counts['quarantined_document_chunks']+=1
            result=dict(result,pairs=[],controls=[],fallback=[],pending=[])
        for parent in result['fallback']:
            db.execute('insert or ignore into fallback values(?,?)',(parent['pair_id'],json.dumps(parent,ensure_ascii=False)))
        for p in result['pairs']:
            scope=p['split']+'/'+p['view'];k=len(p['edits']);fs={e['taxonomy']['family'] for e in p['edits']}
            floor=1000 if p['split']=='train' else 100
            if quotas[(scope,k)]>=targets[scope][k] and all((scope,f) in waived or families[(scope,f)]>=(family_targets[scope].get(f,0) if family_targets is not None else floor) for f in fs):
                counts['pool_quota_surplus']+=1;continue
            if not register(p['original'],scope) or not register(p['corrupted'],scope):counts['cross_scope_text']+=1;continue
            key=pair_key(p['original'],p['corrupted'])
            if db.execute('select 1 from pair_keys where key=?',(key,)).fetchone():counts['duplicate_new_pair']+=1;continue
            db.execute('insert into pair_keys values(?)',(key,))
            db.execute('insert into candidates values(?,?,?,?,?)',(p['pair_id'],p['split'],p['view'],p['original'],json.dumps(p,ensure_ascii=False)))
            quotas[(scope,k)]+=1;families.update((scope,f) for f in fs);counts['retained_pairs']+=1
        for p in result['controls']:
            if not register(p['original'],p['split']+'/'+p['view']):continue
            cursor=db.execute('insert or ignore into controls values(?,?,?,?)',(p['control_id'],p['split'],p['view'],json.dumps(p,ensure_ascii=False)))
            counts['unique_clean_candidates']+=cursor.rowcount
        for pending in result['pending']:
            db.execute('insert or replace into pending values(?,?)',(pending_key(pending),json.dumps(pending,ensure_ascii=False)))
        db.execute('insert into completed values(?,?)',(stage,result['key']))
        counts['completed_'+stage]+=1
        # Publish every change immediately, even between durable checkpoints:
        # workers must never use a time-cached coverage target. On interruption,
        # uncommitted tasks and counters roll back together and are replayed.
        publish_coverage()
        checkpoint_results+=1
        if checkpoint_results>=100 or time.monotonic()-last_checkpoint>=1:
            checkpoint(stage)
    status('starting')
    try:
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn'),initializer=initialize,initargs=(entry,out)) as pool:
            for stage in ('fresh','fallback'):
                if satisfied():break
                if stage=='fresh':stream=with_priority_documents(entry,getattr(args,'priority_documents',None),getattr(args,'prioritize_split',None))
                else:stream=(json.loads(r[0]) for r in db.execute('select payload from fallback order by id'))
                def tasks():
                    seen=0
                    for document in stream:
                        key=document['pair_id'] if stage=='fallback' else document.get('_task_key',document['document_id'])
                        if stage=='fresh' and document.get('_legacy_sentence'):
                            db.execute('insert or ignore into fallback values(?,?)',(document['pair_id'],json.dumps(document,ensure_ascii=False)))
                            continue
                        if db.execute('select 1 from completed where stage=? and key=?',(stage,key)).fetchone():continue
                        from dala.pair_pipeline import split_for
                        split=document.get('split') or split_for(document['document_id'],4242,entry['profile'].get('splits'))
                        scope=split+'/'+evaluation_view(document['document_id'],split)
                        if coverage_required(scope,targets,quotas,families,expected,waived,family_targets)==frozenset():
                            counts['coverage_skip_complete_document']+=1;continue
                        document=dict(document,_family_support={f:families[(scope,f)] for f in expected})
                        yield stage,document
                        seen+=1
                        if args.max_documents and seen>=args.max_documents:break
                for result in bounded_results(pool,process,tasks(),args.workers*2,satisfied):
                    persist(result,stage)
                checkpoint(stage+'_exhausted_or_pool_ready')
            # Retry transient checker failures; valid linguistic negatives remain
            # negative. Unresolved failures are retained separately, never audited.
            for attempt in range(3):
                records=list(db.execute('select id,payload from pending order by id'))
                if not records:break
                for offset in range(0,len(records),args.workers*2):
                    batch=[(key,json.loads(payload)) for key,payload in records[offset:offset+args.workers*2]]
                    for result in bounded_results(pool,retry_pending,batch,args.workers*2):
                        db.execute('delete from pending where id=?',(result['key'],))
                        # Retry bookkeeping is distinct from source completion.
                        stage='retry-'+str(attempt)+'-'+str(int(started))
                        persist(result,stage)
        checkpoint('cpu_generation_finished')
        # Atomic, resumable audit inputs; no GPU requests are made here.
        for table,name in [('candidates','pairs.for-audit.jsonl.gz'),('controls','controls.for-audit.jsonl.gz'),('pending','pending-checker.jsonl.gz')]:
            path=out/name;temporary=path.with_suffix(path.suffix+'.part')
            with gzip.open(temporary,'wt') as handle:
                for (payload,) in db.execute('select payload from '+table+' order by id'):
                    record=json.loads(payload)
                    doc=record.get('document_id',record.get('pair',record.get('parent',{})).get('document_id'))
                    if db.execute('select 1 from quarantined_documents where id=?',(doc,)).fetchone():continue
                    handle.write(payload+'\n')
            temporary.replace(path)
        status('ready_for_gpu_audit' if not db.execute('select 1 from pending limit 1').fetchone() else 'cpu_checker_retries_pending',True)
    except BaseException as exc:
        write(out/'interrupted.json',dict(error=repr(exc),resume_supported=True));raise
    finally:
        db.close()
        local_runtime.cleanup()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inventory',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--resume-migration',type=Path,help='Reviewed exact old/new identity manifest')
    p.add_argument('--priority-documents',type=Path,help='Pinned same-source retrieval, preserving document/split identities')
    p.add_argument('--coverage-resolution',type=Path,help='Reviewed, identity-pinned coverage waivers; observed counts remain unchanged')
    p.add_argument('--prioritize-split',choices=['train','validation','test'])
    p.add_argument('--resume-runner-sha256',help='Explicitly permit a scheduler-only runner migration; all other identity fields must match')
    p.add_argument('--language');p.add_argument('--languages',nargs='+');p.add_argument('--workers',type=int,default=6)
    p.add_argument('--pool-factor',type=float,default=2);p.add_argument('--max-documents',type=int,default=0)
    a=p.parse_args()
    if a.workers<1 or a.pool_factor<1 or a.max_documents<0:p.error('Invalid resource/volume limit')
    if a.language:return run_language(a)
    a.output.mkdir(parents=True,exist_ok=True)
    langs=a.languages or [e['language'] for e in read_json(a.inventory)['languages']]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
    def run(lang):
        cmd=[sys.executable,'-u','-m','scripts.run_additional_v2','--inventory',str(a.inventory),'--output',str(a.output/lang),
             '--language',lang,'--workers',str(a.workers),'--pool-factor',str(a.pool_factor),'--max-documents',str(a.max_documents)]
        with (a.output/(lang+'.log')).open('a') as log:
            code=subprocess.call(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
        receipt=dict(language=lang,exit_code=code,command=cmd,gpu_audit='not_started')
        write(a.output/(lang+'.receipt.json'),receipt);return receipt
    with ThreadPoolExecutor(len(langs)) as pool:results=list(pool.map(run,langs))
    write(a.output/'campaign.json',dict(results=results,complete=True,gpu_audit='not_started'))
    if any(r['exit_code'] for r in results):raise SystemExit(1)

if __name__=='__main__':main()
