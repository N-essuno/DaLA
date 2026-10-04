"""Pin actual v1 task rows and build read-only exclusion indexes for CPU v2."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import copy
import gzip
import json
from pathlib import Path

from dala.additional_v2 import PriorIndex, VERSION
from dala.coverage_v2 import policy
from scripts.dala_v2 import ROOT, read_json, rows, parents, file_hash, write, check_sources


def published_files(lang):
    plan=read_json(ROOT/'export-upload/audited-dala-upload-plan.json')
    files=[]
    for p in plan['new_packages']:
        if p['language']==lang:
            for task in ('correction','acceptability'):
                files.extend((f,task,p['repo_id'],p['revision']) for f in sorted((Path(p['path'])/'data'/task).glob('*.jsonl.gz')))
    if lang in {'en','nl','nb','nn','sv','is','fo','pl'}:
        for p in plan['existing_packages']:
            name=Path(p['path']).name
            if name=='dfm12-dala-'+lang or name in {f'dfm12-dala-{lang}-{t}' for t in ('correction','acceptability')}:
                task=name.rsplit('-',1)[-1] if name.rsplit('-',1)[-1] in {'correction','acceptability'} else None
                files.extend((f,task,p['repo_id'],None) for f in sorted((Path(p['path'])/'data').glob('*.jsonl.gz')))
        # These original all-split releases also predate the DFM12 filtered views.
        if lang in {'en','nl'}:
            base=ROOT/'export-upload'/('dala-english-common-pile' if lang=='en' else 'dala-dutch-dynaword')
            for task in ('correction','acceptability'):
                files.extend((f,task,'schneiderkamplab/'+base.name,None) for f in sorted((base/'data'/task).glob('*.jsonl.gz')))
    return files


def build_one(args):
    entry, output=args;lang=entry['language'];dest=output/lang;dest.mkdir(parents=True,exist_ok=True)
    receipt_path=dest/'prior.json';index_path=dest/'prior.sqlite'
    if receipt_path.exists():
        receipt=read_json(receipt_path)
        if file_hash(index_path)!=receipt['sha256']:raise ValueError('Prior index changed')
        if receipt.get('prior_release_policy')!=entry.get('prior_release_policy'):
            raise ValueError('Prior release policy changed; choose a new index output')
        return lang,receipt
    if index_path.exists():index_path.unlink() # incomplete derived index only
    index=PriorIndex(index_path,writable=True);counts=Counter();files={}
    if entry.get('prior_release_policy')=='none_first_release_v2':
        if lang=='da' or published_files(lang):
            index.close()
            raise ValueError('Cannot declare first release for a language with published v1 inputs')
        for table in ('pairs','clean','originals','texts','documents'):
            counts[table]=index.db.execute('select count(*) from '+table).fetchone()[0]
        index.db.commit();index.close()
        receipt=dict(version=VERSION,language=lang,path=str(index_path.resolve()),sha256=file_hash(index_path),
                     counts=dict(counts),files={},parent_files={},prior_release_policy='none_first_release_v2',
                     normalization='Unicode NFC and whitespace collapse; preserve case and punctuation',
                     clean_exclusion='No previous release exists; within-v2 unique controls still enforced',
                     purpose='Explicit empty read-only index for shared first-release v2 pipeline; not historical data')
        write(receipt_path,receipt)
        return lang,receipt
    if lang=='da':
        for split,path in entry['paths'].items():
            files[path]=dict(sha256=file_hash(path),kind='published_danish_correction_raw')
            for r in read_json(path)['samples']:
                original=r['response'].strip();bad=r['content'].strip()
                index.add_row(original,bad,split,clean=original==bad)
                counts['published_rows']+=1
                if counts['published_rows']%10000==0:index.db.commit()
    else:
        inputs=published_files(lang)
        if not inputs:raise ValueError('Missing actual published rows for '+lang)
        for path,task,repo,revision in inputs:
            split=path.name.split('-')[0].split('.')[0]
            if split=='val':split='validation'
            if split not in {'train','validation','test'}:raise ValueError('Unknown published split: '+str(path))
            files[str(path)]=dict(sha256=file_hash(path),repo_id=repo,revision=revision,kind='published_task_rows')
            for r in rows(path):
                task_name=r.get('task',r.get('metadata',{}).get('task',task))
                content=r['messages'][0]['content'];prefix,sep,text=content.partition('\n\n')
                if not sep:raise ValueError('Missing task delimiter')
                answer=r['messages'][-1]['content'];doc=r.get('metadata',{}).get('document_id')
                if task_name=='correction':index.add_row(answer,text,split,clean=answer==text,document=doc)
                elif task_name=='acceptability':
                    if answer not in {'yes','no'}:raise ValueError('Unknown acceptability label')
                    index.add_row(text,text,split,clean=answer=='yes',document=doc,paired=False)
                else:raise ValueError('Unknown task')
                counts['published_rows']+=1
                if counts['published_rows']%10000==0:index.db.commit()
    # Recover document assignment from producer records only for texts actually
    # present in published rows. Never equate all historical candidates with v1.
    check_sources(entry)
    for split in ('train','validation','test'):
        for p in parents(entry,split):
            prior=index.text_splits(p['original']) | index.text_splits(p['corrupted'])
            for previous in prior:
                index.db.execute('insert or ignore into documents values(?,?)',(p['document_id'],previous))
            counts['parents_joined']+=bool(prior)
            if counts['parents_joined']%10000==0:index.db.commit()
    for table in ('pairs','clean','originals','texts','documents'):
        counts[table]=index.db.execute('select count(*) from '+table).fetchone()[0]
    index.db.commit();index.close()
    receipt=dict(version=VERSION,language=lang,path=str(index_path.resolve()),sha256=file_hash(index_path),
                 counts=counts,files=files,parent_files=entry['file_sha256'],
                 normalization='Unicode NFC and whitespace collapse; preserve case and punctuation',
                 clean_exclusion='union of published controls from both tasks')
    write(receipt_path,receipt);print(lang,dict(counts),flush=True)
    return lang,receipt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inventory',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=8);p.add_argument('--languages',nargs='+')
    a=p.parse_args();snapshot=read_json(a.inventory)
    entries=[e for e in snapshot['languages'] if not a.languages or e['language'] in a.languages]
    a.output.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool:receipts=dict(pool.map(build_one,[(e,a.output) for e in entries]))
    snapshot['languages']=entries;snapshot['policy']=policy()
    for e in entries:
        e['prior_release']=receipts[e['language']]
        e['profile']['parser_threads']=1
    snapshot['additional_only']=dict(version=VERSION,fresh_originals_first=True,clean_target=.5,allow_clean_shortfall=True,gpu_audit='not_started')
    snapshot['parent_inventory_sha256']=file_hash(a.inventory)
    write(a.output/'inventory.json',snapshot)

if __name__=='__main__':main()
