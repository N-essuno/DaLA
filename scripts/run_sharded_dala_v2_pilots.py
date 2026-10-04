"""Partition already selected parents by document and reuse the v2 pilot runner.

This changes execution only. Original train/validation/test assignments, language
inputs and selection policy are preserved. Each shard has its own receipts.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from scripts.dala_v2 import check_sources, file_hash, parents, read_json, write


def document_shard(document_id, shards):
    return int(hashlib.sha256(document_id.encode()).hexdigest(),16) % shards


def pilot_command(inventory, output):
    languages=[e['language'] for e in read_json(inventory)['languages']]
    return [sys.executable,'-m','scripts.run_dala_v2_pilots','--inventory',str(inventory),'--output',str(output),
            '--languages',*languages,'--workers','1','--limit','100000000']


def prepare(inventory, output, shards):
    if shards < 1: raise ValueError('Positive shard count required')
    if output.exists(): raise ValueError('Use a fresh output directory')
    snapshot=read_json(inventory)
    copies=[copy.deepcopy(snapshot) for _ in range(shards)]
    for entry_index, entry in enumerate(snapshot['languages']):
        check_sources(entry)
        for split in ['train','validation','test']:
            paths=[output/'inputs'/str(i)/entry['language']/(split+'.jsonl') for i in range(shards)]
            with ExitStack() as stack:
                streams=[]
                for p in paths:
                    p.parent.mkdir(parents=True,exist_ok=True);streams.append(stack.enter_context(p.open('w')))
                for row in parents(entry,split):
                    streams[document_shard(row['document_id'],shards)].write(json.dumps(row,ensure_ascii=False)+'\n')
            for i,p in enumerate(paths):
                e=copies[i]['languages'][entry_index]
                e['paths'][split]=str(p.resolve());e['file_sha256'][split]=file_hash(p);e['input_adapter']='canonical'
    inventories=[]
    for i,d in enumerate(copies):
        d['shard_parent_inventory_sha256']=file_hash(inventory);d['document_shard']={'index':i,'count':shards}
        p=output/'inputs'/str(i)/'inventory.json';write(p,d);inventories.append(p)
    return inventories


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inventory',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--shards',type=int,default=8);p.add_argument('--workers',type=int,default=8)
    a=p.parse_args()
    if a.workers < 1:raise ValueError('Positive worker count required')
    inventories=prepare(a.inventory,a.output,a.shards)
    def run(item):
        i,inv=item;out=a.output/('shard-'+str(i))
        with (a.output/('shard-'+str(i)+'.log')).open('w') as log:
            code=subprocess.call(pilot_command(inv,out),stdout=log,stderr=log)
        return {'shard':i,'exit_code':code,'output':str(out)}
    with ThreadPoolExecutor(max_workers=a.workers) as pool:results=list(pool.map(run,enumerate(inventories)))
    write(a.output/'shards.json',{'parent_inventory_sha256':file_hash(a.inventory),'status':'unaudited_candidates','results':results})
    if any(r['exit_code'] for r in results):raise SystemExit(1)

if __name__=='__main__':main()
