"""Bounded CPU pilot launcher; each language has its own durable run directory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

from scripts.dala_v2 import LANGUAGES,write


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inventory',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--languages',nargs='+',choices=LANGUAGES,default=LANGUAGES)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--limit',type=int,default=50)
    p.add_argument('--stage',choices=['generate','screen'],default='generate');p.add_argument('--candidate-root',type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if not 1<=a.workers<=21 or a.limit<1:p.error('Positive bounded workers and pilot limit required')
    if a.stage=='screen' and a.candidate_root is None:p.error('Screening needs --candidate-root')
    def run(lang):
        cmd=[sys.executable,'-m','scripts.dala_v2',a.stage,'--inventory',str(a.inventory),
             '--language',lang,'--output',str(a.output/lang)]
        cmd+=['--limit',str(a.limit)] if a.stage=='generate' else ['--input',str(a.candidate_root/lang/'candidates.sqlite')]
        with (a.output/(lang+'.log')).open('a') as log:
            result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
        record=dict(language=lang,command=cmd,exit_code=result.returncode,
                    stage=a.stage,result=str(a.output/lang/('generation.json' if a.stage=='generate' else 'status.json')),log=str(a.output/(lang+'.log')))
        write(a.output/(lang+'.receipt.json'),record)
        return record
    records=[]
    with ThreadPoolExecutor(a.workers) as pool:
        for result in pool.map(run,a.languages):
            records.append(result);write(a.output/'campaign.json',dict(languages=records,complete=len(records)==len(a.languages)))
            print(result['language'],result['exit_code'],flush=True)
    if any(r['exit_code'] for r in records):raise SystemExit(1)


if __name__=='__main__':main()
