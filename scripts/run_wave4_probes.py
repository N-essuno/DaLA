"""Run CPU probe shards in a bounded queue against a frozen runtime."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
import math
import os
from pathlib import Path
import subprocess
import time

from scripts.dala_v2 import write,file_hash
from scripts.merge_wave4_probes import merge
from dala.wave4_gate import code_identity


def run(snapshot,python,workers,limits,shard_counts):
    manifest=json.loads((snapshot/'manifest.json').read_text());runtime=snapshot/'runtime'
    if code_identity(runtime)!=manifest['code_sha256']:raise ValueError('Frozen runtime changed')
    campaign=json.loads((runtime/'config/additional_v2_campaign.json').read_text())
    affinity=campaign['cpu_affinity'];jobs=[];parts={}
    for original in manifest['jobs']:
        language=original['language'];count=shard_counts.get(language,2) if original['kind']=='live' else 1
        limit=limits.get(language,50000);parts.setdefault(language,[])
        for index in range(count):
            output=Path(original['output'])
            if count>1:output=output.with_name(f'live-shard-{index}.json');parts[language].append(output)
            jobs.append(dict(original,output=str(output),shards=count,shard_index=index,
                max_sentences=math.ceil(limit/count)))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
    def execute(job):
        output=Path(job['output']);start=time.time()
        cmd=['taskset','--cpu-list',','.join(map(str,affinity)),str(python),'-m','scripts.probe_wave4_coverage',
            '--language',job['language'],'--profile',job['profile'],'--output',str(output),
            '--max-sentences',str(job['max_sentences']),'--shards',str(job['shards']),
            '--shard-index',str(job['shard_index'])]+(['--live'] if job['kind']=='live' else [])
        with output.with_suffix('.log').open('w') as log:
            process=subprocess.Popen(cmd,cwd=runtime,env=env,stdout=log,stderr=subprocess.STDOUT)
            write(output.with_suffix('.launch.json'),dict(job,pid=process.pid,started_at=start,command=cmd))
            result=process.wait()
        write(output.with_suffix('.completion.json'),dict(returncode=result,seconds=time.time()-start))
        return job,result
    failures=[];completed=[]
    if any(Path(job['output']).exists() for job in jobs):
        raise FileExistsError('Existing probe output: preserve it and use a new frozen snapshot')
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(execute,job) for job in jobs]):
            job,result=future.result();completed.append(dict(job,returncode=result))
            if result:failures.append(job)
            language=job['language'];paths=parts[language]
            if paths and all(p.exists() for p in paths):
                combined=merge([json.loads(p.read_text()) for p in paths])
                combined['shard_receipts']=[dict(path=str(p),sha256=file_hash(p)) for p in paths]
                combined['merge_script_sha256']=file_hash(Path(__file__).with_name('merge_wave4_probes.py'))
                write(snapshot/language/'live-coverage.json',combined)
            write(snapshot/'queue-status.json',dict(workers=workers,total_jobs=len(jobs),completed=completed,
                failed_jobs=failures,at=time.time()))
            print(language,job['kind'],job['shard_index'],result,flush=True)
    if failures:raise RuntimeError(f'{len(failures)} probe jobs failed; preserve evidence and inspect logs')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--snapshot',type=Path,required=True)
    p.add_argument('--python',type=Path,default=Path('/tmp/dala-six-venv/bin/python'))
    p.add_argument('--workers',type=int,default=8);p.add_argument('--limit',action='append',default=[])
    p.add_argument('--shards',action='append',default=[]);a=p.parse_args()
    if a.workers<1:raise ValueError('Positive worker budget required')
    parse=lambda items:{k:int(v) for k,v in (s.split(':',1) for s in items)}
    limits=parse(a.limit);counts=parse(a.shards)
    if any(v<1 for v in [*limits.values(),*counts.values()]):raise ValueError('Positive limits and shards required')
    run(a.snapshot.resolve(),a.python,a.workers,limits,counts)


if __name__=='__main__':main()
