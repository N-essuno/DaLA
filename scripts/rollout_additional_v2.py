"""Apply a reviewed runtime repair while retaining each language checkpoint."""
import argparse,copy,json,os,shutil,subprocess,time
from pathlib import Path
import psutil
from scripts.dala_v2 import ROOT,read_json,write,file_hash

CHANGED={'dala/additional_v2.py','dala/morphology_check.py','dala/language_check.py'}
JAVA='-Xmx4g -XX:ActiveProcessorCount=1 -XX:+UseSerialGC'

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination',type=Path,required=True)
    parser.add_argument('--languages',nargs='+')
    a=parser.parse_args();destination=a.destination.resolve();destination.mkdir(parents=True,exist_ok=False)
    config_path=ROOT/'config/additional_v2_campaign.json';c=read_json(config_path)
    old_main=read_json(Path(c['inventory']));new=copy.deepcopy(old_main)
    entries={e['language']:e for e in new['languages']}
    for lang in ('lv','lt'):
        override=c['language_overrides'][lang]
        entries[lang]=next(e for e in read_json(Path(override['inventory']))['languages'] if e['language']==lang)
    en=entries['en']['profile']['checker']
    en['hard_rule_ids']=sorted(set(en.get('hard_rule_ids',[]))|{'EN_A_VS_AN','SENT_START_THEM'})
    en['grammar_rule_ids_pending_gpu_audit']=['en_v2_possessive_slot']
    entries['nl']['profile']['checker']['grammar_rule_ids_pending_gpu_audit']=['nl_v2_prepositional_pronoun','nl_v2_subject_pronoun']
    new['languages']=[entries[l] for l in c['languages']]
    new['runtime_repair']='bounded scheduling, constrained JVM, phrase lexical screening and explicit English checker classification and selected English/Dutch constraint-only candidates'
    inventory=destination/'inventory.json';write(inventory,new)
    runtime_paths={}
    for variant,base in [('standard',Path(c['original_campaign_runtime'])),('baltic',ROOT)]:
        runtime=destination/variant;runtime.mkdir();runtime_paths[variant]=runtime
        for folder in ['dala','scripts']:
            shutil.copytree(base/folder,runtime/folder,ignore=shutil.ignore_patterns('__pycache__'))
        (runtime/'la_output').symlink_to(ROOT/'la_output',target_is_directory=True)
        (runtime/'config').mkdir()
        for path in (ROOT/'config').iterdir():
            if path.name!='coverage_v2.json':(runtime/'config'/path.name).symlink_to(path,target_is_directory=path.is_dir())
        shutil.copy2(base/'config/coverage_v2.json',runtime/'config/coverage_v2.json')
        for rel in CHANGED|{'scripts/run_additional_v2.py'}:shutil.copy2(ROOT/rel,runtime/rel)
    plans=[]
    for lang in a.languages or c['languages']:
        out=Path(c.get('language_overrides',{}).get(lang,{}).get('output',str(Path(c['output'])/lang)))
        previous=read_json(out/'identity.json');runtime=runtime_paths['baltic' if lang in {'lv','lt'} else 'standard']
        if read_json(runtime/'config/coverage_v2.json')!=previous['policy']:
            raise ValueError('Runtime policy differs from checkpoint; use per-language restart with its recorded policy')
        code={str(p.relative_to(runtime)):file_hash(p) for p in sorted((runtime/'dala').rglob('*.py'))}
        changed={k for k in code.keys()|previous['code'].keys() if code.get(k)!=previous['code'].get(k)}
        if not changed<=CHANGED:raise ValueError('Unreviewed runtime change: '+str(changed))
        current=dict(previous,inventory_sha256=file_hash(inventory),code=code,runner_sha256=file_hash(runtime/'scripts/run_additional_v2.py'))
        migration=destination/(lang+'-migration.json')
        write(migration,dict(previous=previous,current=current,changed_code=sorted(changed),reason=new['runtime_repair'],quality='CPU candidate screening only; no GPU acceptance'))
        matching=[]
        for process in psutil.process_iter(['cmdline']):
            cmd=process.info['cmdline'] or []
            if 'scripts.run_additional_v2' in cmd and '--language' in cmd and '--output' in cmd and cmd[cmd.index('--language')+1]==lang and Path(cmd[cmd.index('--output')+1]).resolve()==out.resolve():matching.append(process)
        if len(matching)!=1:raise RuntimeError(f'Expected one active supervisor for {lang}, found {len(matching)}')
        plans.append(dict(language=lang,old_pid=matching[0].pid,out=str(out),runtime=str(runtime),migration=str(migration),workers=c.get('worker_overrides',{}).get(lang,c['workers_per_language'])))
    write(destination/'plans.json',plans)
    for plan in plans:
        lang=plan['language'];out=Path(plan['out']);process=psutil.Process(plan['old_pid']);children=process.children(recursive=True)
        before=read_json(out/'status.json')
        for q in [process]+children:
            try:q.terminate()
            except psutil.NoSuchProcess:pass
        _,alive=psutil.wait_procs([process]+children,timeout=10)
        for q in alive:
            try:q.kill()
            except psutil.NoSuchProcess:pass
        cmd=['/tmp/dala-six-venv/bin/python','-u','-m','scripts.run_additional_v2','--inventory',str(inventory),'--output',str(out),'--language',lang,'--workers',str(plan['workers']),'--resume-migration',plan['migration']]
        if lang=='fo':cmd+=['--prioritize-split','train']
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',_JAVA_OPTIONS=JAVA)
        with (destination/(lang+'.log')).open('a') as log:
            child=subprocess.Popen(cmd,cwd=plan['runtime'],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        receipt=dict(plan,pid=child.pid,command=cmd,environment={'_JAVA_OPTIONS':JAVA},before=before,at=time.time());write(destination/(lang+'-launch.json'),receipt)
        c.setdefault('scaled_processes',{})[lang]=child.pid
        c.setdefault('language_overrides',{})[lang]=dict(output=str(out),inventory=str(inventory))
        c.setdefault('runtime_overrides',{})[lang]=dict(cwd=plan['runtime'],environment={'_JAVA_OPTIONS':JAVA},prioritize_split='train' if lang=='fo' else None)
        write(config_path,c)
        print(lang,child.pid,'retained',before['counts']['retained_pairs'],flush=True)
    c['runtime_repair_receipts']=str(destination);write(config_path,c)
    write(destination/'launched.json',dict(languages=[p['language'] for p in plans],at=time.time(),gpu_audit='not_started'))

if __name__=='__main__':main()
