"""Restart one additional-v2 language against an exact reviewed runtime manifest."""
import argparse,copy,os,shutil,subprocess,time
from pathlib import Path
import psutil
from scripts.dala_v2 import ROOT,read_json,write,file_hash

def main():
 p=argparse.ArgumentParser();p.add_argument('--language',required=True);p.add_argument('--destination',type=Path,required=True);p.add_argument('--inventory',type=Path,required=True);p.add_argument('--priority-documents',type=Path);p.add_argument('--prioritize-split',choices=['train','validation','test']);p.add_argument('--clear-split-priority',action='store_true');p.add_argument('--coverage-resolution',type=Path);p.add_argument('--update-module',action='append',default=[]);p.add_argument('--workers',type=int);a=p.parse_args()
 cpath=ROOT/'config/additional_v2_campaign.json';c=read_json(cpath);lang=a.language;out=Path(c['language_overrides'][lang]['output']);old=read_json(out/'identity.json');base=Path(c['runtime_overrides'][lang]['cwd']);dest=a.destination.resolve();dest.mkdir(parents=True,exist_ok=False)
 if a.workers is not None:
  if not 1<=a.workers<=320:raise ValueError('Workers must be between1 and320')
  assigned=sum(c['worker_overrides'][l] for l in c['active_languages'] if l!=lang)+a.workers+c.get('preparation_worker_budget',0)
  if assigned>320:raise ValueError('Requested allocation exceeds320 including preparation clients')
 for folder in ['dala','scripts']:shutil.copytree(base/folder,dest/folder,ignore=shutil.ignore_patterns('__pycache__'))
 (dest/'la_output').symlink_to(ROOT/'la_output',target_is_directory=True)
 (dest/'config').mkdir()
 for path in (ROOT/'config').iterdir():
  if path.name!='coverage_v2.json':(dest/'config'/path.name).symlink_to(path,target_is_directory=path.is_dir())
 write(dest/'config/coverage_v2.json',old['policy'])
 modules=['scripts/run_additional_v2.py',*a.update_module]
 for rel in modules:
  if not rel.endswith('.py') or '..' in Path(rel).parts or Path(rel).is_absolute():raise ValueError('Expected repository Python module path')
  shutil.copy2(ROOT/rel,dest/rel)
 new=copy.deepcopy(old);new['code']={str(p.relative_to(dest)):file_hash(p) for p in sorted((dest/'dala').rglob('*.py'))};new['runner_sha256']=file_hash(dest/'scripts/run_additional_v2.py');new['inventory_sha256']=file_hash(a.inventory)
 if a.priority_documents:new['priority_documents_sha256']=file_hash(a.priority_documents)
 if a.coverage_resolution:new['coverage_resolution_sha256']=file_hash(a.coverage_resolution)
 migration=dest/'migration.json';write(migration,dict(previous=old,current=new,reason='Reviewed family recovery and targeted same-source priority',updated_modules=modules))
 process=psutil.Process(c['scaled_processes'][lang]);cmd=process.cmdline();process.suspend();children=process.children(recursive=True);before=read_json(out/'status.json')
 if a.workers is not None:cmd[cmd.index('--workers')+1]=str(a.workers)
 for q in [process]+children:
  try:q.terminate()
  except psutil.NoSuchProcess:pass
 try:process.resume()
 except psutil.NoSuchProcess:pass
 _,alive=psutil.wait_procs([process]+children,timeout=10)
 for q in alive:
  try:q.kill()
  except psutil.NoSuchProcess:pass
 for flag in ['--resume-runner-sha256','--resume-migration']:
  if flag in cmd:i=cmd.index(flag);del cmd[i:i+2]
 cmd[cmd.index('--inventory')+1]=str(a.inventory.resolve());cmd+=['--resume-migration',str(migration)]
 if a.priority_documents:
  if '--priority-documents' in cmd:i=cmd.index('--priority-documents');del cmd[i:i+2]
  cmd+=['--priority-documents',str(a.priority_documents.resolve())]
 if a.coverage_resolution:
  if '--coverage-resolution' in cmd:i=cmd.index('--coverage-resolution');del cmd[i:i+2]
  cmd+=['--coverage-resolution',str(a.coverage_resolution.resolve())]
 if a.clear_split_priority and '--prioritize-split' in cmd:i=cmd.index('--prioritize-split');del cmd[i:i+2]
 if a.prioritize_split:
  if '--prioritize-split' in cmd:i=cmd.index('--prioritize-split');del cmd[i:i+2]
  cmd+=['--prioritize-split',a.prioritize_split]
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',_JAVA_OPTIONS='-Xmx4g -XX:ActiveProcessorCount=1 -XX:+UseSerialGC')
 launch_cmd=(['taskset','--cpu-list',','.join(map(str,c['cpu_affinity']))]+cmd) if c.get('cpu_affinity') else cmd
 with (dest/'run.log').open('a') as log:q=subprocess.Popen(launch_cmd,cwd=dest,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 write(dest/'launch.json',dict(pid=q.pid,command=cmd,before=before,at=time.time()))
 c['scaled_processes'][lang]=q.pid;c['runtime_overrides'][lang]['cwd']=str(dest);c['language_overrides'][lang]['inventory']=str(a.inventory.resolve());
 if a.prioritize_split:c['runtime_overrides'][lang]['prioritize_split']=a.prioritize_split
 elif a.clear_split_priority:c['runtime_overrides'][lang]['prioritize_split']=None
 if a.workers is not None:
  c['worker_overrides'][lang]=a.workers;c['active_worker_budget']=sum(c['worker_overrides'][l] for l in c['active_languages'])
 write(cpath,c);print(lang,q.pid,flush=True)

if __name__=='__main__':main()
