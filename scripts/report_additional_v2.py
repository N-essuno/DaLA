"""Report active versioned CPU campaign outputs, including per-language overrides."""
import argparse
import json
from pathlib import Path
import time


def snapshot(config):
    import psutil
    now=time.time();out={}
    overrides=config.get('language_overrides',{})
    for language in config['languages']:
        root=Path(overrides.get(language,{}).get('output',str(Path(config['output'])/language)))
        path=root/'status.json'
        data=json.loads(path.read_text()) if path.exists() else {}
        out[language]=dict(output=str(root),status=data,paused=language in config.get('paused_languages',[]),
                           cpu={},workers=0,status_age=max(0,now-path.stat().st_mtime) if path.exists() else None)
    for p in psutil.process_iter(['pid','cmdline']):
        c=p.info['cmdline'] or []
        if 'scripts.run_additional_v2' not in c or '--language' not in c:continue
        lang=c[c.index('--language')+1]
        if lang not in out or '--output' not in c:continue
        if Path(c[c.index('--output')+1]).resolve()!=Path(out[lang]['output']).resolve():continue
        for process in [p]+p.children(recursive=True):
            try:
                times=process.cpu_times();out[lang]['cpu'][str(process.pid)]=times.user+times.system
                out[lang]['workers']+=int('multiprocessing.spawn' in ' '.join(process.cmdline()))
            except (psutil.NoSuchProcess,psutil.AccessDenied):pass
    return dict(at=now,languages=out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=Path('config/additional_v2_campaign.json'))
    p.add_argument('--interval',type=float,default=0);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if not 0<=a.interval<=60:p.error('Use a sample interval between 0 and 60 seconds')
    config=json.loads(a.config.read_text());first=snapshot(config)
    if a.interval:time.sleep(a.interval)
    last=snapshot(config) if a.interval else first;elapsed=last['at']-first['at'];result={}
    for lang,x in last['languages'].items():
        y=first['languages'][lang];s=x['status'];counts=s.get('counts',{})
        count=counts.get('retained_pairs',0);old=y['status'].get('counts',{}).get('retained_pairs',0)
        rate=(count-old)/elapsed if elapsed else None
        cores=sum(v-y['cpu'].get(k,v) for k,v in x['cpu'].items())/elapsed if elapsed else None
        target=sum(sum(ks.values()) for ks in s.get('pair_targets',{}).values())
        assigned=(config.get('worker_overrides',{}).get(lang,config['workers_per_language'])
                  if lang in config.get('active_languages',config['languages']) else 0)
        result[lang]=dict(paused=x['paused'],running=bool(x['cpu']),workers=x['workers'],assigned_workers=assigned,stage=s.get('stage'),
                          retained_candidates=count,unique_clean_candidates=counts.get('unique_clean_candidates',0),
                          pairs_per_second=rate,cpu_cores=cores,nominal_pool_target=target,
                          volume_only_eta_seconds=(max(0,target-count)/rate if rate and rate>0 else None),
                          status_age_seconds=x['status_age'],output=x['output'])
    report=dict(at=last['at'],interval_seconds=elapsed,languages=result,
                total_rate=sum(x['pairs_per_second'] or 0 for x in result.values() if not x['paused']),
                total_cores=sum(x['cpu_cores'] or 0 for x in result.values() if not x['paused']),
                workers=sum(x['workers'] for x in result.values() if not x['paused']),
                assigned_workers=sum(x['assigned_workers'] for x in result.values() if not x['paused']),
                client_worker_limit=config.get('client_worker_limit'),
                cpu_affinity_limit=len(config['cpu_affinity']) if config.get('cpu_affinity') else None,
                reserved_logical_cpus=len(config.get('reserved_logical_cpus',[])),
                eta_scope='candidate volume only; excludes GPU audit and unresolved family/source shortages')
    encoded=json.dumps(report,indent=2)+'\n'
    if a.output:a.output.write_text(encoded)
    else:print(encoded,end='')

if __name__=='__main__':main()
