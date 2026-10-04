"""Use immutable rolling snapshots for quota- and family-specific CPU ETAs."""
import argparse
import gzip
import json
from pathlib import Path


def compare(first, last):
    seconds=last['at']-first['at']
    if seconds<=0:raise ValueError('Need two distinct snapshots')
    result={}
    for language,new in last['languages'].items():
        if language not in first['languages']:continue
        old=first['languages'][language];s=new['status'];before=old['status']
        waived={(x['scope'],x['family']) for x in s.get('coverage_waivers',[])}
        expected=set().union(*(set(v) for v in s.get('families',{}).values()))
        cells=[]
        for scope,quotas in s.get('pair_targets',{}).items():
            for kind,targets,key in [('volume',quotas,'retained_by_error_count'),('coverage',{f:1000 if scope.startswith('train/') else 100 for f in expected},'families')]:
                for name,target in targets.items():
                    if kind=='coverage' and (scope,name) in waived:continue
                    count=s.get(key,{}).get(scope,{}).get(name,0)
                    missing=max(0,target-count)
                    if not missing:continue
                    previous=before.get(key,{}).get(scope,{}).get(name,0)
                    gain=count-previous
                    # A changed output identity/counter reset is not a rate estimate.
                    comparable=new['output']==old['output'] and gain>=0
                    eta=missing*seconds/gain if comparable and gain>0 else None
                    cells.append(dict(kind=kind,scope=scope,family_or_quota=name,count=count,missing=missing,gain=gain if comparable else None,eta_hours=eta/3600 if eta is not None else None,over_six_hours=eta is None or eta>21600))
        cores=sum(v-old['cpu'].get(pid,v) for pid,v in new['cpu'].items())/seconds
        stable_processes=set(old['cpu'])==set(new['cpu'])
        result[language]=dict(stage=s.get('stage'),complete=s.get('complete'),workers=new['workers'],assigned_workers=last.get('worker_overrides',{}).get(language,0) if language in last.get('active_languages',[]) else 0,core_equivalents=cores if stable_processes else None,core_equivalents_lower_bound=cores,cpu_window_complete=stable_processes,status_age_seconds=new['status_age'],cells=cells)
    return dict(at=last['at'],window_minutes=seconds/60,languages=result,limitations='CPU excludes processes born or exited within window; restarted outputs have no comparable rate. ETAs exclude audit.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--snapshots',type=Path,default=Path('la_output/v2/monitor/snapshots'));p.add_argument('--minutes',type=float,default=15);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    paths=sorted(a.snapshots.glob('*.json.gz'))
    if len(paths)<2:raise ValueError('Need at least two snapshots')
    last=json.load(gzip.open(paths[-1]));wanted=last['at']-a.minutes*60
    selected=min(paths[:-1],key=lambda path:abs(float(path.name.split('.')[0])-wanted))
    report=compare(json.load(gzip.open(selected)),last)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
    for lang,r in report['languages'].items():
        if r['assigned_workers']:
            print(lang,'workers',r['workers'],'cores',round(r['core_equivalents'],1) if r['core_equivalents'] is not None else 'restart/incomplete-window','missing cells',len(r['cells']),'slow coverage',sum(c['kind']=='coverage' and c['over_six_hours'] for c in r['cells']))


if __name__=='__main__':main()
