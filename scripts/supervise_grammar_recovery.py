"""Monitor additive CPU recovery and transfer released workers after completion.

Never waive a family, change linguistic inputs, launch GPU work or upload.
Completed pools remain supplemental to their immutable parent pools.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import psutil
from scripts.dala_v2 import ROOT, write


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    config=ROOT/'config/additional_v2_campaign.json';done=set();history=[]
    while len(done)<2:
        c=json.loads(config.read_text());now=time.time();report={}
        for lang in ['nl','fa']:
            out=Path(c['language_overrides'][lang]['output']);status=json.loads((out/'status.json').read_text())
            pid=c['scaled_processes'][lang]
            try:
                proc=psutil.Process(pid);cmd=proc.cmdline()
                live=proc.is_running() and '--output' in cmd and Path(cmd[cmd.index('--output')+1]).resolve()==out.resolve()
            except (psutil.NoSuchProcess,psutil.ZombieProcess):live=False
            report[lang]=dict(pid=pid,live=live,complete=status['complete'],stage=status['stage'],
                pairs=status['counts'].get('retained_pairs',0),families=status['families'],
                targets=status.get('family_recovery_targets'),workers=c['worker_overrides'][lang])
            if status['complete'] and not live and lang not in done:
                subprocess.run([sys.executable,'-m','scripts.summarize_cpu_breadth','--language',lang,
                    '--folder',str(out),'--output',str(out/'exported-breadth.json')],cwd=ROOT,check=True)
                breadth=json.loads((out/'exported-breadth.json').read_text())
                if breadth['duplicate_clean_controls'] or breadth['pending_checker_rows']:
                    raise RuntimeError(lang+' needs duplicate/checker repair')
                write(a.output/(lang+'-completion.json'),dict(status=status,breadth=breadth,
                    coverage_satisfied=status['coverage_requirements_met'],
                    note='CPU supplemental pool only; original parent preserved. Unmet targets remain explicit. GPU audit and balanced selection pending.'))
                # Reload after the read-only check to preserve any user allocation.
                c=json.loads(config.read_text());c['worker_overrides'][lang]=0
                c['active_languages']=[l for l in c['active_languages'] if l!=lang]
                c['generation_finished_languages']=sorted(set(c['generation_finished_languages'])|{lang})
                c['active_worker_budget']=sum(c['worker_overrides'][l] for l in c['active_languages'])
                write(config,c);done.add(lang)
        history.append(dict(at=now,languages=report));history=[r for r in history if now-r['at']<=1000]
        oldest=history[0];interval=now-oldest['at']
        if interval>=850:
            for lang,row in report.items():
                stalled=[]
                previous=oldest['languages'][lang]
                for scope,targets in (row['targets'] or {}).items():
                    for family,target in targets.items():
                        current=row['families'].get(scope,{}).get(family,0)
                        old=previous['families'].get(scope,{}).get(family,0)
                        gain=current-old;remaining=max(0,target-current)
                        eta=remaining*interval/gain if gain>0 else None
                        if remaining and (eta is None or eta>21600):
                            stalled.append(dict(scope=scope,family=family,remaining=remaining,gain=gain,eta_seconds=eta))
                row['slow_or_stalled_15min']=stalled
        write(a.output/'status.json',dict(at=now,languages=report,completed=sorted(done),
            quality='CPU generation only; fresh-stage rates exclude deferred old originals; flags require investigation, not automatic waiver'))
        for lang,row in report.items():
            if not row['live'] and not row['complete']:
                write(a.output/'needs-attention.json',dict(language=lang,pid=row['pid'],reason='Generation stopped before completion'))
        active=[l for l in ['nl','fa'] if l not in done and report[l]['live']]
        if len(active)==1 and done:
            c=json.loads(config.read_text());lang=active[0]
            others=sum(c['worker_overrides'][l] for l in c['active_languages'] if l!=lang)
            desired=320-c.get('preparation_worker_budget',0)-others
            if desired>c['worker_overrides'][lang]:
                dest=a.output/('resize-'+lang+'-'+str(int(now)))
                subprocess.run([sys.executable,'-m','scripts.restart_additional_language','--language',lang,
                    '--destination',str(dest),'--inventory',c['language_overrides'][lang]['inventory'],
                    '--workers',str(desired)],cwd=ROOT,check=True)
        if len(done)<2:time.sleep(60)
    c=json.loads(config.read_text());c['status']='cpu_grammar_recovery_complete_pending_gpu_audit';write(config,c)


if __name__=='__main__':main()
