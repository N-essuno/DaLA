"""Record immutable minute snapshots for genuine rolling CPU/coverage estimates.

Read-only: never waives coverage, changes allocations or starts generation.
"""
import argparse,gzip,json,time
from pathlib import Path
from scripts.report_additional_v2 import snapshot

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,default=Path('config/additional_v2_campaign.json'));p.add_argument('--output',type=Path,required=True);p.add_argument('--interval',type=int,default=60);a=p.parse_args()
 if a.interval<15:p.error('Do not poll more frequently than every 15 seconds')
 a.output.mkdir(parents=True,exist_ok=True)
 while True:
  start=time.monotonic()
  try:
   config=json.loads(a.config.read_text());data=snapshot(config)
   if not all('families' in v['status'] for v in data['languages'].values()):raise ValueError('Incomplete status snapshot; skip')
   data['active_languages']=config['active_languages'];data['worker_overrides']=config['worker_overrides'];data['reserved_preparation_workers']=config.get('wave4_preparation_worker_reservation',0)
   path=a.output/(str(int(data['at']))+'.json.gz')
   with gzip.open(path,'wt') as f:json.dump(data,f)
   print(int(data['at']),sum(x['workers'] for x in data['languages'].values()),flush=True)
  except Exception as exc:print('snapshot skipped',repr(exc),flush=True)
  time.sleep(max(0,a.interval-(time.monotonic()-start)))
if __name__=='__main__':main()
