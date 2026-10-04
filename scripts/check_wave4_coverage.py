"""Compare fourth-wave resource/live evidence with the complete legacy inventory."""
import argparse,json,statistics
from pathlib import Path
from scripts.dala_v2 import read_json,write,file_hash
from dala.coverage_v2 import configured_families
from dala.wave4_gate import evaluate,code_identity
from dala.profiles import resource,load_profile

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--language',required=True);p.add_argument('--profile',type=Path);p.add_argument('--root',type=Path,default=Path('la_output/resources/wave4'));a=p.parse_args();folder=a.root/a.language;policy=read_json('config/wave4/coverage-policy.json')
 def maybe(path):return read_json(path) if Path(path).exists() else {}
 try:
  profile=load_profile(a.profile or a.language);book=read_json(resource(profile,'rulebook'));hashes={'rulebook_sha256':file_hash(resource(profile,'rulebook')),'profile_sha256':file_hash(Path(profile['_path'])),'source_manifest_sha256':file_hash(resource(profile,'sources_config')),'code_sha256':code_identity(Path(__file__).resolve().parents[1])}
 except (OSError,KeyError):book={};hashes={}
 reference_hashes=None
 if book and profile.get('annotation_reference_profile'):
  ref=profile['annotation_reference_profile']
  if file_hash(Path(ref['path']))!=ref['sha256']:raise ValueError('Reference profile changed')
  rp=load_profile(ref['path'])
  if rp['language']!=a.language or rp['sources']['adapter']!='conllu':raise ValueError('Reference must be native annotated source')
  reference_hashes=dict(hashes,rulebook_sha256=file_hash(resource(rp,'rulebook')),profile_sha256=file_hash(Path(ref['path'])),source_manifest_sha256=file_hash(resource(rp,'sources_config')))
 result=evaluate(a.language,policy,book,maybe(folder/'annotated-coverage.json'),maybe(folder/'live-coverage.json'),maybe(folder/'safety-probes.json'),hashes,reference_hashes)
 c=read_json('config/additional_v2_campaign.json');baseline={}
 for l in c['languages']:
  inv=read_json(c['language_overrides'][l]['inventory']);e=next(e for e in inv['languages'] if e['language']==l);b=read_json(e['rulebook_path']);fs=configured_families(b);baseline[l]={'grammar_families':sum(f.startswith('grammar.') for f in fs),'spelling_families':sum(f.startswith('spelling.') for f in fs)}
 result['previous_languages']=baseline;result['baseline_summary']={k:{'min':min(v[k] for v in baseline.values()),'median':statistics.median(v[k] for v in baseline.values()),'max':max(v[k] for v in baseline.values())} for k in ['grammar_families','spelling_families']};write(folder/'admission.json',result);print(a.language,'ADMITTED' if result['admitted'] else 'BLOCKED',result['reasons'])
 if not result['admitted']:raise SystemExit(2)
if __name__=='__main__':main()
