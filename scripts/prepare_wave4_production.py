"""Prepare full-source CPU inputs only from an admitted frozen wave-four runtime."""
import argparse
import copy
import json
from pathlib import Path

from dala.wave4_gate import code_identity
from scripts.dala_v2 import file_hash, write
from scripts.prepare_additional_v2 import build_one
from scripts import prepare_european_sources as sources


def prepare(language, admission_root, output, target=478930):
    root=Path(__file__).resolve().parents[1]
    admission_root=Path(admission_root).resolve();output=Path(output).resolve()
    folder=admission_root/language
    admission=json.loads((folder/'admission.json').read_text())
    profile=json.loads((folder/'profile.json').read_text())
    identity=admission['identity']
    if not admission.get('admitted') or admission['language']!=language or profile['language']!=language:
        raise ValueError('Missing matching CPU coverage admission')
    expected=dict(code_sha256=code_identity(root),rulebook_sha256=file_hash(profile['rulebook']),
        profile_sha256=file_hash(folder/'profile.json'),source_manifest_sha256=file_hash(profile['sources_config']))
    if identity!=expected:raise ValueError('Run preparation inside the exact admitted frozen runtime')
    source_manifest=json.loads(Path(profile['sources_config']).read_text())
    if len(source_manifest['sources'])!=1:raise ValueError('Expected a single reviewed source recipe')
    recipe=copy.deepcopy(source_manifest['sources'][0]['preparation'])
    if recipe['language']!=language:raise ValueError('Foreign source recipe')
    # Existing receipt contains all pinned shards. Preserve original document IDs
    # and the pilot's source filters, but impose no pilot document-count cap.
    if output.exists():
        # Only finish a previously prepared identical source snapshot. Never
        # overwrite outputs or reinterpret an incomplete source extraction.
        production=json.loads((output/'profile.json').read_text())
        if production.get('release_policy',{}).get('admission_sha256')!=file_hash(folder/'admission.json'):
            raise ValueError('Existing preparation belongs to another admission')
        manifest=json.loads(Path(production['sources_config']).read_text())
        if len(manifest['sources'])!=1 or manifest['sources'][0]['preparation']!=recipe:
            raise ValueError('Prepared source recipe changed')
        for snapshot in manifest['sources']:
            if file_hash(snapshot['path'])!=snapshot['sha256']:raise ValueError('Prepared source snapshot changed')
        if production['rulebook']!=profile['rulebook']:raise ValueError('Prepared rulebook changed')
    else:
        sources.prepare(recipe,output/'sources',2**63-1,profile_path=folder/'profile.json')
        production=json.loads((output/'sources/profile.json').read_text())
    production['name']='DaLA v2 '+language+' CPU candidate production'
    production['release_policy']=dict(status='cpu_candidate_generation_only',gpu_audit_required=True,
        admission_path=str(folder/'admission.json'),admission_sha256=file_hash(folder/'admission.json'))
    production['prior_release_policy']='none_first_release_v2'
    production['_path']=str(output/'profile.json')
    write(output/'profile.json',production)
    entry=dict(language=language,profile=production,paths={},file_sha256={},input_adapter='canonical',
        input_status='new_language_no_v1',prior_release_policy='none_first_release_v2',target_pairs=target,
        rulebook_path=production['rulebook'],candidate_rulebook_path=production['rulebook'],
        rulebook_sha256=file_hash(production['rulebook']),candidate_rulebook_sha256=file_hash(production['rulebook']),
        source_review=None)
    review=folder/'production-source-review.json'
    if review.exists():entry['source_review']=dict(path=str(review),sha256=file_hash(review))
    _,entry['prior_release']=build_one((entry,output/'prior'))
    write(output/'inventory.json',dict(languages=[entry],additional_only=dict(fresh_originals_first=True,
        clean_target=.5,allow_clean_shortfall=True,gpu_audit='not_started'),coverage_admission=admission,
        frozen_runtime=str(root)))
    print(language,'CPU production inputs ready',output,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--language',required=True);p.add_argument('--admission-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--target',type=int,default=478930)
    a=p.parse_args();prepare(a.language,a.admission_root,a.output,a.target)


if __name__=='__main__':main()
