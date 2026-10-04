"""Assemble current additional-only production inputs; preserve older inventories."""
from pathlib import Path
from scripts.dala_v2 import ROOT,read_json,write,file_hash
from dala.additional_v2 import PriorIndex,VERSION
from dala.coverage_v2 import policy


def main():
    root=ROOT/'la_output/v2/additional-production-v1'
    snapshot=read_json(root/'inventory.json')
    da=next(e for e in snapshot['languages'] if e['language']=='da')
    da['profile'].update(sources=dict(adapter='canonical_jsonl'),sources_config=str(ROOT/'la_output/resources/danish-v2/sources.json'))
    da['profile']['splits']=dict(train_percent=80,validation_percent=10)
    da['profile']['checker']=dict(dialects=['da'],grammar_verification='generator_constraints_pending_gpu_audit')
    for language,relative in [('lv','la_output/resources/latvian-extension/production/lv/profile.json'),('lt','la_output/resources/lithuanian-extension/production-observed/lt/profile.json')]:
        path=ROOT/relative;profile=read_json(path);profile['_path']=str(path)
        profile['parser_threads']=1
        book=Path(profile['rulebook']);prior_path=root/language/'prior.sqlite';prior_path.parent.mkdir(parents=True,exist_ok=True)
        if not prior_path.exists():
            index=PriorIndex(prior_path,True);index.db.commit();index.close()
        prior=dict(version=VERSION,language=language,path=str(prior_path),sha256=file_hash(prior_path),
                   status='new_language_no_published_v1_in_campaign',counts=dict(pairs=0,clean=0),files={})
        write(prior_path.parent/'prior.json',prior)
        snapshot['languages'].append(dict(language=language,profile=profile,paths={},file_sha256={},input_adapter='canonical',
            input_status='new_language_no_v1',target_pairs=478930,rulebook_path=str(book),rulebook_sha256=file_hash(book),
            candidate_rulebook_path=str(book),candidate_rulebook_sha256=file_hash(book),prior_release=prior,source_review=None))
    snapshot['policy']=policy()
    snapshot['additional_only'].update(clean_fraction_mode='target_allow_shortfall',new_languages=['lv','lt'])
    write(root/'production-inventory.json',snapshot)
    write(ROOT/'config/additional_v2_campaign.json',dict(status='cpu_preparation',inventory=str(root/'production-inventory.json'),
        inventory_sha256=file_hash(root/'production-inventory.json'),languages=[e['language'] for e in snapshot['languages']],
        workers_per_language=6,gpu_audit='deferred',policy=policy(),new_pairs_only=True,fresh_originals_first=True,duplicate_clean_controls=False))

if __name__=='__main__':main()
