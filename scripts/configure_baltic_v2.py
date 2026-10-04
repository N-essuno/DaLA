"""Pin improved Baltic language inputs without mutating the running campaign."""
import argparse
import copy
from pathlib import Path

from scripts.dala_v2 import read_json,write,file_hash
from dala.coverage_v2 import configured_families,policy
from dala.profiles import resource
from dala.pair_pipeline import source_functions


def revised_entry(base, profile_path):
    profile_path=profile_path.resolve();profile=read_json(profile_path)
    lang=base['language']
    if profile['language']!=lang:raise ValueError('Language profile mismatch')
    profile['_path']=str(profile_path);profile['parser_threads']=1
    book_path=resource(profile,'rulebook');book=read_json(book_path)
    if book['language']!=lang:raise ValueError('Rulebook language mismatch')
    for rule in book['rules']:
        if rule.get('language',lang)!=lang:raise ValueError('Cross-language rule')
    for source in book.get('sources',{}).values():
        if isinstance(source,dict) and source.get('language',lang)!=lang:raise ValueError('Cross-language evidence')
    families=configured_families(book)
    if 'grammar.verb_governed_case' not in families:raise ValueError('Main government gap remains unconfigured')
    sources_path=resource(profile,'sources_config')
    sources=read_json(sources_path)['sources']
    if any(s['language']!=lang for s in sources):raise ValueError('Cross-language text source')
    snapshotter,_=source_functions(profile)
    snapshots=snapshotter(sources_path,offline=True)
    entry=copy.deepcopy(base)
    entry.update(profile=profile,rulebook_path=str(book_path),candidate_rulebook_path=str(book_path),
                 rulebook_sha256=file_hash(book_path),candidate_rulebook_sha256=file_hash(book_path))
    entry['expansion_receipt']=dict(profile_sha256=file_hash(profile_path),sources_sha256=file_hash(sources_path),
                                  source_snapshots=[r for _,_,r in snapshots],configured_families=families,
                                  evidence='configured and resource-checked; corpus support and linguistic quality require separate evidence')
    return entry


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inventory',type=Path,required=True);p.add_argument('--lv-profile',type=Path,required=True)
    p.add_argument('--lt-profile',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError('Preserve inventories; choose a new path')
    previous=read_json(a.inventory);base={e['language']:e for e in previous['languages']}
    result={k:copy.deepcopy(v) for k,v in previous.items() if k!='languages'}
    result['policy']=policy()
    result['languages']=[revised_entry(base[lang],getattr(a,lang+'_profile')) for lang in ('lv','lt')]
    result['parent_inventory_sha256']=file_hash(a.inventory)
    result['baltic_revision']='main-gap-expansion-before-production'
    write(a.output,result)

if __name__=='__main__':main()
