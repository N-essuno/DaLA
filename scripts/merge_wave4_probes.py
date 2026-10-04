"""Combine complete disjoint-input probe shards with exact evidence deduplication."""
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from scripts.dala_v2 import write,file_hash


def merge(reports):
    if not reports:raise ValueError('No shards')
    count=reports[0]['shard']['count']
    if len(reports)!=count or sorted(r['shard']['index'] for r in reports)!=list(range(count)):
        raise ValueError('Incomplete or duplicate shards')
    keys=['language','parser','rulebook_sha256','profile_sha256','source_manifest_sha256','code_sha256','configured_families']
    if any(r['shard']['count']!=count or any(r[k]!=reports[0][k] for k in keys) for r in reports):
        raise ValueError('Mixed resource or code identities')
    result=deepcopy(reports[0]);result['shard']=dict(count=count,index='merged')
    result['seconds']=sum(r['seconds'] for r in reports)
    result['seconds_kind']='summed shard process wall time, not campaign elapsed time'
    for key in ['counts','context_rejections']:
        combined=Counter()
        for r in reports:combined.update(r.get(key,{}))
        result[key]=dict(combined)
    for kind in ['families','rules']:
        if any(set(r[kind])!=set(reports[0][kind]) for r in reports):raise ValueError('Different inventories')
        for name,entry in result[kind].items():
            hashes=set();forms=set();examples=[];seen=set()
            for r in reports:
                value=r[kind][name]
                if len(set(value['sentence_hashes']))!=value['unique_sentences'] or len(set(value['original_forms']))!=value['unique_original_forms']:
                    raise ValueError('Unsupported shard evidence counts')
                hashes.update(value['sentence_hashes']);forms.update(value['original_forms'])
                for example in value.get('examples',[]):
                    key=(example['original'],example['corrupted'])
                    if key not in seen:examples.append(example);seen.add(key)
            entry.update(unique_sentences=len(hashes),unique_original_forms=len(forms),original_forms=sorted(forms))
            entry.pop('sentence_hashes',None)
            if kind=='families':entry['examples']=examples[:5]
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('shards',type=Path,nargs='+');a=p.parse_args()
    result=merge([json.loads(p.read_text()) for p in a.shards])
    result['shard_receipts']=[dict(path=str(p.resolve()),sha256=file_hash(p)) for p in a.shards]
    write(a.output,result)


if __name__=='__main__':main()
