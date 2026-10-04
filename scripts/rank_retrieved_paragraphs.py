"""Prioritize native source-recipe groups within an existing exact retrieval."""
import argparse,collections,json
from pathlib import Path
from dala.literal_phrases import phrase_pattern
from dala.pair_pipeline import split_for
from dala.coverage_v2 import evaluation_view
from scripts.dala_v2 import read_json,write,file_hash


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inventory',type=Path,required=True);p.add_argument('--retrieval',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--group',action='append',required=True);a=p.parse_args()
    receipt=read_json(a.retrieval/'retrieval.json');language=receipt['language'];entry=next(x for x in read_json(a.inventory)['languages'] if x['language']==language)
    if receipt['inventory_sha256']!=file_hash(a.inventory) or receipt['priority_sha256']!=file_hash(a.retrieval/'priority.jsonl'):raise ValueError('Retrieval identity changed')
    manifest=read_json(entry['profile']['sources_config']);available={g['id']:g for s in manifest['sources'] for g in s.get('preparation',{}).get('retrieval_groups',[])}
    patterns=[]
    for name in a.group:
        g=available[name]
        if g.get('language')!=language or not g.get('source'):raise ValueError('Foreign or unsourced retrieval group')
        patterns.append((phrase_pattern(g['any_phrases']),phrase_pattern(g['required_any_phrases']) if g.get('required_any_phrases') else None))
    buckets=collections.defaultdict(list);counts=collections.Counter()
    with (a.retrieval/'priority.jsonl').open() as stream:
        for line in stream:
            row=json.loads(line);text=row['text'];rank=next((i for i,(pattern,required) in enumerate(patterns) if pattern.search(text) and (required is None or required.search(text))),len(patterns))
            split=row.get('split') or split_for(row['document_id'],4242,entry['profile'].get('splits'));scope=split+'/'+evaluation_view(row['document_id'],split)
            buckets[(scope,rank)].append(line);counts[scope+'|rank'+str(rank)]+=1
    a.output.mkdir(parents=True,exist_ok=False);out=a.output/'priority.jsonl'
    with out.open('w') as stream:
        for key in sorted(buckets,key=lambda k:(k[0].startswith('train/'),k[0],k[1])):stream.writelines(buckets[key])
    receipt.update(parent_retrieval=str(a.retrieval.resolve()),parent_priority_sha256=receipt['priority_sha256'],priority_sha256=file_hash(out),priority_groups=a.group,rank_counts=dict(counts),ranking_scope='Evaluation scopes first, then native groups in requested order; exact rows unchanged.')
    write(a.output/'retrieval.json',receipt);print(dict(counts),flush=True)


if __name__=='__main__':main()
