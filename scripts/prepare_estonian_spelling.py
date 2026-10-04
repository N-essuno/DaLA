"""Extract conservative lexical candidates from the unsplit Tartu L2 corpus.

This resource is used for rule development, never independent evaluation.
No EstGEC-L2 dev/test or Tartu L1 test annotations are used. Only unanimous
single-token corrections survive extraction; shared compilation then requires
an accepted source, rejected target, bounded edit distance and unique correction.
"""
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
REVISION='336473caaebcf592fad9ca924960d024e5dd70f2'
SHA256='f26d80edd0fb6129653557b223a104556bc9b6675e8cb4d244e16673934f8f97'


def extract(text, isolated_edits=False):
    result=[]
    for i,block in enumerate(re.findall(r'<mistake>(.*?)</mistake>',text,re.S),1):
        original=re.findall(r'<original>(.*?)</original>',block,re.S)
        corrected=re.findall(r'<correction>(.*?)</correction>',block,re.S)
        if len(original)!=1 or not corrected:continue
        from dala.spelling_evidence import unanimous_token_edits
        for row in unanimous_token_edits(original[0],corrected,isolated=isolated_edits):
            result.append(dict(row,source_entry=i,evidence_kind='unanimous_isolated_token_human_correction' if isolated_edits else 'unanimous_single_token_human_correction'))
    return result


def main():
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output',type=Path,default=ROOT/'la_output/resources/linguistic-expansion/et-combined-isolated-pairs.json')
    args=cli.parse_args()
    path=ROOT/'la_output/resources/linguistic-expansion/et-tartu-l2-parallel.txt'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA256:raise ValueError('Tartu source changed')
    config=ROOT/'config/linguistic-expansion';lock=json.loads((config/'spelling-sources.json').read_text())
    old=next(x for x in lock['files'] if x['language']=='et');parent=old.get('parent_source',old)
    educational=ROOT/'config/linguistic-expansion/et-spelling-pairs.json'
    if hashlib.sha256(educational.read_bytes()).hexdigest()!=parent['sha256']:raise ValueError('Educational source changed')
    rows=json.loads(educational.read_text())+extract(path.read_text())+extract(path.read_text(),isolated_edits=True)
    output=args.output
    if output.exists():raise ValueError('Use a fresh output file')
    output.write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
    source=dict(language='et',path=str(output),sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        raw_path=str(path),raw_sha256=SHA256,revision=REVISION,format='json_pairs',parent_source=parent,
        url=f'https://github.com/TartuNLP/estgec/tree/{REVISION}/Tartu_L2_corpus',
        evidence_kind='unsplit_tartu_l2_rule_development_and_educational_candidates',license='MIT (pinned repository LICENSE)',
        split_policy='Unsplit Tartu L2 used only as rule-development evidence. Not an independent benchmark. No Tartu L1 test or EstGEC-L2 dev/test annotations used.')
    lock['files']=[source if x['language']=='et' else x for x in lock['files']]
    (config/'spelling-sources.json').write_text(json.dumps(lock,ensure_ascii=False,indent=2)+'\n')
    print(len(rows))

if __name__=='__main__':main()
