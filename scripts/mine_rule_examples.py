"""Extract review candidates from pinned native LanguageTool examples.

These are expert-authored rule examples, not frequencies of natural errors.
No candidate becomes a production mapping without separate lexical review.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET


def extract(path, receipt):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=receipt['sha256']:raise ValueError('Rule source checksum mismatch')
    root=ET.parse(path).getroot();language=receipt['language']
    if root.get('lang')!=language:raise ValueError('Rule source language mismatch')
    found=defaultdict(list)
    for rule in root.iter('rule'):
        for example in rule.findall('example'):
            markers=example.findall('marker')
            if len(markers)!=1:continue
            incorrect=''.join(markers[0].itertext()).strip()
            for correct in example.get('correction','').split('|'):
                correct=correct.strip()
                if not correct.isalpha() or not incorrect.isalpha():continue
                if correct.lower()==incorrect.lower():continue
                found[(correct,incorrect)].append(dict(rule_id=rule.get('id'),rule_name=rule.get('name'),example=''.join(example.itertext()),url=receipt['url']))
    return dict(language=language,evidence_kind='expert_authored_rule_example_not_natural_error_frequency',source=receipt,candidates=[dict(correct=c,incorrect=i,evidence=e) for (c,i),e in sorted(found.items())],status='unreviewed; may include grammar, valid variants or semantic substitutions')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,default=Path('la_output/resources/wave4/languagetool'));p.add_argument('--output',type=Path,default=Path('la_output/resources/wave4/rule-example-candidates'));a=p.parse_args()
    for path in sorted(a.input.glob('*.xml')):
        result=extract(path,json.loads(path.with_name(path.stem+'-receipt.json').read_text()))
        a.output.mkdir(parents=True,exist_ok=True);(a.output/(path.stem+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(path.stem,len(result['candidates']))


if __name__=='__main__':main()
