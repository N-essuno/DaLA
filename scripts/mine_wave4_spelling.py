"""Collect language-owned spelling candidates without admitting mappings."""
import argparse
import csv
from collections import defaultdict
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import lzma
import zipfile

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'la_output/resources/wave4'


def candidates(language):
    if language=='sk':
        for category in ['spelling','diacritics']:
            with lzma.open(BASE/f'spelling/CHIBY/{category}.tsv.xz','rt') as f:
                next(f)
                for lineno,line in enumerate(f,2):
                    if len(line)>1000:continue  # Long paragraph edits cannot be lexical mappings.
                    row=line.rstrip('\n').split('\t')
                    if len(row)!=4:continue
                    _,count,incorrect,correct=row
                    yield correct,incorrect,dict(source='CHIBY-v0.4',kind='observed_wikipedia_revision',frequency=int(count),category=category,line=lineno,license='CC-BY-SA-4.0')
    if language=='hu':
        with zipfile.ZipFile(BASE/'spelling/HunLearner/corrections.zip') as archive:
            for name in archive.namelist():
                for lineno,line in enumerate(archive.read(name).decode('utf-8-sig').splitlines(),1):
                    row=line.split('\t')
                    if len(row)==13:
                        yield row[8],row[1],dict(source='HunLearner',kind='observed_learner_noun_correction',file=name,line=lineno,error_codes=row[9:],license='not_identified_research_only')
    if language=='lb':
        data=json.loads((BASE/'spelling/spellux/correction_dict_extended.json').read_text())
        for correct,row in data.items():
            for incorrect in row['vars']:
                yield correct,incorrect,dict(source='spellux',kind='automatically_mined_user_variant',frequency=row['freq'])
    if language=='fa':
        with (BASE/'spelling/PerSpellData/correct_error.csv').open(encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):yield row['Selected'],row['Error'],dict(source='PerSpellData-confusion-matrix',kind='mixed_correction_resource_requires_review')
    if language in {'be','fa'}:
        for lineno,line in enumerate((BASE/f'languagetool/{language}-replace.txt').read_text().splitlines(),1):
            if line.startswith('#') or '=' not in line:continue
            left,right=line.split('=',1)
            for incorrect in left.split('|'):
                for correct in right.split('|'):yield correct,incorrect,dict(source='LanguageTool-replace',kind='expert_curated_replacement',line=lineno)
    if language=='sl':
        with (BASE/'spelling/DASSLE/DASSLE-v1-DATA.tsv').open() as f:
            next(f)
            for lineno,row in enumerate(csv.reader(f,delimiter='\t'),2):
                if len(row)!=5 or row[0]!='Črkovanje' or row[4] not in {'Šolar 3.0','Jezikovna svetovalnica ZRC SAZU'}:continue
                bad=re.findall(r'\w+|[^\w\s]',row[2]);good=re.findall(r'\w+|[^\w\s]',row[3])
                changes=[op for op in SequenceMatcher(None,bad,good,autojunk=False).get_opcodes() if op[0]!='equal']
                if len(changes)!=1:continue
                op,i,j,k,m=changes[0]
                if op=='replace' and j-i==m-k==1:
                    yield good[k],bad[i],dict(source='DASSLE-v1',origin=row[4],kind='observed_correction_manually_reviewed_upstream',line=lineno,category=row[1],license='CC-BY-NC-SA-4.0')


def main():
    from dala.lexical_resources import load_dictionary
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--language',choices=['lb','fa','be','sl','sk','hu'],required=True);a=p.parse_args()
    root=BASE/'dictionaries/lb' if a.language=='lb' else ROOT/'la_output/resources/european'/a.language
    dictionary=load_dictionary(root,{})
    groups=defaultdict(list);counts=defaultdict(int)
    for correct,incorrect,evidence in candidates(a.language):
        counts['raw']+=1
        if not correct.isalpha() or not incorrect.isalpha() or min(len(correct),len(incorrect))<4:counts['not_single_word']+=1;continue
        if correct.lower()==incorrect.lower():counts['identity_or_case_only']+=1;continue
        if not dictionary.lookup(correct):counts['correct_unknown']+=1;continue
        if dictionary.lookup(incorrect) or dictionary.lookup(incorrect.lower()):counts['incorrect_is_licensed_word']+=1;continue
        if SequenceMatcher(None,correct.lower(),incorrect.lower(),autojunk=False).ratio()<.65:counts['distant_substitution']+=1;continue
        groups[(correct,incorrect)].append(evidence)
    output=BASE/'spelling-candidates';output.mkdir(exist_ok=True)
    rows=[dict(correct=c,incorrect=i,evidence=e) for (c,i),e in sorted(groups.items())]
    result=dict(language=a.language,status='dictionary-screened candidates; NOT agent reviewed or production admitted',counts=dict(counts),candidate_count=len(rows),candidates=rows)
    (output/(a.language+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(a.language,len(rows),dict(counts),flush=True)


if __name__=='__main__':main()
