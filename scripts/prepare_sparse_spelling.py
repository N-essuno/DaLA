"""Rebuild language-isolated spelling evidence from checksummed source recipes."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from dala.spelling_evidence import unanimous_token_edits,xlsx_rows
from scripts.dala_v2 import read_json,write,file_hash


def checked(item):
    path=Path(item['path'])
    if file_hash(path)!=item['sha256']:raise ValueError('Evidence changed: '+str(path))
    return path


def prepare(recipe):
    entries=read_json(checked(recipe['seed']))
    for source in recipe['sources']:
        for evidence in source.get('evidence_files', []): checked(evidence)
        fmt=source['format']
        if fmt=='paired_annotator_xlsx':
            sheets=[xlsx_rows(checked(x)) for x in source['files']]
            groups=[]
            for sheet in sheets:
                g=defaultdict(list)
                for i,row in enumerate(sheet[1:],2):g[row.get('B')].append((i,row))
                groups.append(g)
            for text,rows in groups[0].items():
                if len(rows)!=1 or not text:continue
                matches=[g.get(text,[]) for g in groups]
                if any(len(m)!=1 for m in matches):continue
                annotations=[m[0][1] for m in matches]
                if any(not r.get('C') or not any(t in r.get('E','') for t in source['error_types']) for r in annotations):continue
                corrections=[r['C'] for r in annotations]
                seen=set()
                for isolated in [False,True]:
                    for row in unanimous_token_edits(text,corrections,isolated):
                        key=(row['source_token'],row['correct'],row['incorrect'])
                        if key in seen:continue
                        seen.add(key)
                        entries.append(dict(row,source_row=rows[0][0],source=source['source'],evidence_kind=source['evidence_kind']))
            continue
        path=checked(source)
        if fmt=='json_pairs':entries.extend(read_json(path))
        elif fmt=='typo_tsv':
            for i,line in enumerate(path.read_text().splitlines(),1):
                if not line or line.startswith('#'):continue
                fields=line.split('\t')
                if len(fields)<2 or fields[0] in source.get('exclude_incorrect',[]):continue
                entries.append(dict(correct=fields[1],incorrect=fields[0],source_line=i,source=source['source'],evidence_kind=source['evidence_kind']))
        elif fmt=='tagged_pdf_pairs':
            from pypdf import PdfReader
            for i,page in enumerate(PdfReader(path).pages,1):
                if i<source['start_page']:continue
                for m in re.finditer(source['pattern'],page.extract_text()):
                    entries.append(dict(correct=m[2].lower(),incorrect=m[1].lower(),source_pdf_page=i,source=source['source'],evidence_kind=source['evidence_kind']))
        else:raise ValueError('Unknown evidence format')
    return entries


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--language',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--update-lock',action='store_true');a=p.parse_args()
    recipe=next(r for r in read_json('config/linguistic-expansion/sparse-spelling-recipes.json') if r['language']==a.language)
    if a.output.exists():raise ValueError('Use a fresh output file')
    entries=prepare(recipe);write(a.output,entries)
    if a.update_lock:
        path=Path('config/linguistic-expansion/spelling-sources.json');lock=read_json(path)
        for source in lock['files']:
            if source['language']==a.language:source.update(path=str(a.output.resolve()),sha256=file_hash(a.output),preparation_recipe=recipe)
        write(path,lock)
    print(a.language,len(entries))

if __name__=='__main__':main()
