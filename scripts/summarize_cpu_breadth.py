"""Measure exported CPU candidates, not accepted data or linguistic precision."""
import argparse,gzip,hashlib,json
from collections import Counter,defaultdict
from pathlib import Path
from scripts.dala_v2 import write


def summarize(language,folder):
    counts=Counter();families=defaultdict(Counter);originals=defaultdict(set);forms=defaultdict(set)
    source_scopes={};documents={};controls=set();control_duplicates=0
    def register(record):
        scope=record['split']+'/'+record['view'];text=hashlib.sha256(record['original'].encode()).hexdigest()
        if text in source_scopes and source_scopes[text]!=scope:raise ValueError('Original crosses scopes')
        source_scopes[text]=scope
        document=record.get('document_id')
        if document:
            if document in documents and documents[document]!=scope:raise ValueError('Document crosses scopes')
            documents[document]=scope
        if record['language']!=language:raise ValueError('Foreign record')
        return scope,text
    with gzip.open(folder/'pairs.for-audit.jsonl.gz','rt') as stream:
        for line in stream:
            p=json.loads(line);scope,text=register(p);counts['pairs']+=1;counts['pairs:'+scope]+=1
            found=defaultdict(set)
            for edit in p['edits']:found[edit['taxonomy']['family']].add(edit['original'].lower())
            grammar=any(f.startswith('grammar.') for f in found)
            counts['with_grammar' if grammar else 'without_grammar']+=1
            for f,values in found.items():
                for bucket in [scope,'all']:
                    key=(bucket,f);families[key]['pairs']+=1;originals[key].add(text);forms[key].update(values)
    with gzip.open(folder/'controls.for-audit.jsonl.gz','rt') as stream:
        for line in stream:
            p=json.loads(line);scope,text=register(p);counts['controls']+=1;counts['controls:'+scope]+=1
            control_duplicates+=text in controls;controls.add(text)
    pending=0
    with gzip.open(folder/'pending-checker.jsonl.gz','rt') as stream:
        pending=sum(1 for _ in stream)
    return dict(language=language,counts=dict(counts),duplicate_clean_controls=control_duplicates,pending_checker_rows=pending,
        unique_originals=len(source_scopes),source_documents=len(documents),families={scope:{f:dict(pairs=v['pairs'],unique_originals=len(originals[(scope,f)]),unique_original_forms=len(forms[(scope,f)])) for (s,f),v in sorted(families.items()) if s==scope} for scope in sorted({s for s,f in families})},
        validation='Full gzip/JSON traversal, language and original/document-scope checks. Counts measure exported CPU candidates, not GPU acceptance or native human validation.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--language',required=True);p.add_argument('--folder',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=summarize(a.language,a.folder);write(a.output,result);print(a.language,result['counts'],flush=True)


if __name__=='__main__':main()
