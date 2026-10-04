"""Mine isolated public revision corrections as candidates, never as rules.

A user edit is not proof of correctness. Native dictionary screening and later
language-specific review are mandatory; counts describe this bounded sample.
"""
import argparse, collections, difflib, hashlib, json, re, time
from pathlib import Path
import requests
from bs4 import BeautifulSoup
from dala.lexical_resources import load_dictionary
from scripts.expand_linguistic_inputs import spelling_candidates


class RateLimited(RuntimeError):
    pass


def checked_response(response):
    if response.status_code==429:
        raise RateLimited('HTTP 429; stop requests and resume cached work later. Retry-After='+response.headers.get('Retry-After','unspecified'))
    response.raise_for_status()
    data=response.json()
    if 'error' in data:
        if data['error'].get('code') in {'ratelimited','maxlag'}:raise RateLimited(str(data['error']))
        raise ValueError(data['error'])
    return data


def isolated_changes(diff):
    soup=BeautifulSoup(diff,'html.parser')
    for row in soup.find_all('tr'):
        old=row.find('td',class_='diff-deletedline');new=row.find('td',class_='diff-addedline')
        if old is None or new is None:continue
        a=re.findall(r'\w+|[^\w\s]',old.get_text(),flags=re.UNICODE)
        b=re.findall(r'\w+|[^\w\s]',new.get_text(),flags=re.UNICODE)
        changes=[op for op in difflib.SequenceMatcher(None,a,b,autojunk=False).get_opcodes() if op[0]!='equal']
        if len(changes)!=1:continue
        op,i,j,k,m=changes[0]
        if op!='replace' or j-i!=1 or m-k!=1:continue
        # Stable neighbours exclude isolated field/value changes and truncation.
        if i<1 or j>=len(a) or k<1 or m>=len(b) or a[i-1]!=b[k-1] or a[j]!=b[m]:continue
        yield b[k],a[i],dict(before=' '.join(a[max(0,i-4):j+4]),after=' '.join(b[max(0,k-4):m+4]))


def mine(language,dictionary_root,output,max_changes=2500,max_comparisons=200):
    output.mkdir(parents=True,exist_ok=True);cache=output/'responses';cache.mkdir(exist_ok=True)
    session=requests.Session();session.headers['User-Agent']='DaLA-research/2.0 (public linguistic correction research)'
    url=f'https://{language}.wikipedia.org/w/api.php'
    def fetch(params,name):
        path=cache/(name+'.json')
        if not path.exists():
            response=session.get(url,params=dict(action='query',format='json',**params),timeout=30)
            data=checked_response(response)
            path.write_text(json.dumps(data,ensure_ascii=False)+'\n');time.sleep(2)
        return json.loads(path.read_text()),hashlib.sha256(path.read_bytes()).hexdigest()
    changes=[];continuation={};batch=0
    while len(changes)<max_changes:
        data,_=fetch(dict(list='recentchanges',rcnamespace=0,rctype='edit',rclimit=min(500,max_changes-len(changes)),rcprop='title|ids|timestamp|comment|sizes',rcshow='minor',**continuation),'recent-'+str(batch))
        changes.extend(data.get('query',{}).get('recentchanges',[]));batch+=1
        if not data.get('continue'):break
        continuation=data['continue']
    selected=[r for r in changes if r.get('old_revid') and abs(r.get('newlen',0)-r.get('oldlen',0))<=12][:max_comparisons]
    dictionary=load_dictionary(dictionary_root,{})
    recognized=lambda w:dictionary.lookup(w) or dictionary.lookup(w.capitalize())
    groups=collections.defaultdict(list);counts=collections.Counter(recent_changes=len(changes),selected_comparisons=len(selected));failures=[]
    def write():
        result=dict(language=language,status='observed revision candidates; not agent-reviewed or production-admitted',license='CC-BY-SA-4.0 Wikipedia contributions; attribution retained through revision URLs',counts=dict(counts),failures=failures,
            candidates=[dict(correct=c,incorrect=i,frequency=len(v),evidence=v) for (c,i),v in sorted(groups.items())])
        (output/'spelling-candidates.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    for ordinal,change in enumerate(selected):
        try:
            params=dict(action='compare',fromrev=change['old_revid'],torev=change['revid'],prop='diff')
            # action is part of this request, not inherited from query defaults.
            path=cache/('compare-'+str(change['revid'])+'.json')
            if not path.exists():
                r=session.get(url,params=dict(format='json',**params),timeout=30);data=checked_response(r)
                path.write_text(json.dumps(data,ensure_ascii=False)+'\n');time.sleep(2)
            data=json.loads(path.read_text());sha=hashlib.sha256(path.read_bytes()).hexdigest()
            entries=[dict(correct=c,incorrect=i,context=context) for c,i,context in isolated_changes(data.get('compare',{}).get('*',''))]
            screened,reasons=spelling_candidates(entries,recognized)
            counts.update(reasons);counts['comparisons_completed']+=1
            for row in screened:
                evidence=dict(revision_url=f'https://{language}.wikipedia.org/w/index.php?diff={change["revid"]}&oldid={change["old_revid"]}',revision=change['revid'],old_revision=change['old_revid'],title=change['title'],timestamp=change['timestamp'],comment=change.get('comment',''),response_sha256=sha,context=row['context'])
                groups[(row['correct'],row['incorrect'])].append(evidence)
        except RateLimited as error:
            failures.append(dict(revision=change['revid'],error=str(error)));counts['paused_rate_limit']+=1
            write();print(language,'paused:',error,flush=True);return
        except (requests.RequestException,ValueError) as error:failures.append(dict(revision=change['revid'],error=str(error)))
        if ordinal%20==0:write();print(language,ordinal,len(groups),flush=True)
    write();print(language,'finished',len(groups),dict(counts),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--language',required=True);p.add_argument('--dictionary-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--max-changes',type=int,default=2500);p.add_argument('--max-comparisons',type=int,default=200);a=p.parse_args()
    if not re.fullmatch('[a-z]{2,3}',a.language):raise ValueError('Explicit Wikipedia language code required')
    mine(a.language,a.dictionary_root,a.output,a.max_changes,a.max_comparisons)

if __name__=='__main__':main()
