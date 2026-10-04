"""Prepare isolated fourth-wave inputs through the existing shared compiler.

Preparation is not production admission. A separate evidence gate must pass.
"""
import argparse,json,os,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from scripts.prepare_european_pilots import prepare,write,ROOT

LANGUAGES=('sq','be','bs','bg','hr','hu','lb','sr','sk','sl','fa')

def one(language, live):
    path=ROOT/'config/wave4'/f'{language}.json';spec=json.loads(path.read_text())
    if spec['language']!=language:raise ValueError('Language mismatch')
    missing=[]
    if not spec.get('treebank'):missing.append('native training morphology/treebank')
    if not spec.get('dictionary'):missing.append('pinned native dictionary')
    if live and not spec.get('production_parser'):missing.append('validated native parser')
    if missing:return dict(language=language,status='blocked',missing=missing)
    try:
        coverage=prepare(path,live_parsers=live)
        return dict(language=language,status='prepared_not_admitted',coverage=coverage)
    except Exception as exc:
        return dict(language=language,status='preparation_failed',error=repr(exc))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--languages',nargs='+',choices=LANGUAGES,default=list(LANGUAGES));p.add_argument('--live-parsers',action='store_true');p.add_argument('--workers',type=int,default=2);a=p.parse_args()
    if not 1<=a.workers<=8:p.error('Use 1–8 preparation workers')
    os.environ['CUDA_VISIBLE_DEVICES']=''
    folder=ROOT/'la_output/resources/wave4';folder.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures={l:pool.submit(one,l,a.live_parsers) for l in a.languages}
        results=[]
        for language,f in futures.items():
            result=f.result();results.append(result);write(folder/language/'preparation.json',result);print(language,result['status'],result.get('error',result.get('missing','')),flush=True)
    write(folder/'preparation.json',results)

if __name__=='__main__':main()
