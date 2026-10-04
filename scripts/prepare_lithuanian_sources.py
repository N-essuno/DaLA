"""Connect pinned Lithuanian Wikipedia through shared canonical source preparation."""
import argparse
import json
from pathlib import Path
import requests
from dala.common_pile import sha256_file
from scripts.prepare_european_sources import BASE, ROOT, prepare, write


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'la_output/resources/lithuanian-extension/production/lt')
    parser.add_argument('--profile',type=Path,default=BASE/'lithuanian_extension_v3/lt/profile.json')
    args=parser.parse_args()
    recipe=json.loads((ROOT/'config/lithuanian-production-source.json').read_text())
    path=BASE/'sources/lt-wikipedia.parquet';path.parent.mkdir(parents=True,exist_ok=True)
    url=f'https://huggingface.co/datasets/wikimedia/wikipedia/resolve/{recipe["revision"]}/{recipe["file"]}'
    if not path.exists():
        temporary=path.with_suffix('.download')
        with requests.get(url,stream=True,timeout=(30,180)) as response:
            response.raise_for_status()
            with temporary.open('wb') as output:
                for chunk in response.iter_content(2**20):output.write(chunk)
        if sha256_file(temporary)!=recipe['parquet_sha256']:raise ValueError('Lithuanian source checksum mismatch')
        temporary.rename(path)
    if sha256_file(path)!=recipe['parquet_sha256']:raise ValueError('Lithuanian source checksum mismatch')
    write(BASE/recipe['receipt'],dict(language='lt',path=str(path),sha256=recipe['parquet_sha256'],file=recipe['file'],revision=recipe['revision'],url=url))
    if args.output.exists():raise FileExistsError(args.output)
    # No pilot document-count cap: the shared preparer retains every document
    # in the declared window, sorts by stable hash, and preserves article IDs.
    prepare(recipe,args.output,limit=2**63-1)
    profile=json.loads(args.profile.read_text())
    source_profile=json.loads((args.output/'profile.json').read_text())
    for key in ['parser','parser_backend','parser_settings','parser_expand_mwt','sources','sources_config']:
        profile[key]=source_profile[key]
    profile['parser_threads']=1
    profile['description']='Pinned Lithuanian Wikipedia source candidates with Lithuanian-only lexical/grammar inputs; CPU Stanza; local screening and GPU audit required.'
    write(args.output/'profile.json',profile)


if __name__=='__main__':main()
