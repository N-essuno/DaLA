"""Lithuanian inputs only; delegate all conversion/generation to shared code."""
import argparse
import json
from pathlib import Path
import requests
from scripts.prepare_european_pilots import prepare as prepare_base, write, fetch, ROOT
from scripts.prepare_unimorph_inputs import prepare as prepare_lexical
from scripts.prepare_european_expansion import prepare as prepare_expansion


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id',default='lithuanian_extension_v3')
    parser.add_argument('--live-parser',action='store_true')
    args=parser.parse_args()
    prepare_base(ROOT/'config/european/lt.json', live_parsers=args.live_parser)
    base=ROOT/'la_output/resources/european-expansion'
    folder=base/'unimorph/lit';folder.mkdir(parents=True,exist_ok=True)
    pin=folder/'pin.json'
    if not pin.exists():
        response=requests.get('https://api.github.com/repos/unimorph/lit/commits/master',timeout=60)
        response.raise_for_status();write(pin,{'revision':response.json()['sha']})
    revision=json.loads(pin.read_text())['revision']
    files=[]
    for name in ['lit','README.md']:
        item=fetch(f'https://raw.githubusercontent.com/unimorph/lit/{revision}/{name}',folder/name)
        item['file']=name;files.append(item)
    write(folder/'receipt.json',{'resource':'lit','revision':revision,'files':files,'license_status':'CC BY-SA 3.0; upstream README states Wikipedia source; descriptive paradigms, not normative'})
    recipe=json.loads((ROOT/'config/european-expansion/morphology/lt.json').read_text())
    prepare_lexical(recipe,base)
    source=base/(args.run_id+'-source')/'lt';source.mkdir(parents=True,exist_ok=True)
    write(source/'profile.json',json.loads((ROOT/'config/languages/lt.json').read_text()))
    prepare_expansion('lt',args.run_id,args.run_id+'-source')
    settings=ROOT/'la_output/resources/european/lt/live-parser-settings.json'
    if settings.exists():
        output=base/args.run_id/'lt'
        profile=json.loads((output/'profile.json').read_text())
        profile.update(parser_backend='stanza',parser='stanza-lt-alksnis',parser_settings=json.loads(settings.read_text()))
        write(output/'live-profile.json',profile)


if __name__=='__main__': main()
