"""Derive language-owned orthographic allomorphs without changing morphosyntax.

Only an explicit native policy supplies the final-n operation and POS scope.
The companion context veto is mandatory: these forms are not free variants.
"""
import argparse,json
from pathlib import Path
from dala.common_pile import sha256_file
from scripts.prepare_european_sources import write


def derive(rows,policy):
    if not policy.get('language') or not policy.get('source'):
        raise ValueError('Native surface policy provenance required')
    output=list(rows);dropped={}
    for row in rows:
        pos=row['pos'];features=row['features']
        if pos not in policy['pos']:continue
        if pos in {'VERB','AUX'} and features.get('VerbForm')!='Fin':continue
        if pos=='ADJ' and 'Case' not in features:continue
        forms=sorted({w.rstrip('n') for w in row['forms'] if w.endswith('n') and len(w.rstrip('n'))>=2})
        if not forms:continue
        output.append(dict(row,forms=forms,surface_context='final_n_elision_before_unlicensed_initial',surface_source=policy['source']))
        dropped.setdefault(pos,set()).update(forms)
    return output,{pos:sorted(forms) for pos,forms in dropped.items()}


def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--profile',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    profile=json.loads(a.profile.read_text());policy=profile['morphology_options']['canonical_final_n'];receipt=json.loads((a.input/'receipt.json').read_text())
    if receipt['language']!=profile['language'] or policy['language']!=profile['language']:raise ValueError('Foreign surface evidence')
    source=a.input/'lexical-analyses.json'
    if sha256_file(source)!=receipt['sha256']:raise ValueError('Native input changed')
    rows,dropped=derive(json.loads(source.read_text()),policy)
    a.output.mkdir(parents=True,exist_ok=False);write(a.output/'lexical-analyses.json',rows)
    write(a.output/'receipt.json',dict(receipt,upstream_sha256=receipt['sha256'],sha256=sha256_file(a.output/'lexical-analyses.json'),surface_policy=policy,scope='Native descriptive paradigms plus conditional final-n allomorphs; replacement-side context veto required.'))
    write(a.output/'surface-constraint.json',dict(policy,dropped_forms=dropped))
    print(profile['language'],len(rows),sum(map(len,dropped.values())),flush=True)


if __name__=='__main__':main()
