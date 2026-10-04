"""Compile exact observed Lithuanian nonword mappings into existing rulebook."""
import argparse
import gzip
import json
from pathlib import Path
from dala.common_pile import sha256_file
from dala.language_packs.morphology import MorphologyPack
from dala.profiles import load_profile
from scripts.prepare_european_pilots import ROOT, write


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile',default=str(ROOT/'la_output/resources/lithuanian-extension/production/lt/profile.json'))
    parser.add_argument('--output',type=Path,default=ROOT/'la_output/resources/lithuanian-extension/production-observed/lt')
    args=parser.parse_args()
    profile=load_profile(args.profile);pack=MorphologyPack(profile);book=pack.load_rulebook(profile['rulebook'])
    evidence_path=ROOT/'config/lithuanian-observed-spelling.json'
    evidence=json.loads(evidence_path.read_text())
    if evidence['language']!=profile['language'] or profile['language']!='lt':raise ValueError('Language mismatch')
    accepted=[];rejected=[]
    for item in evidence['pairs']:
        a,b=item['correct'],item['incorrect']
        if not a.isalpha() or not b.isalpha() or a==b:raise ValueError('Not an exact alphabetic spelling substitution')
        if not pack.recognized(a) or pack.recognized(b):
            rejected.append(dict(item,reason='original_unrecognized_or_replacement_recognized'));continue
        accepted.append(item)
    if args.output.exists():raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    book['sources']['lt_observed_spelling']={'language':'lt','evidence':evidence,'evidence_sha256':sha256_file(evidence_path)}
    for i,item in enumerate(accepted,1):
        book['rules'].append(dict(id=f'lt_observed_spelling_{i:03}',language='lt',family='spelling',operator='observed_nonword',pos=['NOUN','ADJ','VERB','AUX','ADV','DET','PRON'],mappings={item['correct']:[item['incorrect']]},requires_lexical_screen=True,sources=['lt_observed_spelling'],evidence_kind='published_observed_student_error_exact_nonword',audit_status='agent_provisional_not_native_validated',active=True))
    with gzip.GzipFile(filename=str(args.output/'rules.json.gz'),mode='wb',mtime=0) as f:f.write(json.dumps(book,ensure_ascii=False).encode())
    profile.pop('_path',None);profile['rulebook']=str(args.output/'rules.json.gz')
    profile['selection']['operator_priority']={'observed_nonword':-1}
    write(args.output/'profile.json',profile)
    write(args.output/'observed-spelling-receipt.json',dict(language='lt',evidence_sha256=sha256_file(evidence_path),accepted=accepted,rejected=rejected,rulebook_sha256=sha256_file(args.output/'rules.json.gz')))
    print(json.dumps({'accepted':len(accepted),'rejected':len(rejected),'profile':str(args.output/'profile.json')}),flush=True)


if __name__=='__main__':main()
