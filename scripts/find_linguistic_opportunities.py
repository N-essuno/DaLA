"""Select existing parents containing language-owned rare-rule opportunities.

This is lexical source retrieval, not grammatical validation. Reuse dala_v2
for parsing, licensing, composition and later screening. No split is changed.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
from scripts.dala_v2 import entries,parents,book_for,check_sources,source_exclusions,read_json,write,file_hash
from dala.coverage_v2 import digest, evaluation_view
import hashlib


def opportunity(rule,text,words=None):
    if words is None:words=re.findall(r"[^\W\d_]+",text.lower())
    tokens=set(words)
    if rule.get('context')=='article_elision':
        return any(("l'"+w) in text.lower() or ('l’'+w) in text.lower() for w in rule['head_lemmas'])
    if rule.get('context')=='phrase_boundary':
        return any(any(words[i:i+len(phrase.split())]==phrase.split() for i in range(len(words)-len(phrase.split())+1)) for phrase in rule['mappings'])
    if rule.get('context')=='finite_negation_swap':
        return len(words)>2 and words[0] in rule['subjects'] and words[2] in rule['negators']
    if rule.get('context')=='relative_object_marker':
        return any(words[i] in rule['markers'] and words[i+1] in rule['relative_forms'] for i in range(len(words)-1))
    forms=rule.get('_opportunity_forms')
    if forms is None:
        forms=set(rule.get('mappings',{})) | set(rule.get('mapping',{}))
        if rule.get('correct'):forms.add(rule['correct'])
        for branch in rule.get('branches',[]):forms.update(branch.get('mapping',{}))
        rule['_opportunity_forms']=forms
    if not forms.intersection(tokens):
        suffixes=[b.get('when',{}).get('suffix') for b in rule.get('branches',[])]
        if not (rule.get('operator')=='suffix' and any(w.endswith(x) for x in suffixes if x for w in tokens)):return False
    if rule.get('context')=='subordinate_mood':
        return any(any(words[i:i+len(phrase)]==phrase for i in range(len(words)-len(phrase)+1)) for phrase in rule['marker_phrases'])
    if rule.get('context') in {'verb_governed_case','governed_determiner_case'} and not tokens.intersection(rule.get('controller_forms',[])):return False
    if rule.get('controllers') and not tokens.intersection(rule['controllers']):return False
    if rule.get('context')=='article_onset' and not tokens.intersection(rule['following_words']):return False
    return True


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--inventory',type=Path,required=True);cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--languages',nargs='+');cli.add_argument('--scan-limit',type=int,default=50000)
    cli.add_argument('--per-rule',type=int,default=40)
    cli.add_argument('--families',nargs='+',help='Restrict retrieval to these linguistic families')
    cli.add_argument('--all-grammar',action='store_true',help='Retrieve existing grammar families as well as new rules')
    cli.add_argument('--include-lexical-spelling',action='store_true',help='Also retrieve exact new lexical spelling sources; does not change licensing or split membership')
    args=cli.parse_args()
    if args.output.exists():raise ValueError('Use a fresh opportunity directory')
    if args.scan_limit<1 or args.per_rule<1:raise ValueError('Positive limits required')
    args.output.mkdir(parents=True)
    snapshot=read_json(args.inventory);selected=[];reports=[]
    for entry in entries(args.inventory,args.languages):
        check_sources(entry);book=book_for(entry,candidate=True);excluded=source_exclusions(entry)
        rules=[r for r in book['rules'] if r.get('active',True) and (r.get('family')!='spelling' or (args.include_lexical_spelling and r.get('operator')=='observed_nonword')) and
               (args.all_grammar or '_v2_' in r['id'] or r.get('family') in {'verb_person_agreement','verb_number_agreement','pronoun_case'})]
        if args.families:rules=[r for r in rules if r.get('family') in args.families]
        if not rules:raise ValueError('No matching retrieval rules for '+entry['language'])
        # No guessed language strings or cross-language morphology.
        counts={};paths={};hashes={}
        for split in ['train','validation','test']:
            path=args.output/entry['language']/(split+'.jsonl');path.parent.mkdir(parents=True,exist_ok=True)
            support=Counter();seen=set();scanned=kept=0
            with path.open('w') as f:
                for parent in parents(entry,split):
                    if scanned>=args.scan_limit:break
                    scanned+=1;text=parent['original'];key=digest([parent['document_id'],text])
                    if split!='train' and evaluation_view(parent['document_id'],split)!='challenge':continue
                    if key in seen or hashlib.sha256(text.encode()).hexdigest() in excluded:continue
                    seen.add(key)
                    words=re.findall(r'[^\W\d_]+',text.lower())
                    matches=[r['id'] for r in rules if support[r['id']]<args.per_rule and opportunity(r,text,words)]
                    if not matches:continue
                    f.write(json.dumps(parent,ensure_ascii=False)+'\n');kept+=1;support.update(matches)
                    if all(support[r['id']]>=args.per_rule for r in rules):break
            counts[split]=dict(scanned=scanned,selected=kept,textual_opportunities=dict(support))
            paths[split]=str(path.resolve());hashes[split]=file_hash(path)
        selected.append(dict(entry,paths=paths,file_sha256=hashes,input_adapter='canonical'))
        reports.append(dict(language=entry['language'],splits=counts,rules=[r['id'] for r in rules]))
        print(entry['language'],{s:x['selected'] for s,x in counts.items()},flush=True)
    snapshot['languages']=selected;snapshot['opportunity_parent_inventory_sha256']=file_hash(args.inventory)
    snapshot['source_retrieval']='train_and_fixed_challenge_lexical_opportunities_not_grammatical_validation'
    write(args.output/'inventory.json',snapshot)
    write(args.output/'retrieval.json',dict(status='unparsed_opportunities_not_accepted',reports=reports,
         parent_inventory_sha256=file_hash(args.inventory),script_sha256=file_hash(__file__),scan_limit=args.scan_limit,per_rule=args.per_rule,families=args.families))

if __name__=='__main__':main()
