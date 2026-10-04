"""Retrieve exact same-source opportunities for explicitly requested families.

This is string/pattern retrieval, never linguistic acceptance or new text.
"""
import argparse,collections,importlib,json,re
from pathlib import Path
from scripts.run_additional_v2 import source_documents
from scripts.dala_v2 import read_json,write
from dala.coverage_v2 import digest,evaluation_view,spelling_mechanism
from dala.pair_pipeline import split_for
from dala.curation import paragraphs as default_paragraphs
from dala.character_operations import replacements
from dala.common_pile import sha256_file
from dala.literal_phrases import phrase_pattern


def native_retrieval_groups(language,book,manifest,families):
    """Use source-owned retrieval phrases, not cross-language grammatical guesses."""
    groups=[]
    active={'grammar.'+r['family'] for r in book['rules'] if r.get('active',True)}
    for source in manifest['sources']:
        for group in source.get('preparation',{}).get('retrieval_groups',[]):
            family='grammar.'+group['family'].removeprefix('grammar.')
            if family not in families or family not in active:continue
            if group.get('language')!=language or not group.get('source'):
                raise ValueError('Retrieval phrases require matching native provenance')
            groups.append((family,phrase_pattern(group['any_phrases']),
                phrase_pattern(group['required_any_phrases']) if group.get('required_any_phrases') else None))
    for rule in book['rules']:
        family='grammar.'+rule['family']
        if family not in families or not rule.get('active',True):continue
        if rule.get('context')=='personal_object_marker':
            if rule.get('language')!=language or not rule.get('sources'):
                raise ValueError('Foreign or unsourced object rule')
            groups.append((family,phrase_pattern([p+' '+m for p in rule['pronouns'] for m in rule['markers']]),None))
        elif rule.get('context')=='auxiliary_complement_mapping':
            if rule.get('language')!=language or not rule.get('sources'):
                raise ValueError('Foreign or unsourced auxiliary rule')
            phrases=[(word+' '+aux if rule['auxiliary_position']=='after' else aux+' '+word)
                     for word in rule['mappings'] for aux in rule['auxiliary_forms']]
            groups.append((family,phrase_pattern(phrases),None))
    return groups


def retrieve(language,inventory,output,families,lexical_screen=False):
    output.mkdir(parents=True,exist_ok=False)
    entry=next(e for e in read_json(inventory)['languages'] if e['language']==language)
    book=read_json(entry['rulebook_path']);words=collections.defaultdict(set);generators=[]
    for rule in book['rules']:
        if rule['operator']=='observed_nonword':
            family='spelling.'+spelling_mechanism(rule['correct'],rule['incorrect'])
            if family in families:words[rule['correct'].lower()].add(family)
        elif rule['operator']=='character_edit' and 'spelling.'+rule['operation'] in families:
            if rule['operation']!='delete_doubled_consonant':
                raise ValueError('Only bounded double-consonant generator retrieval is supported')
            generators.append(rule)
    native_groups=native_retrieval_groups(language,book,read_json(entry['profile']['sources_config']),families)
    if not words and not generators and not native_groups:raise ValueError('No matching native rule evidence')
    word_pattern=re.compile(r'(?<!\w)(?:'+'|'.join(re.escape(w) for w in sorted(words))+r')(?!\w)',re.I) if words else None
    doubled=re.compile(r'\b\w*(\w)\1\w*\b',re.I)
    screened_adapter=None
    if lexical_screen:
        from dala.pair_pipeline import load_adapter
        screened_adapter=load_adapter(entry['profile'])
        screened_adapter.load_rulebook(Path(entry['rulebook_path']))
    def hits(text):
        result={family for family,any_pattern,required in native_groups
                if any_pattern.search(text) and (required is None or required.search(text))}
        if word_pattern:
            for m in word_pattern.finditer(text):result.update(words[m.group().lower()])
        if generators:
            for m in doubled.finditer(text):
                for rule in generators:
                    proposals=replacements(m.group(),rule)
                    if proposals and (not screened_adapter or
                        (screened_adapter.recognized(m.group().lower()) and any(
                            not screened_adapter.spelling_replacement_recognized(p) for p in proposals))):
                        result.add('spelling.'+rule['operation'])
        return result
    module,name=entry['profile']['adapter'].split(':');cls=getattr(importlib.import_module(module),name)
    adapter=cls.__new__(cls);adapter.profile=entry['profile'];adapter.boilerplate=re.compile(r'(?!)')
    paragraphs=getattr(adapter,'paragraphs',default_paragraphs);groups=collections.defaultdict(list);seen=set();counts=collections.Counter();scanned=0
    for doc in source_documents(entry):
        scanned+=1
        if not hits(doc['text']):continue
        for text,offset in paragraphs(doc):
            found=hits(text)
            if not found:continue
            start=doc.get('_chunk_start',0)+offset;key=digest([doc['document_id'],'coverage-paragraph',start,len(text)])
            if key in seen:continue
            seen.add(key);assert doc['text'][offset:offset+len(text)]==text
            split=doc.get('split') or split_for(doc['document_id'],4242,entry['profile'].get('splits'))
            scope=split+'/'+evaluation_view(doc['document_id'],split)
            for family in found:counts[scope+'|'+family]+=1
            groups[scope].append(dict(doc,text=text,_chunk_start=start,_task_key=key))
    path=output/'priority.jsonl'
    with path.open('w') as f:
        for scope in sorted(groups,key=lambda s:(s.startswith('train/'),s)):
            for row in groups[scope]:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    report=dict(language=language,inventory_sha256=sha256_file(inventory),rulebook_sha256=sha256_file(entry['rulebook_path']),families=sorted(families),lexical_screen=lexical_screen,chunks_scanned=scanned,paragraphs=len(seen),matching_paragraphs_by_scope_family=dict(counts),priority_sha256=sha256_file(path),scope='Exhaustive same-source pattern opportunities; optional word-level native dictionary/nonword veto, not sentence eligibility. IDs, split assignments and offsets preserved.')
    write(output/'retrieval.json',report);print(report,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--language',required=True);p.add_argument('--inventory',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--families',nargs='+',required=True);p.add_argument('--lexical-screen',action='store_true');a=p.parse_args();retrieve(a.language,a.inventory,a.output,set(a.families),a.lexical_screen)


if __name__=='__main__':main()
