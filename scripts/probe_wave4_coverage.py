"""Measure native training applicability with the shared parser/pack/checker.

This is CPU coverage evidence, not a claim of independent grammatical precision.
"""
import argparse,json,hashlib,time
from collections import Counter,defaultdict
from pathlib import Path
from dala.profiles import load_profile,resource
from dala.parsing import load_parser
from dala.pair_pipeline import load_adapter
from dala.conllu_source import snapshots,source_records
from dala.morphology_check import MorphologyCheck
from dala.edits import apply_edits
from dala.coverage_v2 import taxonomy,configured_families
from scripts.dala_v2 import write,file_hash
from dala.wave4_gate import code_identity

def probe(language,output,live=False,profile=None,max_sentences=None,shards=1,shard_index=0):
    if shards<1 or not 0<=shard_index<shards:raise ValueError('Invalid shard')
    code_sha256=code_identity(Path(__file__).resolve().parents[1])
    p=load_profile(profile or language);p['parser_threads']=1
    if p['language'] != language:raise ValueError('Probe profile language mismatch')
    if live and p.get('parser_backend')!='bounded_native':
        settings=resource(p,'resource_directory')/'live-parser-settings.json'
        p.update(parser_backend='stanza',parser='stanza-'+language,parser_settings=json.load(open(settings)))
    adapter=load_adapter(p);book=adapter.load_rulebook(resource(p,'rulebook'));rules={r['id']:r for r in book['rules']};parser=load_parser(p);checker=MorphologyCheck(p,adapter=adapter)
    support=defaultdict(set);forms=defaultdict(set);examples=defaultdict(list);counts=Counter();start=time.time();last_progress=start
    rule_support=defaultdict(set);rule_forms=defaultdict(set)
    def inputs():
        if p['sources']['adapter']=='conllu':
            for src,files,_ in snapshots(resource(p,'sources_config')):
                if src['language']!=language:raise ValueError('Foreign source')
                yield from source_records(files['data'],src)
        else:
            if not live:raise ValueError('Unannotated source requires live parser')
            from dala.pair_pipeline import source_functions
            snap,documents=source_functions(p)
            for document in documents(snap(resource(p,'sources_config'))):
                if document['language']!=language:raise ValueError('Foreign source')
                for text,_ in adapter.paragraphs(document):yield dict(text=text)
    try:
            for record_index,rec in enumerate(inputs()):
                if record_index % shards != shard_index:continue
                if max_sentences and counts['sentences']>=max_sentences:break
                counts['input_records']+=1;doc=parser(rec['text'])
                if doc is None:counts['parse_rejected']+=1;continue
                for sent in doc.sents:
                    if max_sentences and counts['sentences']>=max_sentences:break
                    counts['sentences']+=1
                    now=time.time()
                    if now-last_progress>=60:
                        write(output.with_name(output.stem+'-progress.json'),dict(language=language,parser='live' if live else 'annotated',seconds=now-start,counts=dict(counts),families={f:len(v) for f,v in support.items()}))
                        last_progress=now
                    why=adapter.sentence_rejection(sent,set())
                    if why:counts['source_rejected:'+why]+=1;continue
                    counts['eligible_sentences']+=1
                    for e in adapter.candidates(sent,book):
                        original=sent.text;bad=apply_edits(original,[e]);record=e.record();record.update(corrupted_start=e.start,corrupted_end=e.start+len(e.replacement));evidence,why=checker.screen(original,bad,[record])
                        if why:counts['edit_rejected:'+why]+=1;continue
                        family=taxonomy(record,rules)['family'];key=hashlib.sha256(original.encode()).hexdigest();support[family].add(key);forms[family].add(e.original.lower());counts['screened_edits']+=1
                        rule_support[e.rule_id].add(key);rule_forms[e.rule_id].add(e.original.lower())
                        if len(examples[family])<5:examples[family].append(dict(original=original,corrupted=bad,edit=record,evidence=evidence))
    finally:checker.close()
    report=dict(language=language,parser='live' if live else 'annotated',rulebook_sha256=file_hash(resource(p,'rulebook')),profile_sha256=file_hash(Path(p['_path'])),source_manifest_sha256=file_hash(resource(p,'sources_config')),seconds=time.time()-start,counts=dict(counts),configured_families=configured_families(book),families={f:dict(unique_sentences=len(support[f]),unique_original_forms=len(forms[f]),examples=examples[f]) for f in configured_families(book)},quality='CPU rule/dictionary screened; no GPU audit or human linguistic validation',negative_probes_passed=False)
    report['code_sha256']=code_sha256
    report['shard']=dict(count=shards,index=shard_index)
    for family in report['families']:
        report['families'][family]['original_forms']=sorted(forms[family])
        if shards>1:report['families'][family]['sentence_hashes']=sorted(support[family])
    report['context_rejections']=dict(getattr(adapter,'context_diagnostics',{}))
    report['rules']={rid:dict(unique_sentences=len(rule_support[rid]),unique_original_forms=len(rule_forms[rid]),operator=r['operator'],evidence_kind=r.get('evidence_kind')) for rid,r in rules.items()}
    if shards>1:
        for rid in report['rules']:
            report['rules'][rid].update(sentence_hashes=sorted(rule_support[rid]),original_forms=sorted(rule_forms[rid]))
    write(output,report);print(language,report['parser'],dict(counts),flush=True)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--language',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--live',action='store_true');p.add_argument('--profile',type=Path);p.add_argument('--max-sentences',type=int);p.add_argument('--shards',type=int,default=1);p.add_argument('--shard-index',type=int,default=0);a=p.parse_args();probe(a.language,a.output,a.live,a.profile,a.max_sentences,a.shards,a.shard_index)
if __name__=='__main__':main()
