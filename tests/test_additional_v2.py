"""Release-identity regressions; fixtures are not linguistic judgments."""
import json
from pathlib import Path
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from dala.additional_v2 import PriorIndex, normalized, pair_key, text_key, screen_pair
from test_coverage_v2 import fixture


class PriorIndexTests(unittest.TestCase):
    def test_normalization_preserves_linguistic_differences(self):
        self.assertEqual(text_key(' cafe\u0301\nhere '),text_key('café here'))
        for other in ('Cafe here','cafe here','café here.','CAFÉ here'):
            self.assertNotEqual(text_key(other),text_key('café here'))

    def test_actual_pairs_clean_union_and_concurrent_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'prior.sqlite';index=PriorIndex(path,True)
            index.add_row('The cat sleeps.','The cat sleep.','train',document='doc')
            index.add_row('Another sentence.','Another sentence.','train',clean=True)
            index.add_row('Badly spelt sentnce.','Badly spelt sentnce.','test',paired=False)
            index.db.commit();index.close()
            def read(_):
                reader=PriorIndex(path)
                self.assertTrue(reader.has_pair('The  cat sleeps.','The cat sleep.'))
                self.assertFalse(reader.has_pair('The cat sleeps.','The cat sleps.'))
                self.assertFalse(reader.has_clean('The cat sleeps.'))
                self.assertTrue(reader.has_clean('Another sentence.'))
                self.assertTrue(reader.conflict('New source.','New sorce.','doc','test'))
                self.assertTrue(reader.conflict('Badly spelt sentnce.','Badly spelt sentence.','newdoc','train'))
                with self.assertRaises(Exception):reader.db.execute("insert into pairs values('not-allowed')")
                reader.close();return True
            with ThreadPoolExecutor(8) as pool:self.assertTrue(all(pool.map(read,range(32))))

    def test_isolated_and_combined_screening(self):
        p=fixture(0,2);p.pop('screening_v2')
        class Checker:
            software={'name':'test-only'}
            def __init__(self):self.calls=[]
            def screen(self,a,b,edits,named):self.calls.append((a,b,edits));return {'test_only':True},None
        checker=Checker();self.assertIsNone(screen_pair(p,checker));self.assertEqual(len(checker.calls),3)
        self.assertEqual([len(c[2]) for c in checker.calls],[1,1,2])
        self.assertEqual(p['screening_v2']['status'],'pass')

if __name__=='__main__':unittest.main()

class AdditionalSelectionTests(unittest.TestCase):
    def test_reused_originals_do_not_force_duplicate_controls(self):
        from dala.additional_release_v2 import select_controls
        from test_coverage_v2 import audited
        p=fixture(0,1);q=fixture(1,1)
        q.update(original=p['original'],corrupted=p['original'].replace('word','wrdo',1))
        q['edits'][0]['replacement']='wrdo';q=audited(q)
        with tempfile.TemporaryDirectory() as tmp:
            index=PriorIndex(Path(tmp)/'prior.sqlite',True)
            cs=select_controls([p,q],[],index)
            self.assertEqual(len(cs['train']),1)
            index.add_row(p['original'],p['original'],'train',clean=True)
            self.assertEqual(len(select_controls([p,q],[],index)['train']),0)
            index.close()

    def test_selector_allows_new_variants_of_one_original(self):
        from dala.coverage_v2 import allocation
        from dala.selection_v2 import select_group
        from test_coverage_v2 import audited
        pairs=[];i=0
        for k,n in allocation(320).items():
            for _ in range(n):pairs.append(fixture(i,k));i+=1
        p,q=pairs[:2]
        q.update(original=p['original'],corrupted=p['original'].replace('word','wrdo',1))
        q['edits'][0]['replacement']='wrdo';pairs[1]=audited(q)
        selected,report=select_group(pairs,320,additional=True,time_limit=30)
        self.assertEqual(len(selected),320)
        self.assertEqual(len({p['original'] for p in selected}),319)

    def test_export_zero_controls_and_independent_validation(self):
        from argparse import Namespace
        from dala.coverage_v2 import allocation,evaluation_view,policy
        from dala.composition_v2 import validate_structure
        from dala.additional_release_v2 import export_additional,validate_additional_export
        from scripts.dala_v2 import file_hash,rows
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=[];i=0;index=PriorIndex(root/'prior.sqlite',True)
            for split,view in [('train','representative'),('validation','representative'),('validation','challenge'),('test','representative'),('test','challenge')]:
                for k,n in allocation(320).items():
                    for _ in range(n):
                        doc=f'doc{i}'
                        while evaluation_view(doc,split)!=view:doc+='x'
                        pair=fixture(i,k,split,doc);data.append(pair);i+=1
                        index.add_row(pair['original'],pair['original'],split,clean=True,document=doc)
            index.db.commit();index.close()
            prior=dict(path=str(root/'prior.sqlite'),sha256=file_hash(root/'prior.sqlite'))
            inp=root/'selected.jsonl';inp.write_text(''.join(json.dumps(p)+'\n' for p in data))
            inv=root/'inventory.json';inv.write_text('{}')
            entry=dict(profile=dict(prompts=dict(acceptability='Accept?',correction='Correct.')),prior_release=prior)
            with patch('scripts.dala_v2.entries',return_value=[entry]),patch('scripts.dala_v2.check_sources'),patch('scripts.dala_v2.book_for',return_value={'rules':[]}),patch('dala.additional_release_v2.validate_rule_edits',side_effect=lambda p,b:validate_structure(p)):
                export_additional(Namespace(input=inp,inventory=inv,output=root/'package',controls=None))
                result=validate_additional_export(root/'package')
            self.assertEqual(result['unique_clean_controls'],0)
            self.assertEqual(result['additional_pairs'],1600)
            for f in (root/'package/data').rglob('*.gz'):
                self.assertTrue(all(r['metadata']['variant']=='corrupted' for r in rows(f)))

class CPUPreparationTests(unittest.TestCase):
    def test_document_chunks_preserve_identity_and_offsets(self):
        from scripts.run_additional_v2 import document_chunks
        text='This is a full sentence. '*100+'\nAnother complete paragraph.'
        chunks=list(document_chunks(dict(document_id='stable',text=text),max_chars=100))
        self.assertGreater(len(chunks),1)
        for c in chunks:
            start=c['_chunk_start'];self.assertEqual(c['text'],text[start:start+len(c['text'])])
            self.assertEqual(c['document_id'],'stable')
        self.assertEqual(len({c['_task_key'] for c in chunks}),len(chunks))

    def test_generator_grammar_check_retains_spelling_rejections(self):
        from dala.additional_v2 import GeneratorGrammarCheck
        class Checker:
            software={'test_only':True}
            def screen(self,a,b,edits,named):
                return (None,'missed_spelling') if edits else ({'source':'pass'},None)
        checker=GeneratorGrammarCheck(Checker())
        self.assertIsNone(checker.screen('correct','incorrect',[{'corruption_type':'grammar'}])[1])
        self.assertEqual(checker.screen('correct','incorrect',[{'corruption_type':'spelling'}])[1],'missed_spelling')
        self.assertFalse(checker.software['corrupted_grammar_independently_verified'])

    def test_clean_audit_cache_and_binding_without_network(self):
        from dala.clean_audit_v2 import CleanAuditor,accepted_control
        class Response:
            def raise_for_status(self):pass
            def json(self):return {'choices':[{'message':{'content':json.dumps({'original_correct':'yes','reason':'test fixture only'})}}]}
        with tempfile.TemporaryDirectory() as tmp:
            a=CleanAuditor(Path(tmp)/'audit.sqlite','http://invalid','test','pinned-test')
            p=dict(language='en',original='A test sentence.',screening_clean_v2=dict(status='pass',text_sha256=text_key('A test sentence.')))
            with patch.object(a.session,'post',return_value=Response()) as post:
                result=a.audit(p);self.assertTrue(accepted_control(result))
                self.assertTrue(accepted_control(a.audit(p)));self.assertEqual(post.call_count,1)
            result['original']='Changed sentence.';self.assertFalse(accepted_control(result));a.close()

    def test_first_release_uses_explicit_empty_index_without_legacy_sources(self):
        from scripts.prepare_additional_v2 import build_one
        with tempfile.TemporaryDirectory() as tmp, patch('scripts.prepare_additional_v2.published_files',return_value=[]), patch('scripts.prepare_additional_v2.check_sources') as check:
            entry=dict(language='sq',prior_release_policy='none_first_release_v2')
            language,receipt=build_one((entry,Path(tmp)))
            self.assertEqual(language,'sq');self.assertTrue(all(n==0 for n in receipt['counts'].values()))
            self.assertEqual(receipt['files'],{});check.assert_not_called()
            self.assertEqual(build_one((entry,Path(tmp)))[1],receipt)
            with self.assertRaises(ValueError):build_one((dict(language='sq'),Path(tmp)))

    def test_first_release_cannot_bypass_existing_published_pairs(self):
        from scripts.prepare_additional_v2 import build_one
        with tempfile.TemporaryDirectory() as tmp, patch('scripts.prepare_additional_v2.published_files',return_value=['existing']):
            with self.assertRaises(ValueError):build_one((dict(language='sq',prior_release_policy='none_first_release_v2'),Path(tmp)))
