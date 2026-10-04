"""Scheduling and fail-closed resume tests, independent of linguistic quality."""
import tempfile
import threading
import unittest
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from scripts.run_additional_v2 import bounded_results, check_resume_identity
from scripts.dala_v2 import write,read_json

class SchedulingTests(unittest.TestCase):
    def test_slow_first_task_does_not_block_results_or_refill(self):
        release=threading.Event();third=threading.Event()
        def run(x):
            if x==0:release.wait(3)
            if x==2:third.set()
            return x
        with ThreadPoolExecutor(2) as pool:
            results=bounded_results(pool,run,range(4),2)
            try:
                self.assertEqual(next(results),1)
                self.assertEqual(next(results),2)
                self.assertTrue(third.is_set())
            finally:release.set()
            self.assertEqual(sorted(results),[0,3])

    def test_stop_drains_submitted_work_without_consuming_all_input(self):
        stopped=False;consumed=[]
        def items():
            for x in range(100):consumed.append(x);yield x
        with ThreadPoolExecutor(2) as pool:
            results=bounded_results(pool,lambda x:x,items(),2,lambda:stopped)
            first=next(results);stopped=True
            remaining=list(results)
        self.assertEqual(sorted([first]+remaining),consumed)
        self.assertEqual(len(consumed),2)

    def test_runner_migration_does_not_allow_input_or_code_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'identity.json';old=dict(runner_sha256='old',code={'x':'unchanged'},language='nl');write(path,old)
            new=dict(old,runner_sha256='new')
            with self.assertRaises(ValueError):check_resume_identity(path,new)
            with self.assertRaises(ValueError):check_resume_identity(path,dict(new,code={'x':'changed'}),'old')
            check_resume_identity(path,new,'old')
            self.assertEqual(read_json(path),old)
            self.assertTrue((path.parent/'runner-migration-old.json').exists())

    def test_prioritize_train_preserves_documents_and_splits(self):
        from unittest.mock import patch
        from scripts.run_additional_v2 import prioritized_documents
        docs=[dict(document_id='a',split='test'),dict(document_id='b',split='train'),dict(document_id='c',split='validation')]
        with patch('scripts.run_additional_v2.source_documents',side_effect=lambda e:iter(docs)):
            rows=list(prioritized_documents({'profile':{}},'train'))
        self.assertEqual(rows,[docs[1],docs[0],docs[2]])

    def test_exact_migration_rejects_unreviewed_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'identity.json';manifest=Path(tmp)/'migration.json'
            old=dict(runner_sha256='old',code={'x':'a'});new=dict(runner_sha256='new',code={'x':'b'})
            write(path,old);write(manifest,dict(previous=old,current=new))
            check_resume_identity(path,new,migration=manifest)
            with self.assertRaises(ValueError):check_resume_identity(path,dict(new,code={'x':'c'}),migration=manifest)

    def test_targeted_replay_preserves_source_and_deduplicates_traversal(self):
        from unittest.mock import patch
        from scripts.run_additional_v2 import with_priority_documents
        import json
        docs=[dict(document_id='a',_task_key='one',split='test',text='original'),dict(document_id='b',_task_key='two',split='train',text='other')]
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'priority.jsonl';path.write_text(json.dumps(docs[0])+'\n'+json.dumps(docs[0])+'\n')
            with patch('scripts.run_additional_v2.prioritized_documents',return_value=iter(docs)):
                result=list(with_priority_documents({},path))
        self.assertEqual(len(result),2)
        self.assertEqual(result[0]['document_id'],'a')
        self.assertEqual(result[0]['split'],'test')
        self.assertEqual(result[0]['text'],'original')
        self.assertNotEqual(result[0]['_task_key'],'one')
        self.assertEqual(result[1],docs[1])

    def test_single_load_still_checks_pinned_rulebook(self):
        from unittest.mock import Mock
        from scripts.run_additional_v2 import load_worker_book
        from scripts.dala_v2 import file_hash
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'rules.json';write(path,{'language':'xx','rules':[]})
            entry={'language':'xx','profile':{'rulebook':str(path),'_path':str(Path(tmp)/'profile.json')},'candidate_rulebook_path':str(path),'candidate_rulebook_sha256':file_hash(path)}
            adapter=Mock();adapter.load_rulebook.return_value={'language':'xx','rules':[]}
            self.assertIs(load_worker_book(entry,adapter),adapter.load_rulebook.return_value)
            self.assertEqual(adapter.load_rulebook.call_count,1)
            write(path,{'language':'wrong'})
            with self.assertRaises(ValueError):load_worker_book(entry,adapter)
