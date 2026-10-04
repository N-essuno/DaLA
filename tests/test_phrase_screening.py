import unittest
from types import SimpleNamespace
from dala.morphology_check import MorphologyCheck,recognized_source_span

class PhraseScreeningTests(unittest.TestCase):
    def checker(self):
        c=MorphologyCheck.__new__(MorphologyCheck)
        c.adapter=SimpleNamespace(language='nb',recognized=lambda word:word in {'kommer','ikke','i','går'})
        c.source_checker=None
        return c

    def test_licensed_grammar_phrase_is_checked_word_by_word(self):
        edit=dict(rule_id='nb_order',corruption_type='finite_verb_placement',original='kommer ikke',replacement='ikke kommer',corrupted_start=4,corrupted_end=15)
        evidence,reason=self.checker().screen('Jeg kommer ikke.','Jeg ikke kommer.',[edit])
        self.assertIsNone(reason)
        self.assertTrue(evidence['lexical_checks'][0]['original_recognized'])
        edit['original']='kommer xxx'
        self.assertEqual(self.checker().screen('','',[edit])[1],'dictionary_unrecognized_original')

    def test_nonword_guard_still_rejects_real_word_spelling(self):
        edit=dict(rule_id='spell',corruption_type='spelling',original='kommer',replacement='ikke',corrupted_start=0,corrupted_end=4)
        self.assertEqual(self.checker().screen('','',[edit])[1],'dictionary_recognizes_replacement')
        self.assertFalse(recognized_source_span(lambda word:True,''))


class SelectedGrammarTests(unittest.TestCase):
    def test_only_reviewed_grammar_can_use_constraint_evidence(self):
        from dala.additional_v2 import SelectedGrammarCheck
        class Checker:
            software={}
            def screen(self,a,b,edits,names):
                if a=='bad source':return None,'checker_source_error'
                return ({'ok':True},None) if not edits else (None,'checker_missed_edit')
        checker=SelectedGrammarCheck(Checker(),['possessive'])
        edit=dict(rule_id='possessive',corruption_type='possessive_agreement')
        evidence,reason=checker.screen('clean','bad',[edit])
        self.assertIsNone(reason)
        self.assertEqual(evidence['generator_only_rule_ids'],['possessive'])
        self.assertEqual(checker.screen('bad source','bad',[edit])[1],'checker_source_error')
        self.assertEqual(checker.screen('clean','bad',[dict(edit,rule_id='other')])[1],'checker_missed_edit')
        self.assertEqual(checker.screen('clean','bad',[dict(edit,corruption_type='spelling')])[1],'checker_missed_edit')
        self.assertEqual(checker.screen('clean','bad',[edit,dict(edit,rule_id='other')])[1],'checker_missed_edit')

class SharedWorkerAdapterTests(unittest.TestCase):
    def test_checker_reuses_only_explicit_worker_adapter(self):
        from unittest.mock import patch
        adapter=SimpleNamespace(language='nb')
        with patch('dala.morphology_check.load_adapter') as loader:
            c=MorphologyCheck({'language':'nb','checker':{}},adapter=adapter)
            self.assertIs(c.adapter,adapter)
            loader.assert_not_called()
            c.close()
