"""Opt-in third-person syncretism guards, not linguistic precision estimates."""
import unittest
from dala.language_packs.morphology import MorphologyPack


class SyncreticPersonTests(unittest.TestCase):
    def setup_case(self, number='Sing', verb_number='', subject_case='Nom'):
        import spacy
        from spacy.tokens import Doc
        doc=Doc(spacy.blank('xx').vocab,words=['subject','works'],heads=[1,1],deps=['nsubj','ROOT'],pos=['NOUN','VERB'],
                morphs=[f'Number={number}|Case={subject_case}','Person=3|Mood=Ind|VerbForm=Fin'+('|'+'Number='+verb_number if verb_number else '')],lemmas=['subject','work'])
        pack=MorphologyPack.__new__(MorphologyPack);pack.profile={};pack.analyses={('subject','NOUN'):[dict(features=dict(Number=number,Case=subject_case))]}
        rule=dict(id='test-person',context='nominal_subject_person',family='verb_person_agreement',feature='Person',pos=['VERB'],
                  recover_syncretic_third_person_number=True,subject_policy=dict(pos=['NOUN'],allow_nominal_case=['Nom'],
                  reject_dependents=['case','conj','cc','nummod','nmod','acl'],reject_clause_dependents=['expl','csubj']))
        pair=dict(before=dict(Person='3',Mood='Ind',VerbForm='Fin'),after=dict(Person='1',Number=number,Mood='Ind',VerbForm='Fin'))
        return pack,doc,rule,pair

    def test_opt_in_recovers_number_only_from_clear_nominal_subject(self):
        for number in ('Sing','Plur'):
            pack,doc,rule,pair=self.setup_case(number)
            self.assertIsNone(pack.context_rejection(doc[1],rule,pair))
            edit=pack.edit(doc[:],doc[1],'different',rule)
            self.assertIn(0,edit.protected_tokens)
            del rule['recover_syncretic_third_person_number']
            self.assertEqual(pack.context_rejection(doc[1],rule,pair),'nominal_person_number')

    def test_rejects_number_change_and_missing_lexical_support(self):
        pack,doc,rule,pair=self.setup_case()
        pair['after']['Number']='Plur'
        self.assertIsNotNone(pack.context_rejection(doc[1],rule,pair))
        pair['after']['Number']='Sing';pack.analyses={}
        self.assertIsNotNone(pack.context_rejection(doc[1],rule,pair))
        pack.analyses={('subject','NOUN'):[dict(features=dict(Number='Sing')),dict(features=dict(Number='Plur'))]}
        self.assertIsNotNone(pack.context_rejection(doc[1],rule,pair))

    def test_missing_case_and_nonfinite_source_do_not_qualify(self):
        pack,doc,rule,pair=self.setup_case(subject_case='Acc')
        self.assertIsNotNone(pack.context_rejection(doc[1],rule,pair))
        pack,doc,rule,pair=self.setup_case();doc[1].set_morph('Person=3|Mood=Ind|VerbForm=Inf')
        self.assertIsNotNone(pack.context_rejection(doc[1],rule,pair))

    def test_lexical_source_number_must_match_recovered_number(self):
        pack,doc,rule,pair=self.setup_case()
        pair['before']['Number']='Sing'
        self.assertIsNone(pack.context_rejection(doc[1],rule,pair))
        pair['before']['Number']='Plur'
        self.assertIsNotNone(pack.context_rejection(doc[1],rule,pair))

    def test_no_new_number_corruption_license(self):
        pack,doc,rule,pair=self.setup_case();rule.update(context='nominal_subject_number',feature='Number')
        self.assertIsNotNone(pack.context_rejection(doc[1],rule,pair))

if __name__=='__main__':unittest.main()
