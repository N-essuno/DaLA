import json
from pathlib import Path
import unittest

from scripts.prepare_unimorph_inputs import convert, normalize_surface
from dala.rule_compiler import compile_inflections


def recipe(language):
    return json.loads(Path(f'config/european-expansion/morphology/{language}.json').read_text())


class LexicalExpansionTests(unittest.TestCase):
    def test_persian_prefix_joiner_requires_imperfective_indicative(self):
        configured=json.loads(Path('config/wave4/morphology/fa.json').read_text())
        self.assertEqual(convert('رفت','میرود','V;3;SG;PRS;IPFV',configured)['forms'],['می‌رود'])
        self.assertEqual(convert('رفت','نمیرود','V;3;SG;PRS;IPFV',configured)['forms'],['نمی‌رود'])
        self.assertEqual(convert('رفت','می‌رود','V;3;SG;PRS;IPFV',configured)['forms'],['می‌رود'])
        nominal=dict(configured,tags=dict(configured['tags'],N={'pos':'NOUN'}))
        self.assertEqual(convert('میهن','میهن','N;SG',nominal)['forms'],['میهن'])
        self.assertEqual(convert('مرد','میرد','V;3;SG;PRS;SBJV',configured)['forms'],['میرد'])

    def test_persian_lexical_mood_is_explicit_without_overwriting_other_moods(self):
        configured=json.loads(Path('config/wave4/morphology/fa.json').read_text())
        for tags, expected in [('V;3;SG;PST','Ind'),('V;3;SG;SBJV;PRS','Sub'),('V;2;SG;IMP','Imp')]:
            self.assertEqual(convert('کرد','کرد',tags,configured)['features']['Mood'],expected)
        for tags in ['V;NFIN','V.PTCP;PST']:
            self.assertNotIn('Mood',convert('کرد','کرد',tags,configured)['features'])
        self.assertFalse(convert('کرد','کرد','V;3;SG;PST;COL',configured)['generation_eligible'])

    def test_joiners_are_opt_in_and_cannot_create_spaces_or_bare_markers(self):
        from dala.lexical_resources import is_lexical_word
        self.assertFalse(is_lexical_word('می\u200cرود'))
        self.assertTrue(is_lexical_word('می\u200cرود',['\u200c']))
        for word in ['\u200cرود','می\u200c','می\u200c\u200cرود','می رود']:
            self.assertFalse(is_lexical_word(word,['\u200c']))

    def test_source_notation_removal_is_explicit_and_preserves_letters(self):
        self.assertEqual(normalize_surface('áč', {}), 'áč')
        configured={'source_notation_marks':['\u0301'], 'source_notation_evidence':['native-source-guideline']}
        self.assertEqual(normalize_surface('áč', configured), 'ač')
        self.assertEqual(normalize_surface('ўй', configured), 'ўй')
        with self.assertRaises(ValueError):normalize_surface('á', {'source_notation_marks':['\u0301']})
        with self.assertRaises(ValueError):normalize_surface('ab', {'source_notation_marks':['a'], 'source_notation_evidence':['x']})

    def test_persian_defaults_preserve_explicit_nonfinite_and_mood(self):
        from dala.feature_defaults import apply_feature_defaults
        rules=json.loads(Path('config/wave4/fa.json').read_text())['morphology_options']['annotation_feature_defaults']
        finite={'Person':'3','Number':'Sing','Tense':'Past'}
        self.assertEqual(apply_feature_defaults('VERB',finite,rules)['VerbForm'],'Fin')
        for extra in [{'VerbForm':'Part'},{'VerbForm':'Inf'},{'Mood':'Sub'}]:
            original=dict(finite,**extra)
            self.assertEqual(apply_feature_defaults('VERB',original,rules),original)
        self.assertEqual(apply_feature_defaults('NOUN',finite,rules),finite)
        self.assertNotIn('VerbForm',apply_feature_defaults('VERB',{'Number':'Sing','Tense':'Past'},rules))

    def test_personal_infinitive_remains_nonfinite(self):
        row=convert('falar','falares','V;NFIN;2;SG',recipe('pt-PT'))
        self.assertEqual(row['features']['VerbForm'],'Inf')
        self.assertEqual(row['features']['Person'],'2')

    def test_locative_and_essive_conventions_are_explicit(self):
        self.assertEqual(convert('x','x','N;ESS;SG',recipe('cs'))['features']['Case'],'Loc')
        self.assertEqual(convert('x','x','N;FRML;SG',recipe('fi'))['features']['Case'],'Ess')
        self.assertFalse(convert('x','x','N;ESS;SG',recipe('fi'))['generation_eligible'])

    def test_unknown_clitic_and_register_tags_are_veto_only(self):
        for tag in ['PRO','FORM','LGSPEC1']:
            row=convert('x','x','V;PRS;2;SG;'+tag,recipe('es'))
            self.assertFalse(row['generation_eligible'])
            self.assertIn(tag,row['unmapped_tags'])

    def test_possessors_preserved(self):
        row=convert('x','x','N;GEN;SG;PSS1P',recipe('fi'))
        self.assertEqual(row['features']['Person[psor]'],'1')
        self.assertEqual(row['features']['Number[psor]'],'Plur')

    def test_ambiguous_analysis_vetoes_replacement(self):
        rows=[dict(lemma='x',pos='NOUN',forms=[form],features={'Case':case},normative=True,generation_eligible=eligible)
              for form,case,eligible in [('aa','Nom',True),('bb','Acc',True),('bb','Acc,Nom',False)]]
        rule=compile_inflections('xx',rows,[dict(family='case',context='nominal_agreement',feature='Case',pos=['NOUN'])])[0]
        self.assertNotIn('aa',rule['mappings'])

    def test_unmapped_analysis_cannot_generate_but_still_vetoes(self):
        rows=[dict(lemma='x',pos='NOUN',forms=[form],features=feats,normative=True,generation_eligible=eligible)
              for form,feats,eligible in [('aa',{'Case':'Nom'},True),('bb',{'Case':'Acc'},True),('bb',{},False)]]
        rule=compile_inflections('xx',rows,[dict(family='case',context='nominal_agreement',feature='Case',pos=['NOUN'])])[0]
        self.assertEqual(rule['mappings'],{'bb':['aa']})

    def test_lexical_opt_in_does_not_promote_single_ud_attestations(self):
        rows=[dict(lemma='x',pos='NOUN',forms=[form],features={'Number':number},**extra)
              for form,number,extra in [('aa','Sing',{'attestations':{'aa':1}}),('bb','Plur',{'evidence_kind':'unimorph_descriptive_paradigm'})]]
        rule=compile_inflections('xx',rows,[dict(family='number',context='nominal_agreement',feature='Number',pos=['NOUN'])],{'allow_lexical_evidence':True})[0]
        self.assertFalse(rule['active'])


if __name__=='__main__':unittest.main()
