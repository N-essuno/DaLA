"""Latvian-specific safety boundaries; corruption implementation stays shared."""
import json
from pathlib import Path
import tempfile
import unittest

from dala.rule_compiler import compile_inflections
from scripts.prepare_latvian_extension import extract_spelling

SPEC=json.loads(Path('config/european/lv.json').read_text())


class LatvianExtensionTests(unittest.TestCase):
    def test_preposition_government_never_uses_plural_or_variable_uz(self):
        definitions=[r for r in SPEC['grammar'] if r['family']=='preposition_case']
        morphology=[]
        for number in ['Sing','Plur']:
            for case in ['Nom','Gen','Dat','Acc','Loc']:
                word='word'+number+case
                morphology.append(dict(lemma='word',pos='NOUN',features=dict(Number=number,Case=case),forms=[word],attestations={word:3}))
        for rule in compile_inflections('lv',morphology,definitions,SPEC['compiler_options']):
            self.assertNotIn('uz',rule['controllers'])
            self.assertTrue(rule['active'])
            for pairs in rule['pairs'].values():
                for pair in pairs:
                    self.assertEqual(pair['before']['Number'],'Sing')
                    self.assertEqual(pair['after']['Number'],'Sing')
                    self.assertIn(pair['after']['Case'],['Nom','Loc'])

    def test_third_person_number_and_nonindicative_forms_never_compile(self):
        definition=next(r for r in SPEC['grammar'] if r['family']=='verb_number_agreement')
        morphology=[]
        for person in ['1','2','3']:
            for mood in ['Ind','Cnd','Imp','Nec']:
                for number in ['Sing','Plur']:
                    word='verb'+person+mood+number
                    morphology.append(dict(lemma='verb',pos='VERB',features=dict(Person=person,Mood=mood,Number=number,VerbForm='Fin'),forms=[word],attestations={word:3}))
        rule=compile_inflections('lv',morphology,[definition],SPEC['compiler_options'])[0]
        self.assertTrue(rule['active'])
        for pairs in rule['pairs'].values():
            for pair in pairs:
                self.assertIn(pair['before']['Person'],['1','2'])
                self.assertEqual(pair['before']['Mood'],'Ind')

    def test_extract_only_explicit_content_word_spelling(self):
        def row(form,correct,pos='NOUN',correction='Spelling',features='Typo=Yes'):
            return f'1\t{form}\tlemma\t{pos}\t_\t{features}\t0\troot\t_\tCorrectForm={correct}|CorrectionType={correction}\n'
        blocks=[row('cepeškāsnī','cepeškrāsnī'),row('Eotekls','Eteokls','PROPN'),row('pēc','pēctraumatiskas','ADJ','Spacing,Spelling'),row('wrong','correct','NOUN','Spelling','Foreign=Yes|Typo=Yes')]
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'train.conllu'
            path.write_text('\n'.join('# sent_id = s'+str(i)+'\n# text = Example.\n'+r for i,r in enumerate(blocks)))
            result=extract_spelling(path)
        self.assertEqual([(e['correct'],e['incorrect']) for e in result],[('cepeškrāsnī','cepeškāsnī')])

if __name__=='__main__':unittest.main()
