import json
from pathlib import Path
import unittest

from dala.language_packs.morphology import MorphologyPack
from dala.rule_compiler import compile_inflections
from scripts.prepare_unimorph_inputs import convert
from scripts.prepare_latvian_v2 import CONFIG

SPEC=json.loads((CONFIG/'lv.json').read_text())

class LatvianV2Tests(unittest.TestCase):
    def pack(self):
        p=object.__new__(MorphologyPack);p.profile={};p.analyses={};return p

    def doc(self,words,heads,deps,pos,morphs,lemmas=None):
        import spacy
        from spacy.tokens import Doc
        return Doc(spacy.blank('xx').vocab,words=words,heads=heads,deps=deps,pos=pos,morphs=morphs,lemmas=lemmas or words)

    def test_government_requires_explicit_nominative_subject_and_indicative(self):
        r=next(r for r in SPEC['grammar'] if r['family']=='verb_governed_case');pair=dict(before={'Case':'Dat'},after={'Case':'Nom'})
        def parsed(subject='Case=Nom',mood='Ind',dep='nsubj'):
            return self.doc(['Es','palīdzu','mātei'],[1,1,1],[dep,'ROOT','iobj'],['PRON','VERB','NOUN'],[subject,'VerbForm=Fin|Mood='+mood,'Case=Dat'],['es','palīdzēt','māte'])
        self.assertIsNone(self.pack().context_rejection(parsed()[2],r,pair))
        self.assertEqual(self.pack().context_rejection(parsed(subject='Case=Dat')[2],r,pair),'verb_case_subject_case')
        self.assertEqual(self.pack().context_rejection(parsed(mood='Nec')[2],r,pair),'verb_case_controller_features')
        self.assertEqual(self.pack().context_rejection(parsed(dep='obl')[2],r,pair),'verb_case_subject')
        doc=self.doc(['Es','palīdzu','pie','mātei'],[1,1,3,1],['nsubj','ROOT','case','obl'],['PRON','VERB','ADP','NOUN'],['Case=Nom','Mood=Ind|VerbForm=Fin','','Case=Dat'],['es','palīdzēt','pie','māte'])
        self.assertEqual(self.pack().context_rejection(doc[3],r,pair),'verb_case_complex_object')

    def test_lexical_unknown_tags_remain_veto_only(self):
        recipe=json.loads((CONFIG/'unimorph.json').read_text())
        first=convert('palīdzēt','palīdzam','V;1;PL;PRS;IND',recipe)
        self.assertTrue(first['generation_eligible']);self.assertEqual(first['features']['Number'],'Plur')
        unknown=convert('palīdzēt','palīdzam','V;V.PTCP;PRS;LGSPEC6',recipe)
        self.assertFalse(unknown['generation_eligible']);self.assertEqual(unknown['features']['VerbForm'],'Part')

    def test_parallel_forms_not_mislabeled_as_observed_spelling(self):
        pairs=json.loads((CONFIG/'spelling-advice.json').read_text())
        self.assertFalse(any(e['correct'] in {'bruņrupucis','bruņurupucis'} or e['incorrect'] in {'bruņrupucis','bruņurupucis'} for e in pairs))
        self.assertTrue(all(e['url'].startswith(('https://skrivanek.lv/','https://www.valodaskonsultacijas.lv/')) for e in pairs))

    def test_number_rule_cannot_emit_third_person_number_change(self):
        r=next(r for r in SPEC['grammar'] if r['family']=='verb_number_agreement')
        a=[dict(lemma='verb',pos='VERB',features=dict(Person='3',Mood='Ind',VerbForm='Fin',Number=n),forms=[w],evidence_kind='unimorph_descriptive_paradigm') for n,w in [('Sing','one'),('Plur','many')]]
        self.assertFalse(compile_inflections('lv',a,[r],SPEC['compiler_options'])[0]['active'])

if __name__=='__main__':unittest.main()
