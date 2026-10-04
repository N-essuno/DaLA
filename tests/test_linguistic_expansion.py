import json
from pathlib import Path
import unittest
from scripts.expand_linguistic_inputs import spelling_candidates
from dala.rule_compiler import compile_inflections
from dala.language_packs.morphology import MorphologyPack


class LinguisticExpansionTests(unittest.TestCase):
    def test_bulgarian_postverbal_object_misparse_cannot_license_person_edit(self):
        rule=next(r for r in json.loads(Path('config/wave4/bg.json').read_text())['grammar'] if r['context']=='nominal_subject_person')
        doc=self.doc(['Продължава','образованието'],[0,0],['ROOT','nsubj'],['VERB','NOUN'],['Person=3|Number=Sing|Mood=Ind|VerbForm=Fin','Number=Sing'])
        self.assertEqual(self.pack().context_rejection(doc[0],rule,{}),'nominal_subject_postverbal')

    def test_hungarian_demonstrative_does_not_follow_possessor_attachment(self):
        rule=next(r for r in json.loads(Path('config/wave4/hu.json').read_text())['grammar'] if r['context']=='nominal_agreement')
        doc=self.doc(['ez','az','egyén','kapcsolata'],[2,2,3,3],['det','det','nmod:att','ROOT'],['DET','DET','NOUN','NOUN'],['Case=Nom|Number=Sing|PronType=Dem','PronType=Art','Case=Nom|Number=Sing','Case=Nom|Number=Sing'])
        self.assertEqual(self.pack().context_rejection(doc[0],rule,{}),'nominal_head_relation')

    def test_nominal_number_honors_language_owned_collective_exclusions(self):
        rule=next(r for r in json.loads(Path('config/wave4/sk.json').read_text())['grammar'] if r['context']=='nominal_subject_number')
        doc=self.doc(['väčšina','pracuje'],[1,1],['nsubj','ROOT'],['NOUN','VERB'],['Case=Nom|Number=Sing','Person=3|Number=Sing|Mood=Ind|VerbForm=Fin'])
        doc[0].lemma_='väčšina'
        pair=dict(before={'Person':'3','Number':'Sing'},after={'Person':'3','Number':'Plur'})
        self.assertEqual(self.pack().context_rejection(doc[1],rule,pair),'nominal_subject_excluded_lemma')

    def test_governed_case_can_require_postverbal_direct_object(self):
        rule=dict(context='verb_governed_case',controller_lemmas=['kam'],pos=['NOUN'],
                  object_relations=['obj'],require_postverbal_object=True,
                  required_subject_case='Nom')
        doc=self.doc(['ai','ka','libër'],[1,1,1],['nsubj','ROOT','obj'],
                     ['PRON','VERB','NOUN'],['Case=Nom','VerbForm=Fin','Case=Acc'])
        doc[1].lemma_='kam'
        self.assertIsNone(self.pack().context_rejection(doc[2],rule,{}))
        doc[2].dep_='obl'
        self.assertEqual(self.pack().context_rejection(doc[2],rule,{}),'verb_case_relation')
        front=self.doc(['libër','ka','ai'],[1,1,1],['obj','ROOT','nsubj'],
                       ['NOUN','VERB','PRON'],['Case=Acc','VerbForm=Fin','Case=Nom'])
        front[1].lemma_='kam'
        self.assertEqual(self.pack().context_rejection(front[0],rule,{}),'verb_case_fronted_object')

    def test_native_inflection_veto_does_not_promote_clean_source_acceptance(self):
        pack=self.pack();pack.recognized=lambda w:w=='szövegét'
        pack.lexically_attested_forms={'szöveget'}
        self.assertFalse(pack.recognized('szöveget'))
        self.assertTrue(pack.spelling_replacement_recognized('szöveget'))
        self.assertFalse(pack.spelling_replacement_recognized('szöveégt'))

    def test_linking_article_needs_native_unambiguous_nominal_subject(self):
        from dala.contextual_mappings import candidates
        rules=json.loads(Path('config/wave4/sq.json').read_text())['contextual_rules']
        doc=self.doc(['vajza','e','bukur','punon'],[3,2,0,3],['nsubj','det:adj','amod','ROOT'],['NOUN','DET','ADJ','VERB'],['Case=Nom|Gender=Fem|Number=Sing|Definite=Def','Case=Nom|Gender=Fem|Number=Sing','', 'VerbForm=Fin'])
        analyses={('vajza','NOUN'):[dict(features={'Gender':'Fem','Number':'Sing'})]}
        def edits():return candidates(doc[:],{'rules':rules},'sq',analyses)
        self.assertEqual({(e.corruption_type,e.replacement) for e in edits()},{('adjective_gender','i'),('adjective_case','së'),('adjective_number','bukura')})
        number=next(e for e in edits() if e.corruption_type=='adjective_number')
        self.assertEqual(number.original,'bukur')
        self.assertEqual(doc.text[number.start:number.end],'bukur')
        self.assertEqual(set(edits()[0].protected_tokens),{0,1,2,3})
        for wrong in ['cila','aurës']:
            bad=self.doc(['vajza','e',wrong,'punon'],[3,2,0,3],['nsubj','det:adj','amod','ROOT'],['NOUN','DET','ADJ','VERB'],['Case=Nom|Gender=Fem|Number=Sing|Definite=Def','Case=Nom|Gender=Fem|Number=Sing','', 'VerbForm=Fin'])
            self.assertEqual(candidates(bad[:],{'rules':rules},'sq',analyses),[])
        # Definite plural and indefinite singular vajza are homographic. A
        # possible native plural reading must veto despite a singular parse.
        analyses[('vajza','NOUN')].append(dict(features={'Gender':'Fem','Number':'Plur'}))
        self.assertEqual(edits(),[])
        analyses[('vajza','NOUN')].pop();doc[0].dep_='obj'
        self.assertEqual(edits(),[])
        doc[0].dep_='nsubj';doc[0].pos_='PROPN'
        self.assertEqual(edits(),[])
        doc[0].pos_='NOUN';doc[2].dep_='acl'
        self.assertEqual(edits(),[])

    def test_albanian_adjective_base_object_requires_accusative_and_subject(self):
        from dala.contextual_mappings import candidates
        rule=next(r for r in json.loads(Path('config/wave4/sq.json').read_text())['contextual_rules'] if r['id']=='sq_adjective_number_feminine_object')
        doc=self.doc(['Ai','sheh','vajzën','e','bukur'],[1,1,1,4,2],['nsubj','ROOT','obj','det:adj','amod'],['PRON','VERB','NOUN','DET','ADJ'],['','VerbForm=Fin','Case=Acc|Gender=Fem|Number=Sing','Case=Acc|Gender=Fem|Number=Sing',''])
        analyses={('vajzën','NOUN'):[dict(features={'Gender':'Fem','Number':'Sing'})]}
        def edits():return candidates(doc[:],{'rules':[rule]},'sq',analyses)
        self.assertEqual([(e.original,e.replacement) for e in edits()],[('bukur','bukura')])
        doc[2].set_morph('Case=Nom|Gender=Fem|Number=Sing')
        self.assertEqual(edits(),[])
        doc[2].set_morph('Case=Acc|Gender=Fem|Number=Sing');doc[0].dep_='obj'
        self.assertEqual(edits(),[])

    def test_albanian_linker_subject_in_copular_clause_and_genitive_dependent(self):
        from dala.contextual_mappings import candidates
        rule=next(r for r in json.loads(Path('config/wave4/sq.json').read_text())['contextual_rules'] if r['id']=='sq_adjective_number_feminine_base')
        doc=self.doc(['vajza','e','bukur','është','aktive','familjes'],[4,2,0,4,4,0],['nsubj','det:adj','amod','cop','ROOT','nmod'],['NOUN','DET','ADJ','AUX','ADJ','NOUN'],['Case=Nom|Gender=Fem|Number=Sing','Case=Nom|Gender=Fem|Number=Sing','','VerbForm=Fin','','Case=Gen'])
        analyses={('vajza','NOUN'):[dict(features={'Gender':'Fem','Number':'Sing'})]}
        def edits():return candidates(doc[:],{'rules':[rule]},'sq',analyses)
        self.assertEqual([(e.original,e.replacement) for e in edits()],[('bukur','bukura')])
        doc[5].dep_='conj';self.assertEqual(edits(),[])
        doc[5].dep_='nmod';doc[3].set_morph('VerbForm=Part');self.assertEqual(edits(),[])

    def test_nominal_scope_requires_independently_unambiguous_preserved_gender(self):
        from dala.rule_compiler import compile_inflections
        morphology=[dict(lemma='grouss',pos='ADJ',features=dict(Case='Nom',Gender='Masc',Number='Sing'),forms=['groussen']),dict(lemma='grouss',pos='ADJ',features=dict(Case='Nom',Gender='Fem',Number='Sing'),forms=['grouss']),dict(lemma='grouss',pos='ADJ',features=dict(Case='Nom',Number='Plur'),forms=['grouss'])]
        definition=dict(family='adjective_number',feature='Number',context='licensed_nominal_agreement',pos=['ADJ'],relations=['amod'],required_features={'Case':['Nom'],'Number':['Sing']},syncretism_scope_features=['Case','Gender'],feature_applicability={'Gender':{'Number':['Plur']}})
        rule=compile_inflections('lb',morphology,[definition],{'allow_unattested':True,'ignore_gender_animacy_features':[]})[0]
        self.assertIn('grouss',rule['mappings']['groussen'])
        doc=self.doc(['groussen','Hond','lieft'],[1,2,2],['amod','nsubj','ROOT'],['ADJ','NOUN','VERB'],['Case=Nom|Gender=Masc|Number=Sing','Case=Nom|Gender=Masc|Number=Sing','VerbForm=Fin'])
        doc[0].lemma_='grouss'
        pack=self.pack();pack.analyses={('hond','NOUN'):[dict(features={'Gender':'Masc','Number':'Sing'})],('grouss','ADJ'):morphology[1:]}
        pair=next(p for p in rule['pairs']['groussen'] if p['replacement']=='grouss')
        self.assertIsNone(pack.context_rejection(doc[0],rule,pair))
        pack.analyses[('hond','NOUN')].append(dict(features={'Gender':'Fem','Number':'Sing'}))
        self.assertEqual(pack.context_rejection(doc[0],rule,pair),'adjective_context_feature_ambiguity')
        morphology.append(dict(lemma='grouss',pos='ADJ',features=dict(Case='Nom',Gender='Masc',Number='Sing'),forms=['grouss']))
        self.assertNotIn('grouss',compile_inflections('lb',morphology,[definition],{'allow_unattested':True,'ignore_gender_animacy_features':[]})[0]['mappings'].get('groussen',[]))

    def test_persian_counted_noun_requires_direct_plain_cardinal(self):
        rule=next(r for r in json.loads(Path('config/wave4/fa.json').read_text())['grammar'] if r['context']=='counted_noun_number')
        doc=self.doc(['سه','کتاب'],[1,1],['nummod','ROOT'],['NUM','NOUN'],['NumType=Card','Number=Sing'])
        pair=dict(replacement='کتابها',before={'Number':'Sing'},after={'Number':'Plur'})
        self.assertIsNone(self.pack().context_rejection(doc[1],rule,pair))
        doc[0].pos_='ADJ'
        self.assertEqual(self.pack().context_rejection(doc[1],rule,pair),'counted_noun_numeral')
        doc[0].pos_='NUM';doc[0].dep_='nmod'
        self.assertEqual(self.pack().context_rejection(doc[1],rule,pair),'counted_noun_numeral_count')
        spaced=self.doc(['سه',' ','کتاب'],[2,0,2],['nummod','dep','ROOT'],['NUM','SPACE','NOUN'],['NumType=Card','','Number=Sing'])
        self.assertIsNone(self.pack().context_rejection(spaced[2],rule,pair))

    def test_nominal_syncretism_cannot_bypass_head_ambiguity_via_another_pair(self):
        doc=self.doc(['verejného','obsahu'],[1,1],['amod','ROOT'],['ADJ','NOUN'],['Case=Gen|Gender=Masc|Number=Sing','Case=Gen|Gender=Masc|Number=Sing'])
        rule=dict(context='nominal_agreement',feature='Case',pos=['ADJ'],relations=['amod'])
        pack=self.pack();pack.analyses={('obsahu','NOUN'):[dict(features={'Case':'Gen'}),dict(features={'Case':'Nom'})],('verejný','ADJ'):[dict(features={'Case':'Nom'}),dict(features={'Case':'Acc'})]}
        for case in ['Nom','Acc']:
            pair=dict(replacement='verejný',before={'Case':'Gen'},after={'Case':case})
            self.assertEqual(pack.context_rejection(doc[0],rule,pair),'head_ambiguity')
        pack.analyses[('obsahu','NOUN')]=[dict(features={'Case':'Gen'})]
        self.assertIsNone(pack.context_rejection(doc[0],rule,pair))

    def test_persian_subjunctive_needs_matrix_licensor_not_just_ke(self):
        rule=next(r for r in json.loads(Path('config/wave4/fa.json').read_text())['grammar'] if r['family']=='subordinate_mood')
        doc=self.doc(['خواست','که','برود'],[0,2,0],['ROOT','mark','ccomp'],['VERB','SCONJ','VERB'],['VerbForm=Fin|Mood=Ind','', 'VerbForm=Fin|Mood=Sub|Tense=Pres|Number=Sing|Person=3'])
        pair=dict(before={'Mood':'Sub','VerbForm':'Fin','Tense':'Pres','Number':'Sing','Person':'3'},after={'Mood':'Ind','VerbForm':'Fin','Tense':'Pres','Number':'Sing','Person':'3'})
        pack=self.pack()
        self.assertIsNone(pack.context_rejection(doc[2],rule,pair))
        self.assertIn(0,pack.edit(doc[:],doc[2],'میرود',dict(rule,id='fa_test')).protected_tokens)
        doc[0].lemma_='گفت'
        self.assertEqual(pack.context_rejection(doc[2],rule,pair),'subordinate_matrix_controller')
        doc[0].lemma_='خواست';doc[0].set_morph('VerbForm=Inf')
        self.assertEqual(pack.context_rejection(doc[2],rule,pair),'subordinate_matrix_controller')

    def test_persian_personal_object_marker_excludes_indirect_and_modified_objects(self):
        from dala.contextual_mappings import candidates,permits
        rule=next(r for r in json.loads(Path('config/wave4/fa.json').read_text())['contextual_rules'] if r['context']=='personal_object_marker')
        doc=self.doc(['او','من','را','دید'],[3,3,1,3],['nsubj','obj','case','ROOT'],['PRON','PRON','ADP','VERB'],['Number=Sing','Number=Sing','','VerbForm=Fin'])
        edits=candidates(doc[:],{'rules':[rule]},'fa')
        self.assertEqual([(e.original,e.replacement) for e in edits],[('من را','من')])
        self.assertTrue(permits(rule,edits[0]))
        self.assertEqual(set(edits[0].protected_tokens),{0,1,2,3})
        doc[2].pos_='PART'
        self.assertEqual(len(candidates(doc[:],{'rules':[rule]},'fa')),1)
        doc[1].dep_='obl'
        self.assertEqual(candidates(doc[:],{'rules':[rule]},'fa'),[])
        doc[1].dep_='obj';doc[0].dep_='conj'
        self.assertEqual(candidates(doc[:],{'rules':[rule]},'fa'),[])
        doc[0].dep_='nsubj';doc[3].set_morph('VerbForm=Inf')
        self.assertEqual(candidates(doc[:],{'rules':[rule]},'fa'),[])
        doc[3].set_morph('VerbForm=Fin');doc[1].pos_='NOUN'
        self.assertEqual(candidates(doc[:],{'rules':[rule]},'fa'),[])

    def test_persian_nominal_number_excludes_humans_and_licensed_plural_subjects(self):
        rule=next(r for r in json.loads(Path('config/wave4/fa.json').read_text())['grammar'] if r.get('suffix')=='nonhuman_singular_subject')
        doc=self.doc(['کتاب','بود'],[1,1],['nsubj','ROOT'],['NOUN','VERB'],['Number=Sing','Number=Sing|Person=3|Mood=Ind|VerbForm=Fin'])
        pair=dict(before={'Number':'Sing','Person':'3'},after={'Number':'Plur','Person':'3'})
        pack=self.pack();pack.analyses={('کتاب','NOUN'):[dict(features=dict(Number='Sing'))]}
        self.assertIsNone(pack.context_rejection(doc[1],rule,pair))
        doc[0].lemma_='نویسنده'
        self.assertEqual(pack.context_rejection(doc[1],rule,pair),'nominal_subject_lemma')
        doc[0].lemma_='کتاب';doc[0].set_morph('Number=Plur')
        self.assertEqual(pack.context_rejection(doc[1],rule,pair),'nominal_person_number')
        self.assertEqual(rule['from_values'],['Sing'])
        self.assertEqual(rule['to_values'],['Plur'])

    def test_bulgarian_full_article_only_on_explicit_common_noun_subject(self):
        from dala.contextual_mappings import candidates
        rule=json.loads(Path('config/wave4/bg.json').read_text())['contextual_rules'][0]
        doc=self.doc(['учителят','говори'],[1,1],['nsubj','ROOT'],['NOUN','VERB'],['Gender=Masc|Number=Sing|Definite=Def','VerbForm=Fin|Number=Sing'])
        doc[0].lemma_='учител'
        self.assertEqual([e.replacement for e in candidates(doc[:],{'rules':[rule]},'bg')],['учителя'])
        doc[0].pos_='PROPN'
        self.assertEqual(candidates(doc[:],{'rules':[rule]},'bg'),[])
        doc[0].pos_='NOUN';doc[0].dep_='obj'
        self.assertEqual(candidates(doc[:],{'rules':[rule]},'bg'),[])
        doc[0].dep_='nsubj';doc[1].set_morph('VerbForm=Inf')
        self.assertEqual(candidates(doc[:],{'rules':[rule]},'bg'),[])

    def test_relative_agreement_requires_unambiguous_nominal_antecedent(self):
        rule=next(r for r in json.loads(Path('config/wave4/bg.json').read_text())['grammar'] if r['context']=='relative_antecedent_agreement' and r['feature']=='Gender')
        doc=self.doc(['книгата','която','разказва'],[0,2,0],['ROOT','nsubj','acl:relcl'],['NOUN','PRON','VERB'],['Gender=Fem|Number=Sing','Gender=Fem|Number=Sing|Case=Nom|PronType=Rel','VerbForm=Fin'])
        pair=dict(before={'Gender':'Fem'},after={'Gender':'Masc'})
        pack=self.pack();pack.analyses={('книгата','NOUN'):[dict(features=dict(Gender='Fem',Number='Sing'))]}
        self.assertIsNone(pack.context_rejection(doc[1],rule,pair))
        self.assertIn(0,pack.edit(doc[:],doc[1],'който',dict(rule,id='bg_test')).protected_tokens)
        pack.analyses[('книгата','NOUN')].append(dict(features=dict(Gender='Masc')))
        self.assertEqual(pack.context_rejection(doc[1],rule,pair),'relative_antecedent_ambiguity')
        pack.analyses={}
        self.assertEqual(pack.context_rejection(doc[1],rule,pair),'relative_antecedent_ambiguity')
        doc[0].pos_='PRON'
        self.assertEqual(pack.context_rejection(doc[1],rule,pair),'relative_antecedent')

    def test_hungarian_demonstrative_requires_supporting_article(self):
        rule=next(r for r in json.loads(Path('config/wave4/hu.json').read_text())['grammar'] if r['family']=='determiner_case')
        doc=self.doc(['ebben','a','házban'],[2,2,2],['det','det','ROOT'],['DET','DET','NOUN'],['Case=Ine|Number=Sing|PronType=Dem','PronType=Art|Definite=Def','Case=Ine|Number=Sing'])
        pair=dict(replacement='ebből',before={'Case':'Ine'},after={'Case':'Ela'})
        pack=self.pack();pack.analyses={('házban','NOUN'):[dict(features=dict(Case='Ine'))]}
        self.assertIsNone(pack.context_rejection(doc[0],rule,pair))
        self.assertIn(1,pack.edit(doc[:],doc[0],'ebből',dict(rule,id='hu_test')).protected_tokens)
        doc[1].set_morph('PronType=Dem')
        self.assertEqual(pack.context_rejection(doc[0],rule,pair),'supporting_article')

    def test_hungarian_definite_object_requires_unambiguous_article(self):
        rule=next(r for r in json.loads(Path('config/wave4/hu.json').read_text())['grammar'] if r['context']=='explicit_object_definiteness')
        doc=self.doc(['Péter','szereti','a','kutyát'],[1,1,3,1],['nsubj','ROOT','det','obj'],['PROPN','VERB','DET','NOUN'],['Number=Sing','Definite=Def|Mood=Ind|VerbForm=Fin','Definite=Def|PronType=Art','Case=Acc'])
        pair=dict(before={'Definite':'Def'},after={'Definite':'Ind'})
        self.assertIsNone(self.pack().context_rejection(doc[1],rule,pair))
        edit=self.pack().edit(doc[:],doc[1],'szeret',dict(rule,id='hu_test'))
        self.assertIn(2,edit.protected_tokens)
        doc[2].set_morph('Definite=Ind|PronType=Art')
        self.assertEqual(self.pack().context_rejection(doc[1],rule,pair),'definiteness_article')
        doc[2].set_morph('Definite=Def|PronType=Art');doc[3].set_morph('Case=Dat')
        self.assertEqual(self.pack().context_rejection(doc[1],rule,pair),'definiteness_object_case')

    def test_hungarian_possessor_cannot_change_without_explicit_controller(self):
        rule=next(r for r in json.loads(Path('config/wave4/hu.json').read_text())['grammar'] if r['context']=='explicit_nominal_possessor')
        doc=self.doc(['az','ország','fővárosa'],[1,2,2],['det','nmod:att','ROOT'],['DET','NOUN','NOUN'],['','Case=Nom|Number=Sing','Person[psor]=3|Number[psor]=Sing'])
        pair=dict(before={'Person[psor]':'3','Number[psor]':'Sing'},after={'Person[psor]':'1','Number[psor]':'Sing'})
        self.assertIsNone(self.pack().context_rejection(doc[2],rule,pair))
        self.assertIn(0,self.pack().edit(doc[:],doc[2],'fővárosom',dict(rule,id='hu_test')).protected_tokens)
        doc[1].set_morph('Case=Nom|Number=Plur')
        self.assertEqual(self.pack().context_rejection(doc[2],rule,pair),'possessor_number')
        doc=self.doc(['fővárosa'],[0],['ROOT'],['NOUN'],['Person[psor]=3|Number[psor]=Sing'])
        self.assertEqual(self.pack().context_rejection(doc[0],rule,pair),'possessor_count')

    def test_dative_recipient_requires_distinct_subject_and_no_preposition(self):
        rule=json.loads(Path('config/linguistic-expansion/uk.json').read_text())['grammar'][0]
        doc=self.doc(['Я','допомагати','матері'],[1,1,1],['nsubj','ROOT','iobj'],['PRON','VERB','NOUN'],['Case=Nom','VerbForm=Fin','Case=Dat'])
        pair=dict(before={'Case':'Dat'},after={'Case':'Nom'})
        self.assertIsNone(self.pack().context_rejection(doc[2],rule,pair))
        edit=self.pack().edit(doc[:],doc[2],'мати',dict(rule,id='uk_test'))
        self.assertIn(0,edit.protected_tokens)
        doc=self.doc(['допомагати','матері'],[0,0],['ROOT','iobj'],['VERB','NOUN'],['VerbForm=Fin','Case=Dat'])
        self.assertEqual(self.pack().context_rejection(doc[1],rule,pair),'verb_case_subject')
        doc=self.doc(['Я','допомагати','для','матері'],[1,1,3,1],['nsubj','ROOT','case','obl'],['PRON','VERB','ADP','NOUN'],['Case=Nom','VerbForm=Fin','','Case=Dat'])
        self.assertEqual(self.pack().context_rejection(doc[3],rule,pair),'verb_case_complex_object')
        rule=dict(rule,controller_lemmas=['інший'])
        self.assertEqual(self.pack().context_rejection(doc[3],rule,pair),'verb_case_controller')

    def test_dative_case_allows_finite_perfect_but_not_bare_participle(self):
        rule=json.loads(Path('config/linguistic-expansion/de.json').read_text())['grammar'][0]
        doc=self.doc(['Er','hat','ihm','helfen'],[3,3,3,3],['nsubj','aux','iobj','ROOT'],['PRON','AUX','PRON','VERB'],['Case=Nom','VerbForm=Fin','Case=Dat','VerbForm=Part'])
        pair=dict(before={'Case':'Dat'},after={'Case':'Nom'})
        self.assertIsNone(self.pack().context_rejection(doc[2],rule,pair))
        doc=self.doc(['Er','ihm','helfen'],[2,2,2],['nsubj','iobj','ROOT'],['PRON','PRON','VERB'],['Case=Nom','Case=Dat','VerbForm=Part'])
        self.assertEqual(self.pack().context_rejection(doc[1],rule,pair),'verb_case_finiteness')

    def test_object_relative_omission_requires_clitic_and_object(self):
        from dala.contextual_mappings import candidates,permits
        rule=json.loads(Path('config/linguistic-expansion/ro.json').read_text())['contextual_rules'][0]
        def parsed(relation='obj',clitic_case='Acc'):
            return self.doc(['cartea','pe','care','o','citesc'],[0,2,4,4,0],['ROOT','case',relation,'expl','acl:relcl'],['NOUN','ADP','PRON','PRON','VERB'],['Number=Sing','','PronType=Rel','Case='+clitic_case,'VerbForm=Fin'])
        doc=parsed();edits=candidates(doc[:],{'rules':[rule]},'ro')
        self.assertEqual(len(edits),1)
        self.assertEqual((edits[0].original,edits[0].replacement),('pe care','care'))
        self.assertTrue(permits(rule,edits[0]))
        self.assertEqual(set(edits[0].protected_tokens),set(range(5)))
        self.assertEqual(candidates(parsed('nsubj')[:],{'rules':[rule]},'ro'),[])
        self.assertEqual(candidates(parsed(clitic_case='Dat')[:],{'rules':[rule]},'ro'),[])
        with self.assertRaises(ValueError):candidates(doc[:],{'rules':[rule]},'uk')

    def test_governed_case_retrieval_uses_inflected_controllers(self):
        from scripts.find_linguistic_opportunities import opportunity
        rule=dict(context='verb_governed_case',mappings={'братові':['брат']},controller_lemmas=['телефонувати'],controller_forms=['телефонує'])
        self.assertTrue(opportunity(rule,'Вона телефонує братові щодня.'))
        self.assertFalse(opportunity(rule,'Вона пише братові щодня.'))

    def test_nynorsk_source_is_norm_specific_and_pinned(self):
        lock=json.loads(Path('config/linguistic-expansion/spelling-sources.json').read_text())
        source=next(x for x in lock['files'] if x['language']=='nn')
        self.assertEqual(source['veto_profile'],'nb')
        self.assertEqual(source['preparation_recipe']['language'],'nn')
        self.assertTrue(source['raw_sha256'] and source['sha256'])
        self.assertEqual(source['evidence_kind'],'published_nynorsk_observed_nonword_candidates')

    def test_nominal_person_keeps_number_and_rejects_coordination(self):
        rule=next(r for r in json.loads(Path('config/linguistic-expansion/fr.json').read_text())['grammar'] if r['context']=='nominal_subject_person')
        doc=self.doc(['Le','professeur','travaille'],[1,2,2],['det','nsubj','ROOT'],['DET','NOUN','VERB'],['','Number=Sing','Person=3|Number=Sing|Mood=Ind|VerbForm=Fin'])
        pair=dict(before={'Person':'3','Number':'Sing'},after={'Person':'2','Number':'Sing'})
        self.assertIsNone(self.pack().context_rejection(doc[2],rule,pair))
        pair['after']['Number']='Plur'
        self.assertEqual(self.pack().context_rejection(doc[2],rule,pair),'nominal_person_replacement')
        pair['after']['Number']='Sing'
        doc=self.doc(['professeur','et','élève','travaille'],[3,2,0,3],['nsubj','cc','conj','ROOT'],['NOUN','CCONJ','NOUN','VERB'],['Number=Sing','','Number=Sing','Person=3|Number=Sing|Mood=Ind|VerbForm=Fin'])
        self.assertEqual(self.pack().context_rejection(doc[3],rule,pair),'nominal_person_complex_subject')

    def test_french_auxiliary_homophone_requires_participle_and_subject(self):
        from dala.contextual_mappings import candidates
        rule=next(r for r in json.loads(Path('config/linguistic-expansion/fr.json').read_text())['contextual_rules'] if r['context']=='finite_auxiliary_homophone')
        doc=self.doc(['Elle','a','travaillé'],[2,2,2],['nsubj','aux:tense','ROOT'],['PRON','AUX','VERB'],['','VerbForm=Fin','VerbForm=Part'])
        self.assertEqual([e.replacement for e in candidates(doc[:],{'rules':[rule]},'fr')],['à'])
        doc=self.doc(['elle','a','projet'],[1,1,1],['nsubj','ROOT','obj'],['PRON','VERB','NOUN'],['','VerbForm=Fin',''])
        self.assertEqual(candidates(doc[:],{'rules':[rule]},'fr'),[])

    def test_possessive_pronoun_is_not_changed_in_ellipsis(self):
        from dala.contextual_mappings import candidates
        rule=next(r for r in json.loads(Path('config/linguistic-expansion/en.json').read_text())['contextual_rules'] if r['context']=='possessive_slot')
        doc=self.doc(['their','house'],[1,1],['poss','ROOT'],['PRON','NOUN'],['Poss=Yes','Number=Sing'])
        self.assertEqual([e.replacement for e in candidates(doc[:],{'rules':[rule]},'en')],['theirs'])
        doc=self.doc(['theirs'],[0],['ROOT'],['PRON'],['Poss=Yes'])
        self.assertEqual(candidates(doc[:],{'rules':[rule]},'en'),[])

    def test_word_boundaries_do_not_include_optional_variants(self):
        from dala.contextual_mappings import candidates,permits
        rule=next(r for r in json.loads(Path('config/linguistic-expansion/sv.json').read_text())['contextual_rules'] if r['context']=='phrase_boundary')
        self.assertNotIn('över huvud taget',rule['mappings'])
        self.assertNotIn('i dag',rule['mappings'])
        doc=self.doc(['till','exempel'],[1,1],['case','ROOT'],['ADP','NOUN'],['',''])
        edits=candidates(doc[:],{'rules':[rule]},'sv')
        self.assertEqual([e.replacement for e in edits],['tillexempel'])
        self.assertTrue(permits(rule,edits[0]))

    def test_dutch_dt_does_not_change_inverted_jij(self):
        from dala.contextual_mappings import candidates
        rule=next(r for r in json.loads(Path('config/linguistic-expansion/nl.json').read_text())['contextual_rules'] if r['context']=='explicit_subject_mapping')
        doc=self.doc(['hij','wordt'],[1,1],['nsubj','ROOT'],['PRON','VERB'],['','VerbForm=Fin|Tense=Pres'])
        self.assertEqual([e.replacement for e in candidates(doc[:],{'rules':[rule]},'nl')],['word'])
        doc=self.doc(['wordt','jij'],[0,0],['ROOT','nsubj'],['VERB','PRON'],['VerbForm=Fin|Tense=Pres',''])
        self.assertEqual(candidates(doc[:],{'rules':[rule]},'nl'),[])

    def test_elision_keeps_exact_offsets_and_excludes_unknown_onsets(self):
        from dala.contextual_mappings import candidates,permits
        from dala.edits import apply_edits
        from spacy.tokens import Doc
        import spacy
        rule=next(r for r in json.loads(Path('config/linguistic-expansion/fr.json').read_text())['contextual_rules'] if r['id']=='fr_v2_elision_fem')
        doc=Doc(spacy.blank('fr').vocab,words=["l'",'école'],spaces=[False,False],heads=[1,1],deps=['det','ROOT'],pos=['DET','NOUN'],lemmas=['le','école'],morphs=['','Gender=Fem|Number=Sing'])
        edits=candidates(doc[:],{'rules':[rule]},'fr')
        self.assertEqual(apply_edits(doc.text,edits),'la école')
        self.assertTrue(permits(rule,edits[0]))
        rule=dict(rule,head_lemmas=['image'])
        self.assertEqual(candidates(doc[:],{'rules':[rule]},'fr'),[])

    def test_missing_person_requires_independent_nominal_subject(self):
        rule=next(r for r in json.loads(Path('config/linguistic-expansion/fo.json').read_text())['grammar'] if r['context']=='nominal_subject_person')
        pair=dict(before={'Person':'3','Number':'Sing'},after={'Person':'1','Number':'Sing'})
        doc=self.doc(['Maðurin','kemur'],[1,1],['nsubj','ROOT'],['NOUN','VERB'],['Case=Nom|Number=Sing','VerbForm=Fin|Mood=Ind|Number=Sing'])
        self.assertIsNone(self.pack().context_rejection(doc[1],rule,pair))
        doc=self.doc(['Kemur'],[0],['ROOT'],['VERB'],['VerbForm=Fin|Mood=Ind|Number=Sing'])
        self.assertEqual(self.pack().context_rejection(doc[0],rule,pair),'nominal_person_subject')

    def test_spelling_rejects_variants_style_and_ambiguous_corrections(self):
        known={'color','colour','letter','beautiful','friendly','friendlier'}
        entries=[dict(correct=a,incorrect=b) for a,b in [('color','colour'),('letter','leter'),('friendly','friendlier'),('beautiful','b'),('color','colr'),('colour','colr'),('New','Nwe')]]
        result,counts=spelling_candidates(entries,known.__contains__)
        self.assertEqual([(e['correct'],e['incorrect']) for e in result],[('letter','leter')])
        self.assertEqual(counts['ambiguous_correction'],2)

    def test_recipes_are_isolated_and_mood_not_generalized(self):
        for path in Path('config/linguistic-expansion').glob('*.json'):
            spec=json.loads(path.read_text())
            if 'grammar' not in spec:continue
            self.assertEqual(spec['language'],path.stem)
            self.assertTrue(all(s['language']==path.stem for s in spec['sources'].values()))
            for rule in spec['grammar']:
                if rule['context']=='subordinate_mood':
                    self.assertEqual(rule['to_values'],['Ind'])
                    self.assertTrue(set(rule['required_features']['Tense']) <= {'Pres','Imp'})
                    self.assertNotIn(['que'],rule['marker_phrases'])
                    self.assertNotIn(['perquè'],rule['marker_phrases'])

    def test_mood_compiler_preserves_person_tense_and_syncretism(self):
        morphology=[dict(lemma='v',pos='VERB',forms=[word],normative=True,
            features=dict(VerbForm='Fin',Mood=mood,Number='Sing',Person=person,Tense=tense))
            for word,mood,person,tense in [('alpha','Sub','2','Pres'),('beta','Ind','2','Pres'),('gamma','Ind','3','Pres'),('delta','Ind','2','Past'),('both','Sub','2','Pres'),('both','Ind','2','Pres')]]
        rule=json.loads(Path('config/linguistic-expansion/es.json').read_text())['grammar'][0]
        compiled=compile_inflections('es',morphology,[rule],dict(preserve_all_features=True,ignore_gender_animacy_features=[]))[0]
        self.assertEqual(compiled['mappings']['alpha'],['beta'])

    def test_missing_polarity_requires_language_rule_and_lexical_evidence(self):
        rule=next(r for r in json.loads(Path('config/linguistic-expansion/fi.json').read_text())['grammar'] if r['context']=='nominal_subject_person')
        doc=self.doc(['Lapsi','asuu'],[1,1],['nsubj','ROOT'],['NOUN','VERB'],['Case=Nom|Number=Sing','Mood=Ind|Number=Sing|Person=3|VerbForm=Fin'])
        pair=dict(before=dict(Person='3',Number='Sing',Polarity='Pos'),after=dict(Person='1',Number='Sing',Polarity='Pos'))
        pack=self.pack()
        self.assertEqual(pack.context_rejection(doc[1],rule,pair),'feature_Polarity')
        pack.analyses={('asuu','VERB'):[dict(features=dict(Polarity='Pos')),dict(features={})]}
        self.assertIsNone(pack.context_rejection(doc[1],rule,pair))
        self.assertEqual(pack.context_rejection(doc[1],dict(rule,lexically_recover_missing={}),pair),'feature_Polarity')
        pack.analyses[('asuu','VERB')].append(dict(features=dict(Polarity='Neg')))
        self.assertEqual(pack.context_rejection(doc[1],rule,pair),'feature_Polarity')

    def test_dutch_dt_rejects_plural_subject_analysis(self):
        from dala.contextual_mappings import candidates
        rule=next(r for r in json.loads(Path('config/linguistic-expansion/nl.json').read_text())['contextual_rules'] if r['context']=='explicit_subject_mapping')
        doc=self.doc(['Zij','vindt'],[1,1],['nsubj','ROOT'],['PRON','VERB'],['Number=Plur','VerbForm=Fin|Tense=Pres|Number=Sing|Person=3'])
        self.assertEqual(candidates(doc[:],{'rules':[rule]},'nl'),[])
        doc[0].set_morph('Number=Sing')
        self.assertEqual(len(candidates(doc[:],{'rules':[rule]},'nl')),1)

    def test_dutch_dt_accepts_simple_singular_nominal_subject(self):
        from dala.contextual_mappings import candidates
        rule=next(r for r in json.loads(Path('config/linguistic-expansion/nl.json').read_text())['contextual_rules'] if r['context']=='explicit_subject_mapping')
        doc=self.doc(['De','rechter','vindt'],[1,2,2],['det','nsubj','ROOT'],['DET','NOUN','VERB'],['','Number=Sing','VerbForm=Fin|Tense=Pres|Number=Sing|Person=3'])
        self.assertEqual(len(candidates(doc[:],{'rules':[rule]},'nl')),1)
        doc[1].set_morph('Number=Plur')
        self.assertEqual(candidates(doc[:],{'rules':[rule]},'nl'),[])

    def test_estonian_extraction_requires_unanimous_single_token_edit(self):
        from scripts.prepare_estonian_spelling import extract
        def entry(original,*corrections):
            return '<mistake><original>'+original+'</original>'+''.join('<correction>'+x+'</correction>' for x in corrections)+'</mistake>'
        self.assertEqual(len(extract(entry('aa bb cc','aa dd cc','aa dd cc'))),1)
        self.assertEqual(extract(entry('aa bb cc','aa dd cc','aa ee cc')),[])
        self.assertEqual(extract(entry('aa bb cc','dd bb ee')),[])
        self.assertEqual(extract(entry('aa bb cc','aa bb cc')),[])
        self.assertEqual(extract(entry('aa bb cc','aa dd ee cc')),[])

    def test_nominal_number_requires_independent_number(self):
        rule=next(r for r in json.loads(Path('config/linguistic-expansion/cs.json').read_text())['grammar'] if r['context']=='nominal_subject_number')
        doc=self.doc(['Dítě','bydlí'],[1,1],['nsubj','ROOT'],['NOUN','VERB'],['Case=Nom|Number=Sing','VerbForm=Fin|Mood=Ind|Person=3|Number=Sing'])
        pair=dict(before=dict(Number='Sing',Person='3'),after=dict(Number='Plur',Person='3'))
        p=self.pack();p.analyses={('dítě','NOUN'):[dict(features=dict(Number='Sing'))]}
        self.assertIsNone(p.context_rejection(doc[1],rule,pair))
        p.analyses[('dítě','NOUN')].append(dict(features=dict(Number='Plur')))
        self.assertEqual(p.context_rejection(doc[1],rule,pair),'nominal_number_ambiguity')

    def test_governed_determiner_requires_object_and_distinct_subject(self):
        rule=next(r for r in json.loads(Path('config/linguistic-expansion/de.json').read_text())['grammar'] if r['context']=='governed_determiner_case')
        doc=self.doc(['Er','helfen','dem','Mann'],[1,1,3,1],['nsubj','ROOT','det','iobj'],['PRON','VERB','DET','NOUN'],['Case=Nom','VerbForm=Fin','Case=Dat|Number=Sing','Case=Dat|Number=Sing'])
        pair=dict(before=dict(Case='Dat'),after=dict(Case='Nom'))
        self.assertIsNone(self.pack().context_rejection(doc[2],rule,pair))
        doc[3].dep_='nsubj'
        self.assertEqual(self.pack().context_rejection(doc[2],rule,pair),'verb_case_relation')

    def test_ditransitive_government_requires_other_accusative_object(self):
        rule=next(r for r in json.loads(Path('config/linguistic-expansion/de.json').read_text())['grammar'] if r['context']=='governed_determiner_case')
        doc=self.doc(['Sie','geben','dem','Kind','Bücher'],[1,1,3,1,1],['nsubj','ROOT','det','iobj','obj'],['PRON','VERB','DET','NOUN','NOUN'],['Case=Nom','VerbForm=Fin','Case=Dat|Number=Sing','Case=Dat|Number=Sing','Case=Acc|Number=Plur'])
        pair=dict(before=dict(Case='Dat'),after=dict(Case='Nom'))
        self.assertIsNone(self.pack().context_rejection(doc[2],rule,pair))
        doc[4].dep_='obl'
        self.assertEqual(self.pack().context_rejection(doc[2],rule,pair),'verb_case_missing_theme')

    def test_scoped_adjective_syncretism_cannot_license_oblique_head(self):
        rule=next(r for r in json.loads(Path('config/linguistic-expansion/de.json').read_text())['grammar'] if r['context']=='licensed_adjective_agreement' and r['feature']=='Number')
        doc=self.doc(['kleine','Frau','arbeitet'],[1,2,2],['amod','nsubj','ROOT'],['ADJ','NOUN','VERB'],['Case=Nom|Number=Sing','Case=Nom|Number=Sing','VerbForm=Fin'])
        pair=dict(before=dict(Case='Nom',Number='Sing'),after=dict(Case='Nom',Number='Plur'),replacement='kleinen')
        p=self.pack();p.analyses={('frau','NOUN'):[dict(features=dict(Number='Sing'))],('kleinen','ADJ'):[dict(features=dict(Case='Nom',Number='Plur'))]}
        self.assertIsNone(p.context_rejection(doc[0],rule,pair))
        p.analyses[('kleinen','ADJ')].append(dict(features=dict(Case='Nom,Acc',Number='Sing')))
        self.assertEqual(p.context_rejection(doc[0],rule,pair),'adjective_replacement_ambiguity')
        doc[1].dep_='obj'
        self.assertEqual(p.context_rejection(doc[0],rule,pair),'adjective_nominative_subject')

    def test_prodrop_mood_rejects_alternative_subjunctive_reading(self):
        rule=next(r for r in json.loads(Path('config/linguistic-expansion/ro.json').read_text())['grammar'] if r.get('replacement_mood_veto'))
        doc=self.doc(['Vrea','să','meargă'],[0,2,0],['ROOT','mark','xcomp'],['VERB','PART','VERB'],['VerbForm=Fin','','VerbForm=Fin|Mood=Sub|Person=3|Tense=Pres'])
        pair=dict(before=dict(Mood='Sub'),after=dict(Mood='Ind',Person='3',Number='Sing'),replacement='merge')
        p=self.pack();p.analyses={('merge','VERB'):[dict(features=dict(VerbForm='Fin',Mood='Ind'))]}
        self.assertIsNone(p.context_rejection(doc[2],rule,pair))
        p.analyses[('merge','VERB')].append(dict(features=dict(VerbForm='Fin',Mood='Sub',Person='1')))
        self.assertEqual(p.context_rejection(doc[2],rule,pair),'subordinate_replacement_mood_ambiguity')
        # Incomplete dictionaries must not license 1sg subjunctive fac/merg.
        for form in ['fac','merg','vrea','ia','știe']:
            p.analyses[(form,'VERB')]=[dict(features=dict(VerbForm='Fin',Mood='Ind'))]
            self.assertEqual(p.context_rejection(doc[2],rule,dict(pair,replacement=form)),'subordinate_replacement_closed_forms')

    def test_infinitive_is_not_a_finite_subjunctive_reading(self):
        rule=next(r for r in json.loads(Path('config/linguistic-expansion/ro.json').read_text())['grammar'] if r.get('replacement_mood_veto'))
        morphology=[dict(lemma='merge',pos='VERB',forms=['meargă'],normative=True,features=dict(Mood='Sub',Person='3',Tense='Pres',VerbForm='Fin')),
                    dict(lemma='merge',pos='VERB',forms=['merge'],normative=True,features=dict(Mood='Ind',Person='3',Number='Sing',Tense='Pres',VerbForm='Fin')),
                    dict(lemma='merge',pos='VERB',forms=['merge'],normative=True,features=dict(Tense='Pres',VerbForm='Inf'))]
        compiled=compile_inflections('ro',morphology,[rule],dict(preserve_all_features=True))
        self.assertEqual(compiled[0]['mappings'],{'meargă':['merge']})
        morphology.append(dict(lemma='merge',pos='VERB',forms=['merge'],features=dict(VerbForm='Fin')))
        self.assertEqual(compile_inflections('ro',morphology,[rule])[0]['mappings'],{})

    def test_marker_attached_above_clause_is_bounded(self):
        rule=json.loads(Path('config/linguistic-expansion/ca.json').read_text())['grammar'][0]
        doc=self.doc(['Acaba','abans','que','arribin'],[0,0,3,1],['ROOT','advmod','mark','advcl'],['VERB','ADV','SCONJ','VERB'],['VerbForm=Fin','','','VerbForm=Fin|Tense=Pres|Number=Plur|Person=3|Mood=Sub'])
        pair=dict(before=dict(Mood='Sub'),after=dict(Mood='Ind'),replacement='arriben')
        self.assertIsNone(self.pack().context_rejection(doc[3],rule,pair))
        # A matching surface phrase attached to another clause is insufficient.
        doc[3].head=doc[0]
        self.assertEqual(self.pack().context_rejection(doc[3],rule,pair),'subordinate_marker')

    def test_weak_adjective_requires_lexical_number_and_nominative(self):
        from dala.contextual_mappings import candidates
        rule=next(r for r in json.loads(Path('config/linguistic-expansion/de.json').read_text())['contextual_rules'] if r.get('source_number')=='Sing')
        rule=dict(rule,head_forms={'frau':'Sing'})
        doc=self.doc(['Die','kleine','Frau','arbeitet'],[2,2,3,3],['det','amod','nsubj','ROOT'],['DET','ADJ','NOUN','VERB'],['Case=Nom|Number=Sing','Case=Nom|Number=Sing','Case=Nom|Number=Sing','VerbForm=Fin|Number=Sing'])
        edits=candidates(doc[:],dict(rules=[rule]),'de')
        self.assertEqual([(e.original,e.replacement) for e in edits],[('kleine','kleinen')])
        self.assertEqual(set(edits[0].protected_tokens),{0,1,2,3})
        self.assertEqual(candidates(doc[:],dict(rules=[dict(rule,head_forms={})]),'de'),[])
        doc[2].dep_='obj'
        self.assertEqual(candidates(doc[:],dict(rules=[rule]),'de'),[])

    def test_isolated_observed_edits_require_consensus_and_neighbours(self):
        from scripts.prepare_estonian_spelling import extract
        block=lambda corrections:'<mistake><original>a vigga b tekstt c</original>'+''.join('<correction>'+x+'</correction>' for x in corrections)+'</mistake>'
        out=extract(block(['a viga b tekst c','a viga b tekst c']),isolated_edits=True)
        self.assertEqual({(e['correct'],e['incorrect']) for e in out},{('viga','vigga'),('tekst','tekstt')})
        out=extract(block(['a viga b tekst c','a vigu b tekst c']),isolated_edits=True)
        self.assertEqual([(e['correct'],e['incorrect']) for e in out],[('tekst','tekstt')])
        self.assertEqual(extract(block(['a viga uus tekst c']),isolated_edits=True),[])

    def pack(self):
        p=MorphologyPack.__new__(MorphologyPack);p.profile={};p.analyses={};return p

    def test_source_review_bundle_is_checked_and_language_isolated(self):
        import hashlib
        from tempfile import TemporaryDirectory
        from scripts.expand_linguistic_inputs import apply_source_reviews
        with TemporaryDirectory() as tmp:
            source=Path(tmp)/'review.json';bundle=Path(tmp)/'bundle.json'
            source.write_text(json.dumps({'language':'fo','reviews':[]}))
            record={'path':str(source),'sha256':hashlib.sha256(source.read_bytes()).hexdigest()}
            bundle.write_text(json.dumps({'fo':record}))
            snapshot={'languages':[{'language':'fo'},{'language':'nn'}]}
            apply_source_reviews(snapshot,bundle)
            self.assertNotIn('source_review',snapshot['languages'][1])
            source.write_text(json.dumps({'language':'nn','reviews':[]}))
            with self.assertRaisesRegex(ValueError,'Source review changed'):apply_source_reviews(snapshot,bundle)
            record['sha256']=hashlib.sha256(source.read_bytes()).hexdigest();bundle.write_text(json.dumps({'fo':record}))
            with self.assertRaisesRegex(ValueError,'language mismatch'):apply_source_reviews(snapshot,bundle)

    def test_source_rejects_known_subject_parse_failures(self):
        p=self.pack();p.profile={'morphology_options':{'reject_case_marked_nominal_subject':True}}
        d=self.doc(['Ajunge','din','ministru'],[0,2,0],['ROOT','case','nsubj'],['VERB','ADP','NOUN'],['VerbForm=Fin','','Number=Sing'])
        self.assertEqual(p.sentence_rejection(d[:],set()),'source_case_marked_subject')
        p.profile={'morphology_options':{'reject_adjective_only_nominal_subject':True}}
        p.analyses={('drúgvur','ADJ'):[{'lemma':'drúgvur','features':{'Case':'Nom'}}]}
        d=self.doc(['gjørdist','drúgvur'],[0,0],['ROOT','nsubj'],['VERB','NOUN'],['VerbForm=Fin','Case=Nom'])
        self.assertEqual(p.sentence_rejection(d[:],set()),'source_adjectival_subject_parse')

    def test_faroese_title_adjective_is_protected(self):
        p=self.pack();p.profile={'morphology_options':{'protect_titlecase_nominal_heads':True}}
        rule=next(r for r in json.loads(Path('config/linguistic-expansion/fo.json').read_text())['grammar'] if r['context']=='nominal_agreement')
        d=self.doc(['Heiti','Stólurin'],[1,1],['amod','ROOT'],['ADJ','NOUN'],['',''])
        self.assertEqual(p.context_rejection(d[0],rule,{'before':{},'after':{}}),'nominal_title_risk')

    def test_predicate_agreement_requires_independent_subject_and_copula(self):
        rule=next(r for r in json.loads(Path('config/linguistic-expansion/fo.json').read_text())['grammar'] if r['context']=='predicative_adjective_agreement' and r['feature']=='Number')
        p=self.pack();p.analyses={('hundurin','NOUN'):[{'features':{'Number':'Sing'}}],('stórir','ADJ'):[{'features':{'Number':'Plur'}}]}
        d=self.doc(['Hundurin','er','stórur'],[2,2,2],['nsubj','cop','ROOT'],['NOUN','AUX','ADJ'],['Number=Sing|Case=Nom','VerbForm=Fin','Number=Sing|Case=Nom|Degree=Pos'])
        pair={'before':{'Number':'Sing'},'after':{'Number':'Plur'},'replacement':'stórir'}
        self.assertIsNone(p.context_rejection(d[2],rule,pair))
        p.analyses[('hundurin','NOUN')].append({'features':{'Number':'Plur'}})
        self.assertEqual(p.context_rejection(d[2],rule,pair),'predicate_subject_ambiguity')
        p.analyses[('hundurin','NOUN')].pop()
        p.analyses[('stórir','ADJ')].append({'features':{'Number':'Sing'}})
        self.assertEqual(p.context_rejection(d[2],rule,pair),'predicate_replacement_ambiguity')

    def doc(self,words,heads,deps,pos,morphs):
        from spacy.tokens import Doc
        import spacy
        return Doc(spacy.blank('xx').vocab,words=words,heads=heads,deps=deps,pos=pos,morphs=morphs,lemmas=[w.lower() for w in words])

    def test_subordinate_marker_guard_and_protection(self):
        rule=json.loads(Path('config/linguistic-expansion/es.json').read_text())['grammar'][0]
        rule=dict(rule,id='es_test')
        doc=self.doc(['Trabajo','para','que','puedas'],[0,3,1,0],['ROOT','mark','fixed','advcl'],['VERB','SCONJ','SCONJ','VERB'],['VerbForm=Fin|Mood=Ind','', '', 'VerbForm=Fin|Mood=Sub|Tense=Pres|Number=Sing|Person=2'])
        pair=dict(lemma='puedas',before=dict(VerbForm='Fin',Mood='Sub',Tense='Pres',Number='Sing',Person='2'),after=dict(Mood='Ind'))
        self.assertIsNone(self.pack().context_rejection(doc[3],rule,pair))
        edit=self.pack().edit(doc[:],doc[3],'puedes',rule)
        self.assertIn(2,edit.protected_tokens)
        rule['marker_phrases']=[['sin','que']]
        self.assertEqual(self.pack().context_rejection(doc[3],rule,pair),'subordinate_marker')

    def test_grapheme_operations_preserve_protected_digraphs(self):
        from dala.character_operations import replacements
        rule=json.loads(Path('config/linguistic-expansion/el.json').read_text())['spelling_generators'][0]
        self.assertTrue(replacements('πολιτικός',rule))
        self.assertEqual(replacements('κουκου',rule),())
        self.assertTrue(all(x!='κοικου' for x in replacements('κουκου',rule)))

    def test_contextual_pronouns_require_case_context_and_language(self):
        from dala.contextual_mappings import candidates
        rule=json.loads(Path('config/linguistic-expansion/en.json').read_text())['contextual_rules'][0]
        doc=self.doc(['They','work','with','me'],[1,1,1,2],['nsubj','ROOT','prep','pobj'],['PRON','VERB','ADP','PRON'],['','VerbForm=Fin','',''])
        edits=candidates(doc[:],{'rules':[rule]},'en')
        self.assertEqual([e.replacement for e in edits],['I'])
        self.assertEqual(edits[0].protected_tokens,(2,3))
        with self.assertRaises(ValueError):candidates(doc[:],{'rules':[rule]},'nl')
        rule=dict(rule,controllers=['without'])
        self.assertEqual(candidates(doc[:],{'rules':[rule]},'en'),[])

    def test_article_rule_does_not_guess_pronunciation(self):
        from dala.contextual_mappings import candidates
        rule=json.loads(Path('config/linguistic-expansion/en.json').read_text())['contextual_rules'][2]
        doc=self.doc(['a','university'],[1,1],['det','ROOT'],['DET','NOUN'],['','Number=Sing'])
        self.assertEqual(len(candidates(doc[:],{'rules':[rule]},'en')),1)
        doc=self.doc(['a','user'],[1,1],['det','ROOT'],['DET','NOUN'],['','Number=Sing'])
        self.assertEqual(candidates(doc[:],{'rules':[rule]},'en'),[])


    def test_adposition_cannot_flip_valid_case_alternative_or_wrong_order(self):
        rule=json.loads(Path('config/linguistic-expansion/fi.json').read_text())['grammar'][1]
        doc=self.doc(['Hän','tuli','talon','kanssa'],[1,1,1,2],['nsubj','ROOT','obl','case'],['PRON','VERB','NOUN','ADP'],['','VerbForm=Fin','Case=Gen|Number=Sing',''])
        pair=dict(lemma='talon',before=dict(Case='Gen',Number='Sing'),after=dict(Case='Nom',Number='Sing'))
        self.assertIsNone(self.pack().context_rejection(doc[2],rule,pair))
        rule['marker_order']='before'
        self.assertEqual(self.pack().context_rejection(doc[2],rule,pair),'adposition_order')

    def test_finite_negation_is_main_clause_only(self):
        from dala.contextual_mappings import candidates, permits
        rule=next(r for r in json.loads(Path('config/linguistic-expansion/de.json').read_text())['contextual_rules'] if r['context']=='finite_negation_swap')
        doc=self.doc(['Ich','komme','nicht','.'],[1,1,1,1],['nsubj','ROOT','advmod','punct'],['PRON','VERB','PART','PUNCT'],['','VerbForm=Fin','',''])
        edits=candidates(doc[:],{'rules':[rule]},'de')
        self.assertEqual(len(edits),1)
        self.assertEqual(edits[0].replacement,'nicht komme')
        self.assertTrue(permits(rule,edits[0]))
        doc=self.doc(['weil','ich','komme','nicht','.'],[2,2,2,2,2],['mark','nsubj','ROOT','advmod','punct'],['SCONJ','PRON','VERB','PART','PUNCT'],['','','VerbForm=Fin','',''])
        self.assertEqual(candidates(doc[:],{'rules':[rule]},'de'),[])

    def test_explicit_space_tokens_do_not_disable_word_order(self):
        from dala.contextual_mappings import candidates
        rule=next(r for r in json.loads(Path('config/linguistic-expansion/nb.json').read_text())['contextual_rules'] if r['context']=='finite_negation_swap')
        doc=self.doc(['Jeg',' ','kommer',' ','ikke','.'],[2,0,2,2,2,2],['nsubj','dep','ROOT','dep','advmod','punct'],['PRON','SPACE','VERB','SPACE','PART','PUNCT'],['','','VerbForm=Fin','','',''])
        edits=candidates(doc[:],{'rules':[rule]},'nb')
        self.assertEqual(len(edits),1)
        self.assertTrue(edits[0].replacement.startswith('ikke'))

    def test_subjunctive_copula_uses_clause_markers(self):
        rule=json.loads(Path('config/linguistic-expansion/fr.json').read_text())['grammar'][0]
        doc=self.doc(['travaille','pour','que','soient','heureux'],[0,4,4,4,0],['ROOT','mark','mark','cop','advcl'],['VERB','ADP','SCONJ','AUX','ADJ'],['VerbForm=Fin','','','Mood=Sub|VerbForm=Fin|Tense=Pres|Number=Plur|Person=3',''])
        pair=dict(before=dict(Mood='Sub'),after=dict(Mood='Ind'))
        self.assertIsNone(self.pack().context_rejection(doc[3],rule,pair))
        edit=self.pack().edit(doc[:],doc[3],'sont',dict(rule,id='fr_test'))
        self.assertTrue({1,2}.issubset(edit.protected_tokens))

    def test_romanian_subject_number_requires_independent_evidence(self):
        rule=json.loads(Path('config/linguistic-expansion/ro.json').read_text())['grammar'][1]
        doc=self.doc(['Vreau','să','vină','copilul','.'],[0,2,0,2,0],['ROOT','mark','ccomp','nsubj','punct'],['VERB','PART','VERB','NOUN','PUNCT'],['VerbForm=Fin','','Mood=Sub|VerbForm=Fin|Tense=Pres|Person=3','Case=Nom|Number=Sing',''])
        pair=dict(before=dict(Mood='Sub'),after=dict(Mood='Ind',Number='Sing',Person='3'))
        pack=self.pack();pack.analyses={('copilul','NOUN'):[dict(features=dict(Number='Sing'))]}
        self.assertIsNone(pack.context_rejection(doc[2],rule,pair))
        pack.analyses[('copilul','NOUN')].append(dict(features=dict(Number='Plur')))
        self.assertEqual(pack.context_rejection(doc[2],rule,pair),'subordinate_subject_ambiguity')
        pack.analyses={}
        self.assertEqual(pack.context_rejection(doc[2],rule,pair),'subordinate_subject_ambiguity')

    def test_finnish_quantity_protects_diphthongs_and_ng(self):
        from dala.character_operations import replacements
        rule=json.loads(Path('config/linguistic-expansion/fi.json').read_text())['spelling_generators'][0]
        # Only the internal ng unit is editable here; it must remain protected.
        self.assertEqual(replacements('ainga',rule),())
        self.assertIn('kirjoitta',replacements('kirjoita',rule))
        self.assertNotIn('kiirjoita',replacements('kirjoita',dict(rule,protected_graphemes=rule['protected_graphemes']+['ki'])))

if __name__=='__main__':unittest.main()
