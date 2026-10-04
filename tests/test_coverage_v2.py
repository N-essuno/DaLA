import copy
import json
from pathlib import Path
import tempfile
import unittest

from dala.edits import Corruption
from dala.coverage_v2 import allocation, digest, evaluation_view, policy, spelling_mechanism, summarize, taxonomy
from dala.composition_v2 import compose, independent, pair_from_edits, validate_structure
from dala.audit_v2 import accepted, validate_judgment, VERSION, PROMPT, SCHEMA, pair_signature
from dala.release_v2 import validate_export


def judgment(k):
    return dict(original_correct='yes',corrupted_incorrect='yes',meaning_preserved='yes',composition_valid='yes',
        edits=[dict(index=i,introduces_error='yes',remains_error='yes',plausible='yes') for i in range(k)],reason='Test fixture, not linguistic evidence')


def audited(p):
    p=copy.deepcopy(p)
    p['screening_v2']=dict(status='pass',pair_sha256=pair_signature(p),isolated_checks=[{'test_only':True} for e in p['edits']])
    p['audit']=dict(version=VERSION,model='test-only',model_revision='test-only',prompt_sha256=digest([PROMPT,SCHEMA]),
        pair_sha256=pair_signature(p),isolated=[judgment(1) for e in p['edits']],combined=judgment(len(p['edits'])))
    return p


def fixture(index,k,split='train',document_id=None):
    # Separate families avoid an artificial cap bottleneck in solver tests.
    family=['subject_verb_agreement','noun_number','adjective_number','adjective_gender','pronoun_case'][index//2%5] if index%2==0 else 'spelling'
    spelling=['transpose_internal','delete_internal','substitute_character','duplicate_consonant','delete_doubled_consonant'][index//2%5]
    rid='test:'+str(index%10)
    rule=dict(id=rid,family=family,operator='character_edit' if family=='spelling' else 'test',operation=spelling)
    original=' '.join(['word']*k)+f' unique{index}'
    p=dict(original=original,document_id=document_id or f'doc{index}',language='en',split=split,
           source_name='test',url='https://example.invalid',license='test')
    edits=[Corruption(rid,family,5*i,5*i+4,'word','wrod',(i,)) for i in range(k)]
    return audited(pair_from_edits(p,edits,{rid:rule}))


class RetentionTests(unittest.TestCase):
    def test_exact_preservation_resume_and_incompatible_pair(self):
        import sqlite3
        from scripts.dala_v2 import retain_existing_pair
        db=sqlite3.connect(':memory:')
        db.execute('create table retained_parent_pairs (id text primary key, split text, input_status text, payload text)')
        db.execute('create table candidates (id text primary key, split text, view text, original text, payload text)')
        db.execute('create table retention_status (id text primary key, status text, reason text)')
        book={'rules':[dict(id='typo',family='spelling',correct='word',incorrect='wrod')]}
        parent=pair_from_edits(dict(original='word here',document_id='doc',language='en',split='train'),
            [Corruption('typo','spelling',0,4,'word','wrod',(0,))],{'typo':book['rules'][0]})
        parent=audited(parent)
        self.assertTrue(accepted(parent))
        for _ in range(2):
            self.assertEqual(retain_existing_pair(db,parent,'legacy_task_row_admission',book),'candidate_requires_v2_audit')
        self.assertEqual(db.execute('select count(*) from candidates').fetchone()[0],1)
        raw=json.loads(db.execute('select payload from retained_parent_pairs').fetchone()[0])
        self.assertEqual(raw,json.loads(json.dumps(parent)))
        candidate=json.loads(db.execute('select payload from candidates').fetchone()[0])
        self.assertEqual(candidate['corrupted'],parent['corrupted'])
        self.assertEqual(candidate['prior_audit'],parent['audit'])
        self.assertFalse(accepted(candidate))
        self.assertNotIn('audit',candidate)
        self.assertNotIn('screening_v2',candidate)
        broken=copy.deepcopy(parent);broken['pair_id']='unsupported';broken['edits'][0]['rule_id']='unknown'
        self.assertEqual(retain_existing_pair(db,broken,'legacy',book),'retained_only')
        self.assertEqual(db.execute('select count(*) from retained_parent_pairs').fetchone()[0],2)
        self.assertEqual(db.execute('select count(*) from candidates').fetchone()[0],1)
        changed=copy.deepcopy(parent);changed['original']='changed'
        with self.assertRaises(ValueError):retain_existing_pair(db,changed,'legacy',book)
        db.close()


class CoverageTests(unittest.TestCase):
    def test_allocation(self):
        self.assertEqual(list(allocation(32).values()),[16,8,4,2,1,1])
        for n in range(100):self.assertEqual(sum(allocation(n).values()),n)

    def test_word_ids_do_not_split_mechanism(self):
        rules={str(i):dict(id=str(i),family='spelling') for i in range(2)}
        es=[dict(rule_id='0',original='that',replacement='taht'),dict(rule_id='1',original='word',replacement='wrod')]
        self.assertEqual(taxonomy(es[0],rules)['family'],taxonomy(es[1],rules)['family'])

    def test_unknown_type_rejected(self):
        with self.assertRaises(ValueError):taxonomy(dict(rule_id='x'),{'x':dict(id='x',family='unreviewed')})

    def test_spelling_mechanisms(self):
        self.assertEqual(spelling_mechanism('letter','leter'),'delete_doubled_consonant')
        self.assertEqual(spelling_mechanism('word','worrd'),'duplicate_consonant')
        self.assertEqual(spelling_mechanism('word','wird'),'substitute_character')

    def test_caps_use_rows_not_edits(self):
        p=fixture(0,6)
        report=next(iter(summarize([p]).values()))
        self.assertEqual(report['families']['grammar.subject_verb_agreement'],1)
        self.assertEqual(report['error_counts'],{6:1})

    def test_mixed_counts_twice(self):
        p=fixture(0,2);p['edits'][1]['taxonomy']=dict(family='spelling.transpose_internal',category='spelling',evidence='generated')
        self.assertEqual(next(iter(summarize([p]).values()))['categories'],dict(grammar=1,spelling=1))

    def test_views_document_stable(self):
        self.assertEqual(evaluation_view('doc','test'),evaluation_view('doc','validation'))
        self.assertEqual(evaluation_view('doc','train'),'representative')

    def test_rare_grammar_not_crowded_out(self):
        text='one two six'
        es=[Corruption('g','noun_number',0,3,'one','ones',(0,)),
            Corruption('s','spelling',4,7,'two','tow',(1,)),
            Corruption('s','spelling',8,11,'six','sxi',(2,))]
        cs=list(compose(es,text,family_support={'noun_number':1,'spelling':1000}))
        self.assertEqual(cs[0][0].rule_id,'g')
        self.assertTrue(any(len(c)==2 and all(e.rule_id=='s' for e in c) for c in cs))
        self.assertTrue(any({e.rule_id for e in c}=={'s','g'} for c in cs))

    def test_composition_count_and_determinism(self):
        text='a b c d e f'
        edits=[Corruption('x','spelling',i*2,i*2+1,text[i*2],str(i),(i,)) for i in range(6)]
        first=list(compose(edits,text))
        self.assertEqual({len(c) for c in first},set(range(1,7)))
        self.assertEqual(first,list(compose(list(reversed(edits)),text)))
        self.assertTrue(all(len(c)<=6 for c in first))

    def test_dependencies_and_same_site(self):
        a=Corruption('a','noun_number',0,3,'one','two',(0,2))
        b=Corruption('b','subject_verb_agreement',4,7,'has','have',(2,3))
        self.assertFalse(independent(a,b))
        self.assertFalse(independent(a,Corruption('x','spelling',1,2,'n','x',(9,))))

    def test_roundtrip_offsets(self):
        p=fixture(0,3);self.assertTrue(validate_structure(p))
        p['edits'][1]['corrupted_start']+=1
        with self.assertRaises(ValueError):validate_structure(p)

    def test_audit_rejects_missing_or_duplicate_errors(self):
        a=judgment(2);a['edits'][1]['index']=0
        with self.assertRaises(ValueError):validate_judgment(a,2)
        with self.assertRaises(ValueError):validate_judgment(judgment(1),2)

    def test_audit_rejects_uncertainty_and_cancellation(self):
        p=fixture(0,2);self.assertTrue(accepted(p))
        p['audit']['combined']['composition_valid']='no';self.assertFalse(accepted(p))
        p=fixture(0,2);p['audit']['isolated'][1]['edits'][0]['plausible']='uncertain';self.assertFalse(accepted(p))

    def test_old_or_changed_audit_rejected(self):
        p=fixture(0,1);p['audit']['version']='old';self.assertFalse(accepted(p))
        p=fixture(0,1);p['original']+='changed';self.assertFalse(accepted(p))

    def test_screening_required(self):
        p=fixture(0,1);del p['screening_v2'];self.assertFalse(accepted(p))


try:
    import scipy.optimize
    HAS_SCIPY=True
except ImportError:
    HAS_SCIPY=False


@unittest.skipUnless(HAS_SCIPY,'SciPy selection dependency unavailable')
class SelectionTests(unittest.TestCase):
    def test_feasible_full_geometry(self):
        from dala.selection_v2 import select_group
        pairs=[];index=0
        for k,n in allocation(320).items():
            for _ in range(n):pairs.append(fixture(index,k));index+=1
        chosen,receipt=select_group(pairs,320,time_limit=30)
        self.assertEqual(len(chosen),320)
        self.assertEqual(receipt['status'],'compliant')
        self.assertFalse(next(iter(summarize(chosen).values()))['violations'])
        self.assertEqual([p['pair_id'] for p in chosen],[p['pair_id'] for p in select_group(list(reversed(pairs)),320,time_limit=30)[0]])

    def test_single_error_pool_cannot_claim_v2(self):
        from dala.selection_v2 import select_group
        chosen,r=select_group([fixture(i,1) for i in range(64)],64,time_limit=10)
        self.assertEqual(chosen,[]);self.assertEqual(r['status'],'insufficient_compliant_pool')

    def test_unaudited_input_refused(self):
        from dala.selection_v2 import select_group
        p=fixture(0,1);del p['audit']
        with self.assertRaises(ValueError):select_group([p],32)

    def test_wrong_partition_refused(self):
        from dala.selection_v2 import select_group
        with self.assertRaises(ValueError):select_group([fixture(0,1),fixture(1,1,'test')],32)

    def test_generic_spelling_cannot_fill_release(self):
        from dala.selection_v2 import select_group
        ps=[];i=0
        for k,n in allocation(64).items():
            for _ in range(n):ps.append(fixture(i*10+1,k));i+=1
        chosen,r=select_group(ps,64,time_limit=10)
        self.assertEqual(chosen,[])

    def test_challenge_and_reference(self):
        from dala.selection_v2 import select_group
        ps=[];i=0
        for k,n in allocation(320).items():
            for _ in range(n):ps.append(fixture(i,k));i+=1
        a,ra=select_group(ps,320,challenge=True,time_limit=10)
        reference={f:v/320 for f,v in next(iter(summarize(a).values()))['families'].items()}
        b,rb=select_group(ps,320,reference=reference,time_limit=10)
        self.assertEqual(len(b),320);self.assertEqual(rb['training_reference'],reference)


class ExportTests(unittest.TestCase):
    def test_two_views_clean_controls_and_no_label_inputs(self):
        from argparse import Namespace
        from unittest.mock import patch
        from scripts.dala_v2 import export,rows
        # Export plumbing uses a controlled taxonomy fixture; this test makes
        # no claim that synthetic test judgments are linguistic evidence.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=[];i=0
            for split,view in [('train','representative'),('validation','representative'),('validation','challenge'),('test','representative'),('test','challenge')]:
                for k,n in allocation(320).items():
                    for _ in range(n):
                        doc=f'doc{i}'
                        while evaluation_view(doc,split)!=view:doc+='x'
                        data.append(fixture(i,k,split,doc));i+=1
            input_path=root/'selected.jsonl';input_path.write_text(''.join(json.dumps(p)+'\n' for p in data))
            inv=root/'inventory.json';inv.write_text('{}')
            entry=dict(profile=dict(prompts=dict(acceptability='Accept?',correction='Correct.')))
            def fake_tax(e,rules):return e['taxonomy']
            structural=lambda pair,book:validate_structure(pair)
            with patch('scripts.dala_v2.entries',return_value=[entry]),patch('scripts.dala_v2.check_sources'),patch('scripts.dala_v2.book_for',return_value={'rules':[]}),patch('scripts.dala_v2.taxonomy',side_effect=fake_tax),patch('dala.composition_v2.validate_rule_edits',side_effect=structural),patch('dala.release_v2.validate_rule_edits',side_effect=structural):
                export(Namespace(input=input_path,output=root/'package',inventory=inv))
            for p in (root/'package/data').rglob('*.gz'):
                rs=list(rows(p));self.assertEqual(len(rs),640)
                self.assertEqual(sum(r['metadata']['variant']=='clean' for r in rs),320)
                self.assertTrue(all(set(r)=={'messages','metadata'} for r in rs))
                if 'correction' in str(p):
                    for r in rs:
                        if r['metadata']['variant']=='clean':
                            self.assertEqual(r['messages'][0]['content'].split('\n\n',1)[1],r['messages'][1]['content'])
            self.assertEqual(len(list((root/'package/data').rglob('*.gz'))),10)


if __name__=='__main__':unittest.main()
