"""Coverage-only execution contracts; no linguistic judgments in these fixtures."""
from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock, patch
import sqlite3

from dala.additional_v2 import sentence_candidates
from dala.edits import Corruption
from scripts.run_additional_v2 import coverage_required, worker_coverage_required, process, retry_pending
from scripts.run_additional_v2 import load_coverage_resolution
import json
import pytest


def test_scope_volume_and_family_requirements():
    targets={'train/representative':{1:10},'test/challenge':{1:2}}
    quotas={('train/representative',1):10,('test/challenge',1):1}
    families={('train/representative','grammar.a'):1000,('train/representative','grammar.b'):999}
    assert coverage_required('train/representative',targets,quotas,families,{'grammar.a','grammar.b'})=={'grammar.b'}
    assert coverage_required('test/challenge',targets,quotas,families,{'grammar.a'}) is None
    quotas['test/challenge',1]=2
    families['test/challenge','grammar.a']=100
    assert coverage_required('test/challenge',targets,quotas,families,{'grammar.a'})==frozenset()


def test_no_unrelated_composition_or_lexical_checks():
    sent=SimpleNamespace(text='cats run',start_char=0,end_char=8,start=0,end=2,doc=SimpleNamespace(ents=[]))
    rules=[{'id':'noun','family':'noun_number'},{'id':'verb','family':'verb_number_agreement'}]
    noun=Corruption('noun','noun_number',0,4,'cats','cat',(0,))
    verb=Corruption('verb','verb_number_agreement',5,8,'run','runs',(1,))
    adapter=SimpleNamespace(candidates=lambda s,b:[noun,verb])
    def compose(edits,*args,**kwargs):
        assert edits==[verb]
        return iter(())
    with patch('dala.additional_v2.compose',side_effect=compose) as composer:
        assert list(sentence_candidates(sent,{},adapter,{'rules':rules},required_families={'grammar.verb_number_agreement'}))==[]
        composer.assert_called_once()
    adapter.candidates=Mock(side_effect=AssertionError('No work for a completed scope'))
    assert list(sentence_candidates(sent,{},adapter,{'rules':rules},required_families=set()))==[]


def test_worker_refreshes_live_counts_and_does_not_parse_complete_scope():
    db=sqlite3.connect(':memory:')
    db.executescript('create table quotas(scope,k,n);create table families(scope,family,n);')
    scope='train/representative'
    db.execute('insert into quotas values(?,?,?)',(scope,1,10))
    db.execute('insert into families values(?,?,?)',(scope,'grammar.a',999))
    worker=dict(coverage_db=db,coverage_targets={scope:{1:10}},coverage_families={'grammar.a'},prior=Mock(),adapter=Mock(),profile={})
    with patch('scripts.run_additional_v2.WORKER',worker):
        assert worker_coverage_required(scope)=={'grammar.a'}
        db.execute('update families set n=1000')
        assert worker_coverage_required(scope)==frozenset()
        result=process(('fresh',dict(document_id='doc',split='train',text='unused')))
        assert result['counts']=={'coverage_skip_complete_scope':1}
        assert not result['pairs'] and not result['controls']
        worker['adapter'].paragraphs.assert_not_called()
        result=retry_pending(('pending',dict(kind='pair',pair=dict(split='train',view='representative',document_id='doc',edits=[{'taxonomy':{'family':'grammar.a'}}]))))
        assert result['counts']=={'coverage_skip_obsolete_retry':1}
    db.close()


def test_irrelevant_sentence_never_reaches_checker_or_creates_control():
    sent=SimpleNamespace(text='cats run',start_char=0,end_char=8,start=0,end=2,doc=SimpleNamespace(ents=[]))
    adapter=SimpleNamespace(paragraphs=lambda d:[(d['text'],0)],sentence_rejection=lambda s,m:None,
        candidates=lambda s,b:[Corruption('noun','noun_number',0,4,'cats','cat',(0,))])
    prior=Mock();prior.text_splits.return_value=set()
    checker=Mock()
    worker=dict(prior=prior,adapter=adapter,profile={'language':'xx'},excluded=set(),misspellings=set(),
        book={'rules':[{'id':'noun','family':'noun_number'}]},checker=checker,nlp=lambda text:SimpleNamespace(sents=[sent]))
    with patch('scripts.run_additional_v2.WORKER',worker),patch('scripts.run_additional_v2.worker_coverage_required',return_value={'grammar.verb_number_agreement'}):
        result=process(('fresh',dict(document_id='doc',split='train',text='cats run',document_lineage='unknown')))
    checker.screen.assert_not_called()
    assert result['counts']['coverage_no_required_edit']==1
    assert result['pairs']==result['controls']==[]


def test_explicit_waiver_never_fakes_counts_or_waives_volume(tmp_path):
    scope='test/challenge';family='grammar.preposition_case'
    path=tmp_path/'resolution.json'
    row=dict(scope=scope,family=family,status='waived',reason='Bounded source opportunity exhausted',evidence='receipt.json')
    path.write_text(json.dumps(dict(language='xx',waivers=[row])))
    assert load_coverage_resolution(path,'xx',{scope},{family})==[row]
    counts={(scope,family):7};quotas={(scope,1):10}
    assert coverage_required(scope,{scope:{1:10}},quotas,counts,{family},{(scope,family)})==frozenset()
    assert counts=={(scope,family):7}
    assert coverage_required(scope,{scope:{1:11}},quotas,counts,{family},{(scope,family)}) is None
    with pytest.raises(ValueError):load_coverage_resolution(path,'other',{scope},{family})
    with pytest.raises(ValueError):load_coverage_resolution(path,'xx',{scope},{'different'})
    row.pop('evidence');path.write_text(json.dumps(dict(language='xx',waivers=[row])))
    with pytest.raises(ValueError):load_coverage_resolution(path,'xx',{scope},{family})


def test_local_coverage_snapshot_refreshes_each_call_and_fails_closed(tmp_path):
    from scripts.dala_v2 import write
    scope='train/representative';path=tmp_path/'coverage.json'
    with patch('scripts.run_additional_v2.WORKER',{'coverage_snapshot':path}):
        write(path,{scope:None})
        assert worker_coverage_required(scope) is None
        write(path,{scope:['grammar.a']})
        assert worker_coverage_required(scope)=={'grammar.a'}
        write(path,{scope:[]})
        assert worker_coverage_required(scope)==frozenset()
        path.unlink()
        with pytest.raises(FileNotFoundError):worker_coverage_required(scope)


def test_checkpoint_keeps_resume_counts_atomic_with_candidate_rows(tmp_path):
    from scripts.run_additional_v2 import commit_progress
    path=tmp_path/'progress.sqlite';db=sqlite3.connect(path)
    db.executescript('create table candidates(id primary key);create table metrics(key primary key,value);create table quotas(scope,k,n,primary key(scope,k));create table families(scope,family,n,primary key(scope,family));')
    db.execute('insert into candidates values(1)')
    commit_progress(db,{'retained_pairs':1},{('train',1):1},{('train','grammar.a'):1})
    db.execute('insert into candidates values(2)')
    # An interrupted next batch has no checkpoint. Resume sees neither its
    # candidate nor inconsistent higher counters.
    db.close();db=sqlite3.connect(path)
    assert db.execute('select count(*) from candidates').fetchone()==(1,)
    assert dict(db.execute('select * from metrics'))=={'retained_pairs':1}
    assert db.execute('select n from quotas').fetchone()==(1,)
    assert db.execute('select n from families').fetchone()==(1,)
    db.close()


def test_surface_guard_is_conservative_and_never_bypasses_legacy_overlap_checks():
    from scripts.run_additional_v2 import coverage_surface_possible
    worker=dict(surface_guard_enabled=True,book={'rules':[dict(id='mood',family='subordinate_mood',operator='dictionary_inflection',mappings={'کند':['می‌کند']})]})
    family={'grammar.subordinate_mood'}
    assert not coverage_surface_possible('او رفت',family,worker)
    assert coverage_surface_possible('او کند',family,worker)
    assert coverage_surface_possible('می‌کند',family,worker)  # Conservative substring, not a guessed tokenization.
    assert coverage_surface_possible('او رفت',None,worker)  # Volume generation unchanged.
    assert coverage_surface_possible('او رفت',{'grammar.object_marking'},worker)  # Unknown rule stays parseable.
    worker['surface_guard_enabled']=False
    assert coverage_surface_possible('او رفت',family,worker)


def test_recovery_targets_attempt_only_explicit_underfilled_families():
    scope='train/representative'
    targets={scope:{1:0}}
    goals={scope:{'grammar.a':5000,'grammar.b':2000}}
    families={(scope,'grammar.a'):1500,(scope,'grammar.b'):2000}
    assert coverage_required(scope,targets,{},families,{'grammar.a','grammar.b','spelling.a'},family_targets=goals)=={'grammar.a'}
    families[scope,'grammar.a']=5000
    assert coverage_required(scope,targets,{},families,{'grammar.a','grammar.b','spelling.a'},family_targets=goals)==frozenset()
