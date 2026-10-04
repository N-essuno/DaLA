"""Cross-release identity and CPU screening shared by additional-only v2 stages."""
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sqlite3
import unicodedata

from .coverage_v2 import digest, taxonomy
from .composition_v2 import compose, pair_from_edits, validate_structure
from .audit_v2 import pair_signature

VERSION = 'additional-v2.1'


def normalized(text):
    # Do not remove diacritics, case, or punctuation: these can encode real errors.
    return ' '.join(unicodedata.normalize('NFC', text).split())


def text_key(text):
    return hashlib.sha256(normalized(text).encode()).hexdigest()


def pair_key(original, corrupted):
    return digest([text_key(original), text_key(corrupted)])


class PriorIndex:
    def __init__(self, path, writable=False):
        self.db = sqlite3.connect(str(path) if writable else f'file:{Path(path).resolve()}?mode=ro', uri=not writable)
        if not writable:
            self.db.execute('pragma query_only=ON')
            self.db.execute('pragma mmap_size=536870912')
            self.db.execute('pragma cache_size=-16384')
        if writable:
            self.db.executescript('''
                create table if not exists pairs (key text primary key);
                create table if not exists clean (key text primary key);
                create table if not exists originals (key text primary key);
                create table if not exists texts (key text, split text, primary key(key,split));
                create table if not exists documents (key text, split text, primary key(key,split));
            ''')
    def has_pair(self, original, corrupted):
        return self.db.execute('select 1 from pairs where key=?',(pair_key(original,corrupted),)).fetchone() is not None
    def has_clean(self, text):
        return self.db.execute('select 1 from clean where key=?',(text_key(text),)).fetchone() is not None
    def has_original(self, text):
        return self.db.execute('select 1 from originals where key=?',(text_key(text),)).fetchone() is not None
    def text_splits(self, text):
        return {r[0] for r in self.db.execute('select split from texts where key=?',(text_key(text),))}
    def document_splits(self, doc):
        return {r[0] for r in self.db.execute('select split from documents where key=?',(doc,))}
    def conflict(self, original, corrupted, document, split):
        return bool((self.text_splits(original) | self.text_splits(corrupted) | self.document_splits(document)) - {split})
    def add_row(self, original, corrupted, split, clean=False, document=None, paired=True):
        if clean:
            self.db.execute('insert or ignore into clean values(?)',(text_key(original),))
        elif paired:
            self.db.execute('insert or ignore into pairs values(?)',(pair_key(original,corrupted),))
        if clean or paired:
            self.db.execute('insert or ignore into originals values(?)',(text_key(original),))
        for text in {original,corrupted}:
            self.db.execute('insert or ignore into texts values(?,?)',(text_key(text),split))
        if document:
            self.db.execute('insert or ignore into documents values(?,?)',(document,split))
    def close(self): self.db.close()


def sentence_candidates(sent, parent, adapter, book, round_number=0, supports=None, diagnostics=None, required_families=None):
    """Use the same language adapters and composer as diagnostic v2 generation."""
    rules={r['id']:r for r in book['rules']}
    if required_families is not None and not required_families:return
    edits=adapter.candidates(sent,book)
    if required_families is not None:
        edits=[e for e in edits if taxonomy(dict(rule_id=e.rule_id,original=e.original,replacement=e.replacement),rules)['family'] in required_families]
    if diagnostics is not None:
        diagnostics.update('available_family:'+taxonomy(dict(rule_id=e.rule_id,original=e.original,replacement=e.replacement),rules)['family'] for e in edits)
    if hasattr(adapter,'recognized'):
        edits=[e for e in edits if e.corruption_type!='spelling' or
               (adapter.recognized(e.original.lower()) and not adapter.recognized(e.replacement.lower()))]
    labels={(e.rule_id,e.start,e.replacement):taxonomy(dict(rule_id=e.rule_id,original=e.original,replacement=e.replacement),rules) for e in edits}
    named=[(max(ent.start_char,sent.start_char)-sent.start_char,min(ent.end_char,sent.end_char)-sent.start_char)
           for ent in sent.doc.ents if ent.start<sent.end and ent.end>sent.start]
    for chosen in compose(edits,sent.text,round_number=round_number,labels=labels,family_support=supports or {}):
        p=pair_from_edits(parent,chosen,rules)
        p.update(candidate_origin='new_composition',named_spans=named)
        for e in p['edits']:
            e['original_lemmas']=[t.lemma_ for t in sent if e['start']<=t.idx-sent.start_char<e['end']]
        yield p


def screen_pair(p, checker):
    validate_structure(p)
    checks=[]
    for e in p['edits']:
        isolated=dict(e,corrupted_start=e['start'],corrupted_end=e['start']+len(e['replacement']))
        bad=p['original'][:e['start']]+e['replacement']+p['original'][e['end']:]
        evidence,reason=checker.screen(p['original'],bad,[isolated],p.get('named_spans',[]))
        if reason:return reason
        checks.append(evidence)
    combined,reason=checker.screen(p['original'],p['corrupted'],p['edits'],p.get('named_spans',[]))
    if reason:return reason
    p['screening_v2']=dict(status='pass',pair_sha256=pair_signature(p),isolated_checks=checks,combined=combined,software=checker.software)
    return None


@contextmanager
def local_checker(profile, directory, adapter=None):
    """Worker-local caches; never share non-thread-safe morphology handles."""
    import copy
    from contextlib import ExitStack
    profile=copy.deepcopy(profile);directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    language=profile['language'];settings=profile.setdefault('checker',{})
    settings.update(cache_path=str(directory/'source.sqlite'),instances=1,workers=1)
    with ExitStack() as stack:
        if language in {'en','nl','da'}:
            from .language_check import LanguageCheck,local_server
            url=stack.enter_context(local_server(instance='additional-'+language,threads=1,heap='4g'))
            checker=LanguageCheck(url,directory/'checker.sqlite',dialects=settings.get('dialects',[language]),
                                  lexical_carrier=settings.get('lexical_carrier','The word is '),
                                  hard_rule_ids=settings.get('hard_rule_ids',()),commit_batch_size=128)
        else:
            from .morphology_check import MorphologyCheck
            checker=MorphologyCheck(profile,adapter=adapter)
        stack.callback(checker.close)
        if settings.get('grammar_rule_ids_pending_gpu_audit'):
            checker=SelectedGrammarCheck(checker,settings['grammar_rule_ids_pending_gpu_audit'])
        yield GeneratorGrammarCheck(checker) if settings.get('grammar_verification')=='generator_constraints_pending_gpu_audit' else checker


class GeneratorGrammarCheck:
    """For explicit packs lacking an independent grammar detector (e.g. Danish).

    Source diagnostics and spelling detection remain required. Grammar errors
    are licensed by generator constraints and MUST still pass the GPU audit.
    """
    def __init__(self, checker):
        self.checker=checker
        self.software=dict(checker.software,corrupted_grammar_independently_verified=False,
                           grammar_verification='generator_constraints_pending_gpu_audit')
    def screen(self, original, corrupted, edits, named_spans=()):
        source,reason=self.checker.screen(original,original,[],named_spans)
        if reason:return None,reason
        spelling=[e for e in edits if e['corruption_type']=='spelling']
        if spelling:
            evidence,reason=self.checker.screen(original,corrupted,spelling,named_spans)
            if reason:return None,reason
        else:evidence=None
        return dict(source=source,spelling=evidence,grammatical_validity='generator_constraint_only_requires_audit'),None


class SelectedGrammarCheck:
    """Explicitly approved rule constraints supplement an abstaining detector.

    Source errors, spelling checks and all other grammar requirements still apply.
    These candidates require subsequent GPU audit, as with morphology packs.
    """
    def __init__(self,checker,rule_ids):
        self.checker=checker;self.rule_ids=frozenset(rule_ids)
        self.software=dict(checker.software,grammar_rule_ids_pending_gpu_audit=sorted(self.rule_ids))
    def screen(self,original,corrupted,edits,named_spans=()):
        evidence,reason=self.checker.screen(original,corrupted,edits,named_spans)
        approved=[e for e in edits if e['rule_id'] in self.rule_ids and e['corruption_type']!='spelling']
        if reason!='checker_missed_edit' or not approved:return evidence,reason
        other=[e for e in edits if e not in approved]
        evidence,reason=self.checker.screen(original,corrupted,other,named_spans)
        if reason:return None,reason
        return dict(independent_checks=evidence,
                    generator_only_rule_ids=[e['rule_id'] for e in approved],
                    grammatical_validity='selected_generator_constraints_pending_gpu_audit'),None
