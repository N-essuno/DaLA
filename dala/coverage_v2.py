"""Versioned coverage policy, edit taxonomy and independently recomputed counts.

No legacy profile imports this module. Morphology labels describe linguistic
families; spelling labels describe edit mechanisms, never individual words.
"""
from collections import Counter, defaultdict
import hashlib
import json
from functools import lru_cache
from pathlib import Path

POLICY_PATH = Path(__file__).resolve().parents[1] / 'config/coverage_v2.json'


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':')).encode()).hexdigest()


@lru_cache(maxsize=1)
def policy():
    return json.loads(POLICY_PATH.read_text())


def allocation(n):
    """Largest-remainder integer allocation; deterministic low-k tie breaking."""
    weights = policy()['error_weights']
    out = [n * w // 32 for w in weights]
    for i in sorted(range(6), key=lambda i: (-(n * weights[i] % 32), i))[:n-sum(out)]:
        out[i] += 1
    return {i+1: v for i, v in enumerate(out)}


def spelling_mechanism(original, replacement):
    """Classify topology of an attested edit, not correctness or frequency."""
    a, b = original.lower(), replacement.lower()
    if a == b:
        return 'capitalization' if original != replacement else 'unresolved'
    if any(c.isspace() for c in a+b):
        return 'word_boundary'
    if len(a) == len(b):
        changed = [i for i in range(len(a)) if a[i] != b[i]]
        if len(changed) == 2:
            i, j = changed
            if j == i+1 and a[i] == b[j] and a[j] == b[i]:
                return 'transpose_internal'
        if len(changed) == 1:
            return 'substitute_character'
    if len(a) == len(b)+1:
        positions = [i for i in range(len(a)) if a[:i]+a[i+1:] == b]
        if positions:
            doubled = any((i and a[i] == a[i-1]) or (i+1 < len(a) and a[i] == a[i+1]) for i in positions)
            return 'delete_doubled_consonant' if doubled and all(a[i] not in 'aeiouy' for i in positions) else 'delete_internal'
    if len(b) == len(a)+1:
        positions = [i for i in range(len(b)) if b[:i]+b[i+1:] == a]
        if positions:
            doubled = any((i and b[i] == b[i-1]) or (i+1 < len(b) and b[i] == b[i+1]) for i in positions)
            return 'duplicate_consonant' if doubled and all(b[i] not in 'aeiouy' for i in positions) else 'insert_character'
    return 'lexical_other'


def taxonomy(edit, rules):
    r = rules[edit['rule_id']]
    family = r.get('family', r['id'])
    if family in {'spelling', 'corrupt_spelling'}:
        op = r.get('operation') if r.get('operator') == 'character_edit' else spelling_mechanism(edit['original'], edit['replacement'])
        if op not in {'transpose_internal','delete_internal','substitute_character','delete_doubled_consonant',
                      'duplicate_consonant','substitute_grapheme','capitalization','word_boundary','insert_character','lexical_other'}:
            raise ValueError('Unresolved spelling mechanism: '+str(op))
        return dict(category='spelling', family='spelling.'+op,
                    evidence='generated' if r.get('operator') == 'character_edit' else 'lexical')
    if family == 'word_boundary_spelling':
        return dict(category='spelling',family='spelling.word_boundary',evidence='contextual_rule')
    if family in {'flip_far_for','real_word_confusion'}:
        return dict(category='spelling', family='spelling.real_word_confusion', evidence='contextual_rule')
    if family not in policy()['grammar_families']:
        raise ValueError('Unclassified family: '+family)
    return dict(category='grammar', family='grammar.'+family, evidence='contextual_rule')


def evaluation_view(document_id, split):
    if split == 'train':
        return 'representative'
    if split not in {'validation', 'test'}:
        raise ValueError('Invalid split')
    return ('representative', 'challenge')[int(digest([policy()['seed'], document_id, 'view'])[:8], 16) % 2]


def memberships(pair):
    return ({e['taxonomy']['family'] for e in pair['edits']},
            {e['taxonomy']['category'] for e in pair['edits']})


def configured_families(book):
    result=set();rules={r['id']:r for r in book['rules']}
    for r in book['rules']:
        if not r.get('active',True):continue
        family=r.get('family',r['id'])
        if r.get('operator')=='token_fallback':continue
        if family not in {'spelling','corrupt_spelling'} or r.get('operator')=='character_edit':
            result.add(taxonomy(dict(rule_id=r['id'],original='',replacement=''),rules)['family']);continue
        mappings=[]
        if 'correct' in r:mappings=[(r['correct'],r['incorrect'])]
        elif 'mappings' in r:mappings=[(a,b) for a,bs in r['mappings'].items() for b in bs]
        else:mappings=[(a,b) for branch in r.get('branches',[]) for a,b in branch['mapping'].items()]
        for a,b in mappings:
            result.add(taxonomy(dict(rule_id=r['id'],original=a,replacement=b),rules)['family'])
    return sorted(result)


def summarize(pairs):
    groups = {}
    for p in pairs:
        key = (p['language'], p['split'], p.get('view', evaluation_view(p['document_id'], p['split'])))
        if key not in groups:
            groups[key] = dict(n=0, families=Counter(), categories=Counter(), errors=Counter(),
                               sources=Counter(), mechanisms=Counter(), words=defaultdict(set),
                               substitutions=defaultdict(Counter), documents=defaultdict(set),lemmas=defaultdict(set))
        g = groups[key]; g['n'] += 1
        fs, cs = memberships(p)
        g['families'].update(fs); g['categories'].update(cs); g['errors'][len(p['edits'])] += 1
        g['sources'][p.get('source_name', 'unknown')] += 1
        for f in fs:
            g['documents'][f].add(p['document_id'])
        for e in p['edits']:
            f = e['taxonomy']['family']
            g['mechanisms'][e['taxonomy']['evidence']] += 1
            g['words'][f].add(e['original'].lower())
            g['lemmas'][f].update(x for x in e.get('original_lemmas',[]) if x)
            g['substitutions'][f][(e['original'].lower(), e['replacement'].lower())] += 1
    result = {}
    for key, g in sorted(groups.items()):
        n = g['n']; families = dict(g['families']); categories = dict(g['categories'])
        violations = ([f'family:{f}' for f, v in families.items() if 5*v > n] +
                      [f'category:{c}' for c, v in categories.items() if 3*v > 2*n])
        target = allocation(n)
        if any(g['errors'][k] != v for k, v in target.items()) or any(k not in target for k in g['errors']):
            violations.append('error_count_distribution')
        result['/'.join(key)] = dict(pairs=n, families=families, categories=categories,
            error_counts=dict(g['errors']), error_count_target=target, sources=dict(g['sources']),
            evidence_edit_counts=dict(g['mechanisms']), violations=violations,
            family_diversity={f: dict(words=len(g['words'][f]), documents=len(g['documents'][f]),
                lemmas=len(g['lemmas'][f]) or None,
                substitutions=len(g['substitutions'][f]), top_substitution_edits=max(g['substitutions'][f].values())) for f in families})
    return result
