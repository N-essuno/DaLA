"""Bounded deterministic composition of existing language-licensed edits."""
from dataclasses import asdict
from itertools import combinations

from .edits import Corruption, apply_edits
from .coverage_v2 import digest, evaluation_view, policy, taxonomy


def independent(a, b):
    return (a.end <= b.start or b.end <= a.start) and not set(a.protected_tokens).intersection(b.protected_tokens)


def compose(edits, text, seed=4242, round_number=0, labels=None, family_support=None):
    """Preserve family singletons, then bounded alternatives per count/category.

    A sentence need not support all counts. Missing counts are retained as
    deficits; no spelling stacking at one site or relaxed licensing is allowed.
    """
    options = {(e.rule_id, e.start, e.end, e.replacement): e for e in edits}
    def label(e):
        return labels[e.rule_id,e.start,e.replacement] if labels is not None else dict(
            category='spelling' if e.corruption_type=='spelling' else 'grammar',family=e.corruption_type,evidence='unknown')
    family_support=family_support or {}
    ranked = sorted(options.values(), key=lambda e: (
        family_support.get(label(e)['family'],0),
        digest([seed,round_number,text,label(e)['family']]),label(e)['evidence']=='generated',
        digest([seed, round_number, text, asdict(e)])))
    cfg = policy(); seen = set()
    # Preserve one singleton per available family, even if the character pool
    # contains hundreds of alternatives. Otherwise grammar vanishes before audit.
    families=set()
    for e in ranked:
        f=label(e)['family'];corrupted=apply_edits(text,[e])
        if f not in families and corrupted!=text and corrupted not in seen:
            families.add(f);seen.add(corrupted);yield (e,)
    lanes=[('grammar',[e for e in ranked if label(e)['category']=='grammar']),
           ('spelling',[e for e in ranked if label(e)['category']=='spelling']),('mixed',ranked)]
    for lane, ranked in lanes:
      if lane=='mixed' and len({label(e)['category'] for e in ranked})<2:continue
      for k in range(2, cfg['max_errors']+1):
        found = visited = 0; states=set()
        # Search larger counts independently; a selected singleton does not
        # constrain any later combination.
        def search(indices, chosen):
            nonlocal visited
            if visited >= cfg['composition_search_limit']:
                return
            state=tuple(sorted(indices))
            if state in states:return
            states.add(state)
            if len(chosen) == k:
                if lane!='mixed' or len({label(e)['category'] for e in chosen})==2:
                    yield tuple(sorted(chosen, key=lambda e: e.start))
                return
            used={label(e)['family']:sum(label(x)['family']==label(e)['family'] for x in chosen) for e in chosen}
            available=[i for i,e in enumerate(ranked) if i not in indices and all(independent(e,old) for old in chosen)]
            if len({ranked[i].start for i in available})<k-len(chosen):return
            # Prefer distinct mechanisms/families within a row, then measured
            # scarcity. Repetition is allowed only as opportunity requires.
            available.sort(key=lambda i:(used.get(label(ranked[i])['family'],0),i))
            for i in available:
                visited += 1
                if visited > cfg['composition_search_limit']: return
                e = ranked[i]
                yield from search((*indices,i), [*chosen, e])
        for chosen in search((), []):
            corrupted = apply_edits(text, chosen)
            if corrupted == text or corrupted in seen: continue
            seen.add(corrupted); yield chosen
            found += 1
            if found >= cfg['variants_per_error_count']: break


def pair_from_edits(parent, chosen, rules):
    text = parent['original']; ordered = sorted(chosen, key=lambda e: e.start)
    if not 1 <= len(ordered) <= 6: raise ValueError('Expected 1–6 edits')
    if any(not independent(a, b) for a, b in combinations(ordered, 2)):
        raise ValueError('Dependent edits')
    records = []; delta = 0
    for e in ordered:
        r = asdict(e)
        r['corrupted_start'] = e.start+delta
        r['corrupted_end'] = e.start+delta+len(e.replacement)
        r['taxonomy'] = taxonomy(r, rules)
        if rules[e.rule_id].get('requires_lexical_screen'):
            r['requires_lexical_screen'] = True
        records.append(r); delta += len(e.replacement)-len(e.original)
    p = {k: v for k, v in parent.items() if k not in {'edits','corrupted','checker','audit','pair_id','quality_status','screening_v2','audit_error','candidate_origin','prior_audit','prior_admission','prior_quality_status'}}
    p.update(edits=records, corrupted=apply_edits(text, ordered),
             parent_pair_id=parent.get('pair_id'), quality_status='v2_candidate_requires_audit',
             view=evaluation_view(parent['document_id'], parent['split']), coverage_version=policy()['version'])
    p['pair_id'] = digest([p['language'], p['document_id'], p.get('sentence_start'), text, p['corrupted']])[:32]
    validate_structure(p)
    return p


def validate_structure(pair):
    edits = [Corruption(**{k: e[k] for k in Corruption.__dataclass_fields__}) for e in pair['edits']]
    if not 1 <= len(edits) <= 6 or pair['original'] == pair['corrupted']:
        raise ValueError('Invalid error count/identity')
    if any(not e.protected_tokens for e in edits):
        raise ValueError('Missing dependency protections')
    if any(not independent(a, b) for a, b in combinations(edits, 2)):
        raise ValueError('Interacting edits')
    if apply_edits(pair['original'], edits) != pair['corrupted']:
        raise ValueError('Reconstruction mismatch')
    restored = pair['corrupted']
    for e in sorted(pair['edits'], key=lambda r: r['corrupted_start'], reverse=True):
        a, b = e['corrupted_start'], e['corrupted_end']
        if restored[a:b] != e['replacement']: raise ValueError('Offset mismatch')
        restored = restored[:a]+e['original']+restored[b:]
    if restored != pair['original']: raise ValueError('Inverse mismatch')
    if pair.get('view') != evaluation_view(pair['document_id'], pair['split']):
        raise ValueError('Document/view mismatch')
    return True


def validate_rule_edits(pair, book):
    import importlib
    rules={r['id']:r for r in book['rules']}
    for record in pair['edits']:
        r=rules[record['rule_id']]
        if not r.get('active',True):raise ValueError('Inactive rule retained historically, not a v2 candidate')
        if record['taxonomy']!=taxonomy(record,rules):raise ValueError('Taxonomy does not match rule')
        if record['corruption_type']!=r.get('family',r['id']):raise ValueError('Rule family mismatch')
        e=Corruption(**{k:record[k] for k in Corruption.__dataclass_fields__})
        if book.get('mode')=='legacy':
            from .declarative_candidates import permits
            valid=permits(r,e)
        elif book.get('edit_validator'):
            module,name=book['edit_validator'].split(':')
            valid=getattr(importlib.import_module(module),name)(r,e)
        elif 'correct' in r and 'incorrect' in r:
            valid=(e.original.lower(),e.replacement.lower())==(r['correct'],r['incorrect'])
        else:raise ValueError('No surface validator for rule '+r['id'])
        if not valid:raise ValueError('Unlicensed surface edit')
    return validate_structure(pair)
