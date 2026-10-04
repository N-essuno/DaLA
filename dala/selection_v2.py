"""Joint integer selection with exact geometry, row-membership caps and lineage.

SciPy/HiGHS is already a project dependency. Solver timeouts never certify
infeasibility. Every returned selection is independently checked.
"""
from collections import Counter, defaultdict
import math

from .audit_v2 import accepted
from .coverage_v2 import allocation, digest, memberships, policy, summarize


def select_group(pairs, target, challenge=False, time_limit=120, reference=None, additional=False):
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix
    pairs = sorted(pairs, key=lambda p: p['pair_id'])
    if not pairs: return [], dict(status='empty_accepted_pool', target=target, selected=0)
    if any(not accepted(p) for p in pairs): raise ValueError('Selection requires v2 audited candidates')
    keys = {(p['language'],p['split'],p['view']) for p in pairs}
    if len(keys) != 1: raise ValueError('Select one language/split/view at a time')
    if len({p['pair_id'] for p in pairs}) != len(pairs): raise ValueError('Duplicate candidates')
    if additional:
        from .additional_v2 import normalized, pair_key
        if len({pair_key(p['original'],p['corrupted']) for p in pairs})!=len(pairs):
            raise ValueError('Duplicate normalized pairs')
    n = len(pairs); groups = defaultdict(list); families = defaultdict(list); cats = defaultdict(list); errors = defaultdict(list)
    documents = Counter(p['document_id'] for p in pairs)
    for i, p in enumerate(pairs):
        # Prevent multiple variants and any original/corrupted surface collision.
        if additional:
            groups[normalized(p['corrupted'])].append(i)
        else:
            for text in {p['original'],p['corrupted']}: groups[text].append(i)
        fs, cs = memberships(p)
        for f in fs: families[f].append(i)
        for c in cs: cats[c].append(i)
        errors[len(p['edits'])].append(i)
    # N is a multiple of 32, making all six allocations exact. This sacrifices
    # at most 31 rows versus rounding a requested target; never rounds caps up.
    blocks = n; z = n+1
    reference=reference or {}
    slack={f:n+2+j for j,f in enumerate(sorted(reference))}
    dimensions = n+2+len(slack)
    rows = []; cols = []; values = []; lower = []; upper = []
    def constraint(coefs, lo=-np.inf, hi=np.inf):
        row = len(lower)
        for col, value in coefs.items(): rows.append(row); cols.append(col); values.append(value)
        lower.append(lo); upper.append(hi)
    if additional:
        originals=defaultdict(list)
        for i,p in enumerate(pairs):originals[normalized(p['original'])].append(i)
        for text,indices in groups.items():
            for j in originals.get(text,[]):
                for i in indices:constraint({i:1,j:1},hi=1)
    for indices in groups.values():
        if len(indices) > 1: constraint({i:1 for i in indices}, hi=1)
    for k, weight in enumerate(policy()['error_weights'], 1):
        constraint({**{i:1 for i in errors[k]}, blocks:-weight}, 0, 0)
    for indices in families.values():
        constraint({**{i:5 for i in indices}, blocks:-32}, hi=0)
        if challenge: constraint({**{i:-1 for i in indices}, z:1}, hi=0)
    for category in ('grammar','spelling'):
        constraint({**{i:3 for i in cats[category]}, blocks:-64}, hi=0)
    for f,j in slack.items():
        constraint({**{i:1 for i in families[f]},blocks:-32*reference[f],j:-1},hi=0)
        constraint({**{i:-1 for i in families[f]},blocks:32*reference[f],j:-1},hi=0)
    A = coo_matrix((values,(rows,cols)),shape=(len(lower), dimensions)).tocsc()
    bounds = Bounds(np.zeros(dimensions), np.array([1]*n+[target//32,target]+[target]*len(slack)))
    objective = np.zeros(dimensions); objective[blocks] = -1
    integers = np.ones(dimensions); integers[z:] = 0
    result = milp(objective, integrality=integers, bounds=bounds,
                  constraints=LinearConstraint(A,lower,upper), options=dict(time_limit=time_limit, mip_rel_gap=0))
    if result.x is None:
        return [], dict(status='solver_unresolved', solver_status=int(result.status), message=result.message, target=target, selected=0)
    if result.status != 0:
        return [], dict(status='solver_unresolved',solver_status=int(result.status),target=target,selected=0,
                        feasible_incumbent_pairs=32*round(result.x[blocks]),reason='Timed-out incumbents are not deterministic releases; increase the solver budget')
    b = round(result.x[blocks])
    if b == 0:
        return [], dict(status='insufficient_compliant_pool' if result.status == 0 else 'solver_unresolved',
                        target=target, selected=0, available_by_error_count={k:len(v) for k,v in errors.items()})
    # Fix attained size; improve broad family coverage (challenge) or document
    # diversity preferences, with seeded deterministic tie scores.
    bounds.lb[blocks] = bounds.ub[blocks] = b
    if additional:
        # At fixed maximum size, maximize fresh-source rows before refining
        # family coverage. This prevents generic fallback crowding out fresh data.
        freshness=np.zeros(dimensions)
        for i,p in enumerate(pairs):freshness[i]=-int(p.get('source_tier')=='fresh')
        fresh=milp(freshness,integrality=integers,bounds=bounds,
                   constraints=LinearConstraint(A,lower,upper),options=dict(time_limit=time_limit,mip_rel_gap=0))
        if fresh.status!=0:return [],dict(status='solver_unresolved',target=target,selected=0,reason='Fresh-source preference unresolved')
        fresh_count=round(-fresh.fun)
        constraint({i:1 for i,p in enumerate(pairs) if p.get('source_tier')=='fresh'},fresh_count,fresh_count)
        A=coo_matrix((values,(rows,cols)),shape=(len(lower),dimensions)).tocsc()
    objective = np.zeros(dimensions)
    for i,p in enumerate(pairs):
        rank = int(digest([policy()['seed'],p['pair_id']])[:12],16)/(16**12)
        objective[i] = (math.log1p(documents[p['document_id']])+rank)/(n+1)**2
        if not reference:
            # Once size is fixed, prefer scarce accepted families over abundant
            # generic errors. No quality label or cap is relaxed for this score.
            objective[i] -= sum(1/math.sqrt(len(families[f])) for f in memberships(p)[0])/(n+1)
    if challenge: objective[z] = -1
    for j in slack.values():objective[j]=1
    refined = milp(objective, integrality=integers, bounds=bounds,
                   constraints=LinearConstraint(A,lower,upper), options=dict(time_limit=time_limit,mip_rel_gap=0))
    if refined.status != 0:
        return [],dict(status='solver_unresolved',solver_status=int(refined.status),target=target,selected=0,
                       proven_feasible_pairs=32*b,reason='Coverage refinement did not complete; increase the solver budget')
    chosen_result = refined if refined.x is not None else result
    chosen = [p for i,p in enumerate(pairs) if chosen_result.x[i] > .5]
    report = summarize(chosen)
    if len(chosen) != 32*b or any(v['violations'] for v in report.values()): raise ValueError('Solver selection failed independent policy check')
    if additional:
        originals={normalized(p['original']) for p in chosen}
        corrupted=[normalized(p['corrupted']) for p in chosen]
        if len(set(corrupted))!=len(corrupted) or originals & set(corrupted):raise ValueError('Selection contains conflicting text')
    else:
        texts = [t for p in chosen for t in (p['original'],p['corrupted'])]
        if len(set(texts)) != len(texts): raise ValueError('Selection contains duplicate text')
    return chosen, dict(status='compliant', target=target, selected=len(chosen), shortfall=target-len(chosen),
                        optimal_size_proven=result.status == 0, refinement_complete=refined.status == 0,
                        coverage=report, exact_allocation=allocation(len(chosen)),training_reference=reference)
