"""Fail-closed coverage admission for first-release language packs.

This gate certifies evidence completeness and breadth, never linguistic truth.
"""
from pathlib import Path
import hashlib
import json


def code_identity(root):
    root=Path(root)
    paths=[*sorted((root/'dala').rglob('*.py')),root/'scripts/probe_wave4_coverage.py']
    files={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    return hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()


def evaluate(language, policy, book, annotated, live, safety, hashes, annotated_hashes=None):
    reasons=[];target=policy['languages'][language]
    for label,report in [('rulebook',book),('annotated',annotated),('live',live),('safety',safety)]:
        if report.get('language')!=language:reasons.append(label+': missing or foreign language evidence')
    for label,report in [('annotated',annotated),('live',live),('safety',safety)]:
        expected=annotated_hashes if label=='annotated' and annotated_hashes is not None else hashes
        if any(report.get(k)!=v for k,v in expected.items()):reasons.append(label+': stale or missing resource identity')
    if annotated_hashes is not None and any(annotated_hashes.get(k)!=hashes.get(k) for k in ['rulebook_sha256','code_sha256']):reasons.append('reference/live probes use different rules or code')
    if annotated.get('parser')!='annotated':reasons.append('missing annotated reference probe')
    if live.get('parser')!='live':reasons.append('missing live CPU parser probe')
    families=live.get('families',{})
    def enough_forms(family, evidence):
        closed=target.get('closed_form_inventories',{}).get(family)
        if closed:
            # Closed paradigms cannot supply arbitrary lexical diversity.
            # Require their entire sourced inventory, not a numerical waiver.
            forms=set(closed.get('forms',[]))
            return bool(forms and closed.get('source') and closed.get('rationale')
                        and closed.get('language')==language
                        and forms <= set(evidence.get('original_forms',[])))
        return evidence.get('unique_original_forms',0)>=policy['min_forms_per_family']
    supported={f for f,v in families.items() if v.get('unique_sentences',0)>=policy['min_sentences_per_family'] and enough_forms(f,v)}
    grammar={f for f in supported if f.startswith('grammar.')};spelling={f for f in supported if f.startswith('spelling.')}
    missing=set(target['required_grammar_families'])-grammar
    if missing:reasons.append('unsupported required grammar: '+', '.join(sorted(missing)))
    if len(grammar)<target['min_grammar_families']:reasons.append('insufficient supported grammar families')
    if len(spelling)<policy['min_spelling_families']:reasons.append('insufficient supported spelling families')
    lexical_evidence={'observed_correction_agent_reviewed_nonword','observed_correction_manually_reviewed_upstream','expert_curated_spelling_examples','published_curated_spelling_examples'}
    observed={(r.get('correct'),r.get('incorrect')) for r in book.get('rules',[]) if r.get('active',True) and r.get('operator')=='observed_nonword' and r.get('correct') and r.get('incorrect') and r.get('evidence_kind') in lexical_evidence and r.get('sources') and all(s in book.get('sources',{}) for s in r['sources'])}
    if len(observed)<policy['min_observed_spelling_mappings']:reasons.append('observed spelling inventory too small')
    if any(r.get('language')!=language for r in book.get('rules',[])):reasons.append('cross-language or unlabelled rule')
    if safety.get('negative_probes_passed') is not True or safety.get('negative_probe_count',0)<policy['min_negative_probes']:reasons.append('missing sufficient negative/valid-alternative probes')
    if set(target['required_safety_cases'])-set(safety.get('passed_cases',[])):reasons.append('unverified language-specific ambiguity/script safety cases')
    if safety.get('agent_example_inspection') is not True:reasons.append('examples not inspected')
    return dict(language=language,admitted=not reasons,reasons=reasons,supported_grammar=sorted(grammar),supported_spelling=sorted(spelling),observed_spelling_mappings=len(observed),identity=hashes,quality='CPU coverage admission only; GPU audit and human validation are separate')
