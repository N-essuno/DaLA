"""Span-emitting operators for declarative packs, separate from legacy RNG code.

All vocabulary and feature conditions come from the input rules. These candidate
edits still require isolated and composite audits. Generic token fallback is not
imported into the new composition path.
"""
from .edits import Corruption
from .rule_engine import matches
from .text import flip_preserving_caps


def permits(rule, edit):
    """Surface membership only; syntactic licensing is checked at generation."""
    if not rule.get('active',True):return False
    a,b=edit.original.lower(),edit.replacement.lower();op=rule['operator']
    if op=='contextual_mapping':
        from .contextual_mappings import permits as licensed
        return licensed(rule,edit)
    if op=='lookup':return any(branch['mapping'].get(a)==b for branch in rule['branches'])
    if op in {'child_lookup','next_nominal'}:return rule['mapping'].get(a)==b
    if op=='antecedent':return a in rule['pronouns'] and b==rule['replacement']
    if op=='suffix':
        return any(a.endswith(branch['when'].get('suffix','')) and a[:-branch['remove']]+branch['append']==b for branch in rule['branches'])
    if op=='genitive':
        return any(a.endswith(x) and a[:-len(x)]+y==b for x in rule['suffixes'] for y in rule['suffixes'] if x!=y)
    return False


def candidates(sent, book):
    out = []
    def add(rule, token, replacement, protect=()):
        if replacement != token.text:
            out.append(Corruption(rule['id'], rule.get('family',rule['id']),
                token.idx-sent.start_char, token.idx-sent.start_char+len(token.text),
                token.text, replacement, tuple(sorted({token.i, *(t.i for t in protect)}))))
    for rule in book['rules']:
        if not rule.get('active',True):continue
        op = rule['operator']
        for t in sent:
            if t.dep_ in rule.get('reject_dependencies',[]):continue
            if rule.get('allowed_source_forms') and t.lower_ not in rule['allowed_source_forms']:continue
            if any(c.dep_.split(':')[0] in rule.get('reject_dependents',[]) for c in t.children):continue
            if rule.get('required_object_relations') and not any(c.dep_ in rule['required_object_relations'] for c in t.children):continue
            if rule.get('protect_named_entities') and t.ent_type_:continue
            if op == 'lookup':
                for branch in rule['branches']:
                    if t.lower_ in branch['mapping'] and matches(t,branch['when']):
                        add(rule,t,flip_preserving_caps(t.text,branch['mapping'][t.lower_]), [t.head])
            elif op == 'suffix' and matches(t,rule['gate']):
                for branch in rule['branches']:
                    if matches(t,branch['when']):
                        stem=t.text[:-branch['remove']]; suffix=branch['append']
                        if rule['case']=='preserve_stem': replacement=stem+(suffix.upper() if t.text.isupper() else suffix)
                        else:
                            replacement=(stem.capitalize() if t.text[0].isupper() else stem)+suffix
                            if rule['case']=='capitalize_stem_then_upper' and t.text.isupper(): replacement=replacement.upper()
                        add(rule,t,replacement,[t.head]);break
            elif op == 'child_lookup' and matches(t,rule['parent']):
                for child in t.children:
                    if matches(child,rule['child']) and child.lower_ in rule['mapping']:
                        add(rule,child,flip_preserving_caps(child.text,rule['mapping'][child.lower_]),[t])
            elif op == 'next_nominal' and t.lower_ in rule['mapping']:
                following=next((s for s in sent if s.i>t.i and s.pos_ in rule['pos']),None)
                negative=any(rule['negation_feature'] in s.morph or s.lower_ in rule['negations'] for s in sent)
                question=any(s.text==rule['question'] for s in sent)
                if following is not None and rule['number'][t.lower_] in following.morph.get('Number') and not (
                    t.lower_ in rule['positive_only'] and (negative or question)):
                    add(rule,t,flip_preserving_caps(t.text,rule['mapping'][t.lower_]),[following])
            elif op == 'antecedent' and t.lower_ in rule['pronouns']:
                if any(ent.end<=t.i for ent in sent.doc.ents):
                    # Reference licensing spans are protected conservatively.
                    add(rule,t,flip_preserving_caps(t.text,rule['replacement']),list(sent))
            elif op == 'genitive':
                order=rule['detect_order'] if rule['morph_feature'] in t.morph else rule['fallback_detect_order'] if t.pos_ in rule['pos'] else []
                kind=next((i for i in order if t.text.endswith(rule['suffixes'][i])),None)
                if kind is not None:
                    stem=t.text[:-len(rule['suffixes'][kind])]
                    for i,suffix in enumerate(rule['suffixes']):
                        if i==kind or (i==rule['exclude_suffix'] and any(stem.endswith(s) for s in rule['exclude_if_stem_ends'])):continue
                        add(rule,t,stem+suffix,[t.head])
    if any(r.get("operator")=="contextual_mapping" for r in book["rules"]):
        from .contextual_mappings import candidates as extra_candidates
        out.extend(extra_candidates(sent,book,book["language"]))
    return out


class DeclarativePack:
    def __init__(self, profile): self.profile=profile
    def load_rulebook(self, path):
        import json
        from pathlib import Path
        return json.loads(Path(path).read_text())
    def sentence_rejection(self, sent, misspellings):
        if not 7<=len(sent)<=60:return 'source_length'
        if not any(t.pos_ in {'VERB','AUX'} for t in sent):return 'source_no_verb'
        return None
    def candidates(self,sent,book):return candidates(sent,book)
