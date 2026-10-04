"""Shared exact mappings with language-owned syntactic licensing inputs."""
from .edits import Corruption
from .surface_syntax import source_text, syntax_tokens


def children(token):
    return [c for c in token.children if not c.is_space]


def adjacent(a,b):
    gap=source_text(a)[a.idx+len(a.text):b.idx]
    return a.i<b.i and bool(gap) and gap.isspace() and "\n" not in gap


def validate_rule(rule,language):
    if rule.get('language')!=language or not rule['id'].startswith(language+'_'):
        raise ValueError('Contextual mapping language mismatch')
    if rule['context'] not in {'subject_case','adposition_pronoun','article_onset','finite_negation_swap','relative_object_marker','phrase_boundary','finite_auxiliary_homophone','possessive_slot','explicit_subject_mapping','article_elision','weak_adjective_subject','definite_subject_article','personal_object_marker','linked_modifier_marker','auxiliary_complement_mapping','demonstrative_object_marker'}:
        raise ValueError('Unknown contextual mapping')
    if not rule.get('sources') or not (rule.get('mappings') or rule.get('negators') or rule.get('relative_forms')):raise ValueError('Unsourced contextual mapping')


def permits(rule,edit):
    if rule['context']=='relative_object_marker':
        import re
        m=re.fullmatch(r'(\w+)([^\S\n]+)(\w+)',edit.original)
        return bool(m and m[1].lower() in rule['markers'] and m[3].lower() in rule['relative_forms'] and edit.replacement==m[3])
    if rule['context']=='finite_negation_swap':
        import re
        m=re.fullmatch(r'(\w+)([^\S\n]+)(\w+)',edit.original)
        return bool(m and m[3].lower() in rule['negators'] and edit.replacement==m[3]+m[2]+m[1])
    return edit.replacement.lower() in rule['mappings'].get(edit.original.lower(),[])


def candidates(sent,book,language,analyses=None):
    out=[]
    for rule in book['rules']:
        if rule.get('operator')!='contextual_mapping' or not rule.get('active',True):continue
        validate_rule(rule,language)
        if rule['context']=='linked_modifier_marker':
            out.extend(linked_modifier_marker(sent,rule,analyses or {}))
            continue
        if rule['context']=='personal_object_marker':
            out.extend(personal_object_marker(sent,rule))
            continue
        if rule['context']=='demonstrative_object_marker':
            out.extend(demonstrative_object_marker(sent,rule))
            continue
        if rule['context']=='relative_object_marker':
            out.extend(relative_object_marker(sent,rule))
            continue
        if rule['context']=='finite_negation_swap':
            out.extend(negation_swap(sent,rule))
            continue
        if rule['context']=='article_elision':
            out.extend(article_elision(sent,rule))
            continue
        if rule['context']=='phrase_boundary':
            out.extend(phrase_boundary(sent,rule))
            continue
        for t in sent:
            if t.ent_type_ or getattr(t,'surface_protected',False) or t.text.lower() not in rule['mappings']:continue
            if not t.is_alpha or t.pos_ not in rule['pos']:continue
            if any(c.dep_.split(':')[0] in {'conj','cc','appos','acl'} for c in children(t)):continue
            h=t.head;protect=[t,h,*t.children]
            if rule['context']=='auxiliary_complement_mapping':
                if any(t.morph.get(k)!=v for k,v in rule['required_features'].items()):continue
                auxiliaries=[c for c in children(t) if c.dep_.split(':')[0] in {'aux','cop'}]
                if len(auxiliaries)!=1:continue
                aux=auxiliaries[0]
                if aux.text.lower() not in rule['auxiliary_forms'] or aux.pos_ not in {'AUX','VERB'}:continue
                if aux.morph.get('VerbForm')!=['Fin']:continue
                if rule['auxiliary_position']=='after':
                    if not adjacent(t,aux):continue
                elif rule['auxiliary_position']=='before':
                    if not adjacent(aux,t):continue
                else:raise ValueError('Unknown auxiliary position')
                if any(c.dep_.split(':')[0] in {'conj','cc','expl','csubj'} for c in children(t)):continue
                if any(getattr(x,'surface_protected',False) for x in [t,aux,*children(t)]):continue
                protect.extend(children(t))
            elif rule['context']=='definite_subject_article':
                if t.pos_!='NOUN' or t.dep_!='nsubj':continue
                if any(t.morph.get(k)!=[v] for k,v in rule['required_features'].items()):continue
                if t.lemma_.casefold()!=rule['source_lemmas'].get(t.text.lower()):continue
                if any(c.dep_.split(':')[0] in {'case','det','amod','nmod','nummod','appos','acl','conj','cc'} for c in children(t)):continue
                if h.pos_ not in {'VERB','AUX'} or h.morph.get('VerbForm')!=['Fin']:continue
                if h.morph.get('Number')!=['Sing']:continue
                if len([c for c in children(h) if c.dep_=='nsubj'])!=1:continue
                if any(c.dep_.split(':')[0] in {'conj','cc','expl','csubj'} for c in children(h)):continue
                protect.extend(children(h))
            elif rule['context']=='weak_adjective_subject':
                number=rule['source_number']
                if t.dep_!='amod' or h.pos_!='NOUN' or h.dep_!='nsubj':continue
                if t.morph.get('Case')!=['Nom'] or h.morph.get('Case')!=['Nom']:continue
                if t.morph.get('Number')!=[number] or h.morph.get('Number')!=[number]:continue
                if rule.get('head_forms',{}).get(h.text.lower())!=number:continue
                if any(c.dep_.split(':')[0] in {'conj','cc','appos','acl','nmod','nummod'} for c in children(h)):continue
                determiners=[c for c in children(h) if c.dep_=='det']
                if len(determiners)!=1:continue
                det=determiners[0]
                if det.text.lower() not in rule['determiners'] or det.morph.get('Case')!=['Nom'] or det.morph.get('Number')!=[number]:continue
                if not det.i<t.i<h.i:continue
                clause=h.head
                if clause.pos_ not in {'VERB','AUX'} or clause.morph.get('VerbForm')!=['Fin']:continue
                if clause.morph.get('Number')!=[number]:continue
                if len([c for c in children(clause) if c.dep_=='nsubj'])!=1:continue
                if any(c.dep_.split(':')[0] in {'conj','cc','expl','csubj'} for c in children(clause)):continue
                protect.extend([clause,*children(clause),*children(h)])
            elif rule['context']=='finite_auxiliary_homophone':
                if t.dep_.split(':')[0]!='aux' or t.pos_!='AUX' or t.morph.get('VerbForm')!=['Fin']:continue
                if h.pos_!='VERB' or h.morph.get('VerbForm')!=['Part']:continue
                subjects=[c for c in children(h) if c.dep_=='nsubj']
                if len(subjects)!=1 or any(c.dep_.split(':')[0] in {'conj','cc','expl','csubj'} for c in children(h)):continue
                protect.extend(children(h))
            elif rule['context']=='possessive_slot':
                if t.dep_ not in rule['relations'] or h.pos_!='NOUN' or t.i>=h.i:continue
                if any(c.dep_.split(':')[0] in {'conj','cc','appos'} for c in children(h)):continue
                if t.morph.get('Poss')!=['Yes'] and t.text.lower() not in rule.get('possessive_forms',[]):continue
                protect.extend(children(h))
            elif rule['context']=='explicit_subject_mapping':
                if t.morph.get('VerbForm')!=['Fin'] or t.morph.get('Tense')!=['Pres']:continue
                clause=h if t.dep_.split(':')[0] in {'aux','cop'} else t
                subjects=[c for c in children(clause) if c.dep_=='nsubj']
                if len(subjects)!=1:continue
                subject=subjects[0]
                pronominal=subject.pos_=='PRON' and subject.text.lower() in rule['subjects']
                nominal=subject.pos_ in rule.get('nominal_subject_pos',[]) and subject.morph.get('Number')==[rule.get('nominal_subject_number')]
                if not (pronominal or nominal):continue
                if nominal and subject.lemma_.lower() in rule.get('nominal_subject_excluded_lemmas',[]):continue
                if t.morph.get('Number') not in ([],['Sing']) or t.morph.get('Person') not in ([],['3']):continue
                if subject.morph.get('Number') not in ([],['Sing']):continue
                if subject.i>=t.i:continue
                if pronominal and children(subject):continue
                if nominal and any(c.dep_.split(':')[0] not in {'det','amod'} for c in children(subject)):continue
                if any(c.dep_.split(':')[0] in {'conj','cc','expl','csubj'} for c in children(clause)):continue
                protect.extend([clause,*children(clause)])
            elif rule['context']=='subject_case':
                if t.dep_!='nsubj' or t.i>=h.i or children(t):continue
                if h.pos_ not in {'VERB','AUX'} or h.morph.get('VerbForm')!=['Fin']:continue
                if any(c.dep_ in {'conj','cc','expl','csubj'} for c in h.children):continue
                if len([c for c in h.children if c.dep_=='nsubj'])!=1:continue
            elif rule['context']=='adposition_pronoun':
                if t.dep_=='pobj' and h.pos_=='ADP':marker=h
                else:
                    markers=[c for c in children(t) if c.dep_=='case' and c.pos_=='ADP']
                    if t.dep_.split(':')[0] not in {'obl','nmod'} or len(markers)!=1:continue
                    marker=markers[0]
                if marker.text.lower() not in rule['controllers'] or not adjacent(marker,t):continue
                if any(c!=t for c in children(marker)) or any(c!=marker for c in children(t)):continue
                protect.append(marker)
            else:
                if t.dep_!='det' or h.pos_!='NOUN':continue
                if h.morph.get('Number')!=['Sing'] or t.i+1>=sent.end:continue
                next_token=syntax_tokens(t)[t.i+1]
                if next_token.text.lower() not in rule['following_words']:continue
                if next_token.ent_type_ or next_token.pos_ not in {'ADJ','NOUN'}:continue
                if next_token!=h and (next_token.head!=h or next_token.dep_!='amod'):continue
                protect.append(next_token)
            if any(getattr(x,'surface_protected',False) for x in protect):continue
            for target in rule['mappings'][t.text.lower()]:
                title=t.text.istitle() and (t.text.lower() not in rule.get('intrinsically_capitalized_sources',[]) or t.idx==sent.start_char)
                replacement=rule.get('fixed_case',{}).get(target,target.capitalize() if title else target)
                if replacement!=t.text:
                    out.append(Corruption(rule['id'],rule['family'],t.idx-sent.start_char,t.idx-sent.start_char+len(t.text),t.text,replacement,tuple(sorted({x.i for x in protect}))))
    return out


def linked_modifier_marker(sent,rule,analyses):
    """Bounded article–adjective–noun agreement, with language-owned forms.

    Only a contiguous attributive modifier of an explicit common-noun subject.
    Case is established by both syntax and annotation; gender/number additionally
    require unambiguous native lexical evidence. No inference from suffixes.
    """
    out=[]
    for marker in sent:
        original=marker.text.lower()
        modifier_target=rule.get('target')=='modifier'
        if original not in (rule['source_features'] if modifier_target else rule['mappings']) or marker.pos_!='DET' or marker.dep_ not in rule['marker_relations']:continue
        adj=marker.head;head=adj.head;clause=head.head
        if adj.pos_!='ADJ' or adj.dep_!='amod' or head.pos_!='NOUN' or head.dep_ not in rule.get('head_relations',['nsubj']):continue
        if rule.get('modifier_forms') is not None and adj.text.lower() not in rule['modifier_forms']:continue
        if adj.morph.get('Poss')==['Yes'] or not adjacent(head,marker) or not adjacent(marker,adj):continue
        expected=rule['source_features'][original]
        if any(head.morph.get(k)!=[v] or marker.morph.get(k)!=[v] for k,v in expected.items()):continue
        if any(head.morph.get(k)!=[v] for k,v in rule.get('head_required_features',{}).items()):continue
        native=analyses.get((head.text.lower(),'NOUN'),[])
        if not native or any({a['features'].get(k) for a in native}!={expected[k]} for k in ['Gender','Number']):continue
        finite=clause if clause.pos_ in {'VERB','AUX'} and clause.morph.get('VerbForm')==['Fin'] else None
        if finite is None and rule.get('allow_finite_copula'):
            copulas=[t for t in children(clause) if t.dep_=='cop' and t.pos_=='AUX' and t.morph.get('VerbForm')==['Fin']]
            if len(copulas)==1:finite=copulas[0]
        if finite is None:continue
        if len([c for c in children(clause) if c.dep_=='nsubj'])!=1:continue
        if any(c.dep_.split(':')[0] in {'conj','cc','expl','csubj'} for c in children(clause)):continue
        forbidden={'conj','cc','appos','acl','nmod','nummod','case'}-set(rule.get('permitted_head_dependents',[]))
        if any(c.dep_.split(':')[0] in forbidden for c in children(head)):continue
        if any(c.i!=marker.i for c in children(adj)) or children(marker):continue
        protected=[marker,adj,head,clause,finite,*children(head),*children(clause)]
        if any(t.ent_type_ or getattr(t,'surface_protected',False) for t in [marker,adj,head]):continue
        if any(getattr(t,'surface_protected',False) for t in protected):continue
        target=adj if modifier_target else marker
        for replacement in rule['mappings'].get(target.text.lower(),[]):
            if replacement==target.text.lower():continue
            if target.text.isupper():replacement=replacement.upper()
            elif target.text.istitle():replacement=replacement.capitalize()
            start=target.idx-sent.start_char
            out.append(Corruption(rule['id'],rule['family'],start,start+len(target.text),target.text,replacement,
                tuple(sorted({t.i for t in protected}))))
    return out


def demonstrative_object_marker(sent,rule):
    """Remove an overt marker only from a native-licensed definite noun phrase.

    Exact noun+marker mappings and demonstratives are language inputs. An overt
    subject, finite predicate and simple contiguous noun phrase exclude topical,
    indefinite, coordinated and infinitival interpretations.
    """
    out=[]
    for noun in sent:
        if noun.pos_!='NOUN' or noun.dep_!='obj' or noun.ent_type_:continue
        clause=noun.head
        if clause.pos_!='VERB' or clause.morph.get('VerbForm')!=['Fin']:continue
        if clause.dep_.split(':')[0] in {'conj','xcomp'}:continue
        subjects=[t for t in children(clause) if t.dep_=='nsubj']
        if len(subjects)!=1:continue
        if any(t.dep_.split(':')[0] in {'conj','cc','appos','expl','csubj'} for t in children(clause)):continue
        modifiers=children(noun)
        markers=[t for t in modifiers if t.dep_=='case']
        determiners=[t for t in modifiers if t.dep_=='det']
        if len(markers)!=1 or len(determiners)!=1 or len(modifiers)!=2:continue
        marker,det=markers[0],determiners[0]
        if det.text not in rule['demonstratives'] or det.pos_ not in {'DET','PRON'} or children(det):continue
        if marker.text not in rule['markers'] or marker.pos_ not in rule['marker_pos'] or children(marker):continue
        if not adjacent(det,noun) or not adjacent(noun,marker):continue
        if any(t.dep_.split(':')[0] in {'conj','cc','appos'} for t in children(subjects[0])):continue
        protect=[noun,det,marker,clause,subjects[0],*children(clause)]
        if any(getattr(t,'surface_protected',False) for t in protect):continue
        start=noun.idx-sent.start_char;end=marker.idx-sent.start_char+len(marker.text)
        original=sent.text[start:end]
        if noun.text not in rule['mappings'].get(original,[]):continue
        out.append(Corruption(rule['id'],rule['family'],start,end,original,noun.text,
                              tuple(sorted({t.i for t in protect}))))
    return out


def personal_object_marker(sent,rule):
    """Drop a postposed marker on a licensed definite personal object only."""
    out=[]
    for pronoun in sent:
        if pronoun.pos_!='PRON' or pronoun.dep_!='obj' or pronoun.text not in rule['pronouns']:continue
        clause=pronoun.head
        if clause.pos_!='VERB' or clause.morph.get('VerbForm')!=['Fin']:continue
        if clause.dep_.split(':')[0] in {'conj','xcomp'}:continue
        subjects=[t for t in children(clause) if t.dep_=='nsubj']
        if len(subjects)!=1:continue
        if any(t.dep_.split(':')[0] in {'conj','cc','appos','expl','csubj'} for t in children(clause)):continue
        markers=[t for t in children(pronoun) if t.dep_=='case']
        if len(markers)!=1 or any(t!=markers[0] for t in children(pronoun)):continue
        marker=markers[0]
        if marker.pos_ not in rule.get('marker_pos',['ADP']) or marker.text not in rule['markers'] or children(marker):continue
        if not adjacent(pronoun,marker):continue
        if any(t.dep_.split(':')[0] in {'conj','cc','appos'} for t in children(subjects[0])):continue
        protect=[pronoun,marker,clause,subjects[0],*children(clause)]
        if any(getattr(t,'surface_protected',False) or t.ent_type_ for t in [pronoun,marker]):continue
        if any(getattr(t,'surface_protected',False) for t in protect):continue
        start=pronoun.idx-sent.start_char;end=marker.idx-sent.start_char+len(marker.text)
        original=sent.text[start:end]
        if pronoun.text not in rule['mappings'].get(original,[]):continue
        out.append(Corruption(rule['id'],rule['family'],start,end,original,pronoun.text,
                              tuple(sorted({t.i for t in protect}))))
    return out


def negation_swap(sent,rule):
    """Move postfinite negation before the verb in a simple main declarative."""
    tokens=[t for t in sent if not t.is_space]
    if len(tokens)<4 or tokens[-1].text!='.' or any(t.is_quote for t in tokens):return []
    subject,verb,neg=tokens[:3]
    subject_context=[subject]
    if rule.get('allow_nominal_subject'):
        roots=[t for t in tokens if t.dep_=='ROOT' and t.pos_ in {'VERB','AUX'}]
        if len(roots)==1:
            root=roots[0];subjects=[t for t in children(root) if t.dep_=='nsubj']
            if len(subjects)==1 and subjects[0].pos_=='NOUN':
                subject=subjects[0];prefix=[t for t in tokens if t.i<root.i]
                subject_context=[subject,*children(subject)]
                if not prefix or set(prefix)!=set(subject_context):return []
                if any(t!=subject and t.dep_ not in {'det','amod'} for t in prefix):return []
                if any(t.ent_type_ or children(t) for t in prefix if t!=subject):return []
                index=tokens.index(root)
                if index+1>=len(tokens):return []
                verb,neg=root,tokens[index+1]
    if rule.get('verb_forms') is not None and verb.text.lower() not in rule['verb_forms']:return []
    nominal=rule.get('allow_nominal_subject') and subject.pos_=='NOUN'
    if not nominal and (subject.pos_!='PRON' or subject.text.lower() not in rule['subjects']):return []
    if subject.dep_!='nsubj' or subject.ent_type_:return []
    if not nominal and children(subject):return []
    if verb.pos_ not in {'VERB','AUX'} or verb.morph.get('VerbForm')!=['Fin']:return []
    clause=verb if verb.dep_=='ROOT' else verb.head if verb.dep_.split(':')[0] in {'aux','cop'} else None
    if clause is None or clause.dep_!='ROOT' or subject.head!=clause:return []
    if any(t.dep_.split(':')[0] in {'mark','conj','cc','csubj','expl'} for t in clause.children):return []
    if len([c for c in clause.children if c.dep_=='nsubj'])!=1:return []
    if neg.text.lower() not in rule['negators'] or neg.pos_ not in {'ADV','PART'}:return []
    if neg.head not in {clause,verb} or neg.dep_.split(':')[0] not in {'advmod','neg'}:return []
    if children(neg) or any(getattr(t,'surface_protected',False) for t in [*subject_context,verb,neg,clause]):return []
    start=verb.idx-sent.start_char;end=neg.idx-sent.start_char+len(neg.text)
    gap=sent.text[start+len(verb.text):neg.idx-sent.start_char]
    if not gap or not gap.isspace() or '\n' in gap:return []
    return [Corruption(rule['id'],rule['family'],start,end,sent.text[start:end],neg.text+gap+verb.text,
                       tuple(sorted({t.i for t in [*subject_context,verb,neg,clause]})))]


def relative_object_marker(sent,rule):
    """Omit a required marker only on an explicitly parsed object relative."""
    out=[]
    for pronoun in sent:
        if pronoun.text.lower() not in rule['relative_forms'] or pronoun.pos_!='PRON' or pronoun.dep_!='obj':continue
        clause=pronoun.head
        if clause.dep_ not in rule['clause_relations'] or 'Rel' not in pronoun.morph.get('PronType') or clause.pos_!='VERB' or clause.head.pos_!='NOUN':continue
        markers=[c for c in children(pronoun) if c.dep_=='case']
        if len(markers)!=1:continue
        marker=markers[0]
        if marker.pos_!='ADP' or marker.text.lower() not in rule['markers'] or not adjacent(marker,pronoun):continue
        if children(marker) or any(c!=marker for c in children(pronoun)):continue
        clitics=[c for c in children(clause) if c.pos_=='PRON' and c.text.lower() in rule['object_clitics'] and c.morph.get('Case')==['Acc'] and c.dep_ in rule['clitic_relations']]
        if not clitics:continue
        protected=[marker,pronoun,clause,clause.head,*children(clause)]
        if any(getattr(t,'surface_protected',False) for t in protected) or pronoun.ent_type_ or marker.ent_type_:continue
        start=marker.idx-sent.start_char;end=pronoun.idx-sent.start_char+len(pronoun.text)
        out.append(Corruption(rule['id'],rule['family'],start,end,sent.text[start:end],pronoun.text,tuple(sorted({t.i for t in protected}))))
    return out


def phrase_boundary(sent,rule):
    """Closed norm-specified multiword expressions, never arbitrary word joining."""
    out=[];tokens=[t for t in sent if not t.is_space]
    for source,targets in rule['mappings'].items():
        words=source.split()
        for i in range(len(tokens)-len(words)+1):
            span=tokens[i:i+len(words)]
            if [t.text.lower() for t in span]!=words:continue
            if any(t.ent_type_ or getattr(t,'surface_protected',False) or t.pos_=='PROPN' for t in span):continue
            if any(not adjacent(a,b) for a,b in zip(span,span[1:])):continue
            start=span[0].idx-sent.start_char;end=span[-1].idx-sent.start_char+len(span[-1].text)
            original=sent.text[start:end]
            # Permit exact canonical spacing only, making membership auditable.
            if original.lower()!=source:continue
            for target in targets:
                replacement=target.capitalize() if span[0].text.istitle() else target
                protected={t.i for t in span}|{t.head.i for t in span}
                out.append(Corruption(rule['id'],rule['family'],start,end,original,replacement,tuple(sorted(protected))))
    return out


def article_elision(sent,rule):
    """Undo mandatory elision before a closed list of unambiguous noun onsets."""
    out=[]
    for t in sent:
        h=t.head
        if t.text.lower() not in rule['mappings'] or t.pos_!='DET' or t.dep_!='det':continue
        if h.pos_!='NOUN' or h.lemma_.lower() not in rule['head_lemmas']:continue
        if h.morph.get('Number')!=['Sing'] or h.morph.get('Gender')!=[rule['gender']]:continue
        if t.idx+len(t.text)!=h.idx or h.ent_type_:continue
        if any(getattr(x,'surface_protected',False) for x in [t,h]):continue
        if any(c.dep_.split(':')[0] in {'conj','cc','appos'} for c in children(h)):continue
        target=rule['mappings'][t.text.lower()][0]
        replacement=target.capitalize() if t.text[0].isupper() else target
        start=t.idx-sent.start_char
        out.append(Corruption(rule['id'],rule['family'],start,start+len(t.text),t.text,replacement,tuple(sorted({t.i,h.i}))))
    return out
