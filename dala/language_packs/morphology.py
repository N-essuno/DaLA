"""Conservative, data-driven UD constraints with independent dictionary guards.

These are candidate generators, not an independent grammaticality oracle.
Production eligibility requires a language-specific audit of each active family.
"""
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import gzip
import json
import re
from pathlib import Path

from ..character_operations import replacements
from ..edits import Corruption
from ..english_rules import select_edits
from ..profiles import resource
from ..surface_syntax import source_text, syntax_tokens
from ..lexical_resources import is_lexical_word


def permits(rule, edit):
    if rule.get('operator')=='contextual_mapping':
        from ..contextual_mappings import permits as licensed
        return licensed(rule,edit)
    # Never case-fold surface spellings: ß and final ς carry orthography.
    if rule['operator'] == 'character_edit':
        return edit.replacement.lower() in replacements(edit.original, rule)
    return edit.replacement.lower() in rule.get('mappings', {}).get(edit.original.lower(), [])


def features_compatible(parsed, lexical):
    """Comma-separated UD values are alternatives, not one literal value."""
    return all(k not in lexical or set(v.split(',')) & set(lexical[k].split(',')) for k,v in parsed.items())


class MorphologyPack:
    @property
    def options(self): return self.profile.get('morphology_options',{})

    def __init__(self, profile):
        from ..lexical_resources import load_dictionary
        self.profile = profile
        self.language = profile['language']
        self.exclusions = set(json.loads(resource(profile, 'exclusions').read_text()))
        root = resource(profile, 'resource_directory')
        receipt = json.loads((root / 'receipt.json').read_text())
        self.resource_receipt = receipt
        if receipt['language'] != self.language:
            raise ValueError('Morphology resource language mismatch')
        for record in receipt['files']:
            path = root / record.get('relative_path', Path(record['path']).name)
            if hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
                raise ValueError(f'Language resource checksum mismatch: {path}')
        self.dictionary = load_dictionary(root, profile.get('lexical_backend', {}))
        self.normative_words = set()
        wordfile = root / 'normative-words.txt'
        if receipt.get('normative_words_sha256'):
            if hashlib.sha256(wordfile.read_bytes()).hexdigest() != receipt['normative_words_sha256']:
                raise ValueError('Normative wordlist checksum mismatch')
            self.normative_words = set(wordfile.read_text().splitlines())
        self.recognized = lru_cache(maxsize=200000)(lambda word: word in self.normative_words or self.dictionary.lookup(word) or (profile.get('dictionary_case_variants', False) and self.dictionary.lookup(word.capitalize())))
        path = root / 'morphology.json'
        if hashlib.sha256(path.read_bytes()).hexdigest() != receipt['morphology_sha256']:
            raise ValueError('Morphology resource checksum mismatch')
        self.analyses = defaultdict(list)
        for entry in json.loads(path.read_text()):
            for form in entry['forms']: self.analyses[(form, entry['pos'])].append(entry)
        self.context_diagnostics = Counter()
        # Descriptive morphology is not promoted into clean-source acceptance.
        # It is nevertheless a conservative veto against calling an attested
        # native inflection a nonword when a dictionary backend misses it.
        self.lexically_attested_forms={form for form,_ in self.analyses}
        self.rule_priority = {}
        self.book = None

    def spelling_replacement_recognized(self, word):
        return self.recognized(word) or word in self.lexically_attested_forms

    def load_rulebook(self, path):
        path = Path(path)
        with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as stream:
            book = json.load(stream)
        if book['language'] != self.language: raise ValueError('Rulebook standard mismatch')
        if book['sources']['morphology'] != self.resource_receipt:
            raise ValueError('Rulebook was compiled against different morphology resources')
        if any(source.get('language', self.language) != self.language for source in book['sources'].values()):
            raise ValueError('Rule evidence language mismatch')
        ids = set()
        self.by_word = defaultdict(list)
        for rule in book['rules']:
            if rule.get('language', self.language) != self.language or not rule['id'].startswith(self.language + '_'):
                raise ValueError('Rule language mismatch')
            if rule['id'] in ids or not rule.get('sources') or any(s not in book['sources'] for s in rule['sources']):
                raise ValueError('Duplicate or unsourced rule')
            ids.add(rule['id'])
            if rule['operator'] != 'character_edit':
                for word in rule.get('mappings',{}): self.by_word[word].append(rule)
        self.book = book
        operator_priority = self.profile.get('selection', {}).get('operator_priority', {})
        self.rule_priority = {r['id']: operator_priority.get(r['operator'], 0) for r in book['rules']}
        return book

    def paragraphs(self, document):
        # No paragraph-count cap. Preserve raw source coordinates.
        for m in re.finditer(r'[^\r\n\u2028\u2029]+', document['text']):
            raw = m.group(); text = raw.strip()
            offset = m.start() + len(raw) - len(raw.lstrip())
            limit = self.profile['curation']['max_paragraph_chars']
            cursor = 0
            while len(text) - cursor > limit:
                boundaries = list(re.finditer(r'[.!?]\s+', text[cursor:cursor+limit]))
                if not boundaries: break
                end = cursor + boundaries[-1].start() + 1
                chunk = text[cursor:end]
                if len(chunk) >= 35: yield chunk, offset + cursor
                cursor = end
                while cursor < len(text) and text[cursor].isspace(): cursor += 1
            if 35 <= len(text) - cursor <= limit:
                yield text[cursor:], offset + cursor

    def sentence_rejection(self, sent, misspellings):
        if getattr(sent, "pre_rejection", None): return sent.pre_rejection
        for token in sent:
            if token.pos_ != 'NOUN' or token.dep_ != 'nsubj': continue
            if self.options.get('reject_case_marked_nominal_subject') and any(c.dep_ == 'case' for c in token.children):
                return 'source_case_marked_subject'
            if (self.options.get('reject_adjective_only_nominal_subject')
                    and not self.analyses.get((token.text.lower(), 'NOUN'))
                    and self.analyses.get((token.text.lower(), 'ADJ'))):
                return 'source_adjectival_subject_parse'
        # Fill only unanimous lexical features compatible with the parser's
        # analysis. Faroese uses surface forms because its parser has no lemmas.
        for token in sent:
            if self.options.get('annotation_feature_defaults'):
                from ..feature_defaults import apply_feature_defaults
                token.set_morph(apply_feature_defaults(token.pos_,token.morph.to_dict(),self.options['annotation_feature_defaults']))
            if not is_lexical_word(token.text,self.options.get('word_internal_characters',())): continue
            feats = token.morph.to_dict()
            if token.pos_ in {'VERB','AUX'} and feats.get('Mood') in {'Ind','Sub','Imp'}:
                feats.setdefault('VerbForm','Fin')
            pronoun=self.profile.get('personal_pronoun_features',{}).get(token.text.lower())
            if pronoun and token.pos_=='PRON' and (feats.get('Case')=='Nom' or (self.profile.get('personal_pronoun_by_dependency') and token.dep_=='nsubj' and 'Case' not in feats)):
                if any(k in feats and feats[k]!=v for k,v in pronoun.items()):return 'source_pronoun_lexical_conflict'
                feats.update(pronoun)
            analyses = self.analyses.get((token.text.lower(), token.pos_), [])
            if token.pos_ == 'AUX': analyses = [*analyses,*self.analyses.get((token.text.lower(),'VERB'),[])]
            known = analyses
            compatible=[a for a in analyses if features_compatible(feats,a['features'])]
            lemmas={a['lemma'] for a in compatible}
            if (self.options.get('lemma_strategy')!='surface_unique' and len(lemmas)==1
                    and token.lemma_.casefold() not in lemmas):
                # Dictionary and parser conventions differ (den/en, langt/langur).
                # Canonicalize only when the compatible dictionary lemma is unique.
                token.lemma_=next(iter(lemmas))
            analyses=[a for a in compatible if self.options.get('lemma_strategy')=='surface_unique' or a['lemma']==token.lemma_.casefold()]
            if known and not compatible and token.pos_ in {'VERB','AUX','ADJ','DET'}:
                return 'source_morphology_conflict'
            for key in {'Gender','Number','Person','VerbForm','Definite','Degree','Voice','Case','Tense','Mood','Animacy','Polarity'} - feats.keys():
                values = {a['features'].get(key) for a in analyses}
                if len(values) == 1 and None not in values: feats[key] = next(iter(values))
            token.set_morph(feats)
        # Reject independently visible source agreement errors before injecting
        # any edit elsewhere. Do not confuse possessive weak adjectives with
        # errors: only definite NOUN -> indefinite ADJECTIVE is disallowed.
        for token in sent:
            head=token.head
            if (token.pos_ not in self.options.get('source_nominal_pos',['ADJ']) or token.dep_.split(':')[0] not in self.options.get('source_nominal_relations',['amod']) or head.pos_!='NOUN'
                    or not self.simple(token) or not self.simple(head)): continue
            left=self.analyses.get((token.text.lower(),token.pos_),[])
            right=self.analyses.get((head.text.lower(),'NOUN'),[])
            if not left or not right: continue
            for feature in ['Gender','Number','Case','Definite']:
                a={v for x in left for v in x['features'].get(feature, '').split(',')}
                b={v for x in right for v in x['features'].get(feature, '').split(',')}
                if '' in a or '' in b: continue
                if feature=='Definite' and b!={'Def'}: continue
                if not a & b: return 'source_nominal_agreement_conflict'
        if self.options.get('source_pronoun_agreement'):
            for token in sent:
                if token.pos_ not in {'VERB','AUX'} or token.morph.get('VerbForm')!=['Fin']:continue
                head=token.head if token.dep_.split(':')[0] in {'aux','cop'} else token
                subjects=[c for c in head.children if c.dep_ in {'nsubj','nsubj:pass'}]
                if len(subjects)!=1:continue
                subject=subjects[0]
                if subject.pos_!='PRON' or subject.morph.get('Case')!=['Nom'] or not self.simple(subject):continue
                if self.options.get('complete_verb_agreement_from_subject'):
                    analyses=[a for pos in ['VERB','AUX'] for a in self.analyses.get((token.text.lower(),pos),[])
                              if a['features'].get('VerbForm')=='Fin'
                              and all(not token.morph.get(k) or token.morph.get(k)==[v] for k,v in a['features'].items())
                              and all(not subject.morph.get(k) or a['features'].get(k) in {None,subject.morph.get(k)[0]} for k in ['Number','Person'])]
                    feats=token.morph.to_dict()
                    for key in ['Number','Person']:
                        values={a['features'].get(key) for a in analyses}
                        if len(values)==1 and None not in values:feats.setdefault(key,next(iter(values)))
                    token.set_morph(feats)
                for feature in ['Number','Person']:
                    a=subject.morph.get(feature);b=token.morph.get(feature)
                    if a and b and a!=b:return 'source_pronoun_agreement_conflict'
        text = sent.text
        if hashlib.sha256(text.encode()).hexdigest() in self.exclusions: return 'audited_source_exclusion'
        words = [t for t in sent if t.is_alpha]
        c = self.profile['curation']
        if not c['min_words'] <= len(words) <= c['max_words'] or not c.get('min_sentence_chars',35) <= len(text) <= c['max_sentence_chars']: return 'length'
        from ..source_screen import source_text_rejection
        reason = source_text_rejection(text, c)
        if reason: return reason
        def unresolved(t):
            if t.pos_!='X':return t.pos_=='SYM'
            # A bounded parser can attest a word lexically without choosing its
            # POS. It remains X (and uneditable), and the dictionary screen below
            # still applies. Unknown words and failed clause recognition fail.
            return not (self.profile.get('parser_backend')=='bounded_native'
                and self.options.get('allow_native_opaque_lexical_tail')
                and getattr(t._,'native_opaque_lexical',False))
        if any(t.is_quote or t.like_url or t.like_email or unresolved(t) for t in sent): return 'nonprose_or_quotation'
        roots = [t for t in sent if t.dep_ == 'ROOT']
        if len(roots) != 1: return 'no_unique_root'
        root = roots[0]
        children = list(root.children)
        if not any(t.dep_.split(':')[0] in {'nsubj', 'csubj'} for t in children): return 'no_main_subject'
        if any(t.dep_ == 'mark' for t in children): return 'standalone_subordinate'
        finite = [t for t in [root, *children] if t.morph.get('VerbForm') == ['Fin']]
        if not finite: return 'no_finite_main_verb'
        # Names are excluded from corruption and may be absent from a dictionary.
        unknown = [t.text.lower() for t in words if t.pos_ != 'PROPN' and not self.recognized(t.text.lower())]
        if unknown:
            if self.profile.get('source_dictionary_diagnostics'):
                for word in unknown:
                    self.context_diagnostics['source_dictionary_unknown:' + word] += 1
            return 'source_dictionary_unknown'
        if any(t.text.lower() in self.profile.get('standard_exclusions', []) for t in words):
            return 'other_written_standard'
        return None

    def select_edits(self, text, edits, seed, max_errors):
        priority = self.profile['selection']['priority']
        if self.profile['selection'].get('strategy') == 'hash_rotate_grammar_then_spelling':
            grammar = sorted((f for f in priority if f != 'spelling'),
                             key=lambda f: hashlib.sha256(f'{seed}\0{text}\0{f}'.encode()).digest())
            targets=set(self.profile['selection'].get('coverage_targets', []))
            priority = [f for f in grammar if f in targets] + [f for f in grammar if f not in targets] + ['spelling']
        return select_edits(text, edits, seed, max_errors, priority=priority, rule_priority=self.rule_priority)

    @staticmethod
    def simple(token):
        return not any(c.dep_.split(':')[0] in {'conj', 'cc', 'appos'} for c in token.children)

    def licensed_context(self, token, rule, pair):
        reason = self.context_rejection(token, rule, pair)
        if not hasattr(self, 'context_diagnostics'): self.context_diagnostics = Counter()
        self.context_diagnostics[rule.get('family', 'unspecified') + ':' + (reason or 'licensed')] += 1
        return reason is None

    def context_rejection(self, token, rule, pair):
        surface=self.options.get('canonical_final_n')
        if surface and token.pos_ in surface['pos']:
            if surface.get('language')!=self.language or not surface.get('source'):
                raise ValueError('Surface constraint requires native provenance')
            following=next((t for t in token.doc[token.i+1:] if not t.is_space),None)
            keep=following is None or following.is_punct or following.text[0].lower() in surface['keep_before_initials']
            replacement=pair.get('replacement','').lower()
            if replacement.endswith('n') and not keep:
                return 'replacement_surface_context'
            if replacement in surface.get('dropped_forms',{}).get(token.pos_,[]) and keep:
                return 'replacement_surface_context'
        # Fail closed when the edited token or its local syntactic context
        # depends on a contracted surface span.
        if rule.get('context') in {'nominal_subject_person','nominal_subject_number','verb_governed_case','governed_determiner_case'}:
            anchor = token.head if rule['context']=='governed_determiner_case' else token
            clause = anchor.head if rule['context'] in {'verb_governed_case','governed_determiner_case'} or token.dep_.split(':')[0] in {'aux','cop'} else token
            subjects = [c for c in clause.children if c.dep_=='nsubj']
            context = [token,clause,*subjects,*(c for subject in subjects for c in subject.children)]
            if rule['context'] in {'verb_governed_case','governed_determiner_case'}:
                context.extend([anchor,*anchor.children])
                context.extend(c for c in clause.children if c.dep_.split(':')[0]=='aux')
        elif rule.get('context')=='subordinate_mood':
            clause=token.head if token.dep_.split(':')[0] in {'aux','cop'} else token
            subjects=[c for c in clause.children if c.dep_=='nsubj']
            context=[token,clause,*subjects,*(c for s in subjects for c in s.children)]
        elif rule.get('context') == 'predicative_adjective_agreement':
            context = [token, *token.children, *(c for s in token.children if s.dep_ == 'nsubj' for c in s.children)]
        else:
            context = [token]
            for _ in range(2):
                context = [*context, *(t.head for t in context),
                           *(c for t in context for c in t.children)]
        if any(getattr(t, 'surface_protected', False) for t in context):
            return 'protected_surface_context'
        feature = rule.get('feature')
        before = pair.get('before', {})
        after = pair.get('after', {})
        if pair.get('lemma'):
            if rule.get('lemma_evidence')=='compatible_analyses':
                lemmas={a['lemma'] for a in self.analyses.get((token.text.lower(),token.pos_),[]) if features_compatible(token.morph.to_dict(),a['features'])}
                if pair['lemma'] not in lemmas:return 'lemma'
            elif self.options.get('lemma_strategy')=='surface_unique':
                positions=[token.pos_]+(['VERB'] if token.pos_=='AUX' else [])
                lemmas = {a['lemma'] for pos in positions for a in self.analyses.get((token.text.lower(), pos), [])}
                if lemmas != {pair['lemma']}: return 'lemma'
            elif token.lemma_.casefold() != pair['lemma']:
                return 'lemma'
        if token.pos_ not in rule['pos']: return 'pos'
        for k, v in before.items():
            if (k == 'Number' and not token.morph.get('Number') and feature == 'Person'
                    and rule.get('context') == 'nominal_subject_person'
                    and rule.get('recover_syncretic_third_person_number', False)
                    and before.get('Person') == '3'):
                continue  # Verified against the independent overt subject below.
            if rule.get('context') in {'nominal_subject_person','nominal_subject_number'} and k=='Person' and v=='3' and not token.morph.get('Person'):
                continue  # The licensed overt noun supplies person independently.
            if not token.morph.get(k) and rule.get('lexically_recover_missing',{}).get(k)==v:
                evidence={a['features'].get(k) for a in self.analyses.get((token.text.lower(),token.pos_),[]) if features_compatible(token.morph.to_dict(),a['features'])}-{None}
                if evidence=={v} and not any(c.morph.get(k)==['Neg'] for c in token.children):continue
            if not set(token.morph.get(k)) & set(v.split(',')): return 'feature_' + k
        if any(not set(token.morph.get(k)) & set(values) for k, values in rule.get('required_features', {}).items()): return 'required_feature'
        if not self.simple(token): return 'coordination'
        kind = rule['context']
        if kind == 'modal_mood':
            if token.morph.get('VerbForm')!=['Fin'] or token.morph.get('Mood')!=['Sub']:
                return 'modal_finite_subjunctive'
            if token.morph.get('Tense')!=['Pres'] or after.get('Tense')!='Pres':
                return 'modal_present_only'
            controllers=[c for c in token.children if c.dep_.split(':')[0] in rule['controller_relations']
                         and c.pos_ in rule['controller_pos'] and c.text in rule['controllers']]
            if len(controllers)!=1 or controllers[0].i>=token.i:return 'modal_controller'
            if any(c.dep_.split(':')[0] in {'conj','cc','csubj'} for c in token.children):return 'modal_complex_clause'
            if any(getattr(c,'surface_protected',False) for c in [controllers[0],*controllers[0].children]):return 'modal_protected_controller'
            return None
        if kind == 'counted_noun_number':
            if token.pos_!='NOUN' or before.get('Number')!='Sing' or after.get('Number')!='Plur':return 'counted_noun_features'
            numerals=[c for c in token.children if c.dep_=='nummod']
            if len(numerals)!=1:return 'counted_noun_numeral_count'
            numeral=numerals[0]
            if numeral.pos_!='NUM' or numeral.text not in rule['numerals']:return 'counted_noun_numeral'
            if any(not c.is_space for c in numeral.children):return 'counted_noun_complex_numeral'
            from ..contextual_mappings import adjacent
            if not adjacent(numeral,token):return 'counted_noun_adjacency'
            if any(c!=numeral and c.dep_.split(':')[0] in {'det','nummod','nmod','acl','appos','conj','cc'} for c in token.children):return 'counted_noun_complexity'
            return None
        if kind == 'relative_antecedent_agreement':
            # The antecedent, not the relative clause's predicate, determines
            # the relative pronoun's gender/number. Restrict to explicit
            # subject relatives, excluding sentential/free relatives.
            if token.dep_!='nsubj' or token.text.lower() not in rule['relative_forms']:
                return 'relative_subject'
            clause=token.head
            if clause.dep_!='acl:relcl' or clause.pos_!='VERB' or clause.morph.get('VerbForm')!=['Fin']:
                return 'relative_clause'
            head=clause.head
            if head.pos_!='NOUN' or not self.simple(head):return 'relative_antecedent'
            if any(c.dep_.split(':')[0] in {'conj','cc','appos','nummod'} for c in head.children):
                return 'relative_antecedent_complexity'
            if any(c.dep_.split(':')[0] in {'conj','cc','expl','csubj'} for c in clause.children):
                return 'relative_clause_complexity'
            if len([c for c in clause.children if c.dep_=='nsubj'])!=1:return 'relative_subject_count'
            if token.morph.get('Number')!=head.morph.get('Number'):return 'relative_number'
            expected=set(before[feature].split(','))
            if set(head.morph.get(feature))!=expected:return 'relative_antecedent_feature'
            analyses=self.analyses.get((head.text.lower(),'NOUN'),[])
            if not analyses or any(not a['features'].get(feature) or set(a['features'][feature].split(','))!=expected for a in analyses):
                return 'relative_antecedent_ambiguity'
            if expected & set(after[feature].split(',')):return 'relative_licensed_replacement'
            return None
        if kind == 'explicit_object_definiteness':
            objects=[c for c in token.children if c.dep_=='obj' and c.pos_=='NOUN']
            if len(objects)!=1:return 'definiteness_object_count'
            obj=objects[0]
            if obj.morph.get('Case')!=rule['object_case']:return 'definiteness_object_case'
            if not self.simple(obj) or any(c.dep_.split(':')[0] in rule['reject_object_dependents'] for c in obj.children):return 'definiteness_complex_object'
            if any(c.dep_.split(':')[0] in rule['reject_clause_dependents'] for c in token.children):return 'definiteness_complex_clause'
            articles=[c for c in obj.children if c.dep_=='det']
            if len(articles)!=1:return 'definiteness_article_count'
            article=articles[0]
            if article.text.lower() not in rule['articles'] or article.morph.get('PronType')!=['Art'] or article.morph.get('Definite')!=['Def']:return 'definiteness_article'
            if before.get('Definite')!='Def' or after.get('Definite')!='Ind':return 'definiteness_direction'
            return None
        if kind == 'explicit_nominal_possessor':
            possessors=[c for c in token.children if c.dep_ in rule['possessor_relations']]
            if len(possessors)!=1:return 'possessor_count'
            possessor=possessors[0]
            if possessor.pos_!='NOUN' or possessor.morph.get('Case') not in rule['possessor_cases']:return 'possessor_type'
            if not self.simple(possessor) or any(c.dep_.split(':')[0] in rule['reject_possessor_dependents'] for c in possessor.children):return 'possessor_complexity'
            if possessor.morph.get('Number')!=token.morph.get('Number[psor]') or not possessor.morph.get('Number'):return 'possessor_number'
            if before.get('Person[psor]')!='3' or after.get('Person[psor]') not in {'1','2'}:return 'possessor_direction'
            return None
        if kind in {'nominal_subject_person','nominal_subject_number'}:
            if token.morph.get('VerbForm') != ['Fin'] or token.morph.get('Person') not in ([],['3']):
                return 'nominal_person_finite'
            clause = token.head if token.dep_.split(':')[0] in {'aux','cop'} else token
            subjects = [c for c in clause.children if c.dep_ == 'nsubj']
            policy = rule['subject_policy']
            if len(subjects) != 1 or subjects[0].pos_ not in policy['pos']:
                return 'nominal_person_subject'
            subject = subjects[0]
            if policy.get('require_preverbal') and subject.i>=token.i:
                return 'nominal_subject_postverbal'
            if subject.lemma_.casefold() in policy.get('excluded_lemmas', []):
                return 'nominal_subject_excluded_lemma'
            if policy.get('lemmas') and subject.lemma_.casefold() not in policy['lemmas']:
                return 'nominal_subject_lemma'
            if any(c.dep_ == 'case' for c in subject.children):
                return 'nominal_subject_case_marker'
            if any(c.dep_.split(':')[0] in policy['reject_dependents'] for c in subject.children):
                return 'nominal_person_complex_subject'
            if any(c.dep_.split(':')[0] in policy['reject_clause_dependents'] for c in clause.children):
                return 'nominal_person_complex_clause'
            if subject.morph.get('Case') and not set(subject.morph.get('Case')).intersection(policy['allow_nominal_case']):
                return 'nominal_person_case'
            recover_number = (kind == 'nominal_subject_person' and feature == 'Person'
                and rule.get('recover_syncretic_third_person_number', False)
                and not token.morph.get('Number'))
            if recover_number:
                # Some languages do not mark number in third-person finite
                # forms. Only an independently unambiguous common-noun subject
                # can supply it for a PERSON edit; no number edit is licensed.
                number = subject.morph.get('Number')
                if (subject.pos_ != 'NOUN' or subject.morph.get('Case') != ['Nom']
                        or number not in (['Sing'], ['Plur'])
                        or token.morph.get('Person') != ['3'] or before.get('Person') != '3'
                        or token.morph.get('Mood') != ['Ind']):
                    return 'nominal_person_number_recovery_context'
                analyses = self.analyses.get((subject.text.lower(), 'NOUN'), [])
                values = {v for a in analyses for v in a['features'].get('Number', '').split(',')}
                if values != set(number): return 'nominal_person_number_recovery_ambiguity'
                if before.get('Number') not in (None, number[0]): return 'nominal_person_number_recovery_ambiguity'
                if after.get('Number') != number[0] or after.get('Person') not in {'1', '2'}:
                    return 'nominal_person_replacement'
                return None
            if subject.morph.get('Number') != token.morph.get('Number'):
                return 'nominal_person_number'
            # Person, unlike number, is fixed at third person by an overt
            # common-noun subject. Number syncretism cannot license first/second
            # person. The verb's number is preserved, not corrupted here.
            if kind == 'nominal_subject_number':
                values={v for a in self.analyses.get((subject.text.lower(),'NOUN'),[]) for v in a['features'].get('Number','').split(',')}
                if values != set(before['Number'].split(',')):return 'nominal_number_ambiguity'
                if after.get('Person')!='3' or after.get('Number')==before.get('Number'):return 'nominal_number_replacement'
                return None
            if after.get('Number') != before.get('Number') or after.get('Person') not in {'1','2'}:
                return 'nominal_person_replacement'
            return None
        if kind in {'verb_governed_case','governed_determiner_case'}:
            anchor=token
            if kind=='governed_determiner_case':
                if token.dep_!='det' or token.head.pos_!='NOUN':return 'verb_case_determiner'
                anchor=token.head
                if not self.simple(anchor):return 'verb_case_complex_object'
                if anchor.morph.get('Case')!=token.morph.get('Case'):return 'verb_case_nominal_case'
                if anchor.morph.get('Number')!=token.morph.get('Number'):return 'verb_case_nominal_number'
            head = anchor.head
            if anchor.dep_.split(':')[0] not in rule.get('object_relations',{'obj','iobj','obl'}) or head.pos_ != 'VERB':
                return 'verb_case_relation'
            if rule.get('require_postverbal_object') and anchor.i<=head.i:
                return 'verb_case_fronted_object'
            if head.lemma_.casefold() not in rule['controller_lemmas']:
                return 'verb_case_controller'
            theme_case=rule.get('required_other_object_case',{}).get(head.lemma_.casefold())
            if theme_case and not any(c!=anchor and c.dep_=='obj' and c.morph.get('Case')==[theme_case]
                    and not getattr(c,'surface_protected',False) for c in head.children):
                return 'verb_case_missing_theme'
            if any(not set(head.morph.get(k)) & set(v) for k,v in rule.get('required_controller_features',{}).items()):return 'verb_case_controller_features'
            finite_auxiliaries = [c for c in head.children if c.dep_ == 'aux' and c.pos_ == 'AUX' and c.morph.get('VerbForm') == ['Fin']]
            if head.morph.get('VerbForm') != ['Fin'] and not (head.morph.get('VerbForm') == ['Part'] and len(finite_auxiliaries) == 1):
                return 'verb_case_finiteness'
            if any(c.dep_.split(':')[0] in {'case','nummod','acl','appos','conj','cc'} for c in anchor.children):
                return 'verb_case_complex_object'
            # Without a separate overt subject, a nominative replacement could
            # turn the recipient into a grammatical subject in pro-drop languages.
            subjects = [c for c in head.children if c.dep_ == 'nsubj']
            if len(subjects) != 1 or subjects[0] == anchor or not self.simple(subjects[0]):
                return 'verb_case_subject'
            if rule.get('required_subject_case') and subjects[0].morph.get('Case') != [rule['required_subject_case']]:
                return 'verb_case_subject_case'
            if any(c.dep_.split(':')[0] in {'conj','cc','expl','csubj',*rule.get('excluded_clause_relations',[])} for c in head.children):
                return 'verb_case_clause'
            return None
        if kind in {'strict_adposition_case','strict_adposition_determiner_case'}:
            anchor=token
            if kind=='strict_adposition_determiner_case':
                anchor=token.head
                if token.dep_!='det' or anchor.pos_!='NOUN':return 'adposition_determiner_relation'
                if anchor.morph.get('Case')!=token.morph.get('Case'):return 'adposition_determiner_case'
                for key in ['Gender','Number']:
                    values={v for a in self.analyses.get((anchor.text.lower(),'NOUN'),[]) for v in a['features'].get(key,'').split(',')}
                    if values!={before.get(key)} or anchor.morph.get(key)!=[before.get(key)]:return 'adposition_determiner_head_ambiguity'
            markers = [t for t in anchor.children if t.dep_ == 'case']
            if len(markers) != 1 or anchor.dep_.split(':')[0] not in {'obl', 'nmod'}:
                return 'adposition_structure'
            marker = markers[0]
            if marker.pos_ != 'ADP' or marker.text.lower() not in rule['controllers']:
                return 'adposition_controller'
            if any(not c.is_space for c in marker.children): return 'compound_adposition'
            if (marker.i < anchor.i) != (rule['marker_order'] == 'before'):
                return 'adposition_order'
            # Do not reinterpret a quantity, quotation or a complex noun phrase.
            if any(c.dep_.split(':')[0] in {'nummod','acl','appos','conj','cc'} for c in anchor.children):
                return 'adposition_complex_nominal'
            return None
        if kind == 'subordinate_mood':
            if rule.get('replacement_mood_veto'):
                if any(after.get(k)!=v for k,v in rule.get('replacement_required_features',{}).items()):return 'subordinate_replacement_features'
                if pair['replacement'] not in rule.get('replacement_forms',[]):return 'subordinate_replacement_closed_forms'
                alternatives=[a for pos in ['VERB','AUX'] for a in self.analyses.get((pair['replacement'].lower(),pos),[]) if a['features'].get('VerbForm') in {None,'Fin'}]
                if not alternatives or any(not a['features'].get('Mood') or set(a['features']['Mood'].split(',')) & set(rule['replacement_mood_veto']) for a in alternatives):return 'subordinate_replacement_mood_ambiguity'
            clause = token.head if token.dep_.split(':')[0] in {'aux','cop'} else token
            if clause.dep_.split(':')[0] not in rule['clause_relations']:
                return 'subordinate_relation'
            if rule.get('matrix_controllers'):
                matrix=clause.head
                if not self.simple(matrix):return 'subordinate_matrix_coordination'
                licensed=False
                for controller in rule['matrix_controllers']:
                    if matrix.lemma_.casefold() not in controller['lemmas'] or matrix.pos_ not in controller['pos']:continue
                    if controller.get('finite') and matrix.morph.get('VerbForm')!=['Fin']:continue
                    if controller.get('finite_copula') and not any(c.dep_=='cop' and c.pos_=='AUX' and c.morph.get('VerbForm')==['Fin'] for c in matrix.children):continue
                    licensed=True
                if not licensed:return 'subordinate_matrix_controller'
            if rule.get('replacement_agreement_subjects'):
                subjects = [t for t in clause.children if t.dep_ == 'nsubj']
                if len(subjects) != 1 or not self.simple(subjects[0]): return 'subordinate_subject'
                subject = subjects[0]
                noun_policy = rule.get('replacement_noun_subject', {})
                if subject.pos_ == 'PRON' and subject.text.lower() in rule['replacement_agreement_subjects']:
                    if subject.morph.get('Person') != [after.get('Person')]: return 'subordinate_subject_agreement'
                elif subject.pos_ in noun_policy.get('pos', []):
                    if after.get('Person') != noun_policy['person']: return 'subordinate_subject_agreement'
                    if noun_policy.get('require_unambiguous_lexical_number'):
                        analyses = self.analyses.get((subject.text.lower(), subject.pos_), [])
                        numbers = {v for a in analyses for v in a['features'].get('Number', '').split(',')}
                        if numbers != {after.get('Number')}: return 'subordinate_subject_ambiguity'
                    if any(c.dep_.split(':')[0] in {'nummod','appos','conj','cc'} for c in subject.children):
                        return 'subordinate_subject'
                else:
                    return 'subordinate_subject'
                if subject.morph.get('Number') != [after.get('Number')]: return 'subordinate_subject_agreement'
                for key in ('Number','Person'):
                    if token.morph.get(key) and token.morph.get(key) != [after.get(key)]:
                        return 'subordinate_token_agreement'
            markers = [t for t in clause.children if t.dep_ == 'mark']
            # Some parsers attach the lexical introducer above the clause
            # (Catalan abans -> verb -> que), rather than under the marker.
            lexical=[t for t in syntax_tokens(token) if not t.is_space]
            for marker in markers:
                end=next((i for i,t in enumerate(lexical) if t.i==marker.i),-1)
                for phrase in rule['marker_phrases']:
                    members=lexical[max(0,end-len(phrase)+1):end+1]
                    if [t.text.lower() for t in members]!=phrase:continue
                    if members[-1].i>=token.i:continue
                    if not all(t.head==clause or t.head in members or t==clause.head for t in members):continue
                    if any(t.pos_ not in {'SCONJ','ADP','PART','NOUN','ADV'} for t in members):continue
                    if any(getattr(t,'surface_protected',False) for t in members):continue
                    if not all(source_text(a)[a.idx+len(a.text):b.idx].isspace() for a,b in zip(members,members[1:])):continue
                    return None

            for marker in markers:
                members = sorted([marker, *(c for c in marker.children if c.dep_ == 'fixed')], key=lambda t: t.i)
                # Multiword markers may attach each component directly to the verb.
                if len(members) == 1: members = sorted(markers, key=lambda t: t.i)
                if [t.text.lower() for t in members] not in rule['marker_phrases']: continue
                if any(not source_text(a)[a.idx+len(a.text):b.idx].isspace() for a,b in zip(members,members[1:])): continue
                if members[-1].i >= token.i: continue
                if any(t.pos_ not in {'SCONJ','ADP','PART','NOUN'} for t in members): continue
                if any(getattr(t,'surface_protected',False) for t in members): continue
                return None
            return 'subordinate_marker'
        if kind in {'licensed_adjective_agreement','licensed_nominal_agreement'}:
            head=token.head
            relations=rule.get('relations',['amod']) if kind=='licensed_nominal_agreement' else ['amod']
            if token.dep_ not in relations or head.pos_!='NOUN' or not self.simple(head):return 'adjective_structure'
            clause=head.head
            if head.dep_!='nsubj' or head.morph.get('Case')!=['Nom']:return 'adjective_nominative_subject'
            if clause.pos_ not in {'VERB','AUX'} or clause.morph.get('VerbForm')!=['Fin']:return 'adjective_finite_clause'
            if any(c.dep_.split(':')[0] in {'conj','cc','expl','csubj'} for c in clause.children):return 'adjective_complex_clause'
            if len([c for c in clause.children if c.dep_=='nsubj'])!=1:return 'adjective_subject_count'
            if any(c.dep_.split(':')[0] in {'nummod','nmod','appos','acl','conj','cc'} for c in head.children):return 'adjective_complex_noun'
            expected=set(before[feature].split(','))
            if feature!='Case':
                values={v for a in self.analyses.get((head.text.lower(),'NOUN'),[]) for v in a['features'].get(feature,'').split(',')}
                if values!=expected or set(head.morph.get(feature))!=expected:return 'adjective_head_ambiguity'
            elif expected!={'Nom'}:return 'adjective_source_case'
            scope=rule.get('syncretism_scope_features',['Case'])
            constraints={'Case':'Nom'}
            for key in set(scope)-{'Case'}:
                values={v for a in self.analyses.get((head.text.lower(),'NOUN'),[]) for v in a['features'].get(key,'').split(',')}
                if len(values)!=1 or '' in values or set(head.morph.get(key))!=values or before.get(key) not in values:
                    return 'adjective_context_feature_ambiguity'
                constraints[key]=next(iter(values))
            alternatives=[a for a in self.analyses.get((pair['replacement'].lower(),token.pos_),[])
                if all(not a['features'].get(k) or v in a['features'][k].split(',') for k,v in constraints.items())]
            if any(not a['features'].get(feature) or set(a['features'][feature].split(',')) & expected for a in alternatives):return 'adjective_replacement_ambiguity'
            return None
        if kind == 'predicative_adjective_agreement':
            subjects = [c for c in token.children if c.dep_ == 'nsubj']
            copulas = [c for c in token.children if c.dep_ == 'cop']
            if token.dep_ != 'ROOT' or len(subjects) != 1 or len(copulas) != 1: return 'predicate_structure'
            head = subjects[0]
            if head.pos_ != 'NOUN' or head.morph.get('Case') != ['Nom'] or not self.simple(head): return 'predicate_subject'
            if copulas[0].text.lower() not in rule['copula_forms'] or copulas[0].morph.get('VerbForm') != ['Fin']: return 'predicate_copula'
            if any(c.dep_.split(':')[0] in {'conj','cc','expl','csubj','obj','iobj','ccomp','xcomp'} for c in token.children): return 'predicate_complex'
            if any(c.dep_.split(':')[0] in {'case','nummod','nmod','acl','appos','conj','cc'} for c in head.children): return 'predicate_complex_subject'
            expected = set(before[feature].split(','))
            values = {v for a in self.analyses.get((head.text.lower(),'NOUN'),[]) for v in a['features'].get(feature,'').split(',')}
            if values != expected or set(head.morph.get(feature)) != expected: return 'predicate_subject_ambiguity'
            if feature == 'Gender' and head.morph.get('Number') != ['Sing']: return 'predicate_gender_number'
            alternatives = self.analyses.get((pair['replacement'].lower(),'ADJ'),[])
            if not alternatives or any(not a['features'].get(feature) or set(a['features'][feature].split(',')) & expected for a in alternatives): return 'predicate_replacement_ambiguity'
            return None
        if kind == 'nominal_agreement':
            if rule.get('supporting_articles'):
                articles=[c for c in token.head.children if c.i!=token.i and c.dep_=='det' and c.text.lower() in rule['supporting_articles'] and c.morph.get('PronType')==['Art']]
                if len(articles)!=1 or not token.i<articles[0].i<token.head.i:return 'supporting_article'
            head = token.head
            if token.dep_.split(':')[0] not in rule['relations'] or head.pos_ != 'NOUN' or not self.simple(head): return 'context'
            if head.dep_ in rule.get('excluded_head_relations', []): return 'nominal_head_relation'
            if self.options.get('protect_titlecase_nominal_heads') and head.text.istitle() and head.i > token.i:
                return 'nominal_title_risk'
            # No coordinated noun phrases, possessive ellipsis, or cross-standard gender conversion.
            original_values = set(before[feature].split(','))
            replacement_values = set(after[feature].split(','))
            # A surface form can have several case/number/gender readings.
            # Reject if *any* reading is licensed by the head, rather than
            # allowing another compiled pair to bypass that ambiguity veto.
            replacement_analyses=[a for a in self.analyses.get((pair['replacement'].lower(),token.pos_),[])
                if all(k==feature or not a['features'].get(k)
                       or bool(set(v.split(',')) & set(a['features'][k].split(',')))
                       for k,v in before.items())]
            if any(not a['features'].get(feature) for a in replacement_analyses):
                return 'replacement_feature_ambiguity'
            replacement_values.update(v for a in replacement_analyses
                                      for v in a['features'][feature].split(','))
            if rule.get('require_replacement_feature_exclusion'):
                alternatives=self.analyses.get((pair['replacement'].lower(),'ADJ'),[])
                if not alternatives or any(not a['features'].get(feature) or set(a['features'][feature].split(',')) & original_values for a in alternatives):return 'replacement_feature_ambiguity'
            if not original_values & set(head.morph.get(feature)): return 'head_feature'
            if replacement_values & set(head.morph.get(feature)): return 'head_allows_replacement'
            if feature == 'Gender' and any(set((before[feature],after[feature])) <= set(group)
                    for group in self.options.get('gender_equivalences',[])):return 'context'
            if feature == 'Gender' and head.morph.get('Number') != ['Sing']: return 'context'
            if feature == 'Definite' and before[feature] == 'Ind':
                # Weak adjectives can have licensed bare/possessive uses. Only
                # inject weak declension after an explicit indefinite article.
                articles=self.profile.get('indefinite_articles',[])
                if not any(c.dep_=='det' and c.text.lower() in articles for c in head.children):return 'context'
            # A parser chooses one analysis; that does not exclude other valid
            # readings (e.g. Swedish singular/plural "hus" or "resultat").
            if rule.get('head_feature_controllers'):
                controls=[c for c in head.children if c.dep_=='det' and rule['head_feature_controllers'].get(c.text.lower()) in original_values]
                if len(controls)==1 and head.morph.get('Number')==['Sing']:return None
            head_analyses = self.analyses.get((head.text.lower(), 'NOUN'), [])
            values = {v for a in head_analyses for v in a['features'].get(feature, '').split(',')}
            if (not head_analyses or '' in values or not original_values & values
                    or replacement_values & values): return 'head_ambiguity'
            return None
        if kind == 'finite_agreement':
            if token.morph.get('VerbForm') != ['Fin']: return 'context'
            subjects = [t for t in token.children if t.dep_ == 'nsubj']
            if token.dep_.split(':')[0] in {'aux', 'cop'}: subjects = [t for t in token.head.children if t.dep_ == 'nsubj']
            if len(subjects) != 1: return 'subject_count'
            subject = subjects[0]
            if not self.simple(subject): return 'subject_coordination'
            if subject.morph.get(feature) != token.morph.get(feature): return 'subject_feature_' + subject.pos_
            if subject.pos_ == 'PRON' and subject.text.lower() in rule['subjects']: return None
            policy = rule.get('noun_subject', {})
            if feature != 'Number' or subject.pos_ != 'NOUN' or not policy: return 'subject_type'
            if subject.lemma_.casefold() not in policy['lemmas']: return 'noun_subject_lemma'
            if any(c.dep_.split(':')[0] in {'nummod', 'nmod', 'acl', 'advmod'} for c in subject.children): return 'noun_subject_complex'
            if any(c.dep_.split(':')[0] in {'expl', 'csubj'} for c in token.children): return 'expletive'
            analyses = self.analyses.get((subject.text.lower(), 'NOUN'), [])
            values = {v for a in analyses for v in a['features'].get('Number', '').split(',')}
            if values != set(before['Number'].split(',')): return 'noun_subject_ambiguity'
            return None
        if kind == 'governed_verb':
            controllers = [t for t in token.children if t.dep_.split(':')[0] in {'aux', 'mark'}]
            if token.dep_.split(':')[0] == 'xcomp': controllers.append(token.head)
            return None if any(t.text.lower() in rule['controllers'] for t in controllers) else 'controller'
        if kind == 'preposition_case':
            markers = [t for t in token.children if t.dep_ == 'case']
            return None if len(markers) == 1 and markers[0].text.lower() in rule['controllers'] and token.dep_.split(':')[0] in {'obl', 'nmod'} else 'controller'
        if kind == 'subject_pronoun':
            return None if (token.dep_ == 'nsubj' and token.head.pos_ in {'VERB', 'AUX'} and self.simple(token.head)
                    and (not rule.get('controllers') or token.head.lemma_.casefold() in rule['controllers'])) else 'controller'
        return 'context'

    def candidates(self, sent, book):
        out = []
        for token in sent:
            if getattr(token, 'surface_protected', False): continue
            if not is_lexical_word(token.text,self.options.get('word_internal_characters',())) or token.pos_ in {'PROPN', 'X'} or token.ent_type_: continue
            if self.options.get('protect_capitalized_lemmas') and token.lemma_[:1].isupper(): continue
            if token.text[0].isupper() and token.idx != sent.start_char and token.pos_ not in self.profile.get('capitalized_corruption_pos', []): continue
            original = token.text.lower()
            if not self.recognized(original): continue
            for rule in self.by_word.get(original, []):
                if rule['operator']=='contextual_mapping':continue
                if rule['operator'] == 'observed_nonword':
                    if token.pos_ not in rule['pos']: continue
                    for replacement in rule['mappings'].get(original, []):
                        if replacement != original and not self.spelling_replacement_recognized(replacement):
                            out.append(self.edit(sent, token, replacement, rule))
                    continue
                for pair in rule['pairs'].get(original, []):
                    replacement = pair['replacement']
                    if replacement == original: continue
                    if not self.recognized(replacement):
                        self.context_diagnostics[rule['family']+':replacement_dictionary'] += 1
                        continue
                    if not self.licensed_context(token, rule, pair): continue
                    out.append(self.edit(sent, token, replacement, rule))
            if token.pos_ not in {'NOUN', 'ADJ', 'VERB', 'ADV'}: continue
            for rule in book['rules']:
                if rule['operator'] != 'character_edit': continue
                candidates = [s for s in replacements(original, rule) if not self.spelling_replacement_recognized(s)]
                if candidates:
                    # Deterministic variation over the sentence and token, not only alphabetical choice.
                    replacement = min(candidates, key=lambda s: hashlib.sha256(f'{sent.text}\0{token.i}\0{s}'.encode()).digest())
                    out.append(self.edit(sent, token, replacement, rule))
        from ..contextual_mappings import candidates as extra_candidates
        if any(r.get('operator')=='contextual_mapping' for r in book['rules']):
            out.extend(extra_candidates(sent,book,self.language,self.analyses))
        return out

    @staticmethod
    def edit(sent, token, replacement, rule):
        if token.text.istitle(): replacement = replacement.capitalize()
        elif token.text.isupper(): replacement = replacement.upper()
        start = token.idx - sent.start_char
        protected = {token.i, token.head.i, *(t.i for t in token.children)}
        if rule.get('context')=='relative_antecedent_agreement':
            protected.add(token.head.head.i)
            protected.update(t.i for t in token.head.children)
            protected.update(t.i for t in token.head.head.children)
        if rule.get('supporting_articles'):protected.update(t.i for t in token.head.children)
        if rule.get('context') in {'explicit_object_definiteness','explicit_nominal_possessor'}:
            protected.update(t.i for c in token.children for t in c.children)
        if rule.get('context') == 'predicative_adjective_agreement':
            protected.update(t.i for c in token.children if c.dep_ == 'nsubj' for t in c.children)
        if rule.get('context') in {'nominal_subject_person','nominal_subject_number'}:
            clause = token.head if token.dep_.split(':')[0] in {'aux','cop'} else token
            protected.update(t.i for t in clause.children)
            protected.update(t.i for c in clause.children if c.dep_ == 'nsubj' for t in c.children)
        if rule.get('context') in {'verb_governed_case','governed_determiner_case'}:
            anchor=token.head if rule['context']=='governed_determiner_case' else token
            protected.update(t.i for t in anchor.children)
            protected.update(t.i for t in anchor.head.children)
            protected.add(anchor.head.i)
        if rule.get('context') == 'subordinate_mood':
            clause = token.head if token.dep_.split(':')[0] in {'aux','cop'} else token
            if rule.get('matrix_controllers'):
                protected.add(clause.head.i)
                protected.update(t.i for t in clause.head.children)
            protected.update(t.i for t in clause.children)
            protected.update(t.i for c in clause.children if c.dep_ == 'mark' for t in c.children)
            protected.add(clause.head.i)
            protected.update(t.i for t in clause.head.children)
        return Corruption(rule['id'], rule['family'], start, start + len(token.text), token.text, replacement,
                          tuple(sorted(protected)))
