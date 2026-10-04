"""Small, explicit clause recognizer for languages without dependency models.

This is not a general dependency parser. Language-owned modes accept complete
restricted clauses or annotate a bounded initial subject–finite-verb span. Native
lexical readings and optional native POS tags constrain every accepted slot.
Language-owned tables supply closed classes and construction restrictions.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path


def compatible(features, required):
    return all(value in features.get(key, '').split(',') for key, value in required.items())


def unanimous(rows, keys):
    out = {}
    for key in keys:
        values = {v for row in rows for v in row['features'].get(key, '').split(',')}
        if len(values) != 1 or '' in values:
            return None
        out[key] = values.pop()
    return out


class BoundedClauseParser:
    def __init__(self, profile):
        import spacy
        from .common_pile import sha256_file
        settings = profile['parser_settings']
        self.language = profile['language']
        self.spec = json.loads(Path(settings['specification']).read_text())
        if self.spec['language'] != self.language:
            raise ValueError('Foreign bounded grammar specification')
        for path, expected in settings['file_sha256'].items():
            if sha256_file(Path(path)) != expected:
                raise ValueError('Bounded parser input changed: ' + path)
        self.lexicon = defaultdict(list)
        for row in json.loads(Path(settings['morphology']).read_text()):
            for word in row['forms']:
                self.lexicon[word.lower()].append(row)
        for word, rows in self.spec['closed_forms'].items():
            self.lexicon[word].extend(rows)
        if self.spec.get('final_n_variants'):
            policy=self.spec['final_n_variants']
            for word, rows in list(self.lexicon.items()):
                for row in list(rows):
                    if row['pos'] not in policy['pos'] or not word.endswith('n'):
                        continue
                    if row['pos'] in {'VERB','AUX'} and row['features'].get('VerbForm')!='Fin':
                        continue
                    if row['pos']=='ADJ' and 'Case' not in row['features']:
                        continue
                    row['_final_n_surface']='keep'
                    self.lexicon[word.rstrip('n')].append(dict(row,_final_n_surface='drop'))
        model = settings.get('pos_model')
        self.nlp = spacy.load(model) if model else spacy.blank('xx')
        if model:
            # The pinned native tagger contains a zero-width static-vector
            # projection. One empty row fixes indexing without adding values.
            if self.nlp.vocab.vectors.shape == (0, 0) and settings.get('empty_vector_row_workaround'):
                self.nlp.vocab.vectors.resize((1, 0))
        self.nlp.add_pipe('sentencizer')
        self.meta = {'version': 'bounded-native-clause-v1', 'scope': self.spec.get('clause_scope','complete_restricted_clause')}
        self.rejections = Counter()

    def readings(self, token, pos=None, required=None):
        allowed = self.spec.get('native_pos_tags', {}).get(token.tag_)
        rows = self.lexicon.get(token.text.lower(), [])
        return [r for r in rows if (pos is None or r['pos'] == pos)
                and (allowed is None or r['pos'] in allowed)
                and self.surface_allowed(token,r)
                and compatible(r['features'], required or {})]

    def surface_allowed(self,token,row):
        variant=row.get('_final_n_surface')
        if not variant:return True
        following=next((t for t in token.doc[token.i+1:] if not t.is_space),None)
        policy=self.spec['final_n_variants']
        keep=following is None or following.is_punct or following.text[0].lower() in policy['keep_before_initials']
        return variant==('keep' if keep else 'drop')

    def resolve(self, rows, required=None):
        rows = [r for r in rows if compatible(r['features'], required or {})]
        if not rows or len({(r['lemma'], r['pos']) for r in rows}) != 1:
            return None
        keys = set.intersection(*(set(r['features']) for r in rows))
        features = {}
        for key in keys:
            values = {r['features'][key] for r in rows}
            if len(values) == 1:
                features[key] = values.pop()
        return {'lemma': rows[0]['lemma'], 'pos': rows[0]['pos'], 'features': features}

    def noun_phrase(self, tokens, case):
        """Return one exact NP analysis; never consume an arbitrary prefix."""
        if not tokens:
            return None
        head = tokens[-1]
        nouns = self.readings(head, 'NOUN')
        # A language may have case-invariant noun paradigms (e.g. Luxembourgish).
        nouns = [r for r in nouns if compatible(r['features'], {'Case': case})
                 or ('Case' not in r['features'] and self.spec.get('case_invariant_nouns'))]
        features = unanimous(nouns, ['Gender', 'Number']) if nouns else None
        if features is None:
            return None
        resolved = self.resolve(nouns)
        if resolved is None:
            return None
        features['Case'] = case
        result = {head.i: dict(resolved, features=dict(resolved['features'], **features), relation='head')}
        def modifier_features(token,pos):
            required=dict(features)
            for feature,condition in self.spec.get('modifier_feature_inapplicability',{}).get(pos,{}).items():
                if all(features.get(k) in values for k,values in condition.items()):required.pop(feature,None)
            for feature in self.spec.get('head_licensed_features',[]):
                value=resolved['features'].get(feature)
                if value and ',' not in value and any(feature in r['features'] for r in self.readings(token,pos)):
                    required[feature]=value
            return required
        prefixes = list(tokens[:-1])
        if prefixes:
            determiner = self.resolve(self.readings(prefixes[0], 'DET', modifier_features(prefixes[0],'DET')))
            if determiner:
                result[prefixes[0].i] = dict(determiner, relation='det')
                prefixes.pop(0)
        if len(prefixes) > self.spec.get('max_attributive_adjectives', 2):
            return None
        for token in prefixes:
            adjective = self.resolve(self.readings(token, 'ADJ', modifier_features(token,'ADJ')))
            if adjective is None:
                return None
            result[token.i] = dict(adjective, relation='amod')
        return head.i, result

    def recognize(self, tokens):
        if self.spec.get('clause_scope') == 'native_pos_prefix':
            return self.recognize_prefix(tokens)
        if not tokens or tokens[-1].text != '.' or any(t.is_punct for t in tokens[:-1]):
            return None
        words = tokens[:-1]
        if any(not t.is_alpha and t.text.lower() not in self.spec.get('nonalphabetic_closed_forms', []) for t in words):
            return None
        finite = [(i, self.readings(t, required={'VerbForm': 'Fin', 'Mood': 'Ind'}))
                  for i, t in enumerate(words)]
        finite = [(i, [r for r in rows if r['pos'] in {'VERB', 'AUX'}]) for i, rows in finite]
        finite = [(i, rows) for i, rows in finite if rows]
        if len(finite) != 1:
            return None
        pivot, verbs = finite[0]
        if not 0 < pivot <= self.spec.get('max_subject_tokens', 4):
            return None
        prefix = words[:pivot]
        subject = None
        if len(prefix) == 1:
            rows = self.readings(prefix[0], 'PRON', {'Case': 'Nom'})
            # Ambiguous si-like singular/plural pronouns do not establish number.
            agreement = unanimous(rows, ['Person', 'Number']) if rows else None
            resolved = self.resolve(rows) if agreement else None
            if resolved:
                subject = prefix[0].i, {prefix[0].i: dict(resolved, relation='head')}
        if subject is None:
            subject = self.noun_phrase(prefix, 'Nom')
            if subject:
                agreement = {'Person': '3', 'Number': subject[1][subject[0]]['features']['Number']}
        if subject is None:
            return None
        verb = self.resolve(verbs, agreement)
        if verb is None:
            return None
        verb_i = words[pivot].i
        result = {verb_i: dict(verb, head=verb_i, dep='ROOT')}

        def attach(phrase, head, relation):
            phrase_head, members = phrase
            for i, row in members.items():
                result[i] = dict(row, head=head if i == phrase_head else phrase_head,
                                 dep=relation if i == phrase_head else row['relation'])
        attach(subject, verb_i, 'nsubj')
        suffix = words[pivot+1:]
        object_seen = False
        copular = verb['lemma'] in self.spec.get('copula_lemmas', [])
        while suffix:
            first = suffix[0]
            closed = self.spec['closed_forms'].get(first.text.lower(), [])
            adverb = self.resolve(self.readings(first, 'ADV'))
            if first.text.lower() in self.spec.get('adverbs', []):
                adverb = {'lemma': first.text.lower(), 'pos': 'ADV', 'features': {}}
            if adverb:
                result[first.i] = dict(adverb, head=verb_i, dep='advmod')
                suffix = suffix[1:]
                continue
            prep_case = self.spec.get('adposition_cases', {}).get(first.text.lower())
            start = 1 if prep_case else 0
            options = []
            if prep_case and len(suffix) > 1:
                pronoun = self.resolve(self.readings(suffix[1], 'PRON', {'Case': prep_case}))
                if pronoun:
                    options.append((2, (suffix[1].i, {suffix[1].i: dict(pronoun, relation='head')})))
            if not object_seen or prep_case:
                for end in range(start+1, min(len(suffix), start+4)+1):
                    phrase = self.noun_phrase(suffix[start:end], prep_case or ('Nom' if copular else 'Acc'))
                    if phrase:
                        options.append((end, phrase))
            if len(options) != 1:
                return None
            end, phrase = options[0]
            attach(phrase, verb_i, 'obl' if prep_case else ('xcomp' if copular else 'obj'))
            if prep_case:
                result[first.i] = dict(lemma=first.text.lower(), pos='ADP', features={}, head=phrase[0], dep='case')
            else:
                object_seen = True
            suffix = suffix[end:]
        result[tokens[-1].i] = dict(lemma='.', pos='PUNCT', features={}, head=verb_i, dep='punct')
        return result

    def recognize_prefix(self, tokens):
        """Annotate only an independently licensed initial subject/finite verb.

        The remainder keeps native POS tags and unanimous lexical features but
        receives no invented syntactic roles. No nominal or verb-government
        corruption can use these opaque dependencies. Separately enabled local
        constructions require their own native evidence. POS constraints may
        come from a native model or an explicitly configured lexical inventory;
        neither mode claims a complete dependency parse.
        """
        if not self.spec.get('native_pos_tags'):
            raise ValueError('Prefix scope requires native POS evidence')
        if not tokens or tokens[-1].text != '.':
            return None
        licensed=[]
        for pivot in range(1,min(len(tokens)-1,self.spec.get('max_subject_tokens',4)+1)):
            prefix=tokens[:pivot]
            if any(t.is_punct or (not t.is_alpha and t.text.lower() not in self.spec.get('nonalphabetic_closed_forms',[])) for t in prefix):continue
            verbs=[r for r in self.readings(tokens[pivot],required={'VerbForm':'Fin','Mood':'Ind'}) if r['pos'] in {'VERB','AUX'}]
            if not verbs:continue
            subject=None;agreement=None
            if len(prefix)==1:
                rows=self.readings(prefix[0],'PRON',{'Case':'Nom'})
                agreement=unanimous(rows,['Person','Number']) if rows else None
                resolved=self.resolve(rows) if agreement else None
                if resolved:subject=(prefix[0].i,{prefix[0].i:dict(resolved,relation='head')})
            if subject is None:
                subject=self.noun_phrase(prefix,'Nom')
                if subject and self.spec.get('require_nominal_determiner') and not any(r['relation']=='det' for r in subject[1].values()):
                    subject=None
                if subject:agreement={'Person':'3','Number':subject[1][subject[0]]['features']['Number']}
            if subject and tokens[0].text.lower() in self.spec.get('excluded_subject_forms',[]):
                subject=None
            verb=self.resolve(verbs,agreement) if subject else None
            if verb:licensed.append((pivot,subject,verb))
        if len(licensed)!=1:return None
        pivot,subject,verb=licensed[0];verb_i=tokens[pivot].i
        result={verb_i:dict(verb,head=verb_i,dep='ROOT')}
        head,members=subject
        for i,row in members.items():
            result[i]=dict(row,head=verb_i if i==head else head,dep='nsubj' if i==head else row['relation'])
        for token in tokens[pivot+1:]:
            if token.is_punct:
                row=dict(lemma=token.text,pos='PUNCT',features={})
            else:
                allowed=self.spec['native_pos_tags'].get(token.tag_,[])
                rows=self.readings(token);row=self.resolve(rows)
                if row is None:
                    # POS-only tags are not inflection or dependency evidence.
                    poses={r['pos'] for r in rows} & set(allowed)
                    pos=next(iter(poses)) if len(poses)==1 else allowed[0] if len(allowed)==1 else 'X'
                    row=dict(lemma=token.text.lower(),pos=pos,features={})
            result[token.i]=dict(row,head=verb_i,dep='punct' if row['pos']=='PUNCT' else 'dep',
                                native_opaque_lexical=bool(row['pos']=='X' and
                                    (self.readings(token) or (token.tag_ and self.spec['native_pos_tags'].get(token.tag_)))))
        negators=self.spec.get('postfinite_negators',[])
        if pivot+1<len(tokens):
            token=tokens[pivot+1]
            allowed=self.spec['native_pos_tags'].get(token.tag_,[])
            if token.text.lower() in negators and set(allowed)&{'PART','ADV'}:
                result[token.i]=dict(lemma=token.text.lower(),pos='ADV',features={},head=verb_i,dep='advmod')
        if self.spec.get('recognize_simple_adposition_pronouns'):
            for index in range(pivot+1,len(tokens)-1):
                marker,pronoun=tokens[index:index+2]
                case=self.spec.get('adposition_cases',{}).get(marker.text.lower())
                if not case or result[marker.i]['pos']!='ADP':continue
                if index+2<len(tokens):
                    following=tokens[index+2]
                    if result[following.i]['pos'] in {'DET','ADJ','NOUN','PROPN','X'}:continue
                row=self.resolve(self.readings(pronoun,'PRON',{'Case':case}))
                if row is None:continue
                result[pronoun.i]=dict(row,head=verb_i,dep='obl')
                result[marker.i]=dict(lemma=marker.text.lower(),pos='ADP',features={},head=pronoun.i,dep='case')
        # Optional exact local NPs: every member is natively inflected and the
        # following boundary cannot be another nominal/unknown token. This
        # adds no roles to the remaining opaque tail.
        def local_np(start, case):
            candidates=[]
            for end in range(start+1,min(len(tokens)-1,start+4)+1):
                if result[tokens[end].i]['pos'] in {'NOUN','PROPN','ADJ','DET','PRON','X'}:continue
                phrase=self.noun_phrase(tokens[start:end],case)
                if phrase:candidates.append(phrase)
            return candidates[0] if len(candidates)==1 else None
        def attach_local(phrase,dep):
            head,members=phrase
            for i,row in members.items():
                result[i]=dict(row,head=verb_i if i==head else head,dep=dep if i==head else row['relation'])
        if self.spec.get('recognize_simple_adposition_nouns'):
            for index in range(pivot+1,len(tokens)-1):
                marker=tokens[index];case=self.spec.get('adposition_cases',{}).get(marker.text.lower())
                if not case or result[marker.i]['pos']!='ADP':continue
                phrase=local_np(index+1,case)
                if phrase:
                    attach_local(phrase,'obl')
                    result[marker.i]=dict(lemma=marker.text.lower(),pos='ADP',features={},head=phrase[0],dep='case')
        frame=self.spec.get('immediate_object_frames',{}).get(verb['lemma'])
        if frame:
            phrase=local_np(pivot+1,frame['Case'])
            if phrase:
                head=next(t for t in tokens if t.i==phrase[0])
                # Explicitly exclude nominative-syncretic fronted/ambiguous
                # objects; a guessed SVO order is not enough case evidence.
                if not self.readings(head,'NOUN',{'Case':'Nom'}):attach_local(phrase,'obj')
        return result

    def __call__(self, text):
        from spacy.tokens import Doc,Token
        from .parsing import ParsedDocument
        parsed = self.nlp(text)
        heads = list(range(len(parsed))); deps = ['ROOT']*len(parsed)
        pos = ['X']*len(parsed); lemmas = [t.text for t in parsed]; morphs = ['']*len(parsed)
        starts = [False]*len(parsed)
        opaque=set()
        for sentence in parsed.sents:
            starts[sentence.start] = True
            tokens = [t for t in sentence if not t.is_space]
            recognized = self.recognize(tokens)
            if recognized is None:
                self.rejections['outside_bounded_native_grammar'] += 1
            for token in sentence:
                row = (recognized or {}).get(token.i)
                if row:
                    if row.get('native_opaque_lexical'):opaque.add(token.i)
                    heads[token.i] = row['head']; deps[token.i] = row['dep']
                    pos[token.i] = row['pos']; lemmas[token.i] = row['lemma']
                    morphs[token.i] = '|'.join(k+'='+v for k, v in sorted(row['features'].items()))
                else:
                    heads[token.i] = sentence.start
                    deps[token.i] = 'ROOT' if token.i == sentence.start else 'dep'
                    if token.is_space:pos[token.i] = 'SPACE'
        doc = Doc(parsed.vocab, words=[t.text for t in parsed], spaces=[bool(t.whitespace_) for t in parsed],
                  heads=heads, deps=deps, pos=pos, lemmas=lemmas, morphs=morphs, sent_starts=starts)
        if doc.text != text:
            self.rejections['unalignable_whitespace'] += 1
            return None
        if not Token.has_extension('native_opaque_lexical'):
            Token.set_extension('native_opaque_lexical',default=False)
        for index in opaque:doc[index]._.native_opaque_lexical=True
        return ParsedDocument(doc)

    def pipe(self, inputs, as_tuples=False, batch_size=64):
        for item in inputs:
            text, context = item if as_tuples else (item, None)
            doc = self(text)
            if doc is not None:
                yield (doc, context) if as_tuples else doc
