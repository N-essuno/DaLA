"""Apply sourced language-owned inflection tables to native attestations only."""


def extend(language, morphology, specifications, recognized):
    additions = []
    for spec in specifications:
        if spec.get('language') != language or not spec.get('source'):
            raise ValueError('Inflection extension requires matching language and source')
        for row in morphology:
            if row['pos'] != spec['pos'] or not row.get('generation_eligible', True):
                continue
            if any(row['features'].get(k) != v for k, v in spec['from_features'].items()):
                continue
            for form in row['forms']:
                for old, new in spec['suffixes'].items():
                    if not old or not form.endswith(old):
                        continue
                    replacement = form[:-len(old)] + new
                    if replacement == form or not recognized(form) or not recognized(replacement):
                        continue
                    additions.append(dict(lemma=row['lemma'], pos=row['pos'],
                        features=dict(row['features'], **spec['to_features']), forms=[replacement],
                        generation_eligible=True, evidence_kind='lexicon_descriptive_paradigm',
                        derivation=dict(source_form=form, specification_id=spec['id'], source=spec['source'])))
    return additions
