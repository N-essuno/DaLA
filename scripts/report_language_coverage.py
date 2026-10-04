"""Summarize recorded DaLA edits without conflating rules and phenomena.

Input is HRM-Text's sampled-error report, not an independent corpus recount.
Keep raw type counts and rule IDs so the derived assessment is inspectable.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def summarize(report):
    rows = []
    for language, source in report['languages'].items():
        counts = source['corruption_type_edit_occurrences']
        spelling = counts.get('spelling', counts.get('corrupt_spelling', 0))
        grammar = {k: v for k, v in counts.items() if k not in {
            'spelling', 'corrupt_spelling', 'flip_far_for', 'word_deletion', 'word_swap'}}
        # Dutch's named syntactic families are intentionally included even where
        # the source report's generic allowlist leaves them unclassified.
        grammar_total = sum(grammar.values())
        total = sum(counts.values())
        spelling_ids = source['categories']['spelling']['rule_ids']
        mechanisms = ('transpose_internal', 'delete_internal', 'substitute_character',
                      'delete_doubled_consonant', 'duplicate_consonant')
        generators = [r for r in spelling_ids if r.endswith(mechanisms)]
        lexical = [r for r in spelling_ids if r not in generators]
        strongest = max(grammar, key=grammar.get)
        nominal = sum(v for k, v in grammar.items()
                      if k.startswith(('adjective_', 'determiner_', 'article_')))
        row = dict(
            language=language,
            observed_grammar_families=len(grammar),
            observed_lexical_mapping_ids=None if language == 'da' else len(lexical),
            observed_character_generators=len(generators),
            annotated_edit_occurrences=total,
            grammar_edit_occurrences=grammar_total,
            spelling_edit_occurrences=spelling,
            spelling_pct_of_annotated_edits=round(100 * spelling / total, 2),
            strongest_grammar_family=strongest,
            strongest_grammar_pct=round(100 * grammar[strongest] / grammar_total, 2),
            nominal_pct_of_grammar=None if language == 'da' else round(100 * nominal / grammar_total, 2),
            grammar_families_below_1000={k: v for k, v in grammar.items() if v < 1000},
            grammar_family_counts=grammar,
            recorded_type_counts=counts,
            observed_rule_ids=source['rule_ids'],
        )
        assert total > 0 and grammar_total > 0
        assert len(generators) + len(lexical) == len(spelling_ids)
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    raw = args.report.read_bytes()
    source = json.loads(raw)
    rows = summarize(source)
    args.output.mkdir(parents=True, exist_ok=True)
    result = dict(
        source_path=str(args.report.resolve()),
        source_sha256=hashlib.sha256(raw).hexdigest(),
        source_denominators=source['denominators'],
        scope='Recorded annotated DaLA correction edit occurrences in the sampled training report; excludes clean controls and unknown annotations.',
        methodology={
            'grammar': 'All recorded named types except spelling, Danish flip_far_for, and English word_deletion/word_swap. Dutch syntactic families included explicitly.',
            'spelling_percent': 'Spelling edit occurrences / all recorded DaLA edit occurrences. English may have two edits per row. Not a percentage of all correction rows.',
            'mapping_ids': 'Observed lexical IDs, not configured inventory; Danish bundles its dictionary in one ID and is reported separately.',
            'thin_family': 'Below 1000 recorded edits is a diagnostic flag only, not a linguistic quality threshold.',
            'nominal': 'Adjective, determiner and article family labels. Danish legacy names not converted.',
            'limitations': 'No new linguistic review, no independent reconstruction of sampled rows, no native-speaker precision estimate. No natural error-frequency claim.',
        },
        languages=rows,
    )
    (args.output / 'metrics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    fields = [k for k, v in rows[0].items() if not isinstance(v, (dict, list))]
    with (args.output / 'metrics.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {len(rows)} language summaries to {args.output}')


if __name__ == '__main__':
    main()
