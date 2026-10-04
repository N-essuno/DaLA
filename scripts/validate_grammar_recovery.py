"""Real-parser regression probes for Dutch/Persian recovery inputs."""
import argparse
import json
from pathlib import Path
from dala.parsing import load_parser
from dala.pair_pipeline import load_adapter
from scripts.dala_v2 import write


def validate(inventory, output):
    entry=json.loads(inventory.read_text())['languages'][0];p=entry['profile'];p['parser_threads']=1
    adapter=load_adapter(p);book=adapter.load_rulebook(Path(entry['candidate_rulebook_path']));parser=load_parser(p)
    if p['language']=='fa':
        probes=[
            ('modal_present','من باید امروز این کتاب را در خانه بخوانم.','fa_subordinate_mood_explicit_modal',True),
            ('modal_past_allowed','من باید دیروز به خانه می‌رفتم.','fa_subordinate_mood_explicit_modal',False),
            ('inanimate_plural','این کتاب‌ها روی میز قرار دارد.','fa_verb_number_agreement_nonhuman_singular_subject',False),
            ('honorific','ایشان امروز در این شهر زندگی می‌کنند.','fa_verb_number_agreement_nonhuman_singular_subject',False),
            ('perfect','او این کتاب را پیش از سفر خوانده بود.','fa_v2_perfect_participle',True),
            ('present_perfect','او این کتاب را پیش از سفر خوانده است.','fa_v2_perfect_participle',True),
            ('future_complement','او این کتاب را فردا در خانه خواهد خواند.','fa_v2_future_complement',True),
            ('past_without_future','او این کتاب را پیش از سفر خواند.','fa_v2_future_complement',False),
            ('finite_is_not_participle','او این کتاب را پیش از سفر خواند.','fa_v2_perfect_participle',False),
            ('definite_object','او این کتاب را دیروز در خانه خواند.','fa_v2_demonstrative_object_marker',True),
            ('indefinite_object','او یک کتاب را دیروز در خانه خواند.','fa_v2_demonstrative_object_marker',False),
        ]
    else:
        probes=[
            ('singular_noun','De student werkt morgen aan het nieuwe project.','nl_v2_nominal_number',True),
            ('plural_noun','De studenten werken morgen aan het nieuwe project.','nl_v2_nominal_number',False),
            ('coordinated_noun','De student en de docent werken aan het nieuwe project.','nl_v2_nominal_number',False),
            ('quantified_subject','Een aantal studenten werkt aan het nieuwe project.','nl_v2_nominal_number',False),
            ('relative','Het besluit dat gisteren werd genomen heeft grote gevolgen.','relative_pronoun_agreement:inanimate_het',True),
            ('complementizer','Ook vermeldt het rapport dat de tekening niet overeenstemde met de feitelijke situatie.','relative_pronoun_agreement:inanimate_het',False),
            ('human_relative','Het meisje dat hier woont heeft gisteren haar diploma gekregen.','relative_pronoun_agreement:inanimate_het',False),
        ]
    results=[]
    for name,text,rid,expected in probes:
        edits=[];guards=[]
        for sent in parser(text).sents:
            # Normalize native annotation features through the production path.
            guards.append(adapter.sentence_rejection(sent,set()))
            edits.extend(adapter.candidates(sent,book))
        matching=[e.record() for e in edits if e.rule_id==rid]
        results.append(dict(probe=name,original=text,expected=expected,passed=bool(matching)==expected,
                            rule=rid,edits=matching,source_guards=guards))
    if p['language']=='fa':
        mood=[r for r in book['rules'] if r.get('family')=='subordinate_mood']
        safe=all('می‌کند' not in r['mappings'].get('بشود',[]) for r in mood)
        results.append(dict(probe='preserve_mood_lexical_voice',passed=safe))
    report=dict(language=p['language'],passed=all(r['passed'] for r in results),results=results,
        quality='Automatic real-parser constraints, not human validation or GPU audit')
    write(output,report)
    print(json.dumps(report,ensure_ascii=False),flush=True)
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inventory',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();validate(a.inventory,a.output)
