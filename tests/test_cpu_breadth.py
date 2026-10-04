import gzip,json
import pytest
from scripts.summarize_cpu_breadth import summarize


def fixtures(root,pairs,controls=()):
    for name,rows in [('pairs',pairs),('controls',controls),('pending-checker',[])]:
        suffix='.for-audit.jsonl.gz' if name!='pending-checker' else '.jsonl.gz'
        with gzip.open(root/(name+suffix),'wt') as stream:
            for row in rows:stream.write(json.dumps(row)+'\n')


def test_breadth_distinguishes_pair_count_from_independent_sources(tmp_path):
    pair=dict(language='sq',split='train',view='representative',document_id='doc',original='A source sentence.',edits=[dict(original='source',taxonomy={'family':'grammar.verb_number_agreement'})])
    control={k:v for k,v in pair.items() if k!='edits'}
    fixtures(tmp_path,[pair,pair],[control,control])
    result=summarize('sq',tmp_path)
    assert result['families']['all']['grammar.verb_number_agreement']==dict(pairs=2,unique_originals=1,unique_original_forms=1)
    assert result['duplicate_clean_controls']==1


def test_breadth_rejects_document_scope_leakage(tmp_path):
    pair=dict(language='sq',split='train',view='representative',document_id='doc',original='First source.',edits=[])
    fixtures(tmp_path,[pair,dict(pair,split='validation',original='Other source.')])
    with pytest.raises(ValueError,match='Document crosses scopes'):summarize('sq',tmp_path)
