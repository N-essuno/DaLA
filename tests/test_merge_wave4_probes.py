from copy import deepcopy
import pytest
from scripts.merge_wave4_probes import merge


def shards():
    first=dict(language='xx',parser='live',rulebook_sha256='r',profile_sha256='p',
        source_manifest_sha256='s',code_sha256='c',configured_families=['grammar.x'],
        shard=dict(count=2,index=0),seconds=1,counts={'sentences':2},context_rejections={},
        rules={},families={'grammar.x':dict(unique_sentences=2,unique_original_forms=1,
            sentence_hashes=['same','one'],original_forms=['word'],examples=[])})
    second=deepcopy(first);second['shard']['index']=1
    second['families']['grammar.x']['sentence_hashes']=['same','two']
    return [first,second]


def test_shards_deduplicate_source_sentences_and_forms_exactly():
    result=merge(shards())
    assert result['families']['grammar.x']['unique_sentences']==3
    assert result['families']['grammar.x']['unique_original_forms']==1
    assert result['counts']['sentences']==4


def test_missing_duplicate_stale_or_unsupported_shards_fail():
    x=shards()
    with pytest.raises(ValueError):merge(x[:1])
    with pytest.raises(ValueError):merge([x[0],x[0]])
    x=shards();x[1]['code_sha256']='different'
    with pytest.raises(ValueError):merge(x)
    x=shards();x[1]['families']['grammar.x']['unique_sentences']=30
    with pytest.raises(ValueError):merge(x)
