from dala.conllu_source import records
from scripts.prepare_european_pilots import attested_morphology


def test_textless_annotation_is_opt_in_for_lexical_evidence_only(tmp_path):
    source=tmp_path/'training.conllu'
    source.write_text('# sent_id = one\n1\tlibër\tlibër\tNOUN\t_\tNumber=Sing|Gender=Masc\t_\t_\t_\t_\n2\ti\ti\tDET\t_\t_\t_\t_\t_\t_\n\n')
    assert list(records(source))==[]
    assert attested_morphology(source,{})[0]==[]
    forms,counts=attested_morphology(source,dict(morphology_only_allow_missing_text=True,morphology_pos=['NOUN']))
    assert len(forms)==1 and forms[0]['pos']=='NOUN'
    assert forms[0]['attestations']=={'libër':1}
    assert counts['eligible']==1
    assert list(records(source))==[]  # Never invent a source sentence or parse.
