"""Extract explicitly Nynorsk orthographic examples from a pinned CC-BY thesis.

Only the vowel/consonant sections (PDF pages 62–69) are used. Current Nynorsk
and Bokmål lexicons veto valid words and cross-standard conversions separately.
"""
import json,re
from pathlib import Path
from pypdf import PdfReader
from scripts.dala_v2 import read_json,write,file_hash


def main():
    root=Path('la_output/resources/linguistic-expansion')
    raw=root/'nn-stofring-2019.pdf'
    sha=file_hash(raw)
    if sha != "d3552b14a99c23b8b9f068d7894af04ace8806018698b30c0b69dead4a0a2f8d":
        raise ValueError("Nynorsk source PDF changed")
    previous=read_json(root/'nn-curated-pairs.json')
    entries=list(previous);seen={(e['correct'],e['incorrect']) for e in entries}
    for page in range(62,70):
        text=PdfReader(raw).pages[page-1].extract_text()
        for m in re.finditer(r'([^\W\d_]+)\s*\(nn\.\s*([^\W\d_]+)\)',text):
            wrong,correct=m[1].lower(),m[2].lower()
            if (correct,wrong) in seen:continue
            entries.append(dict(correct=correct,incorrect=wrong,source_pdf_page=page,
                source='Støfring 2019, orthographic examples explicitly marked nn.',evidence_kind='reported_nynorsk_learner_error',
                sources=['https://hdl.handle.net/11250/2605894']))
            seen.add((correct,wrong))
    # The compiler's independent dictionary veto rejects accepted variants.
    path=root/'nn-research-pairs.json';write(path,entries)
    lock=read_json('config/linguistic-expansion/spelling-sources.json')
    old=next(x for x in lock['files'] if x['language']=='nn')
    source=dict(language='nn',format='json_pairs',path=str(path.resolve()),sha256=file_hash(path),
        raw_path=str(raw.resolve()),raw_sha256=sha,url='https://hdl.handle.net/11250/2605894',
        public_file_endpoint='https://api.nva.unit.no/publication/01990e780d2c-b76443ee-638a-4508-9a24-a41805899a6a/filelink/c650de81-9629-468a-9337-83d3bbc4e142',
        license='CC-BY-4.0 (NVA OpenFile metadata); prior two educator examples retain their attribution',
        evidence_kind='published_nynorsk_learner_error_examples',prior_source=old.get("prior_source",old),
        scope='Nynorsk-labelled orthography examples only, PDF pages 62–69; not whole pupil texts or Bokmål examples; no frequency estimates',
        veto_profile='nb')
    lock['files']=[x for x in lock['files'] if x['language']!='nn']+[source]
    write('config/linguistic-expansion/spelling-sources.json',lock)
    print(len(entries),'raw examples',sha)

if __name__=='__main__':main()
