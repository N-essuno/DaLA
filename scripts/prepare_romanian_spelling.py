"""Combine pinned Romanian autocorrections with observed non-diacritic typos.

Only explicit letter errors from Romanian Academy/CNA September 2008 page 2;
no proper names, ambiguous replacements, style edits or source sentences.
"""
from pathlib import Path
import json,hashlib,xml.etree.ElementTree as ET
root=Path('la_output/resources/linguistic-expansion');lp=Path('config/linguistic-expansion/spelling-sources.json');lock=json.loads(lp.read_text());old=next(x for x in lock['files'] if x['language']=='ro')
old=old.get('parent_source',old)
if hashlib.sha256(Path(old['path']).read_bytes()).hexdigest()!=old['sha256']:raise ValueError('Romanian parent evidence changed')
report=root/'ro-academy-monitoring-2008.pdf'
if hashlib.sha256(report.read_bytes()).hexdigest()!='1d7407e367c6d28c2c6de1bbff793023847930c83bf1f8e0023ae6f91ce5eb5e':raise ValueError('Romanian report changed')
ns={'block':'http://openoffice.org/2001/block-list'}
entries=[]
for e in ET.parse(old['path']).getroot():
 a=e.attrib;wrong=a.get('{http://openoffice.org/2001/block-list}abbreviated-name');correct=a.get('{http://openoffice.org/2001/block-list}name')
 if correct and wrong:entries.append(dict(correct=correct,incorrect=wrong,evidence_kind='authored_autocorrection',source=old['url']))
for correct,wrong in [('speranțe','spranțe'),('administrația','administația'),('termenul','temenul'),('probleme','probeleme'),('filmul','flimul'),('apropie','aproprie'),('muncitor','mucitor'),('finanțator','finanațator'),('penitenciarul','penintenciarul'),('trafic','trafcic'),('românesc','românescu'),('oficial','odficial')]:
 entries.append(dict(correct=correct,incorrect=wrong,evidence_kind='observed_broadcast_typo',source='https://media.cna.ro/raport_de_monitorizare_limba_romana_sept_2008_c44ba5c927.pdf',source_pdf_page=2,normalization='Romanian cedilla letters normalized to comma-below; no fabricated missing diacritics'))
p=root/'ro-combined-pairs.json';p.write_text(json.dumps(entries,ensure_ascii=False,indent=2)+'\n');new=dict(old,path=str(p.resolve()),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),format='json_pairs',evidence_kind='authored_and_observed_romanian_spelling',parent_source=old,additional_source='Romanian Academy/CNA 2008 PDF page 2; named entities, real-word errors and ambiguous/multiple corrections excluded')
lock['files']=[new if x['language']=='ro' else x for x in lock['files']];lp.write_text(json.dumps(lock,ensure_ascii=False,indent=2)+'\n');print(len(entries))
