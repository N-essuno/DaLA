"""Language-neutral alignment for externally annotated spelling evidence.

This proposes mappings, never certifies misspellings. Independent dictionaries,
ambiguity checks and source-specific annotation selection are still required.
"""
from difflib import SequenceMatcher
import html
import re
import xml.etree.ElementTree as ET
import zipfile


def unanimous_token_edits(original, corrections, isolated=False):
    tokenize=lambda s:re.findall(r'[^\W\d_]+|\d+|[^\w\s]',html.unescape(s),re.UNICODE)
    src=tokenize(original);votes=[]
    for correction in corrections:
        dst=tokenize(correction);edits={}
        ops=[op for op in SequenceMatcher(None,src,dst,autojunk=False).get_opcodes() if op[0]!='equal']
        if not isolated and len(ops)!=1:return []
        for op,a,b,c,d in ops:
            if op!='replace' or b-a!=1 or d-c!=1:continue
            if isolated:
                if src.count(src[a])!=1:continue
                if a==0 or c==0 or b==len(src) or d==len(dst):continue
                if src[a-1]!=dst[c-1] or src[b]!=dst[d]:continue
            if not src[a].islower() or not dst[c].islower():continue
            edits[a]=(dst[c],src[a])
        votes.append(edits)
    if not votes:return []
    return [dict(correct=c,incorrect=w,source_token=position) for position,(c,w) in votes[0].items()
            if all(v.get(position)==(c,w) for v in votes)]


def xlsx_rows(path):
    """Read a pinned annotation sheet without a spreadsheet runtime dependency."""
    ns={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(path) as archive:
        shared=[''.join(e.itertext()) for e in ET.fromstring(archive.read('xl/sharedStrings.xml')).findall('m:si',ns)] if 'xl/sharedStrings.xml' in archive.namelist() else []
        sheet=ET.fromstring(archive.read('xl/worksheets/sheet1.xml'))
        return [{''.join(x for x in c.get('r') if x.isalpha()):shared[int(c.find('m:v',ns).text)] if c.get('t')=='s' else ''.join(c.itertext()) for c in row}
                for row in sheet.findall('.//m:row',ns)]
