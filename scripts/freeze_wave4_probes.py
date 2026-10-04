"""Freeze probe code/configuration before measuring candidate coverage.

Resource bundles remain immutable, checksum-bound inputs. This does not admit
languages or turn coverage measurements into linguistic validation.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

from dala.wave4_gate import code_identity


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def freeze(root, destination, bundles, source_profiles=None, reference_profiles=None):
    root, destination = Path(root).resolve(), Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    runtime=destination/'runtime'
    for folder in ['dala','scripts','config']:
        shutil.copytree(root/folder,runtime/folder,
                        ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    # Only data are shared. Runtime policy and implementation are real copies.
    (runtime/'la_output').symlink_to(root/'la_output',target_is_directory=True)
    if (root/'export-upload').exists():
        (runtime/'export-upload').symlink_to(root/'export-upload',target_is_directory=True)
    manifest=dict(code_sha256=code_identity(runtime),languages={},jobs=[])
    for language,bundle in bundles.items():
        bundle=Path(bundle).resolve(); target=destination/language
        reference=json.loads((bundle/'profile.json').read_text())
        if reference['language']!=language:raise ValueError('Foreign bundle')
        if language in (reference_profiles or {}):
            override=json.loads(Path(reference_profiles[language]).read_text())
            if override['language']!=language or override.get('parser_backend')!='conllu':
                raise ValueError('Reference override requires same-language annotated source')
            # Keep the candidate rulebook/dictionary unchanged. Reference data
            # are only for evaluation, never a morphology-mining input.
            for key in ['parser_backend','parser','sources','sources_config']:
                reference[key]=override[key]
            if 'exclusions' in override:reference['exclusions']=override['exclusions']
            if 'curation' in override:reference['curation']=override['curation']
            reference['reference_evidence']=override.get('reference_evidence',{})
        for key in ['sources_config','exclusions']:
            original=Path(reference[key]);copied=target/('reference-'+original.name)
            copied.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(original,copied)
            reference[key]=str(copied)
        reference_path=target/'reference-profile.json';write(reference_path,reference)
        live=dict(reference)
        if language in (reference_profiles or {}):
            candidate=json.loads((bundle/'profile.json').read_text())
            for key in ['parser_backend','parser','parser_settings']:
                if key in candidate:live[key]=candidate[key]
            live['curation']=candidate['curation']
            copied=target/'live-exclusions.json'
            shutil.copyfile(candidate['exclusions'],copied)
            live['exclusions']=str(copied)
        source_profile=Path((source_profiles or {}).get(language,
            root/'la_output/resources/wave4/wikipedia-pilot-v1'/language/'profile.json'))
        previous=json.loads(source_profile.read_text())
        if previous['language']!=language:raise ValueError('Foreign source profile')
        source=target/'live-sources.json';shutil.copyfile(previous['sources_config'],source)
        live.update(sources=previous['sources'],sources_config=str(source),
            annotation_reference_profile=dict(path=str(reference_path),
                sha256=hashlib.sha256(reference_path.read_bytes()).hexdigest()))
        live_path=target/'profile.json';write(live_path,live)
        manifest['languages'][language]=dict(bundle=str(bundle),profile=str(live_path))
        for kind,profile in [('annotated',reference_path),('live',live_path)]:
            manifest['jobs'].append(dict(language=language,kind=kind,profile=str(profile),
                output=str(target/(kind+'-coverage.json'))))
    write(destination/'manifest.json',manifest)
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--destination',type=Path,required=True)
    p.add_argument('--bundle',action='append',required=True,help='LANGUAGE=RESOURCE_DIRECTORY')
    p.add_argument('--source-profile',action='append',default=[],help='LANGUAGE=PROFILE override')
    p.add_argument('--reference-profile',action='append',default=[],help='LANGUAGE=ANNOTATED_PROFILE evaluation-only override')
    a=p.parse_args();freeze(Path(__file__).resolve().parents[1],a.destination,
                          dict(item.split('=',1) for item in a.bundle),
                          dict(item.split('=',1) for item in a.source_profile),
                          dict(item.split('=',1) for item in a.reference_profile))


if __name__=='__main__':main()
