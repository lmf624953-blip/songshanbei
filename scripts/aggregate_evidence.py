#!/usr/bin/env python3
"""Verify and combine completed evidence exports without rewriting raw reports."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def sha256(path):
    value=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*2**20),b''):
            value.update(block)
    return value.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,nargs='+',required=True)
    parser.add_argument('--extra',action='append',default=[],metavar='NAME=FILE')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    sources=[]
    names=set()

    def add(source,relative,role,expected=None):
        relative=Path(relative)
        if relative.is_absolute() or '..' in relative.parts or relative.as_posix() in names:
            raise ValueError(f'Invalid or duplicate evidence destination: {relative}')
        source=source.resolve(strict=True)
        if not source.is_file():
            raise ValueError(f'Evidence must be a regular file: {source}')
        item=dict(path=relative.as_posix(),role=role,original_source=str(source),
                  bytes=source.stat().st_size,sha256=sha256(source))
        if expected is not None and any(item[key]!=expected[key] for key in ('bytes','sha256')):
            raise ValueError(f'Original evidence integrity mismatch: {source}')
        names.add(item['path'])
        sources.append((source,item))

    groups=[]
    for directory in args.inputs:
        directory=directory.resolve(strict=True)
        manifest_path=directory/'manifest.json'
        manifest=json.loads(manifest_path.read_text())
        if not manifest.get('completed') or not manifest.get('files'):
            raise ValueError(f'Incomplete evidence export: {directory}')
        for item in manifest['files']:
            relative=Path(item['path'])
            source=(directory/relative).resolve(strict=True)
            if relative.is_absolute() or '..' in relative.parts or not source.is_relative_to(directory):
                raise ValueError(f'Evidence escapes export: {relative}')
            add(source,Path(directory.name)/relative,item.get('role','Original exported evidence'),item)
        add(manifest_path,Path(directory.name)/'manifest.json','Original export manifest, unmodified')
        groups.append(directory.name)
    for extra in args.extra:
        label,separator,source=extra.partition('=')
        if not separator or not label:
            raise ValueError('--extra requires NAME=FILE')
        add(Path(source),Path('additional')/label,'Additional original validation or build evidence')

    destination=args.output.resolve()
    destination.mkdir(parents=True,exist_ok=False)
    for source,item in sources:
        target=destination/item['path']
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,target)
        if target.stat().st_size!=item['bytes'] or sha256(target)!=item['sha256']:
            raise RuntimeError(f'Evidence changed during copy: {source}')
    result=dict(completed=True,kind='Verified aggregate of generated evidence; never inference state',
        official_acceptance=False,groups=groups,files=[item for _,item in sources])
    (destination/'manifest.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(dict(output_dir=str(destination),files=len(sources),groups=groups),indent=2))


if __name__=='__main__':main()
