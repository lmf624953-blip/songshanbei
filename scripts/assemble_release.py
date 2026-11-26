#!/usr/bin/env python3
"""Package tracked source, verified offline wheels and pristine upstream repos."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(8*2**20),b''):
            value.update(block)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--storage', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--evidence-dir', type=Path,
                        help='Verified generated outputs/reports from export_run_evidence.py')
    args = parser.parse_args()
    dirty = subprocess.check_output(['git','-C',str(ROOT),'status','--porcelain','--untracked-files=no'],text=True)
    if dirty.strip():
        raise SystemExit('Commit tracked source changes before assembling a release')
    commit = subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
    stamp = int(subprocess.check_output(['git','-C',str(ROOT),'show','-s','--format=%ct','HEAD'],text=True))
    pins = json.loads((ROOT/'env/source-pins.json').read_text())
    payloads = json.loads((ROOT/'env/offline-payload-hashes.json').read_text())['files']
    evidence=[]
    if args.evidence_dir is not None:
        evidence_root=args.evidence_dir.resolve(strict=True)
        manifest=json.loads((evidence_root/'manifest.json').read_text())
        if not manifest.get('completed') or not manifest.get('files'):
            raise SystemExit('Incomplete release evidence manifest')
        seen=set()
        for item in manifest['files']:
            relative=Path(item['path'])
            path=(evidence_root/relative).resolve(strict=True)
            if (relative.is_absolute() or '..' in relative.parts or relative.as_posix() in seen
                    or not path.is_relative_to(evidence_root) or not path.is_file()):
                raise SystemExit(f'Invalid evidence path: {relative}')
            if path.stat().st_size!=item['bytes'] or digest(path)!=item['sha256']:
                raise SystemExit(f'Evidence integrity mismatch: {relative}')
            seen.add(relative.as_posix())
            evidence.append((path,relative.as_posix()))
        evidence.append((evidence_root/'manifest.json','manifest.json'))
    for item in payloads:
        path=ROOT/item['path']
        if path.stat().st_size != item['bytes'] or digest(path) != item['sha256']:
            raise SystemExit(f'Offline payload mismatch: {path}')
    for name,pin in pins.items():
        source=args.storage/'sources'/name
        actual=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
        if actual != pin['commit']:
            raise SystemExit(f'Upstream revision mismatch: {name}')
        changed=subprocess.check_output(['git','-C',str(source),'status','--porcelain','--untracked-files=no'],text=True)
        if changed.strip():
            raise SystemExit(f'Pristine upstream has tracked changes: {name}')
        alternates=source/'.git/objects/info/alternates'
        if alternates.exists():
            raise SystemExit(f'External Git object alternates need materializing: {name}')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    def normalized(info):
        info.uid=info.gid=0
        info.uname=info.gname=''
        info.mtime=stamp
        return info
    inventory=[]
    prefix='h3_submission'
    with tarfile.open(args.output,'w:gz',compresslevel=1) as archive:
        release_data=json.dumps(dict(commit=commit,source_pins=pins,model_weights_included=False),indent=2).encode()+b'\n'
        release_info=tarfile.TarInfo(f'{prefix}/env/release.json')
        release_info.size=len(release_data)
        archive.addfile(normalized(release_info),BytesIO(release_data))
        tracked=subprocess.check_output(['git','-C',str(ROOT),'ls-files','-z']).decode().split('\0')
        for relative in filter(None,tracked):
            if relative == 'env/machine.local.sh':
                continue
            path=ROOT/relative
            archive.add(path,arcname=f'{prefix}/{relative}',recursive=False,filter=normalized)
            inventory.append(relative)
        for item in payloads:
            relative=item['path']
            archive.add((ROOT/relative).resolve(),arcname=f'{prefix}/{relative}',recursive=False,filter=normalized)
            inventory.append(relative)
        for path,relative in evidence:
            archive.add(path,arcname=f'{prefix}/evidence/{relative}',recursive=False,filter=normalized)
            inventory.append(f'evidence/{relative}')
        for name in pins:
            source=args.storage/'sources'/name
            archive.add(source/'.git',arcname=f'{prefix}/source-cache/{name}/.git',filter=normalized)
            submodules=subprocess.check_output([
                'git','-C',str(source),'submodule','foreach','--recursive','--quiet',
                'git rev-parse --show-toplevel'],text=True).splitlines()
            for submodule in submodules:
                git_pointer=Path(submodule)/'.git'
                relative=git_pointer.relative_to(source.resolve())
                archive.add(git_pointer,arcname=f'{prefix}/source-cache/{name}/{relative}',filter=normalized)
            files=subprocess.check_output(['git','-C',str(source),'ls-files','--recurse-submodules','-z']).decode().split('\0')
            for relative in filter(None,files):
                path=source/relative
                if path.is_symlink() and not path.resolve().is_relative_to(source.resolve()):
                    raise SystemExit(f'Upstream link escapes repository: {path}')
                archive.add(path,arcname=f'{prefix}/source-cache/{name}/{relative}',recursive=False,filter=normalized)
            print('Packaged pinned source:',name,flush=True)
    manifest=dict(commit=commit,archive=str(args.output.resolve()),sha256=digest(args.output),
                  bytes=args.output.stat().st_size,source_pins=pins,
                  includes_model_weights=False,project_and_dependency_files=inventory)
    manifest['generated_evidence_included']=bool(evidence)
    args.output.with_name(args.output.name+'.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({k:manifest[k] for k in ('commit','archive','sha256','bytes')},indent=2))


if __name__ == '__main__':
    main()
