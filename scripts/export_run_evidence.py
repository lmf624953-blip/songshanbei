#!/usr/bin/env python3
"""Copy completed outputs and original reports into a verifiable evidence folder."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*2**20),b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session',type=Path,required=True)
    parser.add_argument('--reference-matrix',type=Path,required=True)
    parser.add_argument('--log',type=Path,action='append',default=[])
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    session=json.loads(args.session.read_text())
    if not session.get('completed') or not session.get('requests'):
        raise SystemExit('A completed nonempty session report is required')
    matrix=json.loads(args.reference_matrix.read_text())
    destination=args.output_dir.resolve()
    destination.mkdir(parents=True,exist_ok=False)
    files=[]
    def copy(source,relative,role):
        source=source.resolve(strict=True)
        target=destination/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,target)
        digest=sha256(target)
        if digest!=sha256(source):
            raise RuntimeError(f'Evidence changed during copy: {source}')
        files.append(dict(path=relative,role=role,original_source=str(source),
                          bytes=target.stat().st_size,sha256=digest))
    copy(args.session,'session.json','Original completed session report, unmodified')
    requested={str(Path(r['output']).resolve()):i for i,r in enumerate(session['requests'])}
    for path,index in requested.items():
        copy(Path(path),f'requests/{index:04d}/video.mp4','Generated output; never an inference input')
    matched={}
    for key,value in matrix.get('comparisons',{}).items():
        output=value.get('output')
        if output is None or str(Path(output).resolve()) not in requested:
            continue
        index=requested[str(Path(output).resolve())]
        relative=f'requests/{index:04d}/reference-comparison.json'
        copy(Path(value['comparison']),relative,'Unmodified local reference comparison report')
        matched[str(index)]=dict(matrix_key=key,ssim_match_percent=value['ssim_match_percent'],
                                report=relative)
    if not matched:
        raise SystemExit('No completed local reference comparison matches this session')
    for index,path in enumerate(args.log):
        copy(path,f'logs/{index:04d}-{path.name}','Original execution/build log')
    manifest=dict(completed=True,kind='Generated evidence only; not reusable inference state',
        official_acceptance=False,reference_kind=matrix.get('reference_kind'),
        original_session=str(args.session.resolve()),local_reference_comparisons=matched,files=files)
    (destination/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(dict(output_dir=str(destination),files=len(files)),indent=2))


if __name__=='__main__':
    main()
