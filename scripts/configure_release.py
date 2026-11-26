#!/usr/bin/env python3
"""Bind an extracted offline release to the target machine's provided tools/data."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--storage', required=True, type=Path)
    parser.add_argument('--python-base', required=True, type=Path)
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--dtk', type=Path, default=Path('/public/software/compiler/dtk-26.04'))
    parser.add_argument('--gcc', type=Path, default=Path('/public/software/compiler/gcc-11.4.0'))
    args = parser.parse_args()
    for path in (args.python_base, args.model / 'model_index.json',
                 args.dtk / 'env.sh', args.gcc / 'bin/g++'):
        if not path.exists():
            raise SystemExit(f'Required host dependency missing: {path}')
    subprocess.run([str(args.python_base), '-c',
                    'import sys; assert sys.version_info[:2] == (3, 11), sys.version'], check=True)
    storage = args.storage.resolve()
    storage.mkdir(parents=True, exist_ok=True)
    sources = storage / 'sources'
    if not sources.exists():
        cache = ROOT / 'source-cache'
        if not cache.is_dir():
            raise SystemExit('Offline source-cache is missing')
        sources.symlink_to(cache, target_is_directory=True)
    pins = json.loads((ROOT / 'env/source-pins.json').read_text())
    for name, pin in pins.items():
        actual = subprocess.check_output(['git','-C',str(sources/name),'rev-parse','HEAD'],text=True).strip()
        if actual != pin['commit']:
            raise SystemExit(f'Existing source revision differs: {name}')
    model_link = storage / 'models/MiniMax-H3'
    model_link.parent.mkdir(exist_ok=True)
    if model_link.exists() and model_link.resolve() != args.model.resolve():
        raise SystemExit(f'Existing model path differs: {model_link}')
    if not model_link.exists():
        model_link.symlink_to(args.model.resolve(), target_is_directory=True)
    settings = dict(DTK_ROOT=args.dtk.resolve(), SONGSHAN_GCC_ROOT=args.gcc.resolve(),
                    SONGSHAN_STORAGE=storage, SONGSHAN_PYTHON_BASE=args.python_base.resolve(),
                    HYGON_ARCH='gfx936')
    (ROOT / 'env/machine.local.sh').write_text(''.join(
        f'export {name}={shlex.quote(str(value))}\n' for name,value in settings.items()))
    print('Machine configuration written; weights remain at:', args.model.resolve())


if __name__ == '__main__':
    main()
