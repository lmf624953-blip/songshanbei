#!/usr/bin/env python3
"""Prepare a separate Python 3.10 build for the vendor reference backend."""
from concurrent.futures import ThreadPoolExecutor
import importlib.metadata as md
import json
from pathlib import Path
import shutil

from packaging.specifiers import SpecifierSet
from packaging.version import Version, InvalidVersion
import requests

ROOT = Path(__file__).resolve().parents[1]
STORAGE = Path('/work1/share/sugonhpcapp01/zhanghengyu/songshanbei')
DESTINATION = STORAGE / 'runtime/reference-project'


def compatible_pin(line):
    if not line.strip() or line.startswith('#'):
        return line, None
    name, original = line.split('==', 1)
    requirement = md.distribution(name).metadata.get('Requires-Python', '')
    if not requirement or '3.10.21' in SpecifierSet(requirement):
        return line, None
    response = requests.get(f'https://pypi.org/pypi/{name}/json', timeout=30)
    response.raise_for_status()
    choices = []
    for version, files in response.json()['releases'].items():
        try:
            parsed = Version(version)
        except InvalidVersion:
            continue
        if parsed.is_prerelease or parsed.is_devrelease:
            continue
        for file in files:
            filename = file['filename']
            if file.get('yanked') or not filename.endswith('.whl'):
                continue
            if not any(tag in filename for tag in ('-cp310-', '-py3-', '-py2.py3-')):
                continue
            spec = file.get('requires_python') or ''
            if spec and '3.10.21' not in SpecifierSet(spec):
                continue
            choices.append(parsed)
            break
    if not choices:
        raise ValueError(f'No compatible Python 3.10 wheel: {name}')
    chosen = str(max(choices))
    return f'{name}=={chosen}', dict(package=name, candidate_version=original,
                                   reference_version=chosen, reason=requirement)


def main():
    lines = (ROOT / 'env/deployment-requirements.txt').read_text().splitlines()
    with ThreadPoolExecutor(max_workers=8) as pool:
        resolved = list(pool.map(compatible_pin, lines))
    requirements = '\n'.join(line for line, _ in resolved) + '\n'
    (ROOT / 'env/reference-python310-requirements.txt').write_text(requirements)
    differences = [change for _, change in resolved if change]
    (ROOT / 'artifacts/reference-environment-differences.json').write_text(
        json.dumps(differences, indent=2) + '\n')
    DESTINATION.mkdir(parents=True, exist_ok=True)
    for directory in ('scripts', 'env', 'patches', 'songshan_h3'):
        shutil.copytree(ROOT / directory, DESTINATION / directory,
                        dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__', '*.so'))
    (DESTINATION / 'env/deployment-requirements.txt').write_text(requirements)
    for directory in ('artifacts', 'logs', 'downloads'):
        (DESTINATION / directory).mkdir(exist_ok=True)
    shutil.copytree(ROOT / 'downloads/native', DESTINATION / 'downloads/native', dirs_exist_ok=True)
    vendor = DESTINATION / 'downloads/vendor'
    if not vendor.exists():
        vendor.symlink_to(STORAGE / 'runtime/reference-wheels', target_is_directory=True)
    print(json.dumps(dict(project=str(DESTINATION), differences=differences), indent=2))


if __name__ == '__main__':
    main()
