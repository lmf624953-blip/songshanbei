#!/usr/bin/env python3
"""Download and verify the immutable inputs for the optimized H3 runtime."""

import argparse
import hashlib
import os
from pathlib import Path
from shutil import copyfileobj
import tempfile
from urllib.request import urlopen


RELEASE = "d6a0e8dd5346124af7d4d74d4561f9051ea26b32"
BASE_URL = f"https://raw.githubusercontent.com/lmf624953-blip/songshanbei/{RELEASE}/optimization/wzx-opt/"
ASSETS = {
    "artifacts": ("artifacts/", {
        "h3-93731-infini-libs.tar.gz": "215449523fdc90abaa45fd586087bf5eb6b3efd6e3fe2840257392b15f021183",
        "h3-93731-platform-missing-20261129.tar.gz": "36e49594380df235a148da5d9b8623ee6794902bf32fe8d4b1d99c59ed062a29",
        "h3-native-93731-overlay-20261129.tar.gz": "26c6e9b8514fcbe3f39e8b0bc7788296f8b699296bc744f90b7365f905b3c307",
    }),
    "references": ("references/", {
        "00-B/record.json": "0af7b484935b6b3296336ac08b13a463c8a594b51192c2c5404dc942d62ecf37",
        "00-B/video.mp4": "74cb56882fab52b30171dbd3d5c88fc8ae34391957999229bd4596ab36913a60",
        "01-C/record.json": "65037f3b2b908d0e8181f45ab9f139837cc1062b9ef52d3453f85bb5c13a0471",
        "01-C/video.mp4": "42880c1959895b13158ad1eecb0bd2099025595f196f4ac626fb2ed9ab7c3be5",
        "square-first-frame.png": "6126f6e95e87abcd5a4d810ef8ca9bf1ada520fa053d9fa5460eb139d49323a7",
        "square-last-frame.png": "3f34cc71734b96b3ea830886bbe2532e874a819019e7f293f96d2ce2e338b2f4",
    }),
    "assembly": ("source/attention/", {
        "h3-native96-packed.amdgcn": "e9e6ab4574b52751a9d259a8021db25b18cbd3f6ddbf4595925191715e75112e",
    }),
}


def matches(path, expected):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected


def fetch(group, directory, verify_only):
    remote, files = ASSETS[group]
    for name, expected in files.items():
        path = directory / name
        if not matches(path, expected):
            if verify_only:
                raise ValueError(f"Missing or incorrect SHA-256: {path}")
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                try:
                    with urlopen(BASE_URL + remote + name, timeout=45) as response:
                        copyfileobj(response, stream)
                    stream.close()
                    if not matches(temporary, expected):
                        raise ValueError(f"Downloaded asset has incorrect SHA-256: {name}")
                    os.replace(temporary, path)
                finally:
                    temporary.unlink(missing_ok=True)
        print(f"{name}: OK", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=ASSETS)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--verify", action="store_true", help="Check the directory offline")
    args = parser.parse_args()
    try:
        fetch(args.group, args.directory, args.verify)
    except (OSError, ValueError) as error:
        parser.exit(1, f"H3 assets: {error}\n")


if __name__ == "__main__":
    main()
