"""Regenerate the release's packed attention assembly and optionally assemble it."""

import argparse
from hashlib import sha256
from pathlib import Path
from runpy import run_path


ROOT = Path(__file__).resolve().parent


def rebuild(input_assembly: Path) -> bytes:
    tool = run_path(str(ROOT / "h3-retune-packed-prefetch.py"))
    original = input_assembly.read_bytes()
    if sha256(original).hexdigest() != tool["REFERENCE"]:
        raise ValueError("Unexpected input assembly")
    source = tool["load_pv_probabilities_directly"](original.decode(), swizzle_banks=True)
    source = tool["pair_pv_row_additions"](tool["reuse_qk_zero_accumulator"](source))
    return tool["skip_unchanged_row_maximum"](source, unit_alpha=True).encode()


def assemble(source: bytes) -> bytes:
    from songshan_h3.compiler_compat import configure_hygon_compiler
    from triton.backends.amd.compiler import HIPBackend
    from triton.backends.compiler import GPUTarget

    configure_hygon_compiler()
    backend = HIPBackend(GPUTarget("hip", "gfx936", 64))
    options = backend.parse_options(dict(num_warps=4, num_stages=1, kpack=2))
    return backend.make_hsaco(source.decode(), {}, options)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_assembly", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--assemble", action="store_true", help="Also produce a gfx936 HSACO with DTK")
    args = parser.parse_args()
    source = rebuild(args.input_assembly)
    if sha256(source).hexdigest() != "225d58848c5cd920d6a312e7df158109cc7fbffec3dd318ec194a3f1f0bef3c5":
        raise SystemExit("Regenerated assembly differs from the release source")
    args.output.mkdir(parents=True)
    (args.output / "dense-attention-packed.amdgcn").write_bytes(source)
    print("assembly SHA256", sha256(source).hexdigest())
    if args.assemble:
        image = assemble(source)
        (args.output / "dense-attention-packed.hsaco").write_bytes(image)
        print("HSACO SHA256", sha256(image).hexdigest())
