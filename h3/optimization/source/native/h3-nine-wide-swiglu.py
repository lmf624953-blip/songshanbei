"""Build and verify the existing NineToothed row SwiGLU at full FFN width."""

import argparse
import ctypes as ct
import json
import statistics
import sys
from pathlib import Path


WIDTH, TILE, WARPS = 14336, 2048, 8


def build(project, output):
    import ninetoothed as nt
    from aot_codegen import compile_host, compile_image, lower_kernel
    from swiglu_kernel import application_row

    def arrange(*tensors):
        tiles = tuple(tensor.tile((1, TILE)) for tensor in tensors)
        for tile in tiles:
            tile.dtype = tile.dtype.squeeze(0)
        return tiles

    output.mkdir()
    up = nt.Tensor(shape=(None, WIDTH), dtype=nt.bfloat16)
    tensors = (up, nt.Tensor(shape=up.shape, dtype=nt.bfloat16), nt.Tensor(shape=up.shape, dtype=nt.bfloat16))
    source, kernel, bindings = lower_kernel(output, arrange, application_row, tensors, "swiglu", WARPS)
    signature, constants, arguments = {}, {}, []
    for binding in bindings:
        if binding.kind == "tensor":
            signature[binding.name] = "*bf16"
            arguments.append(["ptr", binding.source])
        elif binding.kind == "shape" and binding.dim == 0:
            signature[binding.name] = "i32"
            arguments.append(["i32", "input_rows"])
        elif binding.kind == "stride":
            signature[binding.name] = "constexpr"
            constants[binding.name] = 1 if binding.dim else WIDTH * (2 if binding.source != "output" else 1)
        else:
            raise ValueError(f"Unsupported SwiGLU argument {binding}")
    expected = [["ptr", name] for name in ("up", "gate", "output")] + [["i32", "input_rows"]]
    if arguments != expected:
        raise ValueError(f"Unexpected SwiGLU ABI {arguments}")
    digest, shared = compile_image(output / "swiglu.hsaco", kernel, signature, constants,
                                   ["*bf16", "*bf16", "*bf16", "i32"], WARPS, block=TILE)
    host = output / "swiglu-host.cc"
    host_source = (project / "optimization/adaln/swiglu_host.cc").read_text()
    old = "int blocks=rows;"
    if host_source.count(old) != 1:
        raise ValueError("The SwiGLU host row dispatch has changed")
    host.write_text(host_source.replace(old, f"int blocks=rows*{WIDTH // TILE};"))
    compile_host(output / "swiglu-host.so", (host,), defines=(("H3_SWIGLU_ROW", 1),))
    manifest = dict(mode="row", arguments=arguments, warps=WARPS, tile=TILE, shared=shared,
                    width=WIDTH, hsaco_sha256=digest, source=str(source))
    (output / "swiglu-build.json").write_text(json.dumps(manifest, indent=2) + "\n")


def screen(output):
    import infinicore as ic
    import torch
    from aot_runtime import load_swiglu
    from infinicore.nn.functional import swiglu

    torch.cuda.set_device(0)
    device = ic.device("cuda", 0)
    ic.set_device(device)
    stream = ic.get_stream()
    if type(stream).__name__ == "PyCapsule":
        unwrap = ct.pythonapi.PyCapsule_GetPointer
        unwrap.argtypes, unwrap.restype = [ct.py_object, ct.c_char_p], ct.c_void_p
        stream = unwrap(stream, None)
    timing = torch.cuda.ExternalStream(stream, device=0)
    launcher = load_swiglu(output).songshan_bench_swiglu
    launcher.argtypes = [ct.c_int, ct.c_int] + [ct.c_void_p] * 3 + [ct.c_size_t]
    launcher.restype = ct.c_char_p

    def wrap(tensor):
        return ic.strided_from_blob(tensor.data_ptr(), list(tensor.shape), list(tensor.stride()),
                                    dtype=ic.bfloat16, device=device)

    for rows, magnitude in ((5, None), (2752, 1), (3448, 1), (3448, 64)):
        packed = torch.randn((rows, 2 * WIDTH), device="cuda", dtype=torch.bfloat16)
        if magnitude is None:
            values = torch.arange(65536, dtype=torch.int32, device="cuda").to(torch.int16).view(torch.bfloat16)
            packed[:, WIDTH:].zero_()
            packed[:, WIDTH:].copy_(torch.nn.functional.pad(
                torch.where(torch.isfinite(values), values, 0), (0, rows * WIDTH - values.numel())
            ).view(rows, WIDTH))
        else:
            packed.mul_(magnitude)
        up, gate = packed[:, :WIDTH], packed[:, WIDTH:]
        expected = torch.empty_like(up, memory_format=torch.contiguous_format)
        guarded = torch.full((rows * WIDTH + 64,), -17, dtype=packed.dtype, device=packed.device)
        actual = guarded[:rows * WIDTH].view(rows, WIDTH)
        up_view, gate_view, expected_view = map(wrap, (up, gate, expected))

        def baseline():
            swiglu(up_view, gate_view, out=expected_view)

        def candidate():
            error = launcher(0, rows, up.data_ptr(), gate.data_ptr(), actual.data_ptr(), stream)
            if error:
                raise RuntimeError(error.decode())

        torch.cuda.synchronize()
        baseline()
        candidate()
        torch.cuda.synchronize()
        exact = bool(torch.equal(expected, actual))
        tail_ok = bool(torch.all(guarded[rows * WIDTH:] == -17))
        start, finish = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        samples = [[], []]
        for trial in range(13):
            for mode in (trial % 2, 1 - trial % 2):
                start.record(timing)
                (baseline, candidate)[mode]()
                finish.record(timing)
                finish.synchronize()
                if trial >= 2:
                    samples[mode].append(start.elapsed_time(finish))
        print(json.dumps(dict(rows=rows, magnitude=magnitude, exact=exact, tail_ok=tail_ok,
                              medians_ms=[statistics.median(values) for values in samples])), flush=True)
        if not (exact and tail_ok):
            raise RuntimeError("SwiGLU output differs from the existing kernel")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.project / "optimization/adaln"))
    build(args.project, args.output)
    screen(args.output)
