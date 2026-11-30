"""Build the isolated native replay dispatcher for NineToothed V packing."""

import argparse
import json
import shutil
import sys
from pathlib import Path


PACK_STATE = """
constexpr int pack_min_rows = 4096;
constexpr int pack_max_rows = 65536;
constexpr int pack_block = 256;
std::vector<hipModule_t> pack_modules, original_packed_modules;
std::vector<hipFunction_t> pack_functions, original_packed_functions;
std::mutex pack_buffers_mutex;
std::map<std::pair<int, hipStream_t>, void *> pack_buffers;
"""

PACK_DISPATCH = """
    if (kind == 2) {
        function = original_packed_functions.at(device);
        if (rows >= pack_min_rows && rows <= pack_max_rows) {
            void *packed_value = nullptr;
            {
                std::lock_guard<std::mutex> guard(pack_buffers_mutex);
                auto &buffer = pack_buffers[{device, stream}];
                if (!buffer) {
                    const auto status = hipMalloc(&buffer, size_t(pack_max_rows) * 2688 * 2);
                    if (status != hipErrorOutOfMemory) check(status);
                }
                packed_value = buffer;
            }
            if (packed_value) {
                void *pack_args[] = {&v, &packed_value, &rows, &rows, &scratch, &scratch};
                const int elements = heads * ((rows + 31) / 32) * 4096;
                check(hipModuleLaunchKernel(pack_functions.at(device), (elements + pack_block - 1) / pack_block,
                                           1, 1, 256, 1, 1, 0, stream, pack_args, nullptr));
                v = packed_value;
                function = packed_functions.at(device);
            }
        }
    }
"""

PACK_PREPARE = """
        const std::string directory = std::string(path).substr(0, std::string(path).find_last_of('/') + 1);
        pack_modules.resize(count);
        pack_functions.resize(count);
        original_packed_modules.resize(count);
        original_packed_functions.resize(count);
"""

PACK_LOAD = """
            check(hipModuleLoad(&pack_modules[i], (directory + "value-pack.hsaco").c_str()));
            check(hipModuleGetFunction(&pack_functions[i], pack_modules[i], "h3_packed_value_kernel"));
            check(hipModuleLoad(&original_packed_modules[i], (directory + "dense-attention-original-packed.hsaco").c_str()));
            check(hipModuleGetFunction(&original_packed_functions[i], original_packed_modules[i], "dense_attention_aot_kernel"));
"""


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unexpected attention host source at {old!r}")
    return source.replace(old, new)


def build(project, original, candidate, package):
    import ninetoothed as nt
    from h3_value_pack_definition import arrange, pack

    adaln = project / "optimization/adaln"
    sys.path.insert(0, str(adaln))
    from aot_codegen import compile_host, compile_image, lower_kernel

    package.mkdir()
    tensors = tuple(nt.Tensor(shape=(7, None, 128), dtype=nt.bfloat16) for _ in range(2))
    _, kernel, bindings = lower_kernel(package, arrange, pack, tensors, "h3_packed_value", 4)
    signature, constants, runtime = {}, {}, []
    for binding in bindings:
        if binding.kind == "tensor":
            signature[binding.name] = "*bf16"
            runtime.append(binding.source)
        elif binding.kind == "shape" and binding.dim == 1:
            signature[binding.name] = "i32"
            runtime.append((binding.source, binding.dim))
        elif binding.kind == "stride":
            signature[binding.name] = "constexpr"
            constants[binding.name] = (128, 2688, 1)[binding.dim]
        else:
            raise ValueError(f"Unexpected V packing binding {binding!r}")
    if runtime != ["source", "output", ("source", 1), ("output", 1)]:
        raise ValueError(f"Unexpected V packing ABI {runtime!r}")
    digest, _ = compile_image(package / "value-pack.hsaco", kernel, signature, constants,
                              ["*bf16", "*bf16", "i32", "i32"], 4, block=256)

    for name in ("dense-attention-aot.hsaco", "dense-attention-fallback.hsaco", "dense-attention-packed.hsaco"):
        shutil.copy2(candidate / name, package / name)
    shutil.copy2(original / "dense-attention-packed.hsaco", package / "dense-attention-original-packed.hsaco")
    filename = "dense-attention-aot-build.json"
    record = json.loads((candidate / filename).read_text())
    record.setdefault("experiment", {})["native_value_pack"] = dict(hsaco_sha256=digest, block=256, warps=4)
    (package / filename).write_text(json.dumps(record, indent=2) + "\n")

    source = (adaln / "attention_buffer_host.cc").read_text()
    source = replace_once(source, "#include <cstdint>\n", "#include <cstdint>\n#include <map>\n#include <mutex>\n")
    source = replace_once(source, "int packed_shared = 0;\n", "int packed_shared = 0;\n" + PACK_STATE)
    source = replace_once(source, "    const auto function = kind", "    auto function = kind")
    launch = "    check(hipModuleLaunchKernel(function, heads *"
    source = replace_once(source, launch, PACK_DISPATCH + launch)
    init = "        std::vector<hipFunction_t> pending_functions(count);\n"
    source = replace_once(source, init, init + PACK_PREPARE)
    init = '            check(hipModuleGetFunction(&pending_functions[i], pending_modules[i], "dense_attention_aot_kernel"));\n'
    source = replace_once(source, init, init + PACK_LOAD)
    host = package / "attention-buffer-value-pack.cc"
    host.write_text(source)
    compile_host(package / "dense-attention-aot.so", (host,), defines=(("H3_ATTENTION_QUERY_BLOCK", 128),))


if __name__ == "__main__":
    import importlib.util

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "original", "candidate", "package"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("h3_value_pack_definition", Path(__file__).with_name("h3-nine-value-pack.py"))
    value_pack = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = value_pack
    spec.loader.exec_module(value_pack)
    build(args.project, args.original, args.candidate, args.package)
