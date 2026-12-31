"""Union GEMV variants (MOEFUSE, metal_src.union_gemv_source) compiled with the offline Metal compiler (xcrun metal, a CPU tool: nothing runs on
the GPU) in the signature mx.fast.metal_kernel generates: a syntax check of the generated source for 1-, 2- and 3-bitrate stacks, with and without the passes of 4 rows."""
import re
import shutil
import subprocess

import pytest

S = pytest.importorskip("kyojin_core.ext.mlx.metal_src")

_ATTRS = {"thread_index_in_simdgroup": "uint", "simdgroup_index_in_threadgroup": "uint", "thread_position_in_threadgroup": "uint3",
          "threadgroup_position_in_grid": "uint3", "thread_position_in_grid": "uint3", "threads_per_threadgroup": "uint3"}
_TYPES = {"xh": "float", "ids": "int", "tr0": "uint", "tr1": "uint", "off0": "uint", "off1": "uint", "kk0": "uint8_t", "kk1": "uint8_t",
          "params": "uint"}


def wrap(name, body, nproj):
    """the kernel MLX builds around `body` (mx.fast.metal_kernel: inputs as const device T*, outputs as device T*, the attributes the body
    uses as kernel arguments)"""
    ins = ["xh", "ids", "tr0"] + (["tr1"] if nproj == 2 else []) + ["off0"] + (["off1"] if nproj == 2 else []) + ["kk0"] + \
          (["kk1"] if nproj == 2 else []) + ["params"]
    args = [f"const device {_TYPES[n]}* {n} [[buffer({i})]]" for i, n in enumerate(ins)] + [f"device float* part [[buffer({len(ins)})]]"]
    args += [f"{t} {a} [[{a}]]" for a, t in _ATTRS.items() if re.search(rf"\b{a}\b", body)]
    return f"[[kernel]] void {name}(\n    " + ",\n    ".join(args) + ") {\n" + body + "\n}\n"


@pytest.mark.skipif(shutil.which("xcrun") is None, reason="no Xcode toolchain")
def test_union_variants_compile_offline(tmp_path):
    if subprocess.run(["xcrun", "-sdk", "macosx", "-f", "metal"], capture_output=True).returncode != 0:
        pytest.skip("no offline Metal compiler")
    srcs = []
    for i, (ks, nproj, mm) in enumerate([((2,), 1, 4), ((3, 4), 2, 4), ((2, 3, 4), 2, 8)]):
        srcs.append(wrap(f"k{i}", S.union_gemv_source(ks, nproj, "mul1", mm), nproj))
    f = tmp_path / "u.metal"
    f.write_text("#include <metal_stdlib>\n#include <metal_simdgroup>\nusing namespace metal;\n" + S.HEADER_MOE + "\n" + "\n".join(srcs))   # MLX prepends the same
    p = subprocess.run(["xcrun", "-sdk", "macosx", "metal", "-std=metal3.1", "-c", str(f), "-o", str(tmp_path / "u.air")],
                       capture_output=True, text=True)
    if p.returncode != 0 and "missing Metal Toolchain" in p.stderr:      # `xcrun -f metal` finds the stub; the component itself is not installed on this machine
        pytest.skip("Metal Toolchain component not installed (xcodebuild -downloadComponent MetalToolchain)")
    assert p.returncode == 0, p.stderr[-3000:]
