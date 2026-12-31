"""Probe the lane layout of matmul2d cooperative destination tensors on this GPU: prints per lane the (row, col) of each valid element."""
import sys
import mlx.core as mx
from kyojin_core.ext.mlx.msl import NAX_HEADER as _HEADER

M, N, K = (int(x) for x in (sys.argv[1:4] if len(sys.argv) > 3 else (16, 64, 128)))
src = f"""
    constexpr auto d = matmul2d_descriptor({M}, {N}, {K}, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<d, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA((device half*)a, dextents<int32_t, 2>({K}, {M}));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tB((device half*)b, dextents<int32_t, 2>({K}, {N}));
    auto c = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    const uint ln = thread_index_in_simdgroup;
    out[ln * 128] = c.get_capacity();
    for (uint16_t i = 0; i < c.get_capacity(); ++i) {{
        if (c.is_valid_element(i)) {{ auto ix = c.get_multidimensional_index(i); out[ln * 128 + 1 + i] = int(ix[1]) * 1000 + int(ix[0]); }}
        else out[ln * 128 + 1 + i] = -1;
    }}
"""
k = mx.fast.metal_kernel(name=f"lay_{M}_{N}_{K}", input_names=["a", "b"], output_names=["out"], source=src, header=_HEADER)
o = k(inputs=[mx.zeros((M, K), dtype=mx.float16), mx.zeros((N, K), dtype=mx.float16)], grid=(32, 1, 1), threadgroup=(32, 1, 1),
      output_shapes=[(32 * 128,)], output_dtypes=[mx.int32], init_value=-2)[0].tolist()
cap = o[0]
print("capacity", cap)
for ln in range(32):
    els = o[ln * 128 + 1: ln * 128 + 1 + cap]
    print(ln, " ".join(f"{e // 1000}:{e % 1000}" if e >= 0 else "x" for e in els))
