#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""M5 neural-accelerator (NAX, Metal 4 `matmul2d`) compute peak, fp16 and int8 (M5 Ultra: fp16 ~98 TF, int8 ~186 TOPS at 32x64x64): each simdgroup repeats one MT x 32 x 64 multiply-accumulate on a cache-resident
left tile (device, shared by every threadgroup) and a register right tile, ITERS times; no DRAM traffic, so the rate is the tensor-unit ceiling.
Prints one JSON line {MT: TFLOP/s best}. usage: python tools/nax_peak.py [--iters 4096] [--tgs 4096]"""
import argparse, json, time
import mlx.core as mx

HEADER = r"""
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
#define RA mpp::tensor_ops::__tensor_ops_detail::__remove_addrspace_t
"""
SRC = r"""
    constexpr auto desc = matmul2d_descriptor(MT, NN, KK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device TA, dextents<int32_t, 2>, tensor_inline> tA((device TA*)a, dextents<int32_t, 2>(int(KK), int(MT)));
    auto rB = op.template get_right_input_cooperative_tensor<TA, TA, TC>();
    auto cT = op.template get_destination_cooperative_tensor<RA<decltype(tA)>, RA<decltype(rB)>, TC>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = TC(0);
    for (uint16_t i = 0; i < rB.get_capacity(); ++i) rB[i] = TA(i & 3);
    for (uint it = 0; it < ITERS; ++it) op.run(tA, rB, cT);
    float s = 0.0f;
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) s += float(cT[i]);
    if (thread_position_in_threadgroup.x == 0) y[threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup] = s;
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=4096)
    ap.add_argument("--tgs", type=int, default=4096)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--tiles", type=lambda t: [tuple(int(v) for v in x.split("x")) for x in t.split(",")], default="32x32x64,64x32x64",
                    help="MTxNxK matmul2d tiles")
    a = ap.parse_args()
    k = mx.fast.metal_kernel(name="kyojin_nax_peak", input_names=["a"], output_names=["y"], source=SRC, header=HEADER)
    res = {"device": mx.device_info().get("device_name"), "iters": a.iters, "tgs": a.tgs, "tflops": {}}
    for dt, ta, tc in ((mx.float16, mx.float16, mx.float32), (mx.int8, mx.int8, mx.int32)):
     for (MT, NN, KK) in a.tiles:
        A = (mx.random.normal((MT, KK)) * 2).astype(dt); mx.eval(A)

        def run():
            return k(inputs=[A], template=[("TA", ta), ("TC", tc), ("MT", MT), ("NN", NN), ("KK", KK), ("ITERS", a.iters)], grid=(a.tgs * 128, 1, 1), threadgroup=(128, 1, 1),
                     output_shapes=[(a.tgs * 4,)], output_dtypes=[mx.float32])[0]
        mx.eval(run())
        best = 1e9
        for _ in range(a.reps):
            mx.synchronize(); t0 = time.perf_counter(); y = run(); mx.eval(y); mx.synchronize(); best = min(best, time.perf_counter() - t0)
        assert bool(mx.isfinite(y).all())
        res["tflops"][f"{str(dt).split(chr(46))[-1]} {MT}x{NN}x{KK}"] = round(2.0 * MT * NN * KK * a.iters * a.tgs * 4 / best / 1e12, 1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
