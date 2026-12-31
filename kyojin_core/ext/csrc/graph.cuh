#pragma once

#include <ATen/Tensor.h>
#include <vector>
#include <pybind11/pybind11.h>
namespace py = pybind11;
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda.h>

// hipify doesn't map this type
#if defined(USE_ROCM)
using cudaKernelNodeParams = hipKernelNodeParams;
#endif

using PPTR = std::tuple<int, void*>;

enum GraphedParams
{
    GP_end,

    GP_gemm_A,
    GP_gemm_B_trellis,
    GP_gemm_C,
    GP_gemm_B_suh,
    GP_gemm_A_had,
    GP_gemm_B_svh,

    GP_mgemm,
    GP_mgemm_A,
    GP_mgemm_C,
    GP_mgemm_indices,
    GP_mgemm_weights
};

#if !defined(USE_ROCM)
// True while `stream` is being captured by an outer (whole-forward) CUDA graph. BC objects then launch their
// kernels eagerly into that capture (pointers taken from the current call) instead of capturing or patching their own graph.
inline bool graph_outer_capture(cudaStream_t stream)
{
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone;
}
#endif

class Graph
{
public:
    cudaStream_t capture_stream;
    cudaGraph_t graph;
    cudaGraphExec_t graph_exec;

    // (kernel, param_id, param_offset, value size in bytes). Scalar args (4-byte ints) can be
    // patched too: kernelParams[i] points to each argument's own storage, but adjacent args may
    // be packed, so only `size` bytes are written
    std::vector<std::tuple<void*, int, int, int>> graph_sites;
    std::vector<std::tuple<int, int, int, int>> graph_node_sites;

    std::vector<cudaGraphNode_t> nodes;
    std::vector<cudaKernelNodeParams> node_params;
    // Kernel nodes captured from driver-API launches (Triton cubins) cannot be read through the
    // runtime API ("invalid device function"); their params live here instead
#if !defined(USE_ROCM)
    std::vector<CUDA_KERNEL_NODE_PARAMS> node_params_drv;
#endif
    std::vector<char> node_is_driver;
    std::vector<void*> current_values;
    std::vector<bool> node_needs_update;

    bool need_cublas;
    bool ready;
    bool ready_to_record;
    bool disabled;

    Graph();
    ~Graph();

    cudaStream_t capture_begin();
    void capture_end();

    void record_param(void* kernel, int param_id, int param_offset, int size = 8);
    void launch(std::vector<PPTR> params, cudaStream_t stream);

    void inspect_graph();
};

