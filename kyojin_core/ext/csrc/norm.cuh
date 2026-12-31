#pragma once

#include <ATen/Tensor.h>

class Graph;

void gated_rms_norm
(
    at::Tensor x,
    at::Tensor w,
    at::Tensor y,
    at::Tensor g,
    float epsilon,
    float constant_bias,
    int w_groups = 1,
    bool gate_first = false,
    int gate_act = 0
);

void gated_rms_norm_gr
(
    at::Tensor x,
    at::Tensor w,
    at::Tensor y,
    at::Tensor g,
    float epsilon,
    float constant_bias,
    Graph* graph,
    int w_groups = 1,
    bool gate_first = false,
    int gate_act = 0
);
