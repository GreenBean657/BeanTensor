/**
 * @file Autograd.h
 * @author GreenBean
 * @brief Entry point for the autograd backward ops (CPU vs GPU).
 * Aggregates the per-op node entry points (gemm_g, bias_add_g,
 * relu_g, softmax_ce_g, sum_g, mean_g, batch_norm_g, the elementwise
 * add/sub/mul/div/pow and exp/log nodes, and the indexing/view nodes)
 * plus the shared gradient plumbing (grad accumulation, last-two-dims
 * transpose for GEMM backward, broadcast gradient reduction). The
 * *_g_node functions match Node::_backward_fn's signature and are what
 * the forward ops store when they wire the computation graph.
 * @version 0.8.1
 * @date 2026-12-03
 */
#pragma once

#include "Math/Autograd/GradAcc/GradAcc.h"
#include "Math/Autograd/ReluG/ReluG.h"
#include "Math/Autograd/SigmoidG/SigmoidG.h"
#include "Math/Autograd/TanhG/TanhG.h"
#include "Math/Autograd/FlattenG/FlattenG.h"
#include "Math/Autograd/BiasAddG/BiasAddG.h"
#include "Math/Autograd/SoftmaxCEG/SoftmaxCEG.h"
#include "Math/Autograd/SoftmaxG/SoftmaxG.h"
#include "Math/Autograd/TransposeLast2/TransposeLast2.h"
#include "Math/Autograd/GemmG/GemmG.h"
#include "Math/Autograd/SumG/SumG.h"
#include "Math/Autograd/MeanG/MeanG.h"
#include "Math/Autograd/BatchNormG/BatchNormG.h"
#include "Math/Autograd/ElementwiseG/ElementwiseG.h"
#include "Math/Autograd/IndexingG/IndexingG.h"
