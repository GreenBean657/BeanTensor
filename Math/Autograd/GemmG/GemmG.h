/**
 * @file GemmG.h
 * @author GreenBean
 * @brief Entry point for the GEMM backward node (gemm_g_node). No dedicated
 * CPU/GPU backend: the node reuses matmul plus transpose_last2.
 * @version 0.2.1
 * @date 2026-12-03
 */
#pragma once

#include "Tensor/DTypes.h"

namespace BeanTensor::Tensors {
    class Tensor;
    struct Node;
    namespace detail {

        /**
         * @brief Node entry point for matmul (gemm); matches
         * Node::_backward_fn's signature. The leading Node* is the owning node;
         * the trailing DType is the calling backward()'s assigned grad dtype.
         */
        void gemm_g_node(Node*, Tensor*, Tensor**, size_t, DataTypes::DType);
    }
}
