/**
 * @file GeluG.h
 * @author GreenBean
 * @brief Entry point for GELU backward (CPU vs GPU): dx = dy * gelu'(x).
 * @version 0.1.1
 * @date 2026-12-03
 */
#pragma once

#include "Tensor/DTypes.h"

namespace BeanTensor::Tensors {
    class Tensor;
    struct Node;
    namespace detail {

        /**
         * @brief CPU GELU backward: dx = dy * gelu'(x) (written, not accumulated).
         */
        void gelu_g_cpu(const Tensor&, const Tensor&, const Tensor&);
        /**
         * @brief GPU GELU backward: dx = dy * gelu'(x) (written, not accumulated).
         */
        void gelu_g_gpu(const Tensor&, const Tensor&, const Tensor&);

        /**
         * @brief Node entry point for GELU; matches
         * Node::_backward_fn's signature.
         */
        void gelu_g_node(Node*, Tensor*, Tensor**, size_t, DataTypes::DType);
    }
}

#include "GeluG.hpp"
