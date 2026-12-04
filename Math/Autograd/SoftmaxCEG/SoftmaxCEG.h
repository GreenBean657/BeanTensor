/**
 * @file SoftmaxCEG.h
 * @author GreenBean
 * @brief Entry point for softmax cross-entropy backward (CPU vs GPU):
 * dlogits = (softmax(logits) - onehot(target)) * dloss / rows.
 * @version 0.1.3
 * @date 2026-12-03
 */
#pragma once

#include "Tensor/DTypes.h"

namespace BeanTensor::Tensors {
    class Tensor;
    struct Node;
    namespace detail {

        /**
         * @brief CPU softmax cross-entropy backward, row by row.
         */
        void softmax_ce_g_cpu(const Tensor&, const Tensor&, const Tensor&, Tensor&);
        /**
         * @brief GPU softmax cross-entropy backward, row by row.
         */
        void softmax_ce_g_gpu(const Tensor&, const Tensor&, const Tensor&, const Tensor&);

        /**
         * The leading Node* is the owning node; the trailing DType is the
         * calling backward()'s assigned grad dtype.
         * @brief Node entry point for softmax_ce; matches Node::_backward_fn's
         * signature.
         */
        void softmax_ce_g_node(Node*, const Tensor*, Tensor**, size_t, DataTypes::DType);
        /**
         * @brief Signature bridge between wire_node (mutable output_grad) and
         * softmax_ce_g_node (const output_grad).
         */
        void softmax_ce_g_bridge(Node*, Tensor*, Tensor**, size_t, DataTypes::DType);
    }
}

#include "SoftmaxCEG.hpp"
