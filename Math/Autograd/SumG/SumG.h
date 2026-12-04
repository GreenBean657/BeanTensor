/**
 * @file SumG.h
 * @author GreenBean
 * @brief Sum backward node: dx = the scalar seed broadcast to x's shape.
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
         * The leading Node* is the owning node; the trailing DType is the
         * calling backward()'s assigned grad dtype.
         * @internal
         * Device-neutral: the broadcast is composed entirely from tensor ops
         * that dispatch by device.
         * @endinternal
         * @brief Node entry point for sum; matches Node::_backward_fn's
         * signature.
         */
        void sum_g_node(Node*, Tensor*, Tensor**, size_t, DataTypes::DType);
    }
}
