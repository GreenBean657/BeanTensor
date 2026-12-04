/**
 * @file MeanG.h
 * @author GreenBean
 * @brief Mean backward node: dx = (the scalar seed / numel) broadcast to x's shape.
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
         * Device-neutral: the scale and broadcast are composed entirely from
         * tensor ops that dispatch by device.
         * @endinternal
         * @brief Node entry point for mean; matches Node::_backward_fn's
         * signature.
         */
        void mean_g_node(Node*, Tensor*, Tensor**, size_t, DataTypes::DType);
    }
}
