/**
 * @file TanhG.h
 * @author GreenBean
 * @brief Node entry point for tanh: dx = dy * (1 - t*t), where
 * t = tanh(x) is recomputed from the saved forward input.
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
         * @brief Node entry point for tanh; matches Node::_backward_fn's
         * signature.
         */
        void tanh_g_node(Node*, Tensor*, Tensor**, size_t, DataTypes::DType);
    }
}
