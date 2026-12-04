/**
 * @file Conv2dG.h
 * @author GreenBean
 * @brief Node entry point for Conv2d.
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
         * @brief Node entry point for Conv2d (2- or 3-input).
         */
        void conv2d_g_node(Node*, Tensor*, Tensor**, size_t, DataTypes::DType);
        /**
         * @brief CUDA implementation of the Conv2d node entry point.
         */
        void conv2d_g_node_gpu(Node*, Tensor*, Tensor**, size_t, DataTypes::DType);
    }
}
