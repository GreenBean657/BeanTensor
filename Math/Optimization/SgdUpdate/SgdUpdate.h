/**
 * @file SgdUpdate.h
 * @author GreenBean
 * @brief Entry point for sgd_update (CPU vs GPU).
 * @version 0.1.2
 * @date 2026-12-03
 */
#pragma once

#include "Tensor/DTypes.h"

namespace BeanTensor::Tensors {
    class Tensor;
    namespace detail {

        /**
         * @brief CPU in-place SGD step, w += -lr * g (weights, gradients, learning rate).
         */
        void sgd_update_cpu(const Tensor&, const Tensor&, float64_t);
        /**
         * @brief GPU in-place SGD step, w += -lr * g (weights, gradients, learning rate).
         */
        void sgd_update_gpu(const Tensor&, const Tensor&, float64_t);
    }
}

#include "SgdUpdate.hpp"
