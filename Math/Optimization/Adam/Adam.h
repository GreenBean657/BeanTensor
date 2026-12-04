/**
 * @file Adam.h
 * @author GreenBean
 * @brief Entry point for adam_update (CPU vs GPU): one Adam moment step,
 * m = b1*m + (1-b1)*g, v = b2*v + (1-b2)*g^2, w -= lr * (m/bc1) /
 * (sqrt(v/bc2) + eps), over the weight/gradient/moment buffers.
 * @internal
 * Moment state (m, v, t) is owned by the optimizer-side map in AdamCPU.cpp,
 * not by Tensor.
 * @endinternal
 * @version 0.1.1
 * @date 2026-12-03
 */
#pragma once

#include "Tensor/DTypes.h"

namespace BeanTensor::Tensors {
    class Tensor;
    namespace detail {

        /**
         * @brief CPU in-place Adam moment step (weights, gradients, first/second moments, hyperparameters).
         */
        void adam_update_cpu(const Tensor&, const Tensor&, const Tensor&, const Tensor&,
                             float64_t, float64_t, float64_t, float64_t, float64_t, float64_t);
        /**
         * @brief GPU in-place Adam moment step (weights, gradients, first/second moments, hyperparameters).
         */
        void adam_update_gpu(const Tensor&, const Tensor&, const Tensor&, const Tensor&,
                             float64_t, float64_t, float64_t, float64_t, float64_t, float64_t);
    }
}

#include "Adam.hpp"
