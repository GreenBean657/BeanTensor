/**
 * @file GradAcc.h
 * @author GreenBean
 * @brief Entry point for grad accumulation (CPU vs GPU): g += d in place.
 * @version 0.1.1
 * @date 2026-12-03
 */
#pragma once


namespace BeanTensor::Tensors {
    class Tensor;
    namespace detail {

        /**
         * @brief CPU gradient accumulation, g += d.
         */
        void grad_acc_cpu(const Tensor&, const Tensor&);
        /**
         * @brief GPU gradient accumulation, g += d.
         */
        void grad_acc_gpu(const Tensor&, const Tensor&);
    }
}

#include "GradAcc.hpp"
