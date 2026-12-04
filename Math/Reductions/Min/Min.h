/**
 * @file Min.h
 * @author GreenBean
 * @brief Entry point for min (CPU vs GPU).
 * @version 0.1.1
 * @date 2026-12-03
 */
#pragma once

namespace BeanTensor::Tensors {
    class Tensor;
    namespace detail {

        /**
         * @brief CPU full reduction, smallest element of the input written into the scalar output tensor.
         */
        void min_cpu(const Tensor&, const Tensor&);
        /**
         * @brief GPU full reduction, smallest element of the input written into the scalar output tensor.
         */
        void min_gpu(const Tensor&, const Tensor&);
    }
}

#include "Min.hpp"
