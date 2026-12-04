/**
 * @file Argmax.h
 * @author GreenBean
 * @brief Entry point for argmax (CPU vs GPU).
 * @version 0.3.1
 * @date 2026-12-03
 */
#pragma once

#include <cstdint>

namespace BeanTensor::Tensors {
    class Tensor;
    namespace detail {

        /**
         * @brief CPU flat index of the largest element of the input, written to the output integer.
         */
        void argmax_cpu(const Tensor&, uint64_t&);
        /**
         * @brief GPU flat index of the largest element of the input, written to the output integer.
         */
        void argmax_gpu(const Tensor&, uint64_t&);
        /**
         * @brief CPU argmax along one axis, written as INT64 indices into the output tensor.
         */
        void argmax_axis_cpu(const Tensor&, Tensor&, size_t);
        /**
         * @brief GPU argmax along one axis, written as INT64 indices into the output tensor.
         */
        void argmax_axis_gpu(const Tensor&, const Tensor&, size_t);
    }
}

#include "Argmax.hpp"
