/**
 * @file Matmul.h
 * @author GreenBean
 * @brief Entry point for matmul (CPU vs GPU).
 * @version 0.1.1
 * @date 2026-12-03
 */
#pragma once

namespace BeanTensor::Tensors {
    class Tensor;
    namespace detail {

        /**
         * Queues the CPU GEMM onto the thread pool; errors materialize at sync().
         * @brief CPU backend entry point for matmul.
         */
        void matmul_cpu(const Tensor&, const Tensor&, const Tensor&);

        /**
         * Queues the GPU GEMM onto the thread pool; errors materialize at sync().
         * @brief GPU backend entry point for matmul (CUDA or HIP build).
         */
        void matmul_gpu(const Tensor&, const Tensor&, const Tensor&);
    }
}

#include "Matmul.hpp"
