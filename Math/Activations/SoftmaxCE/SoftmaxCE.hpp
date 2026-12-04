/**
 * @file SoftmaxCE.hpp
 * @author GreenBean
 * @brief CPU-only build fallback for softmax_ce.
 * @version 0.1.2
 * @date 2026-12-03
 */
#pragma once

#include "Helpers/Errors.h"
#include "Tensor/DTypes.h"

#if !defined(USE_HIP) && !defined(USE_CUDA)
namespace BeanTensor::Tensors {
    class Tensor;
    namespace detail {
        // CPU-only build: no GPU backend exists to link against.
        /**
         * @brief CPU-only build stub for GPU softmax_ce.
         * @note Always throws ErrorHandling::GPUTaskOnCPUBuild.
         */
        inline void softmax_ce_gpu(const Tensor&, const Tensor&, const Tensor&) {
            throw ErrorHandling::GPUTaskOnCPUBuild();
        }
    }
}
#endif
