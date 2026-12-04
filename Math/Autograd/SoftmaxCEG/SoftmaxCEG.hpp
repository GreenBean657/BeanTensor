/**
 * @file SoftmaxCEG.hpp
 * @author GreenBean
 * @brief CPU-only build fallback for softmax_ce backward.
 * @version 0.1.1
 * @date 2026-12-03
 */
#pragma once

#include "Helpers/Errors.h"
#include "Tensor/DTypes.h"

#if !defined(USE_HIP) && !defined(USE_CUDA)
namespace BeanTensor::Tensors {
    class Tensor;
    namespace detail {
        /**
         * @brief CPU-only build stub for the GPU softmax_ce backward backend: throws ErrorHandling::GPUTaskOnCPUBuild, since no GPU backend exists to link against.
         */
        inline void softmax_ce_g_gpu(const Tensor&, const Tensor&, const Tensor&, const Tensor&) {
            throw ErrorHandling::GPUTaskOnCPUBuild();
        }
    }
}
#endif
