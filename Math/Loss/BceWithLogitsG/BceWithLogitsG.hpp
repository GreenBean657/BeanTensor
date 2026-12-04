/**
 * @file BceWithLogitsG.hpp
 * @author GreenBean
 * @brief CPU-only build fallback for bce_with_logits backward.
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
         * @brief CPU-only build stub for the GPU bce_with_logits backward backend: throws ErrorHandling::GPUTaskOnCPUBuild.
         */
        inline void bce_with_logits_g_gpu(const Tensor&, const Tensor&, const Tensor&, const Tensor&) {
            throw ErrorHandling::GPUTaskOnCPUBuild();
        }
    }
}
#endif
