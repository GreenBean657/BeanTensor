/**
 * @file Adam.hpp
 * @author GreenBean
 * @brief CPU-only build fallback for adam_update.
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
        // CPU-only build: no GPU backend exists to link against.
        /**
         * @brief CPU-only build stub for the GPU Adam step. Always throws.
         */
        inline void adam_update_gpu(const Tensor&, const Tensor&, const Tensor&, const Tensor&,
                                    float64_t, float64_t, float64_t, float64_t, float64_t, float64_t) {
            throw ErrorHandling::GPUTaskOnCPUBuild();
        }
    }
}
#endif
