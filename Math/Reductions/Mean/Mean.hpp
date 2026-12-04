/**
 * @file Mean.hpp
 * @author GreenBean
 * @brief CPU-only build fallback for Mean.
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
         * @brief CPU-only build stub for the GPU mean reduction. Always throws.
         */
        inline void mean_gpu(const Tensor&, const Tensor&) {
            throw ErrorHandling::GPUTaskOnCPUBuild();
        }
    }
}
#endif
