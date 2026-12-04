/**
 * @file ElementwiseG.hpp
 * @author GreenBean
 * @brief CPU-only build fallback for the elementwise backward GPU backends.
 * @version 0.1.1
 * @date 2026-12-03
 */
#pragma once

#include "Helpers/Errors.h"

#if !defined(USE_HIP) && !defined(USE_CUDA)
namespace BeanTensor::Tensors {
    class Tensor;
    namespace detail {
        /**
         * @brief CPU-only build stub for the GPU broadcast gradient reduction: throws ErrorHandling::GPUTaskOnCPUBuild, since no GPU backend exists to link against.
         */
        inline void bcast_sum_to_gpu(const Tensor&, const Tensor&, Tensor&) {
            throw ErrorHandling::GPUTaskOnCPUBuild();
        }
    }
}
#endif
