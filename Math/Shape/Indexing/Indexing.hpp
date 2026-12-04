/**
 * @file Indexing.hpp
 * @author GreenBean
 * @brief CPU-only build fallback for the indexing ops.
 * @version 0.2.1
 * @date 2026-12-03
 */
#pragma once

#include <cstddef>
#include <vector>

#include "Helpers/Errors.h"
#include "Tensor/DTypes.h"

#if !defined(USE_HIP) && !defined(USE_CUDA)
namespace BeanTensor::Tensors {
    class Tensor;
    namespace detail {
        // CPU-only build: no GPU backend exists to link against.
        /**
         * @brief CPU-only build stub for GPU index_select. Always throws.
         */
        inline void index_select_gpu(const Tensor&, const Tensor&, const Tensor&, size_t) {
            throw ErrorHandling::GPUTaskOnCPUBuild();
        }
        /**
         * @brief CPU-only build stub for GPU gather. Always throws.
         */
        inline void gather_gpu(const Tensor&, const Tensor&, const Tensor&, size_t) {
            throw ErrorHandling::GPUTaskOnCPUBuild();
        }
        /**
         * @brief CPU-only build stub for GPU cat. Always throws.
         */
        inline void cat_gpu(const std::vector<Tensor>&, const Tensor&, size_t) {
            throw ErrorHandling::GPUTaskOnCPUBuild();
        }
    }
}
#endif
