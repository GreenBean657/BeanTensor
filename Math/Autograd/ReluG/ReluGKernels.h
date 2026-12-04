/**
 * @file ReluGKernels.h
 * @author GreenBean
 * @brief SIMD kernels + runtime probes for relu backward (FP32/FP64).
 * @version 0.1.1
 * @date 2026-12-03
 */
#pragma once

#include <cstddef>

#include "Tensor/DTypes.h"

namespace BeanTensor::Math::Autograd {
    [[nodiscard]] bool relu_g_avx2_available();

    [[nodiscard]] bool relu_g_avx512_available();

    void relu_g_f32_range_avx2(float32_t*, const float32_t*, const float32_t*, size_t, size_t);
    void relu_g_f64_range_avx2(float64_t*, const float64_t*, const float64_t*, size_t, size_t);
    void relu_g_f32_range_avx512(float32_t*, const float32_t*, const float32_t*, size_t, size_t);
    void relu_g_f64_range_avx512(float64_t*, const float64_t*, const float64_t*, size_t, size_t);
}
