/**
 * @file GeluGAVX512F64.cpp
 * @author GreenBean
 * @brief AVX512F kernel for GELU backward (FP64 only).
 * @internal
 * Split from the FP32 sibling: FMA contraction breaks bit-parity with
 * the scalar reference (tests/gelu_tests.cpp) across compilers, so the
 * FP64 kernels live in their own translation unit. Do not merge the two.
 * @endinternal
 * @version 0.1.1
 * @date 2026-12-03
 */
#include <immintrin.h>

#include "Math/Autograd/GeluG/GeluGKernels.h"
#include "Math/Activations/Gelu/GeluKernels.h"

namespace BeanTensor::Math::Autograd {

    /**
     * Computes dx[i] = dy[i] * gelu'(x[i]) over [begin, end), 8 lanes per step.
     * The tail runs under a lane mask.  Uses the exact std::erf derivative backend.
     * @brief AVX512F range GELU backward (FP64).
     * @param dx Output gradient buffer.
     * @param x Forward input buffer.
     * @param dy Upstream gradient buffer.
     * @param begin First element computed.
     * @param end One past the last element computed.
     */
    void gelu_g_f64_range_avx512(float64_t* dx, const float64_t* x, const float64_t* dy, const size_t begin, const size_t end) {
        using BeanTensor::Math::Activations::detail::gelu_deriv_exact_lane;
        auto i = begin;
        for (; i + 8 <= end; i += 8) {
            alignas(64) float64_t buf_dx[8];
            for (auto j = size_t{0}; j < 8; ++j) {
                buf_dx[j] = dy[i + j] * gelu_deriv_exact_lane(x[i + j]);
            }
            _mm512_storeu_pd(dx + i, _mm512_load_pd(buf_dx));
        }
        if (i < end) {
            const auto mask = static_cast<__mmask8>((1u << (end - i)) - 1u);
            alignas(64) float64_t buf_dx[8] = {};
            for (auto j = size_t{0}; j < end - i; ++j) {
                buf_dx[j] = dy[i + j] * gelu_deriv_exact_lane(x[i + j]);
            }
            _mm512_mask_storeu_pd(dx + i, mask, _mm512_load_pd(buf_dx));
        }
    }
}
