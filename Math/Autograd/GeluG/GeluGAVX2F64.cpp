/**
 * @file GeluGAVX2F64.cpp
 * @author GreenBean
 * @brief AVX2+FMA kernel for GELU backward (FP64 only).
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
     * Computes dx[i] = dy[i] * gelu'(x[i]) over [begin, end), 4 lanes per step.
     * The tail runs scalar.  Uses the exact std::erf derivative backend.
     * @brief AVX2 range GELU backward (FP64).
     * @param dx Output gradient buffer.
     * @param x Forward input buffer.
     * @param dy Upstream gradient buffer.
     * @param begin First element computed.
     * @param end One past the last element computed.
     */
    void gelu_g_f64_range_avx2(float64_t* dx, const float64_t* x, const float64_t* dy, const size_t begin, const size_t end) {
        using BeanTensor::Math::Activations::detail::gelu_deriv_exact_lane;
        auto i = begin;
        for (; i + 4 <= end; i += 4) {
            alignas(32) float64_t buf_dx[4];
            for (auto j = size_t{0}; j < 4; ++j) {
                buf_dx[j] = dy[i + j] * gelu_deriv_exact_lane(x[i + j]);
            }
            _mm256_storeu_pd(dx + i, _mm256_load_pd(buf_dx));
        }
        for (; i < end; ++i) {
            dx[i] = dy[i] * gelu_deriv_exact_lane(x[i]);
        }
    }
}
