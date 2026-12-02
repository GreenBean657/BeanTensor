/**
 * @file GeluGAVX2F64.cpp
 * @author GreenBean
 * @brief AVX2+FMA kernel for GELU backward (fp64 only).
 * Compiled with -mavx2 -mfma -mf16c; execution is gated at runtime via
 * gelu_g_avx2_available().
 * @internal Split from GeluGAVX2.cpp so this TU can carry -ffp-contract=off
 * (the f64 tier is bit-compared against the scalar exact-lane reference in
 * tests/gelu_tests.cpp, and FMA contraction breaks that across compilers)
 * while the fp32 kernels keep full FMA codegen in the unpinned TU. Do not
 * merge this file back into its fp32 sibling: the separate translation unit
 * IS the fix.
 * @version 0.1
 * @date 2026-12-02
 */
#include <immintrin.h>

#include "Math/Autograd/GeluG/GeluGKernels.h"
#include "Math/Activations/Gelu/GeluKernels.h"

namespace BeanTensor::Math::Autograd {

    /**
     * Computes dx[i] = dy[i] * gelu'(x[i]) over [begin, end), 4 lanes per step.
     * The tail runs scalar.  Uses the exact std::erf derivative backend.
     * @brief AVX2 range GELU backward (fp64).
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
