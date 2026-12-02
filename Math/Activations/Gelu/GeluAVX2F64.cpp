/**
 * @file GeluAVX2F64.cpp
 * @author GreenBean
 * @brief AVX2+FMA kernel for GELU forward (fp64 only).
 * Compiled with -mavx2 -mfma -mf16c; execution is gated at runtime via
 * gelu_avx2_available().
 * @internal Split from GeluAVX2.cpp so this TU can carry -ffp-contract=off
 * (the f64 tier is bit-compared against the scalar exact-lane reference in
 * tests/gelu_tests.cpp, and FMA contraction breaks that across compilers)
 * while the fp32 kernels keep full FMA codegen in the unpinned TU. Do not
 * merge this file back into its fp32 sibling: the separate translation unit
 * IS the fix.
 * @version 0.1
 * @date 2026-12-02
 */
#include <immintrin.h>

#include "Math/Activations/Gelu/GeluKernels.h"

namespace BeanTensor::Math::Activations {

    /**
     * Computes out[i] = gelu(in[i]) over [begin, end), 4 lanes per step.  The
     * tail runs scalar.  Uses the exact std::erf backend with the same
     * saturation branches as the scalar kernel.
     * @brief AVX2 range GELU (fp64).
     * @param out Output buffer.
     * @param in Input buffer.
     * @param begin First element computed.
     * @param end One past the last element computed.
     */
    void gelu_f64_range_avx2(float64_t* out, const float64_t* in, const size_t begin, const size_t end) {
        auto i = begin;
        for (; i + 4 <= end; i += 4) {
            alignas(32) float64_t buf_out[4];
            for (auto j = size_t{0}; j < 4; ++j) {
                buf_out[j] = detail::gelu_exact_lane(in[i + j]);
            }
            _mm256_storeu_pd(out + i, _mm256_load_pd(buf_out));
        }
        for (; i < end; ++i) {
            out[i] = detail::gelu_exact_lane(in[i]);
        }
    }
}
