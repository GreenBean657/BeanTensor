/**
 * @file GeluGAVX512.cpp
 * @author GreenBean
 * @brief AVX512F kernels for GELU backward (FP32).
 *
 * The SIMD path uses the A&S 7.1.26 polynomial-erf derivative evaluated lane-wise
 * with std::exp.  Vector loads/stores amortize memory traffic; the arithmetic is
 * lane-wise scalar so the result stays within the polynomial's documented
 * absolute error bound.
 * @internal
 * The FP64 kernel lives in GeluGAVX512F64.cpp, which carries the
 * no-FMA-contraction bit-parity pin this FP32 TU does not share.
 * @endinternal
 * @version 1.0.1
 * @date 2026-12-03
 */
#include <immintrin.h>

#include "Math/Autograd/GeluG/GeluGKernels.h"
#include "Math/Activations/Gelu/GeluKernels.h"
#include "Helpers/Hardware.h"

namespace BeanTensor::Math::Autograd {

    /**
     * Cached through IncludedCPUFeatures(); callers gate every AVX512 kernel on this.
     * @brief AVX512F verification, for GELU backward kernels.
     * @return True when the CPU supports AVX512F.
     */
    bool gelu_g_avx512_available() {
        return IncludedCPUFeatures().has_feature(CPUFeatureSetType_AVX512F);
    }

    /**
     * Computes dx[i] = dy[i] * gelu'(x[i]) over [begin, end), 16 lanes per step.
     * The tail runs under a lane mask.  Uses the polynomial-erf derivative backend.
     * @brief AVX512F range GELU backward (FP32).
     * @param dx Output gradient buffer.
     * @param x Forward input buffer.
     * @param dy Upstream gradient buffer.
     * @param begin First element computed.
     * @param end One past the last element computed.
     */
    void gelu_g_f32_range_avx512(float32_t* dx, const float32_t* x, const float32_t* dy, const size_t begin, const size_t end) {
        using BeanTensor::Math::Activations::detail::gelu_deriv_poly_lane;
        auto i = begin;
        for (; i + 16 <= end; i += 16) {
            alignas(64) float32_t buf_dx[16];
            for (auto j = size_t{0}; j < 16; ++j) {
                buf_dx[j] = dy[i + j] * gelu_deriv_poly_lane(x[i + j]);
            }
            _mm512_storeu_ps(dx + i, _mm512_load_ps(buf_dx));
        }
        if (i < end) {
            const auto mask = static_cast<__mmask16>((1u << (end - i)) - 1u);
            alignas(64) float32_t buf_dx[16] = {};
            for (auto j = size_t{0}; j < end - i; ++j) {
                buf_dx[j] = dy[i + j] * gelu_deriv_poly_lane(x[i + j]);
            }
            _mm512_mask_storeu_ps(dx + i, mask, _mm512_load_ps(buf_dx));
        }
    }
}
