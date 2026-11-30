/**
 * @file MsvcIsaDefs.h
 * @author GreenBean
 * @brief MSVC compatibility shim for the GCC CPUID intrinsics and builtin
 * feature probes used by Helpers/Hardware.h. GCC ships <cpuid.h>
 * (__get_cpuid_max / __get_cpuid_count) and __builtin_cpu_supports; MSVC has
 * neither, so this header maps them onto the MSVC __cpuid/__cpuidex
 * intrinsics with identical semantics. Only the feature names Hardware.h
 * probes are implemented. On GCC/Clang the real headers are used and this
 * shim compiles to nothing.
 * @version 0.1
 * @date 2026-11-30
 */
#pragma once

#if defined(_MSC_VER) && !defined(__GNUC__)

#include <intrin.h>
#include <immintrin.h>
#include <zmmintrin.h>

#include <cstdint>
#include <cstring>

// MSVC typedefs the bf16 vector types onto the integer vectors
// (typedef __m512i __m512bh), so GCC's reinterpret_cast between them is a
// no-op here and must drop to identity - reinterpret_cast cannot convert
// between struct types. GCC needs the real cast between distinct vector types.
#define BT_SI512_TO_PBH(v) (v)
#define BT_PBH_TO_SI256(v) (v)

// GCC's scalar F16C half->float; MSVC ships only the packed _mm_cvtph_ps form,
// so the scalar conversion is staged through lane zero of the vector one.
[[nodiscard]] static __forceinline float bt_msvc_cvtsh_ss(const uint16_t h) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

#define _cvtsh_ss(h) bt_msvc_cvtsh_ss(h)

// ------------------------- cpuid.h equivalents ---------------------------
// Signature order matches GCC's <cpuid.h>: vendor string is ebx, edx, ecx.

[[nodiscard]] static __forceinline uint32_t bt_msvc_cpuid_max(const uint32_t leaf, uint32_t* const sig) noexcept {
    int regs[4] = {0, 0, 0, 0};
    __cpuid(regs, static_cast<int>(leaf));
    if (sig != nullptr) {
        sig[0] = static_cast<uint32_t>(regs[1]);
        sig[1] = static_cast<uint32_t>(regs[3]);
        sig[2] = static_cast<uint32_t>(regs[2]);
    }
    return static_cast<uint32_t>(regs[0]);
}

[[nodiscard]] static __forceinline int bt_msvc_cpuid_count(const uint32_t leaf, const uint32_t subleaf,
                                                           uint32_t* const a, uint32_t* const b,
                                                           uint32_t* const c, uint32_t* const d) noexcept {
    // A leaf past its region's maximum reports garbage on real hardware; the
    // GCC wrapper refuses it, so do the same.
    const uint32_t region = leaf & 0xF0000000u;
    if (leaf > bt_msvc_cpuid_max(region, nullptr)) {
        return 0;
    }
    int regs[4] = {0, 0, 0, 0};
    __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(subleaf));
    *a = static_cast<uint32_t>(regs[0]);
    *b = static_cast<uint32_t>(regs[1]);
    *c = static_cast<uint32_t>(regs[2]);
    *d = static_cast<uint32_t>(regs[3]);
    return 1;
}

// -------------------- __builtin_cpu_supports equivalent ------------------
// Bit layout per Intel SDM. The AVX family additionally requires the OS to
// have enabled the register state (OSXSAVE + XCR0); GCC's builtin folds the
// same check in, so the shim does too.

namespace bt_msvc_isa_detail {
    struct Cpuid1 {
        uint32_t ecx;
        uint32_t edx;
    };

    [[nodiscard]] inline Cpuid1 leaf1() noexcept {
        int regs[4] = {0, 0, 0, 0};
        __cpuidex(regs, 1, 0);
        return Cpuid1{static_cast<uint32_t>(regs[2]), static_cast<uint32_t>(regs[3])};
    }

    [[nodiscard]] inline uint32_t leaf7_ebx() noexcept {
        int regs[4] = {0, 0, 0, 0};
        __cpuidex(regs, 7, 0);
        return static_cast<uint32_t>(regs[1]);
    }

    [[nodiscard]] inline uint32_t leaf7_ecx() noexcept {
        int regs[4] = {0, 0, 0, 0};
        __cpuidex(regs, 7, 0);
        return static_cast<uint32_t>(regs[2]);
    }

    [[nodiscard]] inline uint32_t leaf7_1_eax() noexcept {
        int regs[4] = {0, 0, 0, 0};
        __cpuidex(regs, 7, 1);
        return static_cast<uint32_t>(regs[0]);
    }

    // XCR0: SSE (bit 1) + AVX (bit 2) enable 256-bit YMM state; opmask (bit 5),
    // ZMM_Hi256 (bit 6) and Hi16_ZMM (bit 7) extend that to the 512-bit tiers.
    [[nodiscard]] inline bool os_avx_enabled() noexcept {
        const auto c1 = leaf1();
        if ((c1.ecx & (1u << 27)) == 0u) {
            return false; // OSXSAVE
        }
        const auto xcr0 = static_cast<uint64_t>(_xgetbv(0));
        return (xcr0 & 0x6u) == 0x6u;
    }

    [[nodiscard]] inline bool os_avx512_enabled() noexcept {
        if (!os_avx_enabled()) {
            return false;
        }
        const auto xcr0 = static_cast<uint64_t>(_xgetbv(0));
        return (xcr0 & 0xE0u) == 0xE0u;
    }
}

[[nodiscard]] static __forceinline bool bt_msvc_cpu_supports(const char* const feature) noexcept {
    using namespace bt_msvc_isa_detail;
    if (std::strcmp(feature, "fma") == 0) {
        return os_avx_enabled() && (leaf1().ecx & (1u << 12)) != 0u;
    }
    if (std::strcmp(feature, "f16c") == 0) {
        return os_avx_enabled() && (leaf1().ecx & (1u << 29)) != 0u;
    }
    if (std::strcmp(feature, "avx") == 0) {
        return os_avx_enabled() && (leaf1().ecx & (1u << 28)) != 0u;
    }
    if (std::strcmp(feature, "avx2") == 0) {
        return os_avx_enabled() && (leaf7_ebx() & (1u << 5)) != 0u;
    }
    if (std::strcmp(feature, "avx512f") == 0) {
        return os_avx512_enabled() && (leaf7_ebx() & (1u << 16)) != 0u;
    }
    if (std::strcmp(feature, "avx512dq") == 0) {
        return os_avx512_enabled() && (leaf7_ebx() & (1u << 17)) != 0u;
    }
    if (std::strcmp(feature, "avx512bw") == 0) {
        return os_avx512_enabled() && (leaf7_ebx() & (1u << 30)) != 0u;
    }
    if (std::strcmp(feature, "avx512vnni") == 0) {
        return os_avx512_enabled() && (leaf7_ecx() & (1u << 11)) != 0u;
    }
    if (std::strcmp(feature, "avx512bf16") == 0) {
        return os_avx512_enabled() && (leaf7_1_eax() & (1u << 5)) != 0u;
    }
    if (std::strcmp(feature, "avx512fp16") == 0) {
        return os_avx512_enabled() && (leaf7_1_eax() & (1u << 23)) != 0u;
    }
    return false;
}

#define __get_cpuid_max(leaf, sig) bt_msvc_cpuid_max((leaf), (sig))
#define __get_cpuid_count(leaf, subleaf, a, b, c, d) bt_msvc_cpuid_count((leaf), (subleaf), (a), (b), (c), (d))
#define __builtin_cpu_supports(feature) bt_msvc_cpu_supports((feature))

#else

#include <cpuid.h>

#define BT_SI512_TO_PBH(v) reinterpret_cast<__m512bh>(v)
#define BT_PBH_TO_SI256(v) reinterpret_cast<__m256i>(v)

#endif
