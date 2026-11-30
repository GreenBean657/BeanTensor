/**
 * @file Alloc.h
 * @author GreenBean
 * @brief Single funnel for every project CPU buffer allocation. TSAN intercepts
 * aligned_alloc and strictly enforces the C11 rule that the size must be a
 * multiple of the alignment; glibc tolerates unrounded sizes, so any raw
 * aligned_alloc(64, odd_size) aborts under TSAN before tests even start.
 * All project CPU buffers must be allocated through bt_aligned_alloc, which
 * rounds the size up to a 64-byte multiple so the C11 contract always holds.
 * Raw aligned_alloc is banned project-wide and enforced by
 * Verifications/aligned_alloc_banned.sh.
 *
 * Portability: MSVC has no C11 aligned_alloc; its _aligned_malloc carries the
 * same contract but MUST be paired with _aligned_free. Freeing therefore goes
 * through bt_aligned_free on every platform so call sites stay portable.
 * @version 0.2
 * @date 2026-11-30
 */
#pragma once

#include <cstddef>
#include <cstdlib>

#if defined(_MSC_VER)
#include <malloc.h>
#endif

/**
 * Allocate a 64-byte-aligned CPU buffer of at least `bytes` bytes.
 * @brief Allocate a 64-byte-aligned CPU buffer.
 * @param bytes Requested size in bytes. Zero is allowed: a minimum 64-byte
 * block is returned because aligned_alloc(64, 0) is implementation-defined
 * and may return nullptr, while project code treats nullptr as OutOfMemory.
 * @return Pointer to the aligned buffer, or nullptr only on allocation
 * failure. Never returns nullptr for bytes == 0.
 */
[[nodiscard]] inline void* bt_aligned_alloc(const size_t bytes) noexcept {
#if defined(_MSC_VER)
    // _aligned_malloc(size, alignment) - argument order is the reverse of the
    // C11 call, and the size need not be an alignment multiple; round anyway
    // so both funnels hand out identical layouts.
    return _aligned_malloc(((bytes + 63) / 64) * 64, 64);
#else
    return std::aligned_alloc(64, ((bytes + 63) / 64) * 64);
#endif
}

/**
 * Release a buffer from bt_aligned_alloc. nullptr is allowed.
 * @brief Free a bt_aligned_alloc buffer.
 * @param p Buffer pointer (or nullptr).
 */
inline void bt_aligned_free(void* const p) noexcept {
#if defined(_MSC_VER)
    _aligned_free(p);
#else
    std::free(p);
#endif
}
