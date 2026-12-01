/**
 * @file DeviceStd.h
 * @author PenguCCN
 * @brief std:: facilities that MSVC marks host-only, made usable in device
 * code. Use bt_dev_std:: instead of std:: — it resolves to cuda::std under
 * nvcc and plain std elsewhere. BT_UNREACHABLE is the portable
 * unreachable-code hint.
 * @version 0.1
 * @date 2026-11-30
 */
#pragma once

#if defined(__CUDACC__)
#include <cuda/std/bit>
#include <cuda/std/cmath>
namespace bt_dev_std = cuda::std;
#else
#include <bit>
#include <cmath>
namespace bt_dev_std = std;
#endif

#if defined(_MSC_VER)
#define BT_UNREACHABLE() __assume(0)
#else
#define BT_UNREACHABLE() __builtin_unreachable()
#endif
