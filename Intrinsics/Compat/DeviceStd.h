/**
 * @file DeviceStd.h
 * @author GreenBean
 * @brief Host/device-portable aliases for std facilities that are host-only
 * under MSVC. libcu++ provides __host__ __device__ constexpr overloads of
 * bit_cast and the NaN/Inf classification functions; plain MSVC std:: does
 * not, so device-visible code must resolve them through cuda::std. Every TU
 * routes through the bt_dev_std alias: CUDA builds get cuda::std, CPU and HIP
 * builds get plain std. BT_UNREACHABLE maps __builtin_unreachable to the
 * MSVC-accepted __assume(0) in both nvcc passes.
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
