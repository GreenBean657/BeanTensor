/**
 * @file DispatchFeatures.cpp
 * @author GreenBean
 * @brief Feature gate for the CPU conversion dispatcher.
 * @internal
 * Holds no conversion code, so IncludedCPUFeatures()'s compile-time macros never
 * reach the scalar fallback in Dispatcher.cpp.
 * @endinternal
 * @version 0.1.1
 * @date 2026-12-03
 */
#include "Intrinsics/Dispatcher.h"

namespace BeanTensor::Intrinsics::detail {

    /**
     * @brief True when the feature is compiled in and reported by the CPU.
     * @param feature The feature to test.
     * @return Whether the dispatcher may take the fast path gated on this feature.
     */
    bool dispatch_has_feature(const CPUFeatureSetTypes feature) {
        return IncludedCPUFeatures().has_feature(feature);
    }
}
