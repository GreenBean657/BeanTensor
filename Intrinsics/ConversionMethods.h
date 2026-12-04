/**
 * @file ConversionMethods.h
 * @author GreenBean
 * @brief Conversion clamp tolerance modes shared by every dtype conversion path.
 * @version 0.1.1
 * @date 2026-12-03
 */
#pragma once
/**
 * Selects the clamp tolerance applied to conversions.
 */
enum class ConversionClampMethod {
    /**
     * Error on source Inf and on finite overflow/underflow, including NaN.
     */
    STRICT,
    /**
     * Error on finite overflow/underflow and NaN, but not on source Inf.
     */
    ALLOW_INF,
    /**
     * Clamp every overflow/underflow and keep NaN as NaN, never erroring.
     */
    PERMISSIVE,

};
