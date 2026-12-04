/**
 * @file Loss.h
 * @author GreenBean
 * @brief Entry point for the loss free functions: mse, bce, and bce_with_logits.
 * @version 0.2.1
 * @date 2026-12-03
 */
#pragma once

namespace BeanTensor::Tensors {
    class Tensor;
}
namespace BeanTensor::Loss {
    /**
     * @brief Mean squared error loss (free function form).
     */
    [[nodiscard]] Tensors::Tensor mse(const Tensors::Tensor&, const Tensors::Tensor&);

    /**
     * @brief Binary cross-entropy (probability form, free function).
     */
    [[nodiscard]] Tensors::Tensor bce(const Tensors::Tensor&, const Tensors::Tensor&);

    /**
     * @brief Binary cross-entropy with logits (free function).
     */
    [[nodiscard]] Tensors::Tensor bce_with_logits(const Tensors::Tensor&, const Tensors::Tensor&);
}

#include "Math/Loss/Mse/Mse.h"
#include "Math/Loss/MseG/MseG.h"
#include "Math/Loss/Bce/Bce.h"
#include "Math/Loss/BceG/BceG.h"
#include "Math/Loss/BceWithLogits/BceWithLogits.h"
#include "Math/Loss/BceWithLogitsG/BceWithLogitsG.h"
