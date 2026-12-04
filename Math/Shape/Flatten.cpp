/**
 * @file Flatten.cpp
 * @author GreenBean
 * @brief Metadata-only flatten: Tensor::flatten builds a rank-2 view and wires
 * a FlattenG autograd node.
 * @version 0.1.1
 * @date 2026-12-03
 */
#include <vector>

#include "Math/Autograd/FlattenG/FlattenG.h"
#include "Tensor/Tensor.h"

namespace BeanTensor::Tensors {

    /**
     * @brief Flatten to a rank-2 view.
     * The result is a {shape[0], numel / shape[0]} view over this tensor's
     * buffer, contiguous-only and sync-free.
     * @return Rank-2 tensor viewing this tensor's data.
     * @throws ErrorHandling::NotImplemented Tensor is non-contiguous.
     * @internal
     * Wires FlattenG so backward reshapes dy back to x.shape().
     * @endinternal
     */
    Tensor Tensor::flatten() const & {
        if (!this->is_contiguous) {
            throw ErrorHandling::NotImplemented();
        }
        if (this->ndim == 0) {
            throw ErrorHandling::NotImplemented();
        }
        auto new_shape = std::vector<size_t>{this->shape[0], this->numel / this->shape[0]};
        auto view = const_cast<Tensor*>(this)->reshape(new_shape);
        view.wire_node(detail::flatten_g_bridge, *this);
        return view;
    }
}
