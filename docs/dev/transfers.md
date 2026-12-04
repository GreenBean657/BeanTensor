# Device transfer internals

The user-facing contract of `Tensor::to()` is in
[`../architecture.md`](../architecture.md) § Device transfers and failure atomicity. This page holds the implementation hooks a caller never touches.

A classification hook, `BeanTensor::Tensors::detail::classify_transfer_failure`, produces a `TransferFailureClassification` with four flags: `alloc_failed_pre_change`, `copy_failed_with_temp`, `h2d_fallback_eligible`, and `fallback_meaningless`. The OOM policy consumes this hook to decide whether to propagate the error or fall back to CPU compute.

Test builds compile in a fault-injection seam (`BeanTensor::Tensors::detail::TransferFaultInjection`) that can arm alloc or copy failures deterministically. It is compiled out of production builds.

A related test-only seam on the OOM policy side, `OOMPolicy::set_compute_fallback_eligible_for_test`, lets the unit tests exercise the compute-fallback path without a real dispatcher integration; the production path derives compute-dispatcher fallback eligibility from op/device metadata.
