cmake_minimum_required(VERSION 4.2)

set(BEANTENSOR_BACKEND "CPU" CACHE STRING "GPU backend: CPU, CUDA, or HIP")
set_property(CACHE BEANTENSOR_BACKEND PROPERTY STRINGS CPU CUDA HIP)
option(USE_STRIX_HALO "Build with StrixHalo NPU backend" OFF)
option(BUILD_PYTHON_BINDINGS "Build the pybind11 'beantensor' Python module (requires pybind11 from pip)" OFF)

string(TOUPPER "${BEANTENSOR_BACKEND}" BEANTENSOR_BACKEND)
if (NOT BEANTENSOR_BACKEND MATCHES "^(CPU|CUDA|HIP)$")
    message(FATAL_ERROR "BEANTENSOR_BACKEND must be CPU, CUDA, or HIP (got '${BEANTENSOR_BACKEND}').")
endif()
# Cache entries from the old boolean-flag interface are inert; a stale
# USE_CUDA=ON must not look like it selected a backend.
if (DEFINED CACHE{USE_CUDA} OR DEFINED CACHE{USE_HIP})
    message(WARNING "USE_CUDA/USE_HIP were replaced by -DBEANTENSOR_BACKEND=CPU|CUDA|HIP; the cached entries are ignored.")
endif()
set(USE_CUDA OFF)
set(USE_HIP OFF)
if (BEANTENSOR_BACKEND STREQUAL "CUDA")
    set(USE_CUDA ON)
elseif (BEANTENSOR_BACKEND STREQUAL "HIP")
    set(USE_HIP ON)
endif()

if (USE_HIP AND WIN32)
    # The HIP backend hard-requires rocBLAS (find_package(rocblas REQUIRED)),
    # which AMD does not ship for Windows. Fail here, before project()
    # enables the HIP language and CMake goes hunting for a ROCm clang that
    # does not exist on this platform either.
    message(FATAL_ERROR "The HIP backend is Linux-only: it requires rocBLAS, which AMD does not ship for Windows. Build CPU-only (the default) or use -DBEANTENSOR_BACKEND=CUDA instead.")
endif()
if (NOT USE_HIP AND NOT USE_CUDA AND NOT USE_STRIX_HALO)
    message(STATUS "No GPU backend selected — building CPU-only.")
endif()

if ((USE_HIP OR USE_CUDA) AND USE_STRIX_HALO)
    message(WARNING "HIP/CUDA and StrixHalo are mutually enabled. This isn't implicitly a problem, but some CPU pathways may rely on NPU; CPU > GPU calls could be delayed from NPU memory allocation transfers.")
endif()

if (USE_STRIX_HALO)
    message(FATAL_ERROR "StrixHalo backend requested, but not implemented yet. Please disable USE_STRIX_HALO and try again.")
endif()


if (USE_CUDA)
    # CUDA device code requires nvcc >= 12.9. CUDA 13 dropped sm_70 (Volta),
    # so 13.x is only usable when 70 is absent from CMAKE_CUDA_ARCHITECTURES;
    # the default arch list below still contains 70, so a CUDA 13 user must
    # either set their own arch list or pin the 12.9 toolkit. The tradeoff on
    # 12.x: nvcc maxes out at -std=c++20 (C++23 arrived in 13.0), so CUDA TUs
    # compile as C++20 while host CXX stays C++23. Toolkit discovery is
    # standard CMake (CUDAToolkit_ROOT env / -D, then system paths).
    if (WIN32)
        # No admin rights on this machine: the toolkit is assembled from the
        # official NVIDIA redistributable zip components (nvcc, cudart, CCCL
        # headers, cuBLAS) merged into build/toolkit/cuda-12.9. The Ninja
        # generator is required — the Visual Studio generator looks for a CUDA
        # toolset that only exists when the toolkit came from the installer.
        set(BEANTENSOR_WIN_TOOLKIT "${CMAKE_SOURCE_DIR}/build/toolkit/cuda-12.9")
        if (EXISTS "${BEANTENSOR_WIN_TOOLKIT}/bin/nvcc.exe" AND NOT DEFINED CUDAToolkit_ROOT)
            set(CUDAToolkit_ROOT "${BEANTENSOR_WIN_TOOLKIT}")
        endif()
        IF ((NOT CMAKE_CUDA_COMPILER OR CMAKE_CUDA_COMPILER MATCHES "NOTFOUND") AND EXISTS "${BEANTENSOR_WIN_TOOLKIT}/bin/nvcc.exe")
            set(CMAKE_CUDA_COMPILER "${BEANTENSOR_WIN_TOOLKIT}/bin/nvcc.exe" CACHE FILEPATH "CUDA compiler" FORCE)
        ENDIF()
    else()
        # nvcc 12.9 only supports host GCC <= 14, but this system defaults to GCC
        # 15, whose libstdc++ headers nvcc's frontend cannot parse. Pin g++-13 as
        # the CUDA host compiler when it is installed.
        if (EXISTS "/usr/bin/g++-13" AND NOT DEFINED CMAKE_CUDA_HOST_COMPILER)
            set(CMAKE_CUDA_HOST_COMPILER "/usr/bin/g++-13")
        endif()
    endif()
    # glibc >= 2.41 declares C23 math functions (cospi/sinpi/rsqrt + f variants)
    # with noexcept, colliding with CUDA 12.9's crt/math_functions.h. The fix is
    # a one-line-per-function patch adding noexcept(true) to those 6 declarations
    # in the toolkit header (documented in the project build notes); -U_GNU_SOURCE is NOT a
    # viable workaround — it breaks libstdc++'s own headers.
    # Default arch list (Volta + Turing + Ampere). The guard must run BEFORE
    # project(... LANGUAGES CUDA): enabling CUDA auto-populates
    # CMAKE_CUDA_ARCHITECTURES (CUDAARCHS env, then GPU detection, then a
    # toolkit fallback), so a NOT DEFINED check after project() would see the
    # auto-detected value and the project default would never apply.
    if (NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 70 75 86)
    endif()
    project(BeanTensorV5 VERSION 1.0.0 LANGUAGES CXX CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    if (CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.9)
        message(FATAL_ERROR "CUDA backend requires nvcc >= 12.9 (found ${CMAKE_CUDA_COMPILER_VERSION}). Install the CUDA 12.9 toolkit or build with -DBEANTENSOR_BACKEND=CPU.")
    endif()
    if (CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.0 AND "70" IN_LIST CMAKE_CUDA_ARCHITECTURES)
        message(FATAL_ERROR "CUDA 13 dropped sm_70 (Volta) support and CMAKE_CUDA_ARCHITECTURES requests 70 (found nvcc ${CMAKE_CUDA_COMPILER_VERSION}). Remove 70 from CMAKE_CUDA_ARCHITECTURES or pin the CUDA 12.9 toolkit.")
    endif()
elseif (USE_HIP)
    project(BeanTensorV5 VERSION 1.0.0 LANGUAGES CXX HIP)
    # HIP TUs otherwise compile at ROCm clang's default (gnu++17); shared
    # headers use std::bit_cast (C++20) and constexpr std::isnan (C++23).
    set(CMAKE_HIP_STANDARD 23)
    set(CMAKE_HIP_STANDARD_REQUIRED ON)
else()
    project(BeanTensorV5 VERSION 1.0.0 LANGUAGES CXX)
endif()

# A bare configure (no -DCMAKE_BUILD_TYPE) on a single-config generator gets
# no optimization flags and live asserts; default it to Release so building
# the library without flags is never silently unoptimized. Multi-config
# generators pick the config at build time and are left alone.
if (NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Route Git to the repo-managed hooks directory so the pre-push gate is active
# in every configured clone.
find_package(Git QUIET)
if(Git_FOUND)
    execute_process(
            COMMAND "${GIT_EXECUTABLE}" config core.hooksPath hooks
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
            OUTPUT_QUIET ERROR_QUIET
    )
endif()

include(CTest)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# [[nodiscard]] cannot be violated. MSVC's equivalent of -Werror=unused-result
# is /we4834; /bigobj absorbs the template-heavy TUs (GEMM, BatchNorm) and
# NOMINMAX keeps windows.h's min/max macros out of the numeric_limits code.
if (MSVC)
    add_compile_options(
            $<$<COMPILE_LANGUAGE:CXX>:/we4834>
            $<$<COMPILE_LANGUAGE:CXX>:/bigobj>
            $<$<COMPILE_LANGUAGE:CXX>:/DNOMINMAX>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/we4834>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/DNOMINMAX>
    )
else()
    add_compile_options(
            $<$<OR:$<COMPILE_LANGUAGE:CXX>,$<COMPILE_LANGUAGE:HIP>>:-Werror=unused-result>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Werror=unused-result>
    )
endif()

# Errors on all basic "warnings" - my code standard is C++ code standard, not whatever I type and then hoping it works.
# (GCC/Clang only: the MSVC equivalents either don't exist or are blanket /WX,
# which the CUDA host pass cannot survive; /we4834 above keeps the nodiscard rule.)
if (NOT MSVC)
set(BEANTENSOR_WERROR_FLAGS
        -Werror=uninitialized
        -Werror=return-type
        -Werror=strict-aliasing
        -Werror=delete-non-virtual-dtor
        -Werror=non-virtual-dtor
        -Werror=implicit-fallthrough
        -Werror=sign-conversion
        -Werror=float-equal
        -Werror=double-promotion
        -Werror=old-style-cast
        -Werror=unused-variable
        -Werror=unused-parameter
        -Werror=unused-but-set-variable
        -Werror=format=2
        -Werror=reorder
)
# -Werror=maybe-uninitialized is GNU-only so let's make it be that.
set(BEANTENSOR_WERROR_FLAGS_GNU ${BEANTENSOR_WERROR_FLAGS} -Werror=maybe-uninitialized -Werror=sequence-point)
set(BEANTENSOR_WERROR_FLAGS_CLANG ${BEANTENSOR_WERROR_FLAGS} -Werror=unsequenced)
if (USE_CUDA)
    set(BEANTENSOR_WERROR_FLAGS_CUDA "")
    foreach (flag IN LISTS BEANTENSOR_WERROR_FLAGS_GNU)
        # nvcc my beloved! - it is rewriting brace-inits into C-style casts during compilation.
        # This triggers the old-style-cast error. Must disable when CUDA touches a file.
        if (NOT flag STREQUAL "-Werror=old-style-cast")
            list(APPEND BEANTENSOR_WERROR_FLAGS_CUDA "-Xcompiler=${flag}")
        endif ()
    endforeach ()
endif ()
add_compile_options(
        "$<$<COMPILE_LANG_AND_ID:CXX,GNU>:${BEANTENSOR_WERROR_FLAGS_GNU}>"
        "$<$<COMPILE_LANG_AND_ID:CXX,Clang>:${BEANTENSOR_WERROR_FLAGS_CLANG}>"
        "$<$<COMPILE_LANG_AND_ID:HIP,Clang>:${BEANTENSOR_WERROR_FLAGS_CLANG}>"
        "$<$<COMPILE_LANGUAGE:CUDA>:${BEANTENSOR_WERROR_FLAGS_CUDA}>"
)
endif()

# ISA flag translation. The per-file kernel TUs carry their ISA in the flags;
# MSVC has no -m<isa> switches, so the same tiers map to /arch:<level> plus the
# ISA availability macros GCC would define (the sources test them in #if
# defined() guards, and Hardware.h's runtime probes stay in lockstep).
if (MSVC)
    set(BT_ISA_AVX2 "/arch:AVX2;/D__AVX2__;/D__AVX__;/D__F16C__")
    set(BT_ISA_AVX2_FMA "/arch:AVX2;/D__AVX2__;/D__AVX__;/D__F16C__;/D__FMA__")
    set(BT_ISA_AVX512 "/arch:AVX512;/D__AVX512F__;/D__AVX512DQ__;/D__AVX2__;/D__AVX__;/D__F16C__;/D__FMA__")
    set(BT_ISA_AVX512_BF16 "/arch:AVX512;/D__AVX512F__;/D__AVX512DQ__;/D__AVX512BF16__;/D__AVX2__;/D__AVX__;/D__F16C__;/D__FMA__")
    set(BT_ISA_AVX512_EW "/arch:AVX512;/D__AVX512F__;/D__AVX512BW__;/D__AVX512BF16__;/D__AVX512DQ__;/D__AVX2__;/D__AVX__;/D__F16C__;/D__FMA__")
    set(BT_ISA_AVX512_FULL "/arch:AVX512;/D__AVX512F__;/D__AVX512BW__;/D__AVX512BF16__;/D__AVX512DQ__;/D__AVX512VNNI__;/D__AVX2__;/D__AVX__;/D__F16C__;/D__FMA__")
    set(BT_ISA_AVX512_DISPATCH "${BT_ISA_AVX512_FULL}")
    set(BT_FP_CONTRACT_OFF "/fp:strict")
    set(BT_O2 "/O2")
    set(BT_O3 "/Ox")
else()
    set(BT_ISA_AVX2 "-mavx2;-mf16c")
    set(BT_ISA_AVX2_FMA "-mavx2;-mfma;-mf16c")
    set(BT_ISA_AVX512 "-mavx512f;-mavx512dq;-mf16c")
    set(BT_ISA_AVX512_BF16 "-mavx512f;-mavx512bf16;-mavx512dq;-mf16c")
    set(BT_ISA_AVX512_EW "-mavx512f;-mavx512bw;-mavx512bf16;-mavx512dq;-mf16c")
    set(BT_ISA_AVX512_FULL "-mavx512f;-mavx512bw;-mavx512bf16;-mavx512dq;-mavx512vnni;-mf16c")
    set(BT_ISA_AVX512_DISPATCH "-mavx512f;-mavx512bw;-mavx512bf16;-mavx512dq;-mavx512vnni;-mavx2;-mfma;-mf16c")
    set(BT_FP_CONTRACT_OFF "-ffp-contract=off")
    set(BT_O2 "-O2")
    set(BT_O3 "-O3")
endif()

if (USE_HIP)
    message(STATUS "Backend: HIP/ROCm")
    list(APPEND CMAKE_PREFIX_PATH /opt/rocm)
    find_package(hip REQUIRED)
    find_package(rocblas REQUIRED)
elseif(USE_CUDA)
    message(STATUS "Backend: CUDA")
    find_package(CUDAToolkit REQUIRED)
    # nvcc 12.9 is pinned to g++-13 as host compiler, so CMake records gcc-13's
    # libstdc++ dir in the CUDA implicit link directories. That libstdc++
    # predates __cxa_call_terminate (emitted by the system g++ 15 compiling our
    # C++23 TUs), and the implicit -L makes the linker pick it over the system
    # one. Search the CXX compiler's own libstdc++ dir first.
    # (GNU/Linux only: MSVC links its own runtime and records no such paths.)
    if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    execute_process(
            COMMAND ${CMAKE_CXX_COMPILER} -print-file-name=libstdc++.so
            OUTPUT_VARIABLE BEANTENSOR_CXX_LIBSTDCXX_PATH
            OUTPUT_STRIP_TRAILING_WHITESPACE
            COMMAND_ERROR_IS_FATAL ANY
    )
    get_filename_component(BEANTENSOR_CXX_LIBSTDCXX_DIR "${BEANTENSOR_CXX_LIBSTDCXX_PATH}" DIRECTORY)
    add_link_options("-L${BEANTENSOR_CXX_LIBSTDCXX_DIR}")
    endif()
endif()

if (USE_STRIX_HALO)
    message(STATUS "Backend: StrixHaloNPU")
    message(FATAL_ERROR "NotImplementedError")
endif()

set(CORE_SOURCES
        Helpers/CPUThreading.h
        Helpers/Hardware.h
        Intrinsics/ConversionMethods.h
        Intrinsics/Native/DTypeConversions.h
        Intrinsics/Shared/SharedIntrinsics.h
        Intrinsics/AVX2/DTypeConversions.h
        Intrinsics/AVX2/DTypeConversions.cpp
        Intrinsics/AVX512/DTypeConversions.h
        Intrinsics/AVX512/DTypeConversions.cpp
        Intrinsics/Dispatcher.h
        Intrinsics/Dispatcher.cpp
        Intrinsics/DispatchFeatures.cpp
        Tensor/DTypes.h
        Tensor/Tensor.h
        Tensor/Tensor.cpp
        Math/Elementwise/Elementwise.h
        Math/Elementwise/Elementwise.hpp
        Math/Elementwise/ElementwiseShared.h
        Math/Elementwise/ElementwiseCudaShared.h
        Math/Elementwise/ElementwiseHipShared.h
        Math/Elementwise/ElementwiseCPU.cpp
        Math/Elementwise/ElementwiseKernels.h
        Math/Elementwise/ElementwiseAVX2.cpp
        Math/Elementwise/ElementwiseAVX512.cpp
        Math/LinearAlgebra/MatMul/Matmul.h
        Math/LinearAlgebra/MatMul/Matmul.hpp
        Math/LinearAlgebra/MatMul/MatmulCPU.cpp
        Math/LinearAlgebra/MatMul/GemmKernels.h
        Math/LinearAlgebra/MatMul/GemmAVX2.cpp
        Math/LinearAlgebra/MatMul/GemmAVX512.cpp
        Math/Reductions/Reductions.h
        Math/Optimization/Optimization.h
        Math/Optimization/SgdUpdate/SgdUpdate.h
        Math/Optimization/SgdUpdate/SgdUpdate.hpp
        Math/Optimization/SgdUpdate/SgdUpdateKernels.h
        Math/Optimization/SgdUpdate/SgdUpdateCPU.cpp
        Math/Optimization/SgdUpdate/SgdUpdateAVX2.cpp
        Math/Optimization/SgdUpdate/SgdUpdateAVX512.cpp
        Math/Optimization/Adam/Adam.h
        Math/Optimization/Adam/Adam.hpp
        Math/Optimization/Adam/AdamCPU.cpp
        Math/Loss/Loss.h
        Math/Loss/Loss.cpp
        Math/Loss/LossShared.h
        Math/Loss/LossCudaShared.h
        Math/Loss/LossHipShared.h
        Math/Dropout/Dropout.h
        Math/Dropout/DropoutShared.h
        Math/Dropout/DropoutCudaShared.h
        Math/Dropout/DropoutHipShared.h
        Math/Dropout/DropoutCPU.cpp
        Math/Dropout/DropoutKernels.h
        Math/Loss/Mse/Mse.h
        Math/Loss/Mse/Mse.hpp
        Math/Loss/Mse/MseCPU.cpp
        Math/Loss/MseG/MseG.h
        Math/Loss/MseG/MseG.hpp
        Math/Loss/MseG/MseGCPU.cpp
        Math/Loss/Bce/Bce.h
        Math/Loss/Bce/Bce.hpp
        Math/Loss/Bce/BceCPU.cpp
        Math/Loss/BceG/BceG.h
        Math/Loss/BceG/BceG.hpp
        Math/Loss/BceG/BceGCPU.cpp
        Math/Loss/BceWithLogits/BceWithLogits.h
        Math/Loss/BceWithLogits/BceWithLogits.hpp
        Math/Loss/BceWithLogits/BceWithLogitsCPU.cpp
        Math/Loss/BceWithLogitsG/BceWithLogitsG.h
        Math/Loss/BceWithLogitsG/BceWithLogitsG.hpp
        Math/Loss/BceWithLogitsG/BceWithLogitsGCPU.cpp
        Math/Reductions/Sum/Sum.h
        Math/Reductions/Sum/Sum.hpp
        Math/Reductions/Sum/SumKernels.h
        Math/Reductions/Sum/SumCPU.cpp
        Math/Reductions/Sum/SumAVX2.cpp
        Math/Reductions/Sum/SumAVX512.cpp
        Math/Reductions/Argmax/Argmax.h
        Math/Reductions/Argmax/Argmax.hpp
        Math/Reductions/Argmax/ArgmaxCPU.cpp
        Math/Reductions/Mean/Mean.h
        Math/Reductions/Mean/Mean.hpp
        Math/Reductions/Mean/MeanCPU.cpp
        Math/Normalization/BatchNorm/BatchNorm.h
        Math/Normalization/BatchNorm/BatchNormShared.h
        Math/Normalization/BatchNorm/BatchNorm.hpp
        Math/Normalization/BatchNorm/BatchNormCPU.cpp
        Math/Reductions/Min/Min.h
        Math/Reductions/Min/Min.hpp
        Math/Reductions/Min/MinCPU.cpp
        Math/Reductions/Max/Max.h
        Math/Reductions/Max/Max.hpp
        Math/Reductions/Max/MaxCPU.cpp
        Math/Compare/Compare.h
        Math/Compare/Equal/Equal.h
        Math/Compare/Equal/Equal.hpp
        Math/Compare/Equal/EqualCPU.cpp
        Math/Shape/Reshape.cpp
        Math/Shape/Flatten.cpp
        Math/Spatial/Spatial.h
        Math/Spatial/SpatialShared.h
        Math/Spatial/MaxPool2d/MaxPool2d.h
        Math/Spatial/MaxPool2d/MaxPool2d.hpp
        Math/Spatial/MaxPool2d/MaxPool2dKernels.h
        Math/Spatial/MaxPool2d/MaxPool2dCPU.cpp
        Math/Spatial/MaxPool2d/MaxPool2dAVX2.cpp
        Math/Spatial/MaxPool2d/MaxPool2dAVX512.cpp
        Math/Spatial/AvgPool2d/AvgPool2d.h
        Math/Spatial/AvgPool2d/AvgPool2d.hpp
        Math/Spatial/AvgPool2d/AvgPool2dKernels.h
        Math/Spatial/AvgPool2d/AvgPool2dCPU.cpp
        Math/Spatial/AvgPool2d/AvgPool2dAVX2.cpp
        Math/Spatial/AvgPool2d/AvgPool2dAVX512.cpp
        Math/Autograd/AvgPool2dG/AvgPool2dG.h
        Math/Autograd/AvgPool2dG/AvgPool2dGCPU.cpp
        Math/Autograd/IndexingG/IndexingG.h
        Math/Autograd/IndexingG/IndexingG.hpp
        Math/Autograd/IndexingG/IndexingGShared.h
        Math/Autograd/IndexingG/IndexingGCPU.cpp
        Math/Autograd/IndexingG/IndexingGCUDA.cu
        Math/Autograd/IndexingG/IndexingGHIP.cpp
        Math/Shape/Indexing/Indexing.h
        Math/Shape/Indexing/Indexing.hpp
        Math/Shape/Indexing/IndexingShared.h
        Math/Shape/Indexing/IndexingCPU.cpp
        Math/Shape/Slice.cpp
        Math/Reductions/ReductionsShared.h
        Math/Reductions/ReductionsCudaShared.h
        Math/Reductions/ReductionsHipShared.h
        Math/Optimization/OptimizationShared.h
        Math/Optimization/OptimizationCudaShared.h
        Math/Optimization/OptimizationHipShared.h
        Math/Optimization/GradScaler/GradScaler.h
        Math/Optimization/GradScaler/GradScaler.cpp
        Math/LinearAlgebra/LinearAlgebra.h
        Math/Activations/Activations.h
        Math/LinearAlgebra/BiasAdd/BiasAdd.h
        Math/LinearAlgebra/BiasAdd/BiasAdd.hpp
        Math/LinearAlgebra/BiasAdd/BiasAddKernels.h
        Math/LinearAlgebra/BiasAdd/BiasAddCPU.cpp
        Math/LinearAlgebra/BiasAdd/BiasAddAVX2.cpp
        Math/LinearAlgebra/BiasAdd/BiasAddAVX512.cpp
        Math/Activations/Relu/Relu.h
        Math/Activations/Relu/Relu.hpp
        Math/Activations/Relu/ReluKernels.h
        Math/Activations/Relu/ReluCPU.cpp
        Math/Activations/Relu/ReluAVX2.cpp
        Math/Activations/Relu/ReluAVX512.cpp
        Math/Activations/Gelu/Gelu.h
        Math/Activations/Gelu/Gelu.hpp
        Math/Activations/Gelu/GeluKernels.h
        Math/Activations/Gelu/GeluCPU.cpp
        Math/Activations/Gelu/GeluAVX2.cpp
        Math/Activations/Gelu/GeluAVX512.cpp
        Math/Activations/Gelu/GeluAVX2F64.cpp
        Math/Activations/Gelu/GeluAVX512F64.cpp
        Math/Activations/SoftmaxCE/SoftmaxCE.h
        Math/Activations/SoftmaxCE/SoftmaxCE.hpp
        Math/Activations/SoftmaxCE/SoftmaxCECPU.cpp
        Math/Activations/Softmax/Softmax.h
        Math/Activations/Softmax/Softmax.hpp
        Math/Activations/Softmax/SoftmaxShared.h
        Math/Activations/Softmax/SoftmaxCudaShared.h
        Math/Activations/Softmax/SoftmaxHipShared.h
        Math/Activations/Softmax/SoftmaxKernels.h
        Math/Activations/Softmax/SoftmaxCPU.cpp
        Math/Activations/Softmax/SoftmaxAVX2.cpp
        Math/Activations/Softmax/SoftmaxAVX512.cpp
        Math/LinearAlgebra/LinearAlgebraShared.h
        Math/LinearAlgebra/LinearAlgebraCudaShared.h
        Math/LinearAlgebra/LinearAlgebraHipShared.h
        Math/Activations/ActivationsShared.h
        Math/Activations/ActivationsCudaShared.h
        Math/Activations/ActivationsHipShared.h
        Math/Autograd/Autograd.h
        Math/Autograd/GradAcc/GradAcc.h
        Math/Autograd/GradAcc/GradAcc.hpp
        Math/Autograd/GradAcc/GradAccKernels.h
        Math/Autograd/GradAcc/GradAccCPU.cpp
        Math/Autograd/GradAcc/GradAccAVX2.cpp
        Math/Autograd/GradAcc/GradAccAVX512.cpp
        Math/Autograd/ReluG/ReluG.h
        Math/Autograd/ReluG/ReluG.hpp
        Math/Autograd/ReluG/ReluGKernels.h
        Math/Autograd/ReluG/ReluGCPU.cpp
        Math/Autograd/ReluG/ReluGAVX2.cpp
        Math/Autograd/ReluG/ReluGAVX512.cpp
        Math/Autograd/GeluG/GeluG.h
        Math/Autograd/GeluG/GeluG.hpp
        Math/Autograd/GeluG/GeluGKernels.h
        Math/Autograd/GeluG/GeluGCPU.cpp
        Math/Autograd/GeluG/GeluGAVX2.cpp
        Math/Autograd/GeluG/GeluGAVX512.cpp
        Math/Autograd/GeluG/GeluGAVX2F64.cpp
        Math/Autograd/GeluG/GeluGAVX512F64.cpp
        Math/Autograd/SigmoidG/SigmoidG.h
        Math/Autograd/SigmoidG/SigmoidGCPU.cpp
        Math/Autograd/TanhG/TanhG.h
        Math/Autograd/TanhG/TanhGCPU.cpp
        Math/Autograd/FlattenG/FlattenG.h
        Math/Autograd/FlattenG/FlattenG.cpp
        Math/Autograd/BiasAddG/BiasAddG.h
        Math/Autograd/BiasAddG/BiasAddG.hpp
        Math/Autograd/BiasAddG/BiasAddGKernels.h
        Math/Autograd/BiasAddG/BiasAddGCPU.cpp
        Math/Autograd/BiasAddG/BiasAddGAVX2.cpp
        Math/Autograd/BiasAddG/BiasAddGAVX512.cpp
        Math/Autograd/SoftmaxCEG/SoftmaxCEG.h
        Math/Autograd/SoftmaxCEG/SoftmaxCEG.hpp
        Math/Autograd/SoftmaxCEG/SoftmaxCEGCPU.cpp
        Math/Autograd/SoftmaxG/SoftmaxG.h
        Math/Autograd/SoftmaxG/SoftmaxG.hpp
        Math/Autograd/SoftmaxG/SoftmaxGCPU.cpp
        Math/Autograd/TransposeLast2/TransposeLast2.h
        Math/Autograd/TransposeLast2/TransposeLast2.hpp
        Math/Autograd/TransposeLast2/TransposeLast2CPU.cpp
        Math/Autograd/GemmG/GemmG.h
        Math/Autograd/GemmG/GemmGCPU.cpp
        Math/Autograd/SumG/SumG.h
        Math/Autograd/SumG/SumGCPU.cpp
        Math/Autograd/MeanG/MeanG.h
        Math/Autograd/MeanG/MeanGCPU.cpp
        Math/Autograd/BatchNormG/BatchNormG.h
        Math/Autograd/BatchNormG/BatchNormGShared.h
        Math/Autograd/BatchNormG/BatchNormGCPU.cpp
        Math/Autograd/Backward.cpp
        Math/Autograd/GradDType.h
        Math/Autograd/AutogradShared.h
        Math/Autograd/AutogradCudaShared.h
        Math/Autograd/AutogradHipShared.h
        Math/Autograd/ElementwiseG/ElementwiseG.h
        Math/Autograd/ElementwiseG/ElementwiseG.hpp
        Math/Autograd/ElementwiseG/ElementwiseGShared.h
        Math/Autograd/ElementwiseG/ElementwiseGCPU.cpp
        Math/Autograd/ElementwiseG/ElementwiseGHIP.cpp
        Math/Autograd/ElementwiseG/ElementwiseGCUDA.cu
        Math/Convolution/Convolution.h
        Math/Convolution/ConvolutionShared.h
        Math/Convolution/ConvolutionCudaShared.h
        Math/Convolution/ConvolutionHipShared.h
        Math/Convolution/Convolution.cpp
        Math/Convolution/Im2Col/Op.h
        Math/Convolution/Im2Col/OpCPU.cpp
        Math/Convolution/Col2Im/Op.h
        Math/Convolution/Col2Im/OpCPU.cpp
        Math/Convolution/Conv2d/Op.h
        Math/Convolution/Conv2d/OpCPU.cpp
        Math/Convolution/Conv2dG.h
        Math/Convolution/Conv2dGCPU.cpp
        Module/Conv2d.h
        Module/Conv2d.cpp
        Random/Generator.h
        Module/Module.h
        Module/ModuleStream.h
        Module/Module.cpp
        Module/Linear.h
        Module/Linear.cpp
        Module/WeightInit.h
        Module/BatchNorm.h
        Module/BatchNorm.cpp
        Module/Relu.h
        Module/Relu.cpp
        Module/Dropout.h
        Module/Dropout.cpp
        Module/Sigmoid.h
        Module/Sigmoid.cpp
        Module/Tanh.h
        Module/Tanh.cpp
        Module/Gelu.h
        Module/Gelu.cpp
        Module/Softmax.h
        Module/Softmax.cpp
        Module/MaxPool2d.h
        Module/MaxPool2d.cpp
        Module/AvgPool2d.h
        Module/AvgPool2d.cpp
        Module/Flatten.h
        Module/Flatten.cpp
        Module/Sequential.h
        Module/Sequential.cpp
        Data/DataLoader.h
        Data/DataLoader.cpp
        Data/Csv.h
        Data/Csv.cpp
        Helpers/Bits.h
        Helpers/Dashboard/Dashboard.h
        Helpers/Dashboard/Dashboard.cpp
        Helpers/KernelTune.h
        Helpers/KernelTune.cpp
        Helpers/OOMPolicy.h
        Helpers/OOMPolicy.cpp
        Metrics/Metrics.h
        Metrics/Metrics.cpp
        Module/ModuleSpec.h
        Serialization/Serialization.h
        Serialization/Serialization.cpp
        Serialization/Lz77.h
        Serialization/Lz77.cpp
)

# AVX512/AVX2 conversion kernels are always compiled with AVX512/AVX2 codegen
# (per-file, so other TUs are unaffected); execution is gated at runtime via
# IncludedCPUFeatures() so CPUs lacking AVX512BF16/AVX2 take the scalar fallback.
# The HIP variant of these flags is applied in the USE_HIP block below.

# Batch normalization pins its arithmetic order for cross-backend bit parity
# (Math/Normalization/BatchNorm/BatchNormShared.h, and the backward formulas
# in Math/Autograd/BatchNormG/BatchNormGShared.h): the pinned steps must never
# be FMA-contracted. GCC defaults to -ffp-contract=fast at -O2 and nvcc defaults
# to -fmad=true, so the pin is enforced per translation unit, not by convention —
# the CPU forward AND backward TUs both carry -ffp-contract=off (the backward
# instantiates dx_element/eval_dx_element from BatchNormGShared.h).
# The HIP backend sources for batch normalization must carry -ffp-contract=off
# inside the SAME COMPILE_OPTIONS entry as their --offload-arch=native property
# (the clobber rule documented in the USE_HIP block), and the batch-norm CPU TUs
# must never join the HIP-language list.
set_source_files_properties(Math/Normalization/BatchNorm/BatchNormCPU.cpp
        Math/Autograd/BatchNormG/BatchNormGCPU.cpp
        PROPERTIES COMPILE_OPTIONS "${BT_FP_CONTRACT_OFF}")
set_source_files_properties(Math/Normalization/BatchNorm/BatchNormCUDA.cu
        Math/Autograd/BatchNormG/BatchNormGCUDA.cu
        PROPERTIES COMPILE_OPTIONS "-fmad=false")
if (USE_HIP)
    # Same pin for the HIP twins, in the SAME entry as --offload-arch=native
    # (the clobber rule above). Set here rather than in the USE_HIP flag
    # blocks so the pin can never be separated from the arch flag.
    set_source_files_properties(Math/Normalization/BatchNorm/BatchNormHIP.cpp
            Math/Autograd/BatchNormG/BatchNormGHIP.cpp
            PROPERTIES COMPILE_OPTIONS "--offload-arch=native;${BT_FP_CONTRACT_OFF}")
endif()

if (USE_CUDA)
    list(APPEND CORE_SOURCES
            Tensor/Ops/TensorOps.cu
            Math/Elementwise/ElementwiseCUDA.cu
            Math/LinearAlgebra/MatMul/MatmulCUDA.cu
            Math/Optimization/SgdUpdate/SgdUpdateCUDA.cu
            Math/Optimization/Adam/AdamCUDA.cu
            Math/Optimization/GradScaler/GradScalerCUDA.cu
            Math/Loss/Mse/MseCUDA.cu
            Math/Loss/MseG/MseGCUDA.cu
            Math/Loss/Bce/BceCUDA.cu
            Math/Loss/BceG/BceGCUDA.cu
            Math/Loss/BceWithLogits/BceWithLogitsCUDA.cu
            Math/Loss/BceWithLogitsG/BceWithLogitsGCUDA.cu
            Math/Dropout/DropoutCUDA.cu
            Math/Reductions/Sum/SumCUDA.cu
            Math/Reductions/Mean/MeanCUDA.cu
            Math/Normalization/BatchNorm/BatchNormCUDA.cu
            Math/Reductions/Argmax/ArgmaxCUDA.cu
            Math/Reductions/Min/MinCUDA.cu
            Math/Reductions/Max/MaxCUDA.cu
            Math/Compare/Equal/EqualCUDA.cu
            Math/LinearAlgebra/BiasAdd/BiasAddCUDA.cu
            Math/Activations/Relu/ReluCUDA.cu
            Math/Activations/Gelu/GeluCUDA.cu
            Math/Activations/SoftmaxCE/SoftmaxCECUDA.cu
            Math/Activations/Softmax/SoftmaxCUDA.cu
            Math/Spatial/MaxPool2d/MaxPool2dCUDA.cu
            Math/Spatial/AvgPool2d/AvgPool2dCUDA.cu
            Math/Spatial/SpatialCudaShared.h
            Math/Autograd/GradAcc/GradAccCUDA.cu
            Math/Autograd/ReluG/ReluGCUDA.cu
            Math/Autograd/GeluG/GeluGCUDA.cu
            Math/Autograd/BiasAddG/BiasAddGCUDA.cu
            Math/Autograd/SoftmaxCEG/SoftmaxCEGCUDA.cu
            Math/Autograd/SoftmaxG/SoftmaxGCUDA.cu
            Math/Autograd/TransposeLast2/TransposeLast2CUDA.cu
            Math/Autograd/ElementwiseG/ElementwiseGCUDA.cu
            Math/Autograd/BatchNormG/BatchNormGCUDA.cu
            Math/Autograd/IndexingG/IndexingGCUDA.cu
            Math/Shape/Indexing/IndexingCUDA.cu
            Math/Convolution/Im2Col/OpCUDA.cu
            Math/Convolution/Col2Im/OpCUDA.cu
            Math/Convolution/Conv2d/OpCUDA.cu
            Math/Convolution/Conv2dGCUDA.cu
    )
elseif (USE_HIP)
    list(APPEND CORE_SOURCES
            Tensor/Ops/TensorOps.cpp
            Math/Elementwise/ElementwiseHIP.cpp
            Math/LinearAlgebra/MatMul/MatmulHIP.cpp
            Math/Optimization/SgdUpdate/SgdUpdateHIP.cpp
            Math/Optimization/Adam/AdamHIP.cpp
            Math/Optimization/GradScaler/GradScalerHIP.cpp
            Math/Loss/Mse/MseHIP.cpp
            Math/Loss/MseG/MseGHIP.cpp
            Math/Loss/Bce/BceHIP.cpp
            Math/Loss/BceG/BceGHIP.cpp
            Math/Loss/BceWithLogits/BceWithLogitsHIP.cpp
            Math/Loss/BceWithLogitsG/BceWithLogitsGHIP.cpp
            Math/Dropout/DropoutHIP.cpp
            Math/Reductions/Sum/SumHIP.cpp
            Math/Reductions/Argmax/ArgmaxHIP.cpp
            Math/Reductions/Mean/MeanHIP.cpp
            Math/Reductions/Min/MinHIP.cpp
            Math/Reductions/Max/MaxHIP.cpp
            Math/Compare/Equal/EqualHIP.cpp
            Math/LinearAlgebra/BiasAdd/BiasAddHIP.cpp
            Math/Activations/Relu/ReluHIP.cpp
            Math/Activations/Gelu/GeluHIP.cpp
            Math/Activations/SoftmaxCE/SoftmaxCEHIP.cpp
            Math/Activations/Softmax/SoftmaxHIP.cpp
            Math/Spatial/MaxPool2d/MaxPool2dHIP.cpp
            Math/Spatial/AvgPool2d/AvgPool2dHIP.cpp
            Math/Spatial/SpatialHipShared.h
            Math/Autograd/GradAcc/GradAccHIP.cpp
            Math/Autograd/ReluG/ReluGHIP.cpp
            Math/Autograd/GeluG/GeluGHIP.cpp
            Math/Autograd/BiasAddG/BiasAddGHIP.cpp
            Math/Autograd/SoftmaxCEG/SoftmaxCEGHIP.cpp
            Math/Autograd/SoftmaxG/SoftmaxGHIP.cpp
            Math/Autograd/TransposeLast2/TransposeLast2HIP.cpp
            Math/Autograd/ElementwiseG/ElementwiseGHIP.cpp
            Math/Autograd/IndexingG/IndexingGHIP.cpp
            Math/Shape/Indexing/IndexingHIP.cpp
            Math/Convolution/Im2Col/OpHIP.cpp
            Math/Convolution/Col2Im/OpHIP.cpp
            Math/Convolution/Conv2d/OpHIP.cpp
            Math/Convolution/Conv2dGHIP.cpp
            Math/Normalization/BatchNorm/BatchNormHIP.cpp
            Math/Autograd/BatchNormG/BatchNormGHIP.cpp
    )
elseif(USE_STRIX_HALO)
    message(FATAL_ERROR "Not yet added (Strix Halo), so must abort.")
endif()

add_library(BeanTensorV5Core STATIC ${CORE_SOURCES})
# The pool calls pthread_get/setaffinity_np directly; glibc >= 2.34 folds
# pthreads into libc so a missing link goes unnoticed locally, but older
# glibc (e.g. manylinux_2_28 wheel builds) keeps a separate libpthread.
find_package(Threads REQUIRED)
target_link_libraries(BeanTensorV5Core PUBLIC Threads::Threads)
if(USE_CUDA)
    target_compile_definitions(BeanTensorV5Core PRIVATE USE_CUDA)
    # nvcc 12.x supports at most -std=c++20; pin it explicitly.
    # -Wno-error=float-equal must come after the -Werror flags: nvcc passes
    # toolkit headers as plain -I (not -isystem), so cuda_bf16.hpp's float
    # comparisons would otherwise trip the project's -Werror=float-equal.
    # float-equal stays an error everywhere except CUDA host passes.
    # --extended-lambda permits explicit __device__ annotations on lambdas
    # (used in SgdUpdateCUDA's int4 lane step); harmless elsewhere.
    target_compile_options(BeanTensorV5Core PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-std=c++20;--extended-lambda>
            $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:GNU,Clang>>:-Xcompiler=-Wno-error=float-equal>
    )
endif()
if(USE_STRIX_HALO)
    target_compile_definitions(BeanTensorV5Core PRIVATE USE_STRIX_HALO)
endif()

if(USE_HIP)
    set_source_files_properties(
            Tensor/Tensor.cpp
            Tensor/Ops/TensorOps.cpp
            Math/LinearAlgebra/MatMul/MatmulCPU.cpp
            Math/Elementwise/ElementwiseHIP.cpp
            Math/LinearAlgebra/MatMul/MatmulHIP.cpp
            Math/LinearAlgebra/MatMul/GemmAVX2.cpp
            Math/LinearAlgebra/MatMul/GemmAVX512.cpp
            Math/Optimization/SgdUpdate/SgdUpdateCPU.cpp
            Math/Optimization/SgdUpdate/SgdUpdateHIP.cpp
            Math/Optimization/Adam/AdamCPU.cpp
            Math/Optimization/Adam/AdamHIP.cpp
            Math/Optimization/GradScaler/GradScalerHIP.cpp
            Math/Loss/Loss.cpp
            Math/Loss/Mse/MseCPU.cpp
            Math/Loss/Mse/MseHIP.cpp
            Math/Loss/MseG/MseGCPU.cpp
            Math/Loss/MseG/MseGHIP.cpp
            Math/Loss/Bce/BceCPU.cpp
            Math/Loss/Bce/BceHIP.cpp
            Math/Loss/BceG/BceGCPU.cpp
            Math/Loss/BceG/BceGHIP.cpp
            Math/Loss/BceWithLogits/BceWithLogitsCPU.cpp
            Math/Loss/BceWithLogits/BceWithLogitsHIP.cpp
            Math/Loss/BceWithLogitsG/BceWithLogitsGCPU.cpp
            Math/Loss/BceWithLogitsG/BceWithLogitsGHIP.cpp
            Math/Reductions/Sum/SumCPU.cpp
            Math/Reductions/Sum/SumHIP.cpp
            Math/Reductions/Argmax/ArgmaxCPU.cpp
            Math/Reductions/Argmax/ArgmaxHIP.cpp
            Math/Reductions/Mean/MeanCPU.cpp
            Math/Reductions/Mean/MeanHIP.cpp
            Math/Reductions/Min/MinCPU.cpp
            Math/Reductions/Min/MinHIP.cpp
            Math/Reductions/Max/MaxCPU.cpp
            Math/Reductions/Max/MaxHIP.cpp
            Math/Compare/Equal/EqualCPU.cpp
            Math/Compare/Equal/EqualHIP.cpp
            Math/Shape/Reshape.cpp
            Math/Optimization/SgdUpdate/SgdUpdateAVX2.cpp
            Math/Optimization/SgdUpdate/SgdUpdateAVX512.cpp
            Math/Reductions/Sum/SumAVX2.cpp
            Math/Reductions/Sum/SumAVX512.cpp
            Math/LinearAlgebra/BiasAdd/BiasAddCPU.cpp
            Math/LinearAlgebra/BiasAdd/BiasAddHIP.cpp
            Math/Activations/Relu/ReluCPU.cpp
            Math/Activations/Relu/ReluHIP.cpp
            Math/Activations/Gelu/GeluCPU.cpp
            Math/Activations/Gelu/GeluHIP.cpp
            Math/Activations/SoftmaxCE/SoftmaxCECPU.cpp
            Math/Activations/SoftmaxCE/SoftmaxCEHIP.cpp
            Math/Activations/Softmax/SoftmaxCPU.cpp
            Math/Activations/Softmax/SoftmaxHIP.cpp
            Math/LinearAlgebra/BiasAdd/BiasAddAVX2.cpp
            Math/LinearAlgebra/BiasAdd/BiasAddAVX512.cpp
            Math/Activations/Relu/ReluAVX2.cpp
            Math/Activations/Relu/ReluAVX512.cpp
            Math/Activations/Gelu/GeluAVX2.cpp
            Math/Activations/Gelu/GeluAVX512.cpp
            Math/Activations/Gelu/GeluAVX2F64.cpp
            Math/Activations/Gelu/GeluAVX512F64.cpp
            Math/Autograd/GradAcc/GradAccCPU.cpp
            Math/Autograd/GradAcc/GradAccHIP.cpp
            Math/Autograd/ReluG/ReluGCPU.cpp
            Math/Autograd/ReluG/ReluGHIP.cpp
            Math/Autograd/GeluG/GeluGCPU.cpp
            Math/Autograd/GeluG/GeluGHIP.cpp
            Math/Autograd/SigmoidG/SigmoidGCPU.cpp
            Math/Autograd/TanhG/TanhGCPU.cpp
            Math/Autograd/BiasAddG/BiasAddGCPU.cpp
            Math/Autograd/BiasAddG/BiasAddGHIP.cpp
            Math/Autograd/SoftmaxCEG/SoftmaxCEGCPU.cpp
            Math/Autograd/SoftmaxCEG/SoftmaxCEGHIP.cpp
            Math/Autograd/SoftmaxG/SoftmaxGCPU.cpp
            Math/Autograd/SoftmaxG/SoftmaxGHIP.cpp
            Math/Autograd/TransposeLast2/TransposeLast2CPU.cpp
            Math/Autograd/TransposeLast2/TransposeLast2HIP.cpp
            Math/Autograd/GemmG/GemmGCPU.cpp
            Math/Autograd/SumG/SumGCPU.cpp
            Math/Autograd/MeanG/MeanGCPU.cpp
            Math/Autograd/Backward.cpp
            Math/Autograd/GradAcc/GradAccAVX2.cpp
            Math/Autograd/GradAcc/GradAccAVX512.cpp
            Math/Autograd/ReluG/ReluGAVX2.cpp
            Math/Autograd/ReluG/ReluGAVX512.cpp
            Math/Autograd/BiasAddG/BiasAddGAVX2.cpp
            Math/Autograd/BiasAddG/BiasAddGAVX512.cpp
            Math/Elementwise/ElementwiseAVX2.cpp
            Math/Elementwise/ElementwiseAVX512.cpp
            Intrinsics/AVX2/DTypeConversions.cpp
            Intrinsics/AVX512/DTypeConversions.cpp
            Intrinsics/Dispatcher.cpp
            Intrinsics/DispatchFeatures.cpp
            Math/Shape/Indexing/IndexingHIP.cpp
            Math/Shape/Indexing/IndexingCPU.cpp
            Math/Shape/Slice.cpp
            Math/Elementwise/ElementwiseCPU.cpp
            Math/Autograd/ElementwiseG/ElementwiseGCPU.cpp
            Math/Autograd/ElementwiseG/ElementwiseGHIP.cpp
            Math/Autograd/IndexingG/IndexingGCPU.cpp
            Math/Autograd/IndexingG/IndexingGHIP.cpp
            Math/Activations/Softmax/SoftmaxAVX2.cpp
            Math/Activations/Softmax/SoftmaxAVX512.cpp
            Math/Autograd/GeluG/GeluGAVX2.cpp
            Math/Autograd/GeluG/GeluGAVX512.cpp
            Math/Autograd/GeluG/GeluGAVX2F64.cpp
            Math/Autograd/GeluG/GeluGAVX512F64.cpp
            Math/Spatial/AvgPool2d/AvgPool2dAVX2.cpp
            Math/Spatial/AvgPool2d/AvgPool2dAVX512.cpp
            Math/Spatial/MaxPool2d/MaxPool2dAVX2.cpp
            Math/Spatial/MaxPool2d/MaxPool2dAVX512.cpp
            Math/Dropout/DropoutHIP.cpp
            Math/Spatial/MaxPool2d/MaxPool2dHIP.cpp
            Math/Spatial/AvgPool2d/AvgPool2dHIP.cpp
            Math/Convolution/Im2Col/OpHIP.cpp
            Math/Convolution/Col2Im/OpHIP.cpp
            Math/Convolution/Conv2d/OpHIP.cpp
            Math/Convolution/Conv2dGHIP.cpp
            Math/Normalization/BatchNorm/BatchNormHIP.cpp
            Math/Autograd/BatchNormG/BatchNormGHIP.cpp
            Module/Module.cpp
            Module/Linear.cpp
            Module/BatchNorm.cpp
            Module/Relu.cpp
            Module/Gelu.cpp
            Module/Sigmoid.cpp
            Module/Tanh.cpp
            Module/Softmax.cpp
            Module/Sequential.cpp
            Data/DataLoader.cpp
            Helpers/KernelTune.cpp
            PROPERTIES LANGUAGE HIP
    )
    set_source_files_properties(
            Tensor/Tensor.cpp
            Tensor/Ops/TensorOps.cpp
            Math/LinearAlgebra/MatMul/MatmulCPU.cpp
            Math/Elementwise/ElementwiseHIP.cpp
            Math/LinearAlgebra/MatMul/MatmulHIP.cpp
            Math/Optimization/SgdUpdate/SgdUpdateCPU.cpp
            Math/Optimization/SgdUpdate/SgdUpdateHIP.cpp
            Math/Optimization/Adam/AdamCPU.cpp
            Math/Optimization/GradScaler/GradScalerHIP.cpp
            Math/Loss/Loss.cpp
            Math/Loss/Mse/MseCPU.cpp
            Math/Loss/MseG/MseGCPU.cpp
            Math/Loss/Bce/BceCPU.cpp
            Math/Loss/BceG/BceGCPU.cpp
            Math/Loss/BceWithLogits/BceWithLogitsCPU.cpp
            Math/Loss/BceWithLogitsG/BceWithLogitsGCPU.cpp
            Math/Reductions/Sum/SumCPU.cpp
            Math/Reductions/Sum/SumHIP.cpp
            Math/Reductions/Argmax/ArgmaxCPU.cpp
            Math/Reductions/Argmax/ArgmaxHIP.cpp
            Math/Reductions/Mean/MeanCPU.cpp
            Math/Reductions/Mean/MeanHIP.cpp
            Math/Reductions/Min/MinCPU.cpp
            Math/Reductions/Min/MinHIP.cpp
            Math/Reductions/Max/MaxCPU.cpp
            Math/Reductions/Max/MaxHIP.cpp
            Math/Compare/Equal/EqualCPU.cpp
            Math/Compare/Equal/EqualHIP.cpp
            Math/Shape/Reshape.cpp
            Math/LinearAlgebra/BiasAdd/BiasAddCPU.cpp
            Math/LinearAlgebra/BiasAdd/BiasAddHIP.cpp
            Math/Activations/Relu/ReluCPU.cpp
            Math/Activations/Relu/ReluHIP.cpp
            Math/Activations/Gelu/GeluCPU.cpp
            Math/Activations/Gelu/GeluHIP.cpp
            Math/Activations/SoftmaxCE/SoftmaxCECPU.cpp
            Math/Activations/SoftmaxCE/SoftmaxCEHIP.cpp
            Math/Activations/Softmax/SoftmaxCPU.cpp
            Math/Activations/Softmax/SoftmaxHIP.cpp
            Math/Autograd/GradAcc/GradAccCPU.cpp
            Math/Autograd/GradAcc/GradAccHIP.cpp
            Math/Autograd/ReluG/ReluGCPU.cpp
            Math/Autograd/ReluG/ReluGHIP.cpp
            Math/Autograd/GeluG/GeluGCPU.cpp
            Math/Autograd/GeluG/GeluGHIP.cpp
            Math/Autograd/SigmoidG/SigmoidGCPU.cpp
            Math/Autograd/TanhG/TanhGCPU.cpp
            Math/Autograd/BiasAddG/BiasAddGCPU.cpp
            Math/Autograd/BiasAddG/BiasAddGHIP.cpp
            Math/Autograd/SoftmaxCEG/SoftmaxCEGCPU.cpp
            Math/Autograd/SoftmaxCEG/SoftmaxCEGHIP.cpp
            Math/Autograd/SoftmaxG/SoftmaxGCPU.cpp
            Math/Autograd/SoftmaxG/SoftmaxGHIP.cpp
            Math/Autograd/TransposeLast2/TransposeLast2CPU.cpp
            Math/Autograd/TransposeLast2/TransposeLast2HIP.cpp
            Math/Autograd/GemmG/GemmGCPU.cpp
            Math/Autograd/SumG/SumGCPU.cpp
            Math/Autograd/MeanG/MeanGCPU.cpp
            Math/Autograd/Backward.cpp
            Math/Shape/Indexing/IndexingCPU.cpp
            Math/Shape/Slice.cpp
            Math/Elementwise/ElementwiseAVX2.cpp
            Math/Elementwise/ElementwiseAVX512.cpp
            Math/Elementwise/ElementwiseCPU.cpp
            Math/Autograd/ElementwiseG/ElementwiseGCPU.cpp
            Math/Autograd/ElementwiseG/ElementwiseGHIP.cpp
            Math/Autograd/IndexingG/IndexingGCPU.cpp
            Math/Autograd/IndexingG/IndexingGHIP.cpp
            Module/Module.cpp
            Module/Linear.cpp
            Module/BatchNorm.cpp
            Module/Relu.cpp
            Module/Gelu.cpp
            Module/Sigmoid.cpp
            Module/Tanh.cpp
            Module/Softmax.cpp
            Module/Sequential.cpp
            Data/DataLoader.cpp
            Helpers/KernelTune.cpp
            PROPERTIES COMPILE_OPTIONS "--offload-arch=native"
    )
    # Only the feature gate carries the ISA union: IncludedCPUFeatures()'s #if
    # defined() guards in Helpers/Hardware.h need every flag they check. Dispatcher.cpp
    # stays flag-free, since its scalar fallback must never be emitted with AVX codegen.
    # Same clobber rule as the AVX512 kernels above: offload arch + host flags in ONE COMPILE_OPTIONS property.
    set_source_files_properties(
            Intrinsics/DispatchFeatures.cpp
            PROPERTIES COMPILE_OPTIONS "--offload-arch=native;-mavx512f;-mavx512bw;-mavx512bf16;-mavx512dq;-mavx512vnni;-mavx2;-mfma;-mf16c"
    )
    # AVX512 kernels: HIP offload arch + host AVX512 codegen combined (the
    # single COMPILE_OPTIONS property would otherwise clobber one or the other).
    set_source_files_properties(
            Intrinsics/AVX512/DTypeConversions.cpp
            PROPERTIES COMPILE_OPTIONS "--offload-arch=native;-mavx512f;-mavx512bf16;-mavx512dq;-mf16c"
    )
    # GEMM's AVX512 kernels additionally need -mavx512bw (16-bit permutes for
    # the dpbf16 pair layouts and packed-lane extract/zip) and -mavx512vnni
    # (vpdpbusd/vpdpwssd integer dot products); the Intrinsics AVX512
    # conversion file needs neither.
    set_source_files_properties(
            Math/LinearAlgebra/MatMul/GemmAVX512.cpp
            PROPERTIES COMPILE_OPTIONS "--offload-arch=native;-mavx512f;-mavx512bw;-mavx512bf16;-mavx512dq;-mavx512vnni;-mf16c"
    )
    # GEMM's AVX2 kernels also need -mfma (register-blocked fmadd path); the
    # Intrinsics AVX2 conversion file does not.
    set_source_files_properties(
            Intrinsics/AVX2/DTypeConversions.cpp
            PROPERTIES COMPILE_OPTIONS "--offload-arch=native;-mavx2;-mf16c"
    )
    # Elementwise AVX512 kernels need -mavx512bf16 (cvtneps2bf16 bf16 narrowing)
    # and -mavx512bw (epi8/epi16 lane ops + 16-bit masked tails); -mavx512dq
    # covers mullo_epi64. Same clobber rule: offload arch + host flags in ONE
    # COMPILE_OPTIONS property.
    set_source_files_properties(
            Math/Elementwise/ElementwiseAVX512.cpp
            PROPERTIES COMPILE_OPTIONS "--offload-arch=native;-mavx512f;-mavx512bw;-mavx512bf16;-mavx512dq;-mf16c"
    )
    set_source_files_properties(
            Math/Elementwise/ElementwiseAVX2.cpp
            PROPERTIES COMPILE_OPTIONS "--offload-arch=native;-mavx2;-mf16c"
    )
    set_source_files_properties(
            Math/LinearAlgebra/MatMul/GemmAVX2.cpp
            PROPERTIES COMPILE_OPTIONS "--offload-arch=native;-mavx2;-mfma;-mf16c"
    )
    # Per-op AVX512 kernels need only AVX512F codegen (fp32/fp64 fma/add);
    # -mavx512dq/-mf16c ride along to match the Intrinsics AVX512 file.
    set_source_files_properties(
            Math/Optimization/SgdUpdate/SgdUpdateAVX512.cpp
            Math/Reductions/Sum/SumAVX512.cpp
            Math/LinearAlgebra/BiasAdd/BiasAddAVX512.cpp
            Math/Activations/Relu/ReluAVX512.cpp
            Math/Activations/Gelu/GeluAVX512.cpp
            Math/Activations/Softmax/SoftmaxAVX512.cpp
            PROPERTIES COMPILE_OPTIONS "--offload-arch=native;-mavx512f;-mavx512dq;-mf16c"
    )
    # Per-op AVX2 kernels get the same -mfma flag set as GEMM's AVX2 file.
    set_source_files_properties(
            Math/Optimization/SgdUpdate/SgdUpdateAVX2.cpp
            Math/Reductions/Sum/SumAVX2.cpp
            Math/LinearAlgebra/BiasAdd/BiasAddAVX2.cpp
            Math/Activations/Relu/ReluAVX2.cpp
            Math/Activations/Gelu/GeluAVX2.cpp
            Math/Activations/Softmax/SoftmaxAVX2.cpp
            PROPERTIES COMPILE_OPTIONS "--offload-arch=native;-mavx2;-mfma;-mf16c"
    )
    # The fp64 GELU kernels are bit-compared against the scalar exact-lane
    # reference in tests/gelu_tests.cpp: FMA contraction is pinned off per TU
    # (same rule as batch normalization, same clobber caveat) so clang and gcc
    # emit identical bits. They live in their own TUs so the fp32 kernels keep
    # full FMA codegen (measured ~20% fp32 regression under a whole-file pin).
    set_source_files_properties(
            Math/Activations/Gelu/GeluAVX512F64.cpp
            Math/Autograd/GeluG/GeluGAVX512F64.cpp
            PROPERTIES COMPILE_OPTIONS "--offload-arch=native;-mavx512f;-mavx512dq;-mf16c;${BT_FP_CONTRACT_OFF}"
    )
    set_source_files_properties(
            Math/Activations/Gelu/GeluAVX2F64.cpp
            Math/Autograd/GeluG/GeluGAVX2F64.cpp
            PROPERTIES COMPILE_OPTIONS "--offload-arch=native;-mavx2;-mfma;-mf16c;${BT_FP_CONTRACT_OFF}"
    )
    # Autograd kernels share the per-op flag split (fp32/fp64 add/cmp only).
    set_source_files_properties(
            Math/Autograd/GradAcc/GradAccAVX512.cpp
            Math/Autograd/ReluG/ReluGAVX512.cpp
            Math/Autograd/GeluG/GeluGAVX512.cpp
            Math/Autograd/BiasAddG/BiasAddGAVX512.cpp
            PROPERTIES COMPILE_OPTIONS "--offload-arch=native;-mavx512f;-mavx512dq;-mf16c"
    )
    set_source_files_properties(
            Math/Autograd/GradAcc/GradAccAVX2.cpp
            Math/Autograd/ReluG/ReluGAVX2.cpp
            Math/Autograd/GeluG/GeluGAVX2.cpp
            Math/Autograd/BiasAddG/BiasAddGAVX2.cpp
            PROPERTIES COMPILE_OPTIONS "--offload-arch=native;-mavx2;-mfma;-mf16c"
    )
    # MaxPool2d AVX kernels: scalar window loops compiled with AVX2/AVX512 flags.
    set_source_files_properties(
            Math/Spatial/MaxPool2d/MaxPool2dAVX512.cpp
            Math/Spatial/AvgPool2d/AvgPool2dAVX512.cpp
            PROPERTIES COMPILE_OPTIONS "--offload-arch=native;-mavx512f;-mavx512dq;-mf16c"
    )
    set_source_files_properties(
            Math/Spatial/MaxPool2d/MaxPool2dAVX2.cpp
            Math/Spatial/AvgPool2d/AvgPool2dAVX2.cpp
            PROPERTIES COMPILE_OPTIONS "--offload-arch=native;-mavx2;-mfma;-mf16c"
    )
else()
    set_source_files_properties(
            Intrinsics/AVX512/DTypeConversions.cpp
            PROPERTIES COMPILE_OPTIONS "${BT_ISA_AVX512_BF16}"
    )
    # Only the feature gate carries the ISA union: IncludedCPUFeatures()'s #if
    # defined() guards in Helpers/Hardware.h need every flag they check. Dispatcher.cpp
    # stays flag-free, since its scalar fallback must never be emitted with AVX codegen.
    set_source_files_properties(
            Intrinsics/DispatchFeatures.cpp
            PROPERTIES COMPILE_OPTIONS "${BT_ISA_AVX512_DISPATCH}"
    )
    # Same split as the HIP branch: GEMM AVX512 kernels get -mavx512bw and
    # -mavx512vnni.
    set_source_files_properties(
            Math/LinearAlgebra/MatMul/GemmAVX512.cpp
            PROPERTIES COMPILE_OPTIONS "${BT_ISA_AVX512_FULL}"
    )
    set_source_files_properties(
            Intrinsics/AVX2/DTypeConversions.cpp
            PROPERTIES COMPILE_OPTIONS "${BT_ISA_AVX2}"
    )
    # Same split as the HIP branch: elementwise AVX512 kernels get -mavx512bw
    # (epi8/epi16 lanes + 16-bit masked tails) and -mavx512bf16 (cvtneps2bf16);
    # -mavx512dq covers mullo_epi64.
    set_source_files_properties(
            Math/Elementwise/ElementwiseAVX512.cpp
            PROPERTIES COMPILE_OPTIONS "${BT_ISA_AVX512_EW}"
    )
    set_source_files_properties(
            Math/Elementwise/ElementwiseAVX2.cpp
            PROPERTIES COMPILE_OPTIONS "${BT_ISA_AVX2}"
    )
    set_source_files_properties(
            Math/LinearAlgebra/MatMul/GemmAVX2.cpp
            PROPERTIES COMPILE_OPTIONS "${BT_ISA_AVX2_FMA}"
    )
    # Same split as the HIP branch: per-op AVX512 gets AVX512F codegen only,
    # AVX2 gets -mfma for the sgd fmadd path.
    set_source_files_properties(
            Math/Optimization/SgdUpdate/SgdUpdateAVX512.cpp
            Math/Reductions/Sum/SumAVX512.cpp
            Math/LinearAlgebra/BiasAdd/BiasAddAVX512.cpp
            Math/Activations/Relu/ReluAVX512.cpp
            Math/Activations/Gelu/GeluAVX512.cpp
            Math/Activations/Softmax/SoftmaxAVX512.cpp
            PROPERTIES COMPILE_OPTIONS "${BT_ISA_AVX512}"
    )
    set_source_files_properties(
            Math/Optimization/SgdUpdate/SgdUpdateAVX2.cpp
            Math/Reductions/Sum/SumAVX2.cpp
            Math/LinearAlgebra/BiasAdd/BiasAddAVX2.cpp
            Math/Activations/Relu/ReluAVX2.cpp
            Math/Activations/Gelu/GeluAVX2.cpp
            Math/Activations/Softmax/SoftmaxAVX2.cpp
            PROPERTIES COMPILE_OPTIONS "${BT_ISA_AVX2_FMA}"
    )
    # fp64 GELU kernels: same bit-parity FMA pin as the HIP branch (see the
    # note there); the test reference TU carries the same pin.
    set_source_files_properties(
            Math/Activations/Gelu/GeluAVX512F64.cpp
            Math/Autograd/GeluG/GeluGAVX512F64.cpp
            PROPERTIES COMPILE_OPTIONS "${BT_ISA_AVX512};${BT_FP_CONTRACT_OFF}"
    )
    set_source_files_properties(
            Math/Activations/Gelu/GeluAVX2F64.cpp
            Math/Autograd/GeluG/GeluGAVX2F64.cpp
            PROPERTIES COMPILE_OPTIONS "${BT_ISA_AVX2_FMA};${BT_FP_CONTRACT_OFF}"
    )
    # Same split as the HIP branch for the Autograd kernels.
    set_source_files_properties(
            Math/Autograd/GradAcc/GradAccAVX512.cpp
            Math/Autograd/ReluG/ReluGAVX512.cpp
            Math/Autograd/GeluG/GeluGAVX512.cpp
            Math/Autograd/BiasAddG/BiasAddGAVX512.cpp
            PROPERTIES COMPILE_OPTIONS "${BT_ISA_AVX512}"
    )
    set_source_files_properties(
            Math/Autograd/GradAcc/GradAccAVX2.cpp
            Math/Autograd/ReluG/ReluGAVX2.cpp
            Math/Autograd/GeluG/GeluGAVX2.cpp
            Math/Autograd/BiasAddG/BiasAddGAVX2.cpp
            PROPERTIES COMPILE_OPTIONS "${BT_ISA_AVX2_FMA}"
    )
    # MaxPool2d AVX kernels: scalar window loops compiled with AVX2/AVX512 flags.
    set_source_files_properties(
            Math/Spatial/MaxPool2d/MaxPool2dAVX512.cpp
            Math/Spatial/AvgPool2d/AvgPool2dAVX512.cpp
            PROPERTIES COMPILE_OPTIONS "${BT_ISA_AVX512}"
    )
    set_source_files_properties(
            Math/Spatial/MaxPool2d/MaxPool2dAVX2.cpp
            Math/Spatial/AvgPool2d/AvgPool2dAVX2.cpp
            PROPERTIES COMPILE_OPTIONS "${BT_ISA_AVX2_FMA}"
    )
endif()
if (USE_CUDA)
    set_source_files_properties(
            Tensor/Ops/TensorOps.cu
            Math/Elementwise/ElementwiseCUDA.cu
            Math/LinearAlgebra/MatMul/MatmulCUDA.cu
            Math/Optimization/SgdUpdate/SgdUpdateCUDA.cu
            Math/Optimization/Adam/AdamCUDA.cu
            Math/Optimization/GradScaler/GradScalerCUDA.cu
            Math/Loss/Mse/MseCUDA.cu
            Math/Loss/MseG/MseGCUDA.cu
            Math/Loss/Bce/BceCUDA.cu
            Math/Loss/BceG/BceGCUDA.cu
            Math/Loss/BceWithLogits/BceWithLogitsCUDA.cu
            Math/Loss/BceWithLogitsG/BceWithLogitsGCUDA.cu
            Math/Dropout/DropoutCUDA.cu
            Math/Reductions/Sum/SumCUDA.cu
            Math/Reductions/Mean/MeanCUDA.cu
            Math/Normalization/BatchNorm/BatchNormCUDA.cu
            Math/Reductions/Argmax/ArgmaxCUDA.cu
            Math/Reductions/Min/MinCUDA.cu
            Math/Reductions/Max/MaxCUDA.cu
            Math/Compare/Equal/EqualCUDA.cu
            Math/LinearAlgebra/BiasAdd/BiasAddCUDA.cu
            Math/Activations/Relu/ReluCUDA.cu
            Math/Activations/Gelu/GeluCUDA.cu
            Math/Activations/SoftmaxCE/SoftmaxCECUDA.cu
            Math/Activations/Softmax/SoftmaxCUDA.cu
            Math/Spatial/MaxPool2d/MaxPool2dCUDA.cu
            Math/Spatial/AvgPool2d/AvgPool2dCUDA.cu
            Math/Autograd/GradAcc/GradAccCUDA.cu
            Math/Autograd/ReluG/ReluGCUDA.cu
            Math/Autograd/GeluG/GeluGCUDA.cu
            Math/Autograd/BiasAddG/BiasAddGCUDA.cu
            Math/Autograd/SoftmaxCEG/SoftmaxCEGCUDA.cu
            Math/Autograd/SoftmaxG/SoftmaxGCUDA.cu
            Math/Autograd/TransposeLast2/TransposeLast2CUDA.cu
            Math/Autograd/BatchNormG/BatchNormGCUDA.cu
            Math/Shape/Indexing/IndexingCUDA.cu
            Helpers/KernelTune.cpp
            Math/Convolution/Im2Col/OpCUDA.cu
            Math/Convolution/Col2Im/OpCUDA.cu
            Math/Convolution/Conv2d/OpCUDA.cu
            Math/Convolution/Conv2dGCUDA.cu
        PROPERTIES LANGUAGE CUDA
    )
endif()
target_include_directories(BeanTensorV5Core PUBLIC ${CMAKE_SOURCE_DIR})

#if(USE_HIP)
#    target_include_directories(BeanTensorV5Core PRIVATE ${HIP_INCLUDE_DIRS})
#endif()

if(USE_HIP)
    # hip::device is intentionally NOT linked: its interface forces -x hip and
    # --offload-arch onto every CXX compile (the legacy amdclang-as-CXX flow).
    # Device compilation here is native CMake HIP language; hip::host carries
    # the headers and runtime.
    target_link_libraries(BeanTensorV5Core PUBLIC hip::host)
    target_link_libraries(BeanTensorV5Core PUBLIC roc::rocblas)
elseif(USE_CUDA)
    target_link_libraries(BeanTensorV5Core PUBLIC CUDA::cudart)
    target_link_libraries(BeanTensorV5Core PUBLIC CUDA::cublas)
endif()

# Python bindings are opt-in: the pybind11 CMake package ships with the pip
# install, and a default build must never require Python on the system.
if (BUILD_PYTHON_BINDINGS)
    add_subdirectory(Bindings)
endif ()

# Demo applications are the integration surface (the mnist_demo ctest is the
# MNIST accuracy gate), but a library consumer building us via add_subdirectory
# gets no use from them — default ON only for top-level builds.
option(BUILD_DEMOS "Build the demo applications (mnist, cnn, csv)" ${PROJECT_IS_TOP_LEVEL})
if (BUILD_DEMOS)
    add_executable(BeanTensorV5 demos/mnist.cpp)
    target_link_libraries(BeanTensorV5 PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5 PRIVATE ${BT_O3})

    add_executable(BeanTensorV5CNN demos/cnn.cpp)
    target_link_libraries(BeanTensorV5CNN PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5CNN PRIVATE ${BT_O3})

    add_executable(BeanTensorV5CSVDemo demos/csv_demo.cpp)
    target_link_libraries(BeanTensorV5CSVDemo PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5CSVDemo PRIVATE ${BT_O3})

    if(USE_HIP)
        target_compile_definitions(BeanTensorV5 PRIVATE USE_HIP)
        target_compile_definitions(BeanTensorV5CNN PRIVATE USE_HIP)
        target_compile_definitions(BeanTensorV5CSVDemo PRIVATE USE_HIP)
    elseif(USE_CUDA)
        target_compile_definitions(BeanTensorV5 PRIVATE USE_CUDA)
        target_compile_definitions(BeanTensorV5CNN PRIVATE USE_CUDA)
        target_compile_definitions(BeanTensorV5CSVDemo PRIVATE USE_CUDA)
    endif()
    if(USE_STRIX_HALO)
        target_compile_definitions(BeanTensorV5 PRIVATE USE_STRIX_HALO)
    endif()
endif()

add_executable(BeanTensorV5GradientParity comparison/gradient_parity.cpp)
target_link_libraries(BeanTensorV5GradientParity PRIVATE BeanTensorV5Core)
if(USE_HIP)
    target_compile_definitions(BeanTensorV5GradientParity PRIVATE USE_HIP)
elseif(USE_CUDA)
    target_compile_definitions(BeanTensorV5GradientParity PRIVATE USE_CUDA)
endif()
if(USE_STRIX_HALO)
    target_compile_definitions(BeanTensorV5GradientParity PRIVATE USE_STRIX_HALO)
endif()
target_compile_options(BeanTensorV5GradientParity PRIVATE
        ${BT_O2}
        ${BT_ISA_AVX2}
)

add_executable(BeanTensorV5GradientParityPerf benchmark/gradient_parity_perf.cpp)
target_link_libraries(BeanTensorV5GradientParityPerf PRIVATE BeanTensorV5Core)
if(USE_HIP)
    target_compile_definitions(BeanTensorV5GradientParityPerf PRIVATE USE_HIP)
elseif(USE_CUDA)
    target_compile_definitions(BeanTensorV5GradientParityPerf PRIVATE USE_CUDA)
endif()
if(USE_STRIX_HALO)
    target_compile_definitions(BeanTensorV5GradientParityPerf PRIVATE USE_STRIX_HALO)
endif()
target_compile_options(BeanTensorV5GradientParityPerf PRIVATE
        ${BT_O2}
        ${BT_ISA_AVX2}
)

if(BUILD_TESTING)
    enable_testing()
    # Fault-injection seams for transfer tests are compiled into the library in
    # test builds only; they have no effect unless a test arms them explicitly.
    target_compile_definitions(BeanTensorV5Core PUBLIC BEANTENSOR_TEST_FAULT_INJECTION=1)
    set_source_files_properties(
            tests/tensor_tests.cpp
            PROPERTIES COMPILE_OPTIONS "${BT_ISA_AVX2}"
    )
    add_executable(BeanTensorV5Tests tests/tensor_tests.cpp)
    if(USE_HIP)
        target_compile_definitions(BeanTensorV5Tests PRIVATE USE_HIP)
    elseif(USE_CUDA)
        target_compile_definitions(BeanTensorV5Tests PRIVATE USE_CUDA)
    endif()
    if(USE_STRIX_HALO)
        target_compile_definitions(BeanTensorV5Tests PRIVATE USE_STRIX_HALO)
    endif()

    target_link_libraries(BeanTensorV5Tests PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5Tests PRIVATE
            ${BT_O2}
            ${BT_ISA_AVX2}
    )
    add_test(NAME BeanTensorV5Tests COMMAND BeanTensorV5Tests)

    add_executable(BeanTensorV5MathTests tests/matmul_tests.cpp)
    if(USE_HIP)
        target_compile_definitions(BeanTensorV5MathTests PRIVATE USE_HIP)
    elseif(USE_CUDA)
        target_compile_definitions(BeanTensorV5MathTests PRIVATE USE_CUDA)
    endif()
    if(USE_STRIX_HALO)
        target_compile_definitions(BeanTensorV5MathTests PRIVATE USE_STRIX_HALO)
    endif()

    target_link_libraries(BeanTensorV5MathTests PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5MathTests PRIVATE
            ${BT_O2}
            ${BT_ISA_AVX2}
    )
    add_test(NAME BeanTensorV5MathTests COMMAND BeanTensorV5MathTests)

    add_executable(BeanTensorV5BasicMathTests tests/basic_ops_tests.cpp)
    if(USE_HIP)
        target_compile_definitions(BeanTensorV5BasicMathTests PRIVATE USE_HIP)
    elseif(USE_CUDA)
        target_compile_definitions(BeanTensorV5BasicMathTests PRIVATE USE_CUDA)
    endif()
    if(USE_STRIX_HALO)
        target_compile_definitions(BeanTensorV5BasicMathTests PRIVATE USE_STRIX_HALO)
    endif()

    target_link_libraries(BeanTensorV5BasicMathTests PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5BasicMathTests PRIVATE
            ${BT_O2}
            ${BT_ISA_AVX2}
    )
    add_test(NAME BeanTensorV5BasicMathTests COMMAND BeanTensorV5BasicMathTests)

    add_executable(BeanTensorV5ComplexMathTests tests/complex_ops_tests.cpp)
    if(USE_HIP)
        target_compile_definitions(BeanTensorV5ComplexMathTests PRIVATE USE_HIP)
    elseif(USE_CUDA)
        target_compile_definitions(BeanTensorV5ComplexMathTests PRIVATE USE_CUDA)
    endif()
    if(USE_STRIX_HALO)
        target_compile_definitions(BeanTensorV5ComplexMathTests PRIVATE USE_STRIX_HALO)
    endif()

    target_link_libraries(BeanTensorV5ComplexMathTests PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5ComplexMathTests PRIVATE
            ${BT_O2}
            ${BT_ISA_AVX2}
    )
    add_test(NAME BeanTensorV5ComplexMathTests COMMAND BeanTensorV5ComplexMathTests)

    add_executable(BeanTensorV5AutogradTests tests/autograd_tests.cpp)
    if(USE_HIP)
        target_compile_definitions(BeanTensorV5AutogradTests PRIVATE USE_HIP)
    elseif(USE_CUDA)
        target_compile_definitions(BeanTensorV5AutogradTests PRIVATE USE_CUDA)
    endif()
    if(USE_STRIX_HALO)
        target_compile_definitions(BeanTensorV5AutogradTests PRIVATE USE_STRIX_HALO)
    endif()

    target_link_libraries(BeanTensorV5AutogradTests PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5AutogradTests PRIVATE
            ${BT_O2}
            ${BT_ISA_AVX2}
    )
    add_test(NAME BeanTensorV5AutogradTests COMMAND BeanTensorV5AutogradTests)

    add_executable(BeanTensorV5MetricsTests tests/metrics_tests.cpp)
    if(USE_HIP)
        target_compile_definitions(BeanTensorV5MetricsTests PRIVATE USE_HIP)
    elseif(USE_CUDA)
        target_compile_definitions(BeanTensorV5MetricsTests PRIVATE USE_CUDA)
    endif()
    if(USE_STRIX_HALO)
        target_compile_definitions(BeanTensorV5MetricsTests PRIVATE USE_STRIX_HALO)
    endif()

    target_link_libraries(BeanTensorV5MetricsTests PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5MetricsTests PRIVATE
            ${BT_O2}
            ${BT_ISA_AVX2}
    )
    add_test(NAME BeanTensorV5MetricsTests COMMAND BeanTensorV5MetricsTests)

    add_executable(BeanTensorV5MetricsEvalTests tests/metrics_eval_tests.cpp)
    if(USE_HIP)
        target_compile_definitions(BeanTensorV5MetricsEvalTests PRIVATE USE_HIP)
    elseif(USE_CUDA)
        target_compile_definitions(BeanTensorV5MetricsEvalTests PRIVATE USE_CUDA)
    endif()
    if(USE_STRIX_HALO)
        target_compile_definitions(BeanTensorV5MetricsEvalTests PRIVATE USE_STRIX_HALO)
    endif()

    target_link_libraries(BeanTensorV5MetricsEvalTests PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5MetricsEvalTests PRIVATE
            ${BT_O2}
            ${BT_ISA_AVX2}
    )
    add_test(NAME BeanTensorV5MetricsEvalTests COMMAND BeanTensorV5MetricsEvalTests)

    add_executable(BeanTensorV5KernelTuneTests tests/kernel_tune_tests.cpp)
    if(USE_HIP)
        target_compile_definitions(BeanTensorV5KernelTuneTests PRIVATE USE_HIP)
    elseif(USE_CUDA)
        target_compile_definitions(BeanTensorV5KernelTuneTests PRIVATE USE_CUDA)
    endif()
    if(USE_STRIX_HALO)
        target_compile_definitions(BeanTensorV5KernelTuneTests PRIVATE USE_STRIX_HALO)
    endif()

    target_link_libraries(BeanTensorV5KernelTuneTests PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5KernelTuneTests PRIVATE
            ${BT_O2}
            ${BT_ISA_AVX2}
    )
    add_test(NAME BeanTensorV5KernelTuneTests COMMAND BeanTensorV5KernelTuneTests)

    add_executable(BeanTensorV5GPUErrorTests tests/gpu_error_tests.cpp)
    if(USE_HIP)
        target_compile_definitions(BeanTensorV5GPUErrorTests PRIVATE USE_HIP)
    elseif(USE_CUDA)
        target_compile_definitions(BeanTensorV5GPUErrorTests PRIVATE USE_CUDA)
    endif()
    if(USE_STRIX_HALO)
        target_compile_definitions(BeanTensorV5GPUErrorTests PRIVATE USE_STRIX_HALO)
    endif()

    target_link_libraries(BeanTensorV5GPUErrorTests PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5GPUErrorTests PRIVATE
            ${BT_O2}
            ${BT_ISA_AVX2}
    )
    add_test(NAME BeanTensorV5GPUErrorTests COMMAND BeanTensorV5GPUErrorTests)

    add_executable(BeanTensorV5ElementwiseTests tests/elementwise_tests.cpp)
    if(USE_HIP)
        target_compile_definitions(BeanTensorV5ElementwiseTests PRIVATE USE_HIP)
    elseif(USE_CUDA)
        target_compile_definitions(BeanTensorV5ElementwiseTests PRIVATE USE_CUDA)
    endif()
    if(USE_STRIX_HALO)
        target_compile_definitions(BeanTensorV5ElementwiseTests PRIVATE USE_STRIX_HALO)
    endif()

    target_link_libraries(BeanTensorV5ElementwiseTests PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5ElementwiseTests PRIVATE
            ${BT_O2}
            ${BT_ISA_AVX2}
    )
    add_test(NAME BeanTensorV5ElementwiseTests COMMAND BeanTensorV5ElementwiseTests)

    add_executable(BeanTensorV5ActivationTests tests/activation_tests.cpp)
    if(USE_HIP)
        target_compile_definitions(BeanTensorV5ActivationTests PRIVATE USE_HIP)
    elseif(USE_CUDA)
        target_compile_definitions(BeanTensorV5ActivationTests PRIVATE USE_CUDA)
    endif()
    if(USE_STRIX_HALO)
        target_compile_definitions(BeanTensorV5ActivationTests PRIVATE USE_STRIX_HALO)
    endif()

    target_link_libraries(BeanTensorV5ActivationTests PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5ActivationTests PRIVATE
            ${BT_O2}
            ${BT_ISA_AVX2}
    )
    add_test(NAME BeanTensorV5ActivationTests COMMAND BeanTensorV5ActivationTests)

    add_executable(BeanTensorV5GeluTests tests/gelu_tests.cpp)
    if(USE_HIP)
        target_compile_definitions(BeanTensorV5GeluTests PRIVATE USE_HIP)
    elseif(USE_CUDA)
        target_compile_definitions(BeanTensorV5GeluTests PRIVATE USE_CUDA)
    endif()
    if(USE_STRIX_HALO)
        target_compile_definitions(BeanTensorV5GeluTests PRIVATE USE_STRIX_HALO)
    endif()

    target_link_libraries(BeanTensorV5GeluTests PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5GeluTests PRIVATE
            ${BT_O2}
            ${BT_ISA_AVX2}
            ${BT_FP_CONTRACT_OFF}
    )
    add_test(NAME BeanTensorV5GeluTests COMMAND BeanTensorV5GeluTests)

    add_executable(BeanTensorV5LossAdamTests tests/mse_adam_tests.cpp)
    if(USE_HIP)
        target_compile_definitions(BeanTensorV5LossAdamTests PRIVATE USE_HIP)
    elseif(USE_CUDA)
        target_compile_definitions(BeanTensorV5LossAdamTests PRIVATE USE_CUDA)
    endif()
    if(USE_STRIX_HALO)
        target_compile_definitions(BeanTensorV5LossAdamTests PRIVATE USE_STRIX_HALO)
    endif()

    target_link_libraries(BeanTensorV5LossAdamTests PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5LossAdamTests PRIVATE
            ${BT_O2}
            ${BT_ISA_AVX2}
    )
    add_test(NAME BeanTensorV5LossAdamTests COMMAND BeanTensorV5LossAdamTests)

    add_executable(BeanTensorV5GradScalerTests tests/grad_scaler_tests.cpp)
    if(USE_HIP)
        target_compile_definitions(BeanTensorV5GradScalerTests PRIVATE USE_HIP)
    elseif(USE_CUDA)
        target_compile_definitions(BeanTensorV5GradScalerTests PRIVATE USE_CUDA)
    endif()
    if(USE_STRIX_HALO)
        target_compile_definitions(BeanTensorV5GradScalerTests PRIVATE USE_STRIX_HALO)
    endif()

    target_link_libraries(BeanTensorV5GradScalerTests PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5GradScalerTests PRIVATE
            ${BT_O2}
            ${BT_ISA_AVX2}
    )
    add_test(NAME BeanTensorV5GradScalerTests COMMAND BeanTensorV5GradScalerTests)

    add_executable(BeanTensorV5BceTests tests/bce_tests.cpp)
    if(USE_HIP)
        target_compile_definitions(BeanTensorV5BceTests PRIVATE USE_HIP)
    elseif(USE_CUDA)
        target_compile_definitions(BeanTensorV5BceTests PRIVATE USE_CUDA)
    endif()
    if(USE_STRIX_HALO)
        target_compile_definitions(BeanTensorV5BceTests PRIVATE USE_STRIX_HALO)
    endif()

    target_link_libraries(BeanTensorV5BceTests PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5BceTests PRIVATE
            ${BT_O2}
            ${BT_ISA_AVX2}
    )
    add_test(NAME BeanTensorV5BceTests COMMAND BeanTensorV5BceTests)

    add_executable(BeanTensorV5ModuleTests tests/module_tests.cpp)
    if(USE_HIP)
        target_compile_definitions(BeanTensorV5ModuleTests PRIVATE USE_HIP)
    elseif(USE_CUDA)
        target_compile_definitions(BeanTensorV5ModuleTests PRIVATE USE_CUDA)
    endif()
    if(USE_STRIX_HALO)
        target_compile_definitions(BeanTensorV5ModuleTests PRIVATE USE_STRIX_HALO)
    endif()

    target_link_libraries(BeanTensorV5ModuleTests PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5ModuleTests PRIVATE
            ${BT_O2}
            ${BT_ISA_AVX2}
    )
    add_test(NAME BeanTensorV5ModuleTests COMMAND BeanTensorV5ModuleTests)

    add_executable(BeanTensorV5BatchNormTests tests/batch_norm_tests.cpp)
    if(USE_HIP)
        target_compile_definitions(BeanTensorV5BatchNormTests PRIVATE USE_HIP)
    elseif(USE_CUDA)
        target_compile_definitions(BeanTensorV5BatchNormTests PRIVATE USE_CUDA)
    endif()
    if(USE_STRIX_HALO)
        target_compile_definitions(BeanTensorV5BatchNormTests PRIVATE USE_STRIX_HALO)
    endif()

    target_link_libraries(BeanTensorV5BatchNormTests PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5BatchNormTests PRIVATE
            ${BT_O2}
            ${BT_ISA_AVX2}
    )
    add_test(NAME BeanTensorV5BatchNormTests COMMAND BeanTensorV5BatchNormTests)

    add_executable(BeanTensorV5Conv2dTests tests/conv2d_tests.cpp)
    if(USE_HIP)
        target_compile_definitions(BeanTensorV5Conv2dTests PRIVATE USE_HIP)
    elseif(USE_CUDA)
        target_compile_definitions(BeanTensorV5Conv2dTests PRIVATE USE_CUDA)
    endif()
    if(USE_STRIX_HALO)
        target_compile_definitions(BeanTensorV5Conv2dTests PRIVATE USE_STRIX_HALO)
    endif()

    target_link_libraries(BeanTensorV5Conv2dTests PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5Conv2dTests PRIVATE
            ${BT_O2}
            ${BT_ISA_AVX2}
    )
    add_test(NAME BeanTensorV5Conv2dTests COMMAND BeanTensorV5Conv2dTests)

    add_executable(BeanTensorV5TrainEvalTests tests/train_eval_tests.cpp)
    if(USE_HIP)
        target_compile_definitions(BeanTensorV5TrainEvalTests PRIVATE USE_HIP)
    elseif(USE_CUDA)
        target_compile_definitions(BeanTensorV5TrainEvalTests PRIVATE USE_CUDA)
    endif()
    if(USE_STRIX_HALO)
        target_compile_definitions(BeanTensorV5TrainEvalTests PRIVATE USE_STRIX_HALO)
    endif()

    target_link_libraries(BeanTensorV5TrainEvalTests PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5TrainEvalTests PRIVATE
            ${BT_O2}
            ${BT_ISA_AVX2}
    )
    add_test(NAME BeanTensorV5TrainEvalTests COMMAND BeanTensorV5TrainEvalTests)

    add_executable(BeanTensorV5DataLoaderTests tests/data_loader_tests.cpp)
    if(USE_HIP)
        target_compile_definitions(BeanTensorV5DataLoaderTests PRIVATE USE_HIP)
    elseif(USE_CUDA)
        target_compile_definitions(BeanTensorV5DataLoaderTests PRIVATE USE_CUDA)
    endif()
    if(USE_STRIX_HALO)
        target_compile_definitions(BeanTensorV5DataLoaderTests PRIVATE USE_STRIX_HALO)
    endif()

    target_link_libraries(BeanTensorV5DataLoaderTests PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5DataLoaderTests PRIVATE
            ${BT_O2}
            ${BT_ISA_AVX2}
    )
    add_test(NAME BeanTensorV5DataLoaderTests COMMAND BeanTensorV5DataLoaderTests)

    add_executable(BeanTensorV5RandomTests tests/random_seed_tests.cpp)
    if(USE_HIP)
        target_compile_definitions(BeanTensorV5RandomTests PRIVATE USE_HIP)
    elseif(USE_CUDA)
        target_compile_definitions(BeanTensorV5RandomTests PRIVATE USE_CUDA)
    endif()
    if(USE_STRIX_HALO)
        target_compile_definitions(BeanTensorV5RandomTests PRIVATE USE_STRIX_HALO)
    endif()

    target_link_libraries(BeanTensorV5RandomTests PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5RandomTests PRIVATE
            ${BT_O2}
            ${BT_ISA_AVX2}
    )
    add_test(NAME BeanTensorV5RandomTests COMMAND BeanTensorV5RandomTests)

    add_executable(BeanTensorV5FlattenTests tests/flatten_tests.cpp)
    if(USE_HIP)
        target_compile_definitions(BeanTensorV5FlattenTests PRIVATE USE_HIP)
    elseif(USE_CUDA)
        target_compile_definitions(BeanTensorV5FlattenTests PRIVATE USE_CUDA)
    endif()
    if(USE_STRIX_HALO)
        target_compile_definitions(BeanTensorV5FlattenTests PRIVATE USE_STRIX_HALO)
    endif()

    target_link_libraries(BeanTensorV5FlattenTests PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5FlattenTests PRIVATE
            ${BT_O2}
            ${BT_ISA_AVX2}
    )
    add_test(NAME BeanTensorV5FlattenTests COMMAND BeanTensorV5FlattenTests)

    add_executable(BeanTensorV5IndexingAutogradTests tests/indexing_autograd_tests.cpp)
    if(USE_HIP)
        target_compile_definitions(BeanTensorV5IndexingAutogradTests PRIVATE USE_HIP)
    elseif(USE_CUDA)
        target_compile_definitions(BeanTensorV5IndexingAutogradTests PRIVATE USE_CUDA)
    endif()
    if(USE_STRIX_HALO)
        target_compile_definitions(BeanTensorV5IndexingAutogradTests PRIVATE USE_STRIX_HALO)
    endif()

    target_link_libraries(BeanTensorV5IndexingAutogradTests PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5IndexingAutogradTests PRIVATE
            ${BT_O2}
            ${BT_ISA_AVX2}
    )
    add_test(NAME BeanTensorV5IndexingAutogradTests COMMAND BeanTensorV5IndexingAutogradTests)

    # Dispatch-gate invariant (Verifications/illegal_dispatch_gates.sh): this TU
    # calls IncludedCPUFeatures().has_feature(), so it must carry per-file flags
    # covering the features it gates on (AVX2/F16C) - its gate copy is blind otherwise.
    set_source_files_properties(
            tests/platform_topology_tests.cpp
            PROPERTIES COMPILE_OPTIONS "${BT_ISA_AVX2}"
    )
    add_executable(BeanTensorV5PlatformTests tests/platform_topology_tests.cpp)
    if(USE_HIP)
        target_compile_definitions(BeanTensorV5PlatformTests PRIVATE USE_HIP)
    elseif(USE_CUDA)
        target_compile_definitions(BeanTensorV5PlatformTests PRIVATE USE_CUDA)
    endif()
    if(USE_STRIX_HALO)
        target_compile_definitions(BeanTensorV5PlatformTests PRIVATE USE_STRIX_HALO)
    endif()

    target_link_libraries(BeanTensorV5PlatformTests PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5PlatformTests PRIVATE
            ${BT_O2}
            ${BT_ISA_AVX2}
    )
    add_test(NAME BeanTensorV5PlatformTests COMMAND BeanTensorV5PlatformTests)

    add_executable(BeanTensorV5DashboardTests tests/dashboard_tests.cpp)
    if(USE_HIP)
        target_compile_definitions(BeanTensorV5DashboardTests PRIVATE USE_HIP)
    elseif(USE_CUDA)
        target_compile_definitions(BeanTensorV5DashboardTests PRIVATE USE_CUDA)
    endif()
    if(USE_STRIX_HALO)
        target_compile_definitions(BeanTensorV5DashboardTests PRIVATE USE_STRIX_HALO)
    endif()

    target_link_libraries(BeanTensorV5DashboardTests PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5DashboardTests PRIVATE
            ${BT_O2}
            ${BT_ISA_AVX2}
    )
    add_test(NAME BeanTensorV5DashboardTests COMMAND BeanTensorV5DashboardTests)

    add_executable(BeanTensorV5DTypeGuardTests tests/tensor_dtype_guard_tests.cpp)
    if(USE_HIP)
        target_compile_definitions(BeanTensorV5DTypeGuardTests PRIVATE USE_HIP)
    elseif(USE_CUDA)
        target_compile_definitions(BeanTensorV5DTypeGuardTests PRIVATE USE_CUDA)
    endif()
    if(USE_STRIX_HALO)
        target_compile_definitions(BeanTensorV5DTypeGuardTests PRIVATE USE_STRIX_HALO)
    endif()

    target_link_libraries(BeanTensorV5DTypeGuardTests PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5DTypeGuardTests PRIVATE
            ${BT_O2}
            ${BT_ISA_AVX2}
    )
    add_test(NAME BeanTensorV5DTypeGuardTests COMMAND BeanTensorV5DTypeGuardTests)

    add_executable(BeanTensorV5GradDTypeTests tests/grad_dtype_tests.cpp)
    if(USE_HIP)
        target_compile_definitions(BeanTensorV5GradDTypeTests PRIVATE USE_HIP)
    elseif(USE_CUDA)
        target_compile_definitions(BeanTensorV5GradDTypeTests PRIVATE USE_CUDA)
    endif()
    if(USE_STRIX_HALO)
        target_compile_definitions(BeanTensorV5GradDTypeTests PRIVATE USE_STRIX_HALO)
    endif()

    target_link_libraries(BeanTensorV5GradDTypeTests PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5GradDTypeTests PRIVATE
            ${BT_O2}
            ${BT_ISA_AVX2}
    )
    add_test(NAME BeanTensorV5GradDTypeTests COMMAND BeanTensorV5GradDTypeTests)

    add_executable(BeanTensorV5DropoutTests tests/dropout_tests.cpp)
    if(USE_HIP)
        target_compile_definitions(BeanTensorV5DropoutTests PRIVATE USE_HIP)
    elseif(USE_CUDA)
        target_compile_definitions(BeanTensorV5DropoutTests PRIVATE USE_CUDA)
    endif()
    if(USE_STRIX_HALO)
        target_compile_definitions(BeanTensorV5DropoutTests PRIVATE USE_STRIX_HALO)
    endif()

    target_link_libraries(BeanTensorV5DropoutTests PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5DropoutTests PRIVATE
            ${BT_O2}
            ${BT_ISA_AVX2}
    )
    add_test(NAME BeanTensorV5DropoutTests COMMAND BeanTensorV5DropoutTests)

    add_executable(BeanTensorV5MaxPool2dTests tests/max_pool2d_tests.cpp)
    if(USE_HIP)
        target_compile_definitions(BeanTensorV5MaxPool2dTests PRIVATE USE_HIP)
    elseif(USE_CUDA)
        target_compile_definitions(BeanTensorV5MaxPool2dTests PRIVATE USE_CUDA)
    endif()
    if(USE_STRIX_HALO)
        target_compile_definitions(BeanTensorV5MaxPool2dTests PRIVATE USE_STRIX_HALO)
    endif()

    target_link_libraries(BeanTensorV5MaxPool2dTests PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5MaxPool2dTests PRIVATE
            ${BT_O2}
            ${BT_ISA_AVX2}
    )
    add_test(NAME BeanTensorV5MaxPool2dTests COMMAND BeanTensorV5MaxPool2dTests)

    add_executable(BeanTensorV5AvgPool2dTests tests/avg_pool2d_tests.cpp)
    if(USE_HIP)
        target_compile_definitions(BeanTensorV5AvgPool2dTests PRIVATE USE_HIP)
    elseif(USE_CUDA)
        target_compile_definitions(BeanTensorV5AvgPool2dTests PRIVATE USE_CUDA)
    endif()
    if(USE_STRIX_HALO)
        target_compile_definitions(BeanTensorV5AvgPool2dTests PRIVATE USE_STRIX_HALO)
    endif()

    target_link_libraries(BeanTensorV5AvgPool2dTests PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5AvgPool2dTests PRIVATE
            ${BT_O2}
            ${BT_ISA_AVX2}
    )
    add_test(NAME BeanTensorV5AvgPool2dTests COMMAND BeanTensorV5AvgPool2dTests)

    add_executable(BeanTensorV5SerializationTests tests/serialization_tests.cpp)
    if(USE_HIP)
        target_compile_definitions(BeanTensorV5SerializationTests PRIVATE USE_HIP)
    elseif(USE_CUDA)
        target_compile_definitions(BeanTensorV5SerializationTests PRIVATE USE_CUDA)
    endif()
    if(USE_STRIX_HALO)
        target_compile_definitions(BeanTensorV5SerializationTests PRIVATE USE_STRIX_HALO)
    endif()

    target_link_libraries(BeanTensorV5SerializationTests PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5SerializationTests PRIVATE
            ${BT_O2}
            ${BT_ISA_AVX2}
    )
    add_test(NAME BeanTensorV5SerializationTests COMMAND BeanTensorV5SerializationTests)

    add_executable(BeanTensorV5TransferAtomicTests tests/transfer_atomic_tests.cpp)
    if(USE_HIP)
        target_compile_definitions(BeanTensorV5TransferAtomicTests PRIVATE USE_HIP)
    elseif(USE_CUDA)
        target_compile_definitions(BeanTensorV5TransferAtomicTests PRIVATE USE_CUDA)
    endif()
    if(USE_STRIX_HALO)
        target_compile_definitions(BeanTensorV5TransferAtomicTests PRIVATE USE_STRIX_HALO)
    endif()

    target_link_libraries(BeanTensorV5TransferAtomicTests PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5TransferAtomicTests PRIVATE
            ${BT_O2}
            ${BT_ISA_AVX2}
    )
    add_test(NAME BeanTensorV5TransferAtomicTests COMMAND BeanTensorV5TransferAtomicTests)

    add_executable(BeanTensorV5OOMPolicyTests tests/oom_policy_tests.cpp)
    if(USE_HIP)
        target_compile_definitions(BeanTensorV5OOMPolicyTests PRIVATE USE_HIP)
    elseif(USE_CUDA)
        target_compile_definitions(BeanTensorV5OOMPolicyTests PRIVATE USE_CUDA)
    endif()
    if(USE_STRIX_HALO)
        target_compile_definitions(BeanTensorV5OOMPolicyTests PRIVATE USE_STRIX_HALO)
    endif()

    target_link_libraries(BeanTensorV5OOMPolicyTests PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5OOMPolicyTests PRIVATE
            ${BT_O2}
            ${BT_ISA_AVX2}
    )
    add_test(NAME BeanTensorV5OOMPolicyTests COMMAND BeanTensorV5OOMPolicyTests)

    add_executable(BeanTensorV5CNNTests tests/cnn_tests.cpp)
    if(USE_HIP)
        target_compile_definitions(BeanTensorV5CNNTests PRIVATE USE_HIP)
    elseif(USE_CUDA)
        target_compile_definitions(BeanTensorV5CNNTests PRIVATE USE_CUDA)
    endif()
    if(USE_STRIX_HALO)
        target_compile_definitions(BeanTensorV5CNNTests PRIVATE USE_STRIX_HALO)
    endif()

    target_link_libraries(BeanTensorV5CNNTests PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5CNNTests PRIVATE
            ${BT_O2}
            ${BT_ISA_AVX2}
    )
    add_test(NAME BeanTensorV5CNNTests COMMAND BeanTensorV5CNNTests)

    add_executable(BeanTensorV5CsvTests tests/csv_loader_tests.cpp)
    if(USE_HIP)
        target_compile_definitions(BeanTensorV5CsvTests PRIVATE USE_HIP)
    elseif(USE_CUDA)
        target_compile_definitions(BeanTensorV5CsvTests PRIVATE USE_CUDA)
    endif()
    if(USE_STRIX_HALO)
        target_compile_definitions(BeanTensorV5CsvTests PRIVATE USE_STRIX_HALO)
    endif()

    target_link_libraries(BeanTensorV5CsvTests PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5CsvTests PRIVATE
            ${BT_O2}
            ${BT_ISA_AVX2}
    )
    add_test(NAME BeanTensorV5CsvTests COMMAND BeanTensorV5CsvTests)

    if (TARGET BeanTensorV5)
        add_test(NAME mnist_demo COMMAND BeanTensorV5)
        set_tests_properties(mnist_demo PROPERTIES LABELS mnist WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
        add_test(NAME mnist_cnn COMMAND BeanTensorV5CNN --train-rows 2048 --test-rows 512 --epochs 1)
        set_tests_properties(mnist_cnn PROPERTIES LABELS mnist WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
        add_test(NAME csv_demo COMMAND BeanTensorV5CSVDemo)
        set_tests_properties(csv_demo PROPERTIES WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    endif()

    if (BUILD_PYTHON_BINDINGS)
        add_test(NAME bindings_smoke
                 COMMAND "${BEANTENSOR_PYTHON3_EXECUTABLE}" ${CMAKE_SOURCE_DIR}/tests/bindings_smoke.py)
        set_tests_properties(bindings_smoke PROPERTIES
                ENVIRONMENT "PYTHONPATH=$<TARGET_FILE_DIR:beantensor>"
                WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

        # btui core logic (python/btui.py, no curses): stdlib unittest, runs
        # directly as a script via its unittest.main() entry point.
        add_test(NAME btui_logic
                 COMMAND "${BEANTENSOR_PYTHON3_EXECUTABLE}" ${CMAKE_SOURCE_DIR}/tests/btui_logic_tests.py)
        set_tests_properties(btui_logic PROPERTIES
                ENVIRONMENT "PYTHONPATH=$<TARGET_FILE_DIR:beantensor>"
                WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

        # btui curses front-end: same unittest style against the headless
        # BufferScreen backend (no terminal needed).
        add_test(NAME btui_ui
                 COMMAND "${BEANTENSOR_PYTHON3_EXECUTABLE}" ${CMAKE_SOURCE_DIR}/tests/btui_ui_tests.py)
        set_tests_properties(btui_ui PROPERTIES
                ENVIRONMENT "PYTHONPATH=$<TARGET_FILE_DIR:beantensor>"
                WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

        # GPU variant: same script with --gpu, synthetic training on
        # Device::GPU. Registered only when the build has a GPU backend.
        if (USE_CUDA OR USE_HIP)
            add_test(NAME bindings_gpu
                     COMMAND "${BEANTENSOR_PYTHON3_EXECUTABLE}" ${CMAKE_SOURCE_DIR}/tests/bindings_smoke.py --gpu)
            set_tests_properties(bindings_gpu PROPERTIES
                    ENVIRONMENT "PYTHONPATH=$<TARGET_FILE_DIR:beantensor>"
                    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
        endif ()

        # Full-run parity contract: digits.py must reproduce the C++ demo's
        # epoch accuracy/loss fields bit-for-bit (wall time stripped before
        # the diff). Skips with exit 0 when the MNIST IDX files are absent.
        # The C++ side runs the full 60k/10k/3-epoch pass; the script also
        # asserts exactly 3 epoch lines per side so an empty stream can never
        # diff green.
        # Skip contract: on GPU-backend builds the C++ demo prints both a CPU
        # and a GPU set of epoch lines that the diff cannot attribute, so the
        # test can never pass there — BT_GPU_BACKEND=1 tells the script to
        # SKIP itself (exit 0) without probing hardware.
        if (TARGET BeanTensorV5)
            add_test(NAME mnist_parity
                     COMMAND bash ${CMAKE_SOURCE_DIR}/tests/mnist_parity.sh
                             $<TARGET_FILE:BeanTensorV5>
                             $<TARGET_FILE_DIR:beantensor>)
            set_tests_properties(mnist_parity PROPERTIES
                    LABELS mnist
                    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
            if (USE_CUDA OR USE_HIP)
                set_tests_properties(mnist_parity PROPERTIES
                        ENVIRONMENT "BT_GPU_BACKEND=1")
            endif ()
        endif ()

        # Same parity contract for the CNN demo: python/cnn.py must reproduce
        # the BeanTensorV5CNN binary's epoch accuracy/loss fields bit-for-bit
        # (wall time stripped before the diff). Skips with exit 0 when the
        # MNIST IDX files are absent. Both sides run the full 60k/10k
        # 2-epoch pass and the script asserts exactly 2 epoch lines per side,
        # so this is the slowest entry in the suite.
        # Skip contract: same as mnist_parity — GPU-backend builds make the
        # C++ demo emit CPU and GPU epoch lines, so BT_GPU_BACKEND=1 makes
        # the script SKIP itself (exit 0) without probing hardware.
        if (TARGET BeanTensorV5CNN)
            add_test(NAME cnn_parity
                     COMMAND bash ${CMAKE_SOURCE_DIR}/tests/cnn_parity.sh
                             $<TARGET_FILE:BeanTensorV5CNN>
                             $<TARGET_FILE_DIR:beantensor>)
            set_tests_properties(cnn_parity PROPERTIES
                    LABELS mnist
                    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
            if (USE_CUDA OR USE_HIP)
                set_tests_properties(cnn_parity PROPERTIES
                        ENVIRONMENT "BT_GPU_BACKEND=1")
            endif ()
        endif ()
    endif ()

    add_executable(BeanTensorV5Benchmarks benchmark/benchmark.cpp)
    if(USE_HIP)
        target_compile_definitions(BeanTensorV5Benchmarks PRIVATE USE_HIP)
    elseif(USE_CUDA)
        target_compile_definitions(BeanTensorV5Benchmarks PRIVATE USE_CUDA)
    endif()
    if(USE_STRIX_HALO)
        target_compile_definitions(BeanTensorV5Benchmarks PRIVATE USE_STRIX_HALO)
    endif()

    target_link_libraries(BeanTensorV5Benchmarks PRIVATE BeanTensorV5Core)
    target_compile_options(BeanTensorV5Benchmarks PRIVATE
            ${BT_O2}
            ${BT_ISA_AVX2}
    )
    add_test(NAME benchmark_smoke COMMAND BeanTensorV5Benchmarks --smoke)

    add_test(NAME gradient_parity_smoke COMMAND BeanTensorV5GradientParity --smoke)
    set_tests_properties(gradient_parity_smoke PROPERTIES WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    add_test(NAME gradient_parity
             COMMAND bash comparison/run_gradient_parity.sh --build-dir ${CMAKE_BINARY_DIR})
    set_tests_properties(gradient_parity PROPERTIES WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    if (USE_CUDA OR USE_HIP)
        add_test(NAME gradient_parity_gpu
                 COMMAND bash comparison/run_gradient_parity.sh --build-dir ${CMAKE_BINARY_DIR} --device gpu)
        set_tests_properties(gradient_parity_gpu PROPERTIES WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    endif()
endif()

if(USE_HIP)
    target_compile_definitions(BeanTensorV5Core PRIVATE USE_HIP)
    target_compile_definitions(BeanTensorV5GradientParity PRIVATE USE_HIP)
elseif(USE_CUDA)
    # target_compile_definitions(BeanTensorV5Core PRIVATE USE_CUDA)
    target_compile_definitions(BeanTensorV5GradientParity PRIVATE USE_CUDA)
endif()
if(USE_STRIX_HALO)
    target_compile_definitions(BeanTensorV5Core PRIVATE USE_STRIX_HALO)
endif()

option(BEANTENSOR_VERIFY "Run the Verifications/*.sh hygiene checks on every build (requires a git work tree)" ON)
if (BEANTENSOR_VERIFY)
add_custom_target(verify ALL
        COMMAND bash ${CMAKE_SOURCE_DIR}/Verifications/run_all.sh ${CMAKE_SOURCE_DIR} ${CMAKE_BINARY_DIR}
        COMMENT "running verifications"
        VERBATIM
)
if(TARGET BeanTensorV5)
    add_dependencies(BeanTensorV5 verify)
endif()
add_dependencies(BeanTensorV5Core verify)
endif()

find_package(Doxygen QUIET)
if(DOXYGEN_FOUND)
    add_custom_target(docs
            COMMAND ${DOXYGEN_EXECUTABLE} ${CMAKE_SOURCE_DIR}/Doxyfile
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
            COMMENT "Generating API documentation"
    )
else()
    add_custom_target(docs
            COMMAND ${CMAKE_COMMAND} -E echo "doxygen not found -- install doxygen to generate API docs"
            COMMENT "Doxygen unavailable"
    )
endif()
