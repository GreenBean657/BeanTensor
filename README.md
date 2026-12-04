[![YES: AI](https://raw.githubusercontent.com/GreenBean657/pro-ai-badge/master/badge.png)](https://github.com/GreenBean657/pro-ai-badge)

# BeanTensor

BeanTensor is a from-scratch C++23 tensor and machine-learning framework with CPU (scalar, AVX2, AVX-512), CUDA, and HIP/ROCm backends. It provides tensors, autograd, neural-network modules, and first-order optimizers built directly on the CUDA/ROCm runtimes and compiler intrinsics, with no external ML libraries.

## Build

BeanTensor builds for exactly one GPU backend, or none at all for a CPU-only build. A bare configure builds CPU-only; select a GPU backend with `-DBEANTENSOR_BACKEND`:

```bash
# CPU only
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel

# CUDA
cmake -B build -S . -DBEANTENSOR_BACKEND=CUDA -DCMAKE_BUILD_TYPE=Release

# HIP/ROCm
cmake -B build -S . -DBEANTENSOR_BACKEND=HIP -DCMAKE_BUILD_TYPE=Release
```

Add `-DBUILD_TESTING=ON` to build the test suite.

### Windows

You need Visual Studio 2022 (the Build Tools install with the C++ workload is enough) and CMake. Run every command below from an **x64 Native Tools Command Prompt** so the MSVC compiler is on PATH, and use the Ninja generator:

```powershell
cmake -B build -S . -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

Backend notes:

- **CPU:** the Visual Studio generator also works if you prefer it.
- **CUDA:** install the CUDA 12.9 toolkit, or, on a machine where you have no admin rights, unpack the official NVIDIA redistributable zip components (nvcc, cudart, CCCL headers, cuBLAS) into `build/toolkit/cuda-12.9` and CMake picks them up automatically. Either way, use the Ninja generator: the Visual Studio generator only finds CUDA when it came from the installer.
- **HIP:** not supported on Windows. The HIP backend needs rocBLAS, which AMD only ships for Linux, so HIP builds are Linux-only.

### Python bindings

Add `-DBUILD_PYTHON_BINDINGS=ON` to any configure above. The build needs pybind11 and Python development headers; the least painful setup is one venv used consistently:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install "pybind11>=3.0" numpy
cmake -B build -S . -DBUILD_PYTHON_BINDINGS=ON -DPython3_EXECUTABLE=$PWD/.venv/bin/python
```

On Windows, activate the venv before running CMake instead of passing `-DPython3_EXECUTABLE`.

For CPU-only Python use, `pip install beantensor` gets you a prebuilt wheel with none of the above.

**CUDA backend toolchain (Linux):** requires nvcc 12.9 or newer. The default architecture list is `70 75 86`; CUDA 13 dropped sm_70 (Volta), so on 13.x pass a list without it (e.g. `-DCMAKE_CUDA_ARCHITECTURES="75;86"`) — the configure stops with a clear error if 70 is requested on 13.x. On CUDA 12.9 with glibc ≥ 2.41 (Ubuntu 25.10+, Fedora 42+, current Arch) you must apply a one-time 6-line patch to a CUDA toolkit header; the build verification fails and prints the exact command if it is missing. See [CUDA_GLIBC_PATCH.md](CUDA_GLIBC_PATCH.md) for what the patch does and why it is safe.

**HIP/ROCm backend toolchain (Linux):** requires ROCm with `hip` and `rocblas`.

## Documentation

- [`docs/architecture.md`](docs/architecture.md) — user-visible semantics: backends, tensors, autograd, modules, and training utilities.
- [`docs/quickstart.md`](docs/quickstart.md) — copy-paste MNIST training example and CPU-only build command.
- [`docs/python-api.md`](docs/python-api.md) — reference for the `beantensor` Python module.
- [`docs/btui.md`](docs/btui.md) — usage guide for the interactive training UI.
- [`docs/dev/mnist-results.md`](docs/dev/mnist-results.md) — end-to-end MNIST acceptance results and repro commands.
- [`docs/dev/`](docs/dev/) — maintainer material: benchmark history, acceptance evidence, the parity harness, the `.bt` byte-layout spec, and the btui/dashboard/transfer internals.
- API reference: `cmake --build build --target docs` (requires Doxygen).
- GitHub Pages: enable Pages in the repo settings (`Settings → Pages → Source: GitHub Actions`) to publish the Doxygen site from the workflow in `.github/workflows/docs.yml`.

## License

MIT. See [LICENSE](LICENSE).
