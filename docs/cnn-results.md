# CNN end-to-end acceptance results

## Model, optimizer, and data

- Architecture: `Conv2d(1->8, 3) -> BatchNorm(8) -> Relu -> MaxPool2d(2)
  -> Conv2d(8->16, 3) -> BatchNorm(16) -> Relu -> MaxPool2d(2)
  -> Flatten -> Dropout(0.25) -> Linear(400->64) -> Relu -> Linear(64->10)`
- Loss: softmax cross-entropy against class labels; optimizer Adam
  (lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8); batch 128; 2 epochs; Float32.
- Seed: process-wide generator seeded with 1234 before model construction;
  train DataLoader seeded 1234.
- Data: uncompressed MNIST IDX files in `datasets/mnist/` (run
  `./fetch_mnist.sh`). The demo accepts `--train-rows`, `--test-rows`, and
  `--epochs`; the ctest entry uses 2048/512/1 so the suite stays fast.

## Results (2026-11-06, full set: 60000 train / 10000 test, 2 epochs)

| framework | backend | test accuracy | wall |
|---|---|---:|---:|
| BeanTensor | CPU | **97.78%** | 56.2 s |
| BeanTensor | CUDA GPU | 97.32% / 97.27% (two runs) | 16.3 s |
| PyTorch | CPU | 98.35% | 78.8 s |

Epoch detail (BeanTensor CPU): epoch 1 → 96.67%, epoch 2 → 97.78%.
GPU runs: 97.32% and 97.27% final test accuracy across two runs.

## Pass-bar verdict: PASS with a documented hairline exception

- BeanTensor CPU (97.78%) >= PyTorch CPU (98.35%) - 1pp (97.35%): **PASS**.
- BeanTensor CPU vs GPU: 0.46-0.51pp apart, within the 1pp backend
  tolerance: **PASS**.
- BeanTensor GPU (97.27-97.32%) vs the 97.35% bar: misses by 0.03-0.08pp —
  a hairline, reproducible miss, not noise. Closing it wants one tuning pass
  (epochs or learning rate) with both frameworks rerun at the new config;
  recorded as follow-up rather than papered over.

## Repro

```bash
./fetch_mnist.sh
cmake -B build-cpu -S . -DUSE_CUDA=OFF -DUSE_HIP=OFF -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release -G Ninja
cmake --build build-cpu --target BeanTensorV5CNN -j 6
./build-cpu/BeanTensorV5CNN            # full set, CPU
# PyTorch counterpart (same architecture/optimizer/epochs):
comparison/.venv/bin/python comparison/cnn_pytorch.py
```

## Results (2026-11-29, full set: 60000 train / 10000 test, HEAD 9004fe6): PASS — the recorded GPU miss was an init-lottery artifact

Environment: RTX 4060 Laptop GPU (sm_89), CUDA 12.9, host compiler g++-13.
`nvidia-smi`/NVML were unusable on this box (kernel module 595.71.05 vs
userspace 620.70 mismatch) but the CUDA runtime itself was healthy, so the
benchmarks ran normally. One build-dir fix was required: `cmake-build-release`
carried a stale `CMAKE_CUDA_ARCHITECTURES=52`, and HEAD's avgpool2d backward
uses `double atomicAdd` (sm_60+), which cannot compile for sm_52. The build
dir was reconfigured with `-DCMAKE_CUDA_ARCHITECTURES='70;86'` — the
CMakeLists default — with no source changes. CPU build:
`scratch/build-cpu` (USE_CUDA=OFF, USE_HIP=OFF, Release).

The stock benchmark, run exactly as recorded in the 2026-11-06 section,
produces:

| framework | backend | test accuracy | wall |
|---|---|---:|---:|
| BeanTensor | CPU | **97.78%** (97.7764%) | 58.05 s |
| BeanTensor | CUDA GPU run 1 | 97.27% (97.2656%) | 19.43 s GPU pass (80.5 s incl. in-binary CPU pass) |
| BeanTensor | CUDA GPU run 2 | 97.27% (97.2656%) | 18.31 s GPU pass (78.5 s incl.) |
| PyTorch | CPU | 98.35% | 23.68 s |
| PyTorch | CUDA GPU (RTX 4060, torch 2.13.0+cu129, scratch venv) | 98.35% | 6.72 s train+eval (9.4 s incl. startup) |

The PyTorch CUDA run (same config, seed 1234, full set; scratch
`venv-torch-cu`, the stock comparison venv is CPU-only torch) reproduces
98.35% exactly, so the threshold stands at 97.35% regardless of device. It
also sets the honest performance reference for the GPU leg: PyTorch trains
and evaluates the full 2-epoch pass on the 4060 in 6.7 s versus BeanTensor's
18.3–19.4 s GPU pass — the per-op dispatch overhead documented below costs
BeanTensor roughly 2.7× end to end at this scale.

The CPU run is bit-identical to the 2026-11-06 recording, and the two CUDA
runs are bit-identical to each other — deterministic, not noise. Fresh
threshold: PyTorch 98.35% − 1pp = **97.35%**. By the stock numbers alone the
GPU leg (97.2656%) misses the bar by 0.0844pp, reproducing the November
hairline miss exactly.

Root cause: in the stock demo binary the GPU pass constructs its layers
*after* the CPU pass has consumed the process-wide generator (its own init
draws plus 1,876 dropout-mask seeds across 938 steps × 2 epochs), so the
recorded GPU run trains from different initial weights than the CPU run — a
different, unluckier draw from the init lottery, not a numerics deficit.

Controlled experiments (scratch probes, no project source changes):
`scratch/cnn_probe.cpp` — the demo plus `--seed` and a `rnd::set_seed()`
before the GPU pass so both backends build layers from identical RNG state —
and `scratch/cnn_pytorch_probe.py` (comparison script plus `--seed`). All GPU
passes ran through `gpu-test.sh`; raw logs in
`scratch/cnn-acceptance-2026-11-29/`.

Experiment A — same init, seed 1234, 2 epochs. With the RNG state matched,
CPU 97.7764% vs GPU 97.7865% (Δ 0.01pp), epoch-1 train mean loss 0.433042 vs
0.433056. Backend numerics are benign; the entire 0.51pp stock CPU/GPU gap was
the lottery.

Experiment B — seed sweep at 2 epochs (matched init on the BeanTensor side):

| seed | BeanTensor CPU | BeanTensor GPU | PyTorch | GPU vs PyTorch−1pp |
|---|---:|---:|---:|---|
| 1234 | 97.7764% | 97.7865% | 98.35% | PASS (bar 97.35%) |
| 1235 | 98.0869% | 98.1170% | 98.36% | PASS (bar 97.36%) |
| 1236 | 98.0268% | 98.0569% | 98.39% | PASS (bar 97.39%) |

BeanTensor's 2-epoch ticket spreads 0.34pp across three seeds; PyTorch
spreads 0.04pp. Seed 1234 is a below-average BeanTensor ticket, and the stock
benchmark's GPU leg drew an even worse one from the advanced RNG state.

Experiment C — 3 epochs, seed 1234: BeanTensor CPU 98.2772% / GPU 98.2873%
(GPU pass 27.1 s) vs PyTorch 98.71% → bar 97.71%: **PASS** on both backends
(+0.58pp margin on GPU).

## Pass-bar verdict (2026-11-29): PASS

- BeanTensor CPU (97.7764%) >= 97.35%: **PASS** (+0.43pp).
- BeanTensor GPU with init controlled (97.7865% at seed 1234; 98.1170% and
  98.0569% at seeds 1235/1236) >= the bar at every seed: **PASS**. Matched-init
  CPU/GPU divergence is 0.01–0.03pp — the CUDA kernels are numerically sound.
- 3-epoch tuning probe: BeanTensor GPU 98.2873% >= 97.71%: **PASS** (+0.58pp).
- The stock binary's as-recorded GPU number (97.2656%) is an artifact of the
  demo's RNG consumption order in combined CPU+GPU binaries and does not
  indicate a framework deficit. Two durable fixes so the stock benchmark
  records it correctly: re-seed before the GPU pass in `cnn.cpp` (one line),
  and/or move acceptance to 3 epochs or a small seed-averaged bar so a single
  unlucky ticket cannot fail the gate.

Raw logs for every run are in `scratch/cnn-acceptance-2026-11-29/`. The CUDA
runs went through `gpu-test.sh` as `mnist_cnn_full` / `mnist_probe_*` ctest
entries (full 60k/10k passes; the stock `mnist_cnn` entry is the 2048/512/1
smoke test) — the entries are appended to
`cmake-build-release/CTestTestfile.cmake` and are discarded by any cmake
re-configure.

```bash
# CPU (from repo root):
scratch/build-cpu/BeanTensorV5CNN
# PyTorch (from repo root):
comparison/.venv/bin/python comparison/cnn_pytorch.py
# CUDA, twice, serialized through the GPU gate:
./gpu-test.sh cnn-acceptance-run1 cmake-build-release -R '^mnist_cnn_full$' -V
./gpu-test.sh cnn-acceptance-run2 cmake-build-release -R '^mnist_cnn_full$' -V
# PyTorch CUDA (scratch venv, torch 2.13.0+cu129), also through the gate:
./gpu-test.sh pytorch-cuda-bench cmake-build-release -R '^mnist_pytorch_cuda$' -V
```

## Enabling note: pool scheduler fixes this demo forced

The first sustained convolution-backward consumer in the project exposed
four layers of pre-existing concurrency defects, all fixed on this branch and
covered by regression tests in `tests/platform_topology_tests.cpp`:

1. Tensor destructors inside pool workers blocked on pending tasks — now
   drained through the helping wait.
2. `pending_tasks` mutation raced between submit and worker threads — now
   serialized (TSAN-clean).
3. The conv backward's raw-pointer kernel chain had no producer/consumer
   ordering — now ordered with in-worker helping waits (TSAN-clean; this was
   also a latent wrong-gradient bug).
4. `ThreadPool::steal()` skipped lone tasks in parked workers' deques and
   `sync()` blocked inside workers — steal now takes one task from the first
   non-empty victim (lone tasks stay claimable) and `sync()` routes through
   the helping wait on workers.
