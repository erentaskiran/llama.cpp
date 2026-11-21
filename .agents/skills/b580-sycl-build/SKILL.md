---
name: b580-sycl-build
description: Build and verify ggml-sycl (native Arc B580 BMG AOT, DPC++ 7.2.0, oneMKL 2026.2, oneDNN 3.12, Level Zero API) and ggml-vulkan in llama.cpp-bonsai-b580 or its worktrees.
---

# B580 SYCL & Vulkan Build / Verification Procedure

Always run commands from the repository checkout root (`REPO`).

## Environment paths (shared read-only toolchains on host)
- DPC++ 7.2.0 (`clang`/`clang++` 23.1.1): `/home/eren/src/XeStrata/.tools/intel-llvm/install`
- oneDNN 3.12 SYCL (Intel GPU): `/home/eren/src/XeStrata/build-xe/onednn`
- Level Zero SDK headers: `/home/eren/src/XeStrata/.tools/intel-llvm/build/_deps/level-zero-loader-src`
- oneMKL 2026.2.1 SYCL + `libze_loader.so`: `/home/eren/llama.cpp-bonsai-b580/.sycl-env`
- Model: `/home/eren/models/prism-ml/Ternary-Bonsai-2-27B-PTQ1_0.gguf`
- PPL corpus: `/home/eren/bonsai-bench/ppl/wiki.test.raw`

## Configure & Build SYCL (B580 native BMG AOT)
Use build directory `build-sycl` inside `REPO` (already git-ignored via `.git/info/exclude` or pass `build-sycl` and do NOT commit build artifacts).

```bash
export PATH="/home/eren/src/XeStrata/.tools/intel-llvm/install/bin:$PATH"
export MKLROOT="/home/eren/llama.cpp-bonsai-b580/.sycl-env"
cmake -B build-sycl -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/home/eren/src/XeStrata/.tools/intel-llvm/install/bin/clang \
  -DCMAKE_CXX_COMPILER=/home/eren/src/XeStrata/.tools/intel-llvm/install/bin/clang++ \
  -DGGML_SYCL=ON \
  -DGGML_SYCL_TARGET=INTEL \
  -DGGML_SYCL_F16=ON \
  -DGGML_SYCL_DEVICE_ARCH=bmg \
  -DLEVEL_ZERO_V1_SDK_PATH=/home/eren/src/XeStrata/.tools/intel-llvm/build/_deps/level-zero-loader-src \
  -DLEVEL_ZERO_V1_SDK_LIB_PATH=/home/eren/llama.cpp-bonsai-b580/.sycl-env/lib \
  -DMKL_DIR=/home/eren/llama.cpp-bonsai-b580/.sycl-env/lib/cmake/mkl \
  -DDNNL_DIR=/home/eren/src/XeStrata/build-xe/onednn/lib/cmake/dnnl \
  -DCMAKE_PREFIX_PATH="/home/eren/llama.cpp-bonsai-b580/.sycl-env;/home/eren/src/XeStrata/build-xe/onednn" \
  -DCMAKE_EXE_LINKER_FLAGS="-L/home/eren/llama.cpp-bonsai-b580/.sycl-env/lib -Wl,-rpath,/home/eren/src/XeStrata/.tools/intel-llvm/install/lib:/home/eren/llama.cpp-bonsai-b580/.sycl-env/lib:/home/eren/src/XeStrata/build-xe/onednn/lib" \
  -DCMAKE_SHARED_LINKER_FLAGS="-L/home/eren/llama.cpp-bonsai-b580/.sycl-env/lib -Wl,-rpath,/home/eren/src/XeStrata/.tools/intel-llvm/install/lib:/home/eren/llama.cpp-bonsai-b580/.sycl-env/lib:/home/eren/src/XeStrata/build-xe/onednn/lib" \
  -DLLAMA_BUILD_TESTS=ON
cmake --build build-sycl -j4 --target test-backend-ops llama-bench llama-perplexity
```

## Run SYCL binaries
```bash
export LD_LIBRARY_PATH="/home/eren/src/XeStrata/.tools/intel-llvm/install/lib:/home/eren/llama.cpp-bonsai-b580/.sycl-env/lib:/home/eren/src/XeStrata/build-xe/onednn/lib:$PWD/build-sycl/bin"
export ONEAPI_DEVICE_SELECTOR="level_zero:0"
```

## Configure & Build Vulkan
NEVER set `LD_LIBRARY_PATH` when running Vulkan binaries! Always `unset LD_LIBRARY_PATH` and set `GGML_VK_VISIBLE_DEVICES=1` (Arc B580; device 0 is AMD iGPU).
```bash
unset LD_LIBRARY_PATH
cmake -B build-vk -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DLLAMA_BUILD_TESTS=ON
cmake --build build-vk -j4 --target test-backend-ops llama-bench
```

## Cleanliness
Before finishing / committing in a worktree, remove temporary build directories (`rm -rf build-sycl build-vk`) OR ensure `git status --short` prints nothing (`build-*` may not be in `.gitignore` in worktrees unless added to `.gitignore`).
