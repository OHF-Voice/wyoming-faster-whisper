# Jetson Xavier NX with JetPack 5

The original deployment used L4T R35.6.5, CUDA 11.4, cuDNN 8.6,
CTranslate2 4.4.0, faster-whisper 1.2.1 and Wyoming Faster Whisper 3.9.1
on Python 3.9. Current main requires Python 3.11 or newer. Rebuild the
wheel for the interpreter in your ARM64 image. The steps below adapt
the original build and still need hardware validation on current main.

## Cross-compile CTranslate2

Install OpenBLAS development files on the NX. The included patch divides
the accumulator before conversion to bfloat16 for CUDA 11.4.

Clone CTranslate2 v4.4.0 on both machines; the x86_64 build host checkout needs its
submodules (`git submodule update --init --depth 1 --jobs 4`). Apply
`ctranslate2-4.4.0-cuda11.patch` to the x86_64 build host checkout with `git apply`.

Copy the target sysroot from the NX into
`/workspace/nx-rootfs`, including `/usr/include`,
`/usr/lib/aarch64-linux-gnu`, `/lib/aarch64-linux-gnu`, and
`/usr/local/cuda-11.4/targets/aarch64-linux/{include,lib}`.
Absolute symlinks from Ubuntu alternatives must be repaired inside the
*copy*: `cudnn*.h` in `/usr/include`, `cblas.h` and
`openblas_config.h` in `/usr/include/aarch64-linux-gnu`, and
`libpthread.so`, `libcudnn.so`, and `libopenblas.so` in the arm64
library directories. Use relative links to the corresponding files in
the copied sysroot. The NX's installed files do not need modification.

The build used NVIDIA's
`nvcr.io/nvidia/jetpack-linux-aarch64-crosscompile-x86:5.1.2` image.
The proposed 5.1.8 tag was unavailable. The toolchain file mounted as
`/workspace/toolchain-aarch64.cmake` contained:

```cmake
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)
set(CMAKE_SYSROOT /workspace/nx-rootfs)
set(CMAKE_C_COMPILER /usr/bin/aarch64-linux-gnu-gcc)
set(CMAKE_CXX_COMPILER /usr/bin/aarch64-linux-gnu-g++)
set(CMAKE_FIND_ROOT_PATH /workspace/nx-rootfs)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
```

The successful CMake configuration used these options (with the source
at `/workspace/CTranslate2`):

```sh
cmake -S /workspace/CTranslate2 -B /workspace/CTranslate2/build-cross \
  -DCMAKE_TOOLCHAIN_FILE=/workspace/toolchain-aarch64.cmake \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/ct2 \
  -DWITH_CUDA=ON -DWITH_CUDNN=ON -DWITH_OPENBLAS=ON -DWITH_MKL=OFF \
  -DOPENMP_RUNTIME=COMP -DCUDA_ARCH_LIST=7.2 \
  -DCUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda-11.4 \
  -DCUDA_TOOLKIT_INCLUDE=/workspace/nx-rootfs/usr/local/cuda-11.4/targets/aarch64-linux/include \
  -DCUDA_CUDART_LIBRARY=/workspace/nx-rootfs/usr/local/cuda-11.4/targets/aarch64-linux/lib/libcudart.so \
  -DCUDA_cublas_LIBRARY=/workspace/nx-rootfs/usr/local/cuda-11.4/targets/aarch64-linux/lib/libcublas.so \
  -DCUDNN_INCLUDE_DIR=/workspace/nx-rootfs/usr/include \
  -DCUDNN_LIBRARIES=/workspace/nx-rootfs/usr/lib/aarch64-linux-gnu/libcudnn.so.8.6.0 \
  -DOPENBLAS_INCLUDE_DIR=/workspace/nx-rootfs/usr/include/aarch64-linux-gnu \
  -DOPENBLAS_LIBRARY=/workspace/nx-rootfs/usr/lib/aarch64-linux-gnu/openblas-pthread/libopenblas.so
cmake --build /workspace/CTranslate2/build-cross -j8
DESTDIR=/workspace/staging cmake --install /workspace/CTranslate2/build-cross
```

The staged `/workspace/staging/opt/ct2` directory was copied to
`/opt/ct2` on the NX, and `/opt/ct2/lib` was added to
`/etc/ld.so.conf.d/ctranslate2.conf` followed by `ldconfig`.

## Build on the NX

Use Python 3.11 with development headers, setuptools, wheel, pybind11
and numpy installed. From CTranslate2 v4.4.0's Python source directory
run `CTRANSLATE2_ROOT=/opt/ct2 python3.11 setup.py bdist_wheel`.
Prepare a new build directory with the following contents:

- `ct2/` copied from the staged /opt/ct2 tree
- the resulting ARM64 cp311 wheel
- this checkout in `wyoming-faster-whisper/`

Use a JetPack 5 compatible ARM64 base with Python 3.11, pip, OpenBLAS,
CUDA 11.4 and cuDNN 8.6. Set JETSON_BASE to that image. From the build directory:

```sh
docker build --build-arg JETSON_BASE="${JETSON_BASE:?set JETSON_BASE}" \
  -f wyoming-faster-whisper/jetson/Dockerfile.whisper -t wyoming-whisper:xavier .
docker compose -f wyoming-faster-whisper/jetson/docker-compose.xavier-nx.yaml up -d
```

The example listens on TCP port 10300 on all interfaces. Use it on a
trusted network. Test with a Wyoming client and a short spoken request.
Base INT8 worked alongside Voice Match on the original deployment.
A model that cannot fit in memory at startup will still fail. The single
500 ms retry only covers CUDA allocation failures during transcription.
