#!/usr/bin/env bash
# Build NAM module for Move Anything (ARM64)
#
# Two-phase build:
#   1. Build NeuralAudio as a static library via CMake cross-compilation
#   2. Compile nam_plugin.cpp and link against libNeuralAudio.a
#
# Automatically uses Docker for cross-compilation if needed.
# Set CROSS_PREFIX to skip Docker (e.g., for native ARM builds).
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
IMAGE_NAME="move-anything-nam-builder"

# Check if we need Docker
if [ -z "$CROSS_PREFIX" ] && [ ! -f "/.dockerenv" ]; then
    echo "=== NAM Module Build (via Docker) ==="
    echo ""

    # Build Docker image if needed
    if ! docker image inspect "$IMAGE_NAME" &>/dev/null; then
        echo "Building Docker image (first time only)..."
        docker build -t "$IMAGE_NAME" -f "$SCRIPT_DIR/Dockerfile" "$REPO_ROOT"
        echo ""
    fi

    # Run build inside container
    echo "Running build..."
    docker run --rm \
        -v "$REPO_ROOT:/build" \
        -u "$(id -u):$(id -g)" \
        -w /build \
        "$IMAGE_NAME" \
        ./scripts/build.sh

    echo ""
    echo "=== Done ==="
    exit 0
fi

# === Actual build (runs in Docker or with cross-compiler) ===
CROSS_PREFIX="${CROSS_PREFIX:-aarch64-linux-gnu-}"

cd "$REPO_ROOT"

echo "=== Building NAM Module ==="
echo "Cross prefix: $CROSS_PREFIX"

# Create build directories. Wipe dist/nam first so stale files from a
# previous build (e.g. removed/renamed models) don't get repackaged.
mkdir -p build/neuralaudio
rm -rf dist/nam
mkdir -p dist/nam

# --- Unloadability ---
# glibc pins any DSO that exports an STB_GNU_UNIQUE symbol NODELETE: dlclose
# never unmaps it. Measured on a Move 2026-10-03: Dexed stayed mapped after
# unload and a reload reused the replaced, deleted file. g++ emits UNIQUE for
# statics inside inline functions and inline static data members (Eigen's
# manage_caching_sizes cache, NeuralAudio::NeuralModel::lstmLoadMode, ...),
# so every C++ translation unit -- NeuralAudio's CMake build AND nam_plugin.cpp
# -- is compiled with -fno-gnu-unique, and the static archives' symbols are
# kept out of .dynsym with --exclude-libs,ALL. The entry point
# move_audio_fx_init_v2 is defined in nam_plugin.cpp, so it stays exported.
# Check: readelf -W --dyn-syms nam.so | awk '$5=="UNIQUE"' -> 0.
NO_UNIQUE_FLAGS="-fno-gnu-unique"

# --- Phase 1: Build NeuralAudio static library via CMake ---
echo ""
echo "--- Phase 1: Building NeuralAudio static library ---"

# Create CMake toolchain file for cross-compilation
cat > build/aarch64-toolchain.cmake << 'TOOLCHAIN_EOF'
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)
set(CMAKE_C_COMPILER aarch64-linux-gnu-gcc)
set(CMAKE_CXX_COMPILER aarch64-linux-gnu-g++)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
TOOLCHAIN_EOF

cmake -S deps/NeuralAudio -B build/neuralaudio \
    -DCMAKE_TOOLCHAIN_FILE="$REPO_ROOT/build/aarch64-toolchain.cmake" \
    -DCMAKE_CXX_STANDARD=20 \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_FLAGS="-Ofast -mcpu=cortex-a72 -DNDEBUG $NO_UNIQUE_FLAGS" \
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
    -DBUILD_UTILS=OFF \
    -DBUILD_NAMCORE=ON \
    -DNAM_ENABLE_A2_FAST=ON \
    -DBUILD_STATIC_RTNEURAL=OFF \
    -DWAVENET_FRAMES=128 \
    -DBUFFER_PADDING=8

# NeuralAudio is an OBJECT library (A2 support needs NAM Core); build just it
# and the libraries it links, not the C API shared library.
cmake --build build/neuralaudio --target NeuralAudio -j"$(nproc)"

echo "NeuralAudio static library built."

# --- Phase 2: Compile NAM plugin and link ---
echo ""
echo "--- Phase 2: Compiling NAM plugin ---"

# The NeuralAudio objects, plus RTNeural's static library when it was built
NA_OBJS=$(find build/neuralaudio/NeuralAudio/CMakeFiles/NeuralAudio.dir -name "*.o" | sort)
RT_LIB=$(find build/neuralaudio -name "libRTNeural.a" | head -1)

if [ -z "$NA_OBJS" ]; then
    echo "ERROR: NeuralAudio objects not found"
    exit 1
fi
echo "Found NeuralAudio objects: $(echo "$NA_OBJS" | wc -l)"
echo "Found RTNeural: ${RT_LIB:-(none)}"

# Pack the objects into an archive so --exclude-libs,ALL keeps their symbols
# (Eigen, nlohmann json, NAM Core) out of .dynsym. Linked as bare objects they
# are all exported and can clash with other modules in the same Move process.
NA_LIB=build/libNeuralAudio.a
rm -f "$NA_LIB"
# shellcheck disable=SC2086  # NA_OBJS is a list of paths without spaces
${CROSS_PREFIX}ar rcs "$NA_LIB" $NA_OBJS

# pffft (C) for the cab convolver. -O2, not -Ofast: its twiddles and
# NEON path don't need fast-math, and the IR spectra are built once.
${CROSS_PREFIX}gcc -O2 -fPIC -mcpu=cortex-a72 -fvisibility=hidden \
    -c src/dsp/pffft/pffft.c -o build/pffft.o

${CROSS_PREFIX}g++ -Ofast -shared -fPIC \
    -std=c++20 \
    -mcpu=cortex-a72 \
    -fomit-frame-pointer -fno-stack-protector \
    $NO_UNIQUE_FLAGS \
    -fvisibility=hidden -fvisibility-inlines-hidden \
    -Wl,--exclude-libs,ALL \
    -DNDEBUG \
    -DNAM_SAMPLE_FLOAT \
    -DDSP_SAMPLE_FLOAT \
    -DLSTM_MATH=FastMath \
    -DWAVENET_MATH=FastMath \
    -DWAVENET_MAX_NUM_FRAMES=128 \
    -DLAYER_ARRAY_BUFFER_PADDING=8 \
    src/dsp/nam_plugin.cpp \
    build/pffft.o \
    -o build/nam.so \
    -Isrc/dsp \
    -Ideps/NeuralAudio \
    -Ideps/NeuralAudio/NeuralAudio \
    -Ideps/NeuralAudio/deps/RTNeural/modules/Eigen \
    -Ideps/NeuralAudio/deps/RTNeural/modules/json \
    -Ideps/NeuralAudio/deps/RTNeural/modules/json/single_include \
    -Ideps/NeuralAudio/deps/RTNeural \
    -Ideps/NeuralAudio/deps/math_approx/include \
    -Ideps/NeuralAudio/deps/RTNeural-NAM/wavenet \
    -Ideps/NeuralAudio/deps/NeuralAmpModelerCore \
    "$NA_LIB" \
    ${RT_LIB:+"$RT_LIB"} \
    -lm -lpthread

echo "Plugin compiled: build/nam.so"

# Only the entry point may be exported: the statically linked libraries'
# symbols stay private (they would clash with other modules in Move's
# process), and a UNIQUE symbol would keep the .so from ever unloading.
EXPORTS=$(${CROSS_PREFIX}readelf -W --dyn-syms build/nam.so |
          awk '$7 != "UND" && ($4 == "FUNC" || $4 == "OBJECT") {print $8}')
if [ "$EXPORTS" != "move_audio_fx_init_v2" ]; then
    echo "ERROR: nam.so exports more than move_audio_fx_init_v2:" >&2
    echo "$EXPORTS" | head -20 >&2
    exit 1
fi
if ${CROSS_PREFIX}readelf -W --dyn-syms build/nam.so | awk '$5 == "UNIQUE"' | grep -q .; then
    echo "ERROR: nam.so has UNIQUE symbols and could never be unloaded" >&2
    exit 1
fi

# --- Package ---
echo ""
echo "--- Packaging ---"

cat src/module.json > dist/nam/module.json
[ -f src/help.json ] && cat src/help.json > dist/nam/help.json
cat build/nam.so > dist/nam/nam.so
chmod +x dist/nam/nam.so

# Always create models/ and cabs/ in the tarball so the Module Store install
# lands the expected directory layout. Existing files are preserved on extract;
# tar only overwrites same-named files (these dirs are empty by default).
mkdir -p dist/nam/models dist/nam/cabs

# Include any bundled models/cabs shipped in the repo
if [ -d "src/models" ] && [ "$(ls -A src/models 2>/dev/null)" ]; then
    cp src/models/* dist/nam/models/
fi
if [ -d "src/cabs" ] && [ "$(ls -A src/cabs 2>/dev/null)" ]; then
    cp src/cabs/* dist/nam/cabs/
fi

# Create tarball for release
cd dist
tar -czvf nam-module.tar.gz nam/
cd ..

echo ""
echo "=== Build Complete ==="
echo "Output: dist/nam/"
echo "Tarball: dist/nam-module.tar.gz"
echo ""
echo "To install on Move:"
echo "  ./scripts/install.sh"
