#!/usr/bin/env bash
# Build OSKAR (CPU, double precision) for tests/crossvalidation/test_oskar_comparison.py.
#
# OSKAR is on neither conda-forge nor PyPI, so the comparison needs a source
# build. Run it through pixi, which supplies the build dependencies:
#
#     pixi run -e crossval-oskar crossval-oskar-build
#
# Inputs (environment variables, all optional):
#   OSKAR_SRC     an OSKAR checkout to build from. Default: the repository's
#                 `simulators/OSKAR` submodule when it is populated, else a
#                 clone of https://github.com/OxfordSKA/OSKAR.git at the pinned
#                 commit, made under the build root.
#   OSKAR_ROOT    the build root. Default: $PIXI_PROJECT_ROOT/.pixi/crossval-build/oskar
#                 (inside `.pixi/`, so git ignores it). The test looks there too.
#   OSKAR_JOBS    parallel build jobs. Default: 4.
#
# Output under the build root: prefix/bin/oskar_sim_interferometer,
# prefix/lib/liboskar.*, python/ (the `oskar` Python bindings, installed with
# `pip --target` so pixi never sees or removes them), and BUILD-INFO.txt.
#
# The pinned commit is the one the 2026-11 audit measured (OSKAR 2.12.3-dev,
# 2026-03-06). A different commit is refused unless OSKAR_ALLOW_OTHER_COMMIT=1.
#
# Departures from OSKAR's default build, each needed on the audit's machines:
#   * -std=c++20 in CMAKE_CXX_FLAGS_RELEASE: conda-forge casacore >= 3.8 headers
#     need C++20, while OSKAR's MS library appends -std=c++17 to CMAKE_CXX_FLAGS
#     (the release flags come later on the command line, so they win).
#   * macOS: Apple clang with conda-forge llvm-openmp through -Xpreprocessor.
#   * Linux: conda-forge c/cxx compilers for the library, so it links the same
#     libstdc++ as casacore, and -Wl,-Bsymbolic, because liboskar exports its
#     bundled cfitsio while casacore loads conda-forge's; the Python bindings
#     with the system gcc when one exists, because OSKAR's setup.py adds
#     -I/usr/include, which clashes with the conda compiler's sysroot.
# CUDA, OpenCL, HARP, ska-sdp-func, Qt (GUI), tests and docs are not built.
set -euo pipefail

PINNED_COMMIT=a31fa3eb713d56c79e68c0ccf802f81f0e39245b

: "${PIXI_PROJECT_ROOT:?run this through pixi: pixi run -e crossval-oskar crossval-oskar-build}"
: "${CONDA_PREFIX:?run this through pixi: pixi run -e crossval-oskar crossval-oskar-build}"
ENV_PREFIX=$CONDA_PREFIX
ROOT=${OSKAR_ROOT:-$PIXI_PROJECT_ROOT/.pixi/crossval-build/oskar}
JOBS=${OSKAR_JOBS:-4}
mkdir -p "$ROOT"

if [[ -n "${OSKAR_SRC:-}" ]]; then
    SRC=$OSKAR_SRC
elif [[ -f "$PIXI_PROJECT_ROOT/simulators/OSKAR/CMakeLists.txt" ]]; then
    SRC=$PIXI_PROJECT_ROOT/simulators/OSKAR
else
    SRC=$ROOT/src
    if [[ ! -d "$SRC/.git" ]]; then
        git clone --quiet https://github.com/OxfordSKA/OSKAR.git "$SRC"
    fi
    git -C "$SRC" checkout --quiet "$PINNED_COMMIT"
fi
COMMIT=$(git -C "$SRC" rev-parse HEAD)
if [[ "$COMMIT" != "$PINNED_COMMIT" && "${OSKAR_ALLOW_OTHER_COMMIT:-0}" != "1" ]]; then
    echo "OSKAR source $SRC is at $COMMIT, not the pinned $PINNED_COMMIT." >&2
    echo "Set OSKAR_ALLOW_OTHER_COMMIT=1 to build it anyway." >&2
    exit 1
fi

CMAKE_ARGS=(
    -S "$SRC" -B "$ROOT/build" -G Ninja
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_INSTALL_PREFIX="$ROOT/prefix"
    -DCMAKE_PREFIX_PATH="$ENV_PREFIX"
    -DCMAKE_INSTALL_RPATH="$ROOT/prefix/lib;$ENV_PREFIX/lib"
    -DFIND_CUDA=OFF -DFIND_OPENCL=OFF -DFIND_SKA_SDP_FUNC=OFF -DBUILD_TESTING=OFF
    -DCMAKE_DISABLE_FIND_PACKAGE_Qt5Core=ON -DCMAKE_DISABLE_FIND_PACKAGE_HARP=ON
    -DCASACORE_INC_DIR="$ENV_PREFIX/include" -DCASACORE_LIB_DIR="$ENV_PREFIX/lib"
    -DHDF5_ROOT="$ENV_PREFIX"
    -DPython3_EXECUTABLE="$ENV_PREFIX/bin/python"
    -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG -std=c++20"
)
case "$(uname -s)" in
    Darwin)
        CMAKE_ARGS+=(
            -DCMAKE_C_COMPILER=/usr/bin/clang -DCMAKE_CXX_COMPILER=/usr/bin/clang++
            -DCMAKE_IGNORE_PREFIX_PATH=/opt/homebrew
            -DOpenMP_C_FLAGS="-Xpreprocessor -fopenmp -I$ENV_PREFIX/include"
            -DOpenMP_C_LIB_NAMES=omp
            -DOpenMP_CXX_FLAGS="-Xpreprocessor -fopenmp -I$ENV_PREFIX/include"
            -DOpenMP_CXX_LIB_NAMES=omp
            -DOpenMP_omp_LIBRARY="$ENV_PREFIX/lib/libomp.dylib"
        )
        PY_CC=/usr/bin/clang
        PY_CXX=/usr/bin/clang++
        ;;
    Linux)
        CMAKE_ARGS+=(-DCMAKE_SHARED_LINKER_FLAGS="-Wl,-Bsymbolic")
        if [[ -x /usr/bin/gcc && -x /usr/bin/g++ ]]; then
            PY_CC=/usr/bin/gcc
            PY_CXX=/usr/bin/g++
        else
            PY_CC=${CC:-gcc}
            PY_CXX=${CXX:-g++}
        fi
        ;;
    *)
        echo "unsupported platform $(uname -s)" >&2
        exit 1
        ;;
esac

cmake "${CMAKE_ARGS[@]}" > "$ROOT/cmake-configure.log" 2>&1
cmake --build "$ROOT/build" -j "$JOBS" > "$ROOT/build.log" 2>&1
cmake --install "$ROOT/build" > "$ROOT/install.log" 2>&1

# The Python bindings, built from a copy so no build directory lands in $SRC.
rm -rf "$ROOT/oskarpy-src" "$ROOT/python"
cp -R "$SRC/python" "$ROOT/oskarpy-src"
OSKAR_INC_DIR="$ROOT/prefix/include" OSKAR_LIB_DIR="$ROOT/prefix/lib" \
    CC="$PY_CC" CXX="$PY_CXX" LDFLAGS="-Wl,-rpath,$ROOT/prefix/lib" \
    "$ENV_PREFIX/bin/python" -m pip install --quiet --no-deps --no-build-isolation \
    --target "$ROOT/python" "$ROOT/oskarpy-src" > "$ROOT/oskarpy-install.log" 2>&1
rm -rf "$ROOT/oskarpy-src"

{
    echo "OSKAR source: $SRC"
    echo "OSKAR commit: $COMMIT"
    echo "built: $(date -u +%Y-%m-%dT%H:%M:%SZ) on $(uname -sm)"
    echo "environment prefix: $ENV_PREFIX"
} > "$ROOT/BUILD-INFO.txt"
"$ROOT/prefix/bin/oskar_sim_interferometer" --version 2>&1 | head -1 >> "$ROOT/BUILD-INFO.txt" || true
cat "$ROOT/BUILD-INFO.txt"
