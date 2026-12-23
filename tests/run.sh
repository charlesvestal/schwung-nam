#!/usr/bin/env bash
# Native tests: the cab convolver against direct convolution, and the
# plugin itself (tests/plugin_test.cpp, with a stub NeuralAudio) plain,
# under ASan+UBSan, and under TSan. Needs a host c++ compiler.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$REPO/build/tests"
mkdir -p "$OUT"
CXX="${CXX:-c++}"
CC="${CC:-cc}"

run() { echo "--- $1"; shift; "$@"; }

"$CC" -O2 -c "$REPO/src/dsp/pffft/pffft.c" -o "$OUT/pffft.o"
"$CXX" -O2 -std=c++17 -I"$REPO/src/dsp" "$REPO/tests/cab_conv_test.cpp" "$OUT/pffft.o" -o "$OUT/cab_conv_test"
run cab_conv_test "$OUT/cab_conv_test" >/dev/null

build_plugin_test() {  # name, extra flags...
    local name=$1; shift
    "$CC" -O1 -g "$@" -c "$REPO/src/dsp/pffft/pffft.c" -o "$OUT/pffft-$name.o"
    "$CXX" -O1 -g -std=c++20 -Wall -Wno-unused-function -Wno-format-truncation "$@" \
        -I"$REPO/tests/stub" -I"$REPO/src/dsp" \
        "$REPO/tests/plugin_test.cpp" "$OUT/pffft-$name.o" -lpthread -o "$OUT/plugin_test-$name"
}

build_plugin_test plain
run "plugin_test" "$OUT/plugin_test-plain"
build_plugin_test asan -fsanitize=address,undefined -fno-omit-frame-pointer
run "plugin_test (ASan+UBSan)" env ASAN_OPTIONS=detect_leaks=1 "$OUT/plugin_test-asan"
build_plugin_test tsan -fsanitize=thread
run "plugin_test (TSan)" env TSAN_OPTIONS=halt_on_error=1 "$OUT/plugin_test-tsan"
