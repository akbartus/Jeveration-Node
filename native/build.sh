#!/bin/sh
# Kept for old instructions: the build is bin/build-native.js now (macOS, Linux and Windows). Arguments pass through,
# e.g. `sh native/build.sh --vulkan`; EXTRA_CMAKE="-DGGML_CUDA=ON" still works too.
set -e
exec node "$(cd "$(dirname "$0")/.." && pwd)/bin/build-native.js" "$@"
