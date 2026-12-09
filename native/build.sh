#!/bin/sh
# Kept for old instructions: the build is bin/build-native.js now. Arguments pass through, e.g. `sh native/build.sh --cpu`.
set -e
exec node "$(cd "$(dirname "$0")/.." && pwd)/bin/build-native.js" "$@"
