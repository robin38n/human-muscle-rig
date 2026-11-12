#!/bin/sh
# Compiles the RealityKit checker next to this script (needs Xcode command line tools, macOS).
set -eu
cd "$(dirname "$0")"
xcrun swiftc -swift-version 5 -parse-as-library -O Sources/*.swift -o rkcheck
echo "built $(pwd)/rkcheck"
