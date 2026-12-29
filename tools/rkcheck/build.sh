#!/bin/sh
set -eu
cd "$(dirname "$0")"
xcrun swiftc -swift-version 5 -parse-as-library -O Sources/*.swift -o rkcheck
echo "built $(pwd)/rkcheck"
