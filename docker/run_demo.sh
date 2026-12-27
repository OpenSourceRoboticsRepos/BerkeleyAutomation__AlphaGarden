#!/bin/bash
# Build the demo image and run the demo (CPU, no display, no network, about 4 minutes after the build).
set -euo pipefail
cd "$(dirname "$0")/.."
IMAGE=osrr/berkeleyautomation__alphagarden:demo
docker build -f docker/Dockerfile.demo -t "$IMAGE" .
docker run --rm --network none --cpus 2 --memory 8g "$IMAGE"
