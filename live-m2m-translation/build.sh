#!/bin/bash

set -e

echo "Translation Service Build Script"
echo "================================"

if command -v nvidia-docker &> /dev/null; then
    echo "NVIDIA Docker detected"
    GPU_AVAILABLE=true
else
    echo "NVIDIA Docker not found, will use CPU-only build"
    GPU_AVAILABLE=false
fi

build_gpu() {
    echo "Building GPU-enabled version..."
    docker-compose build translation-api
    echo "GPU build completed"
}

build_cpu() {
    echo "Building CPU-only version..."
    docker-compose -f docker-compose.cpu.yml build
    echo "CPU build completed"
}

run_gpu() {
    echo "Starting GPU-enabled service..."
    docker-compose up -d translation-api
    echo "Service started on http://localhost:8000"
    echo "Device info: http://localhost:8000/device"
}

run_cpu() {
    echo "Starting CPU-only service..."
    docker-compose -f docker-compose.cpu.yml up -d
    echo "Service started on http://localhost:8000"
    echo "Device info: http://localhost:8000/device"
}

case "${1:-auto}" in
    "gpu")
        build_gpu
        run_gpu
        ;;
    "cpu")
        build_cpu
        run_cpu
        ;;
    "auto")
        if [ "$GPU_AVAILABLE" = true ]; then
            build_gpu
            run_gpu
        else
            build_cpu
            run_cpu
        fi
        ;;
    "build-gpu")
        build_gpu
        ;;
    "build-cpu")
        build_cpu
        ;;
    "run-gpu")
        run_gpu
        ;;
    "run-cpu")
        run_cpu
        ;;
    *)
        echo "Usage: $0 [gpu|cpu|auto|build-gpu|build-cpu|run-gpu|run-cpu]"
        echo ""
        echo "Commands:"
        echo "  gpu       - Build and run GPU version (requires NVIDIA Docker)"
        echo "  cpu       - Build and run CPU-only version"
        echo "  auto      - Auto-detect and use best available option (default)"
        echo "  build-gpu - Build GPU version only"
        echo "  build-cpu - Build CPU version only"
        echo "  run-gpu   - Run GPU version (assumes already built)"
        echo "  run-cpu   - Run CPU version (assumes already built)"
        exit 1
        ;;
esac

echo ""
echo "Build and deployment completed!"
echo "API Documentation: http://localhost:8000/docs"
echo "Health Check: http://localhost:8000/languages"