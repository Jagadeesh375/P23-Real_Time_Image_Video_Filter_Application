#include <iostream>
#include <cstddef>

#include "invert.h"

__global__ void inversionKernel(
    unsigned char* input,
    unsigned char* output,
    int width,
    int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height)
    {
        size_t index = (static_cast<size_t>(y) * width + x) * 3;

        output[index]     = 255 - input[index];
        output[index + 1] = 255 - input[index + 1];
        output[index + 2] = 255 - input[index + 2];
    }
}

Inversion::Inversion()
{
    imgWidth = 0;
    imgHeight = 0;

    startEvent = nullptr;
    stopEvent = nullptr;

    kernelTimeMs = 0.0f;
}

Inversion::~Inversion()
{
    cleanup();
}

bool Inversion::initialize(int width, int height)
{
    if (width <= 0 || height <= 0)
    {
        std::cerr << "Invalid image dimensions\n";
        return false;
    }

    cleanup();

    imgWidth = width;
    imgHeight = height;

    // Create CUDA events for kernel timing
    if (cudaEventCreate(&startEvent) != cudaSuccess)
    {
        std::cerr << "Failed to create start event\n";
        cleanup();
        return false;
    }

    if (cudaEventCreate(&stopEvent) != cudaSuccess)
    {
        std::cerr << "Failed to create stop event\n";
        cleanup();
        return false;
    }

    std::cout << "Inversion initialized successfully\n";

    return true;
}

bool Inversion::process(
    unsigned char* d_input,
    unsigned char* pboOutput,
    int width,
    int height)
{
    if (d_input == nullptr ||
        pboOutput == nullptr ||
        width != imgWidth ||
        height != imgHeight)
    {
        std::cerr << "Invalid input or image dimensions\n";
        return false;
    }

    // Configure CUDA block and grid
    dim3 block(16, 16);

    dim3 grid(
        (width + block.x - 1) / block.x,
        (height + block.y - 1) / block.y
    );

    // Reset kernel timing
    kernelTimeMs = 0.0f;

    // Record kernel start time
    if (cudaEventRecord(startEvent) != cudaSuccess)
    {
        std::cerr << "Failed to record start event\n";
        return false;
    }

    // Launch inversion kernel
    inversionKernel<<<grid, block>>>(
        d_input,
        pboOutput,
        width,
        height
    );

    if (cudaGetLastError() != cudaSuccess)
    {
        std::cerr << "Inversion kernel launch failed\n";
        return false;
    }

    // Record kernel completion
    if (cudaEventRecord(stopEvent) != cudaSuccess)
    {
        std::cerr << "Failed to record stop event\n";
        return false;
    }

    // Wait for kernel completion
    if (cudaEventSynchronize(stopEvent) != cudaSuccess)
    {
        std::cerr << "Inversion kernel execution failed\n";
        return false;
    }

    // Calculate kernel execution time
    if (cudaEventElapsedTime(
            &kernelTimeMs,
            startEvent,
            stopEvent) != cudaSuccess)
    {
        std::cerr << "Failed to calculate kernel time\n";
        return false;
    }

    // Output is already written directly into the mapped OpenGL PBO.
    // No device-to-host copy is required.

    return true;
}

float Inversion::getKernelTime()
{
    return kernelTimeMs;
}

void Inversion::cleanup()
{
    if (startEvent != nullptr)
    {
        cudaEventDestroy(startEvent);
        startEvent = nullptr;
    }

    if (stopEvent != nullptr)
    {
        cudaEventDestroy(stopEvent);
        stopEvent = nullptr;
    }

    imgWidth = 0;
    imgHeight = 0;

    kernelTimeMs = 0.0f;
}
