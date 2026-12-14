#include <iostream>
#include <cstddef>

#include "grayscale.h"

__global__ void grayscaleKernel(
    unsigned char* input,
    unsigned char* output,
    int width,
    int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height)
    {
        size_t inputIndex = (static_cast<size_t>(y) * width + x) * 3;

        unsigned char B = input[inputIndex];
        unsigned char G = input[inputIndex + 1];
        unsigned char R = input[inputIndex + 2];

        unsigned char gray =
            0.114f * B +
            0.587f * G +
            0.299f * R;

        // Write grayscale value into all three channels
        size_t outputIndex = inputIndex;

        output[outputIndex]     = gray;
        output[outputIndex + 1] = gray;
        output[outputIndex + 2] = gray;
    }
}

Grayscale::Grayscale()
{
    imgWidth = 0;
    imgHeight = 0;

    startEvent = nullptr;
    stopEvent = nullptr;

    kernelTimeMs = 0.0f;
}

Grayscale::~Grayscale()
{
    cleanup();
}

bool Grayscale::initialize(int width, int height)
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

    std::cout << "Grayscale initialized successfully\n";

    return true;
}

bool Grayscale::process(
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

    kernelTimeMs = 0.0f;

    // Record kernel start time
    if (cudaEventRecord(startEvent) != cudaSuccess)
    {
        std::cerr << "Failed to record start event\n";
        return false;
    }

    // Execute grayscale kernel using mapped input memory
    grayscaleKernel<<<grid, block>>>(
        d_input,
        pboOutput,
        width,
        height
    );

    if (cudaGetLastError() != cudaSuccess)
    {
        std::cerr << "Grayscale kernel launch failed\n";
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
        std::cerr << "Grayscale kernel execution failed\n";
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

    return true;
}

float Grayscale::getKernelTime()
{
    return kernelTimeMs;
}

void Grayscale::cleanup()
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
