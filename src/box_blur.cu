#include <iostream>
#include <cstddef>
#include "box_blur.h"

#include <cuda_runtime.h>

__global__ void boxBlurKernel(unsigned char *input, unsigned char *output, int width,int height)
{
    int filter_size = 7;
    int halo_pixel = (filter_size - 1) / 2;

    int tile_size = blockDim.x + 2 * halo_pixel;

    // Shared memory for 22 x 22 pixels, 3 channels (BGR)
    __shared__ unsigned char tile[22][22][3];

    // Thread coordinates inside the block
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Step 1: Load pixels from global memory into shared memory
    for(int y = ty; y < tile_size; y += blockDim.y)
    {
        for(int x = tx; x < tile_size; x += blockDim.x)
        {
            // Original image coordinates
            int globalx = blockIdx.x * blockDim.x + x - halo_pixel;
            int globaly = blockIdx.y * blockDim.y + y - halo_pixel;

            if(globalx >= 0 && globalx < width && globaly >= 0 && globaly < height)
            {
                int index = (globaly * width + globalx) * 3;

                tile[y][x][0] = input[index];
                tile[y][x][1] = input[index + 1];
                tile[y][x][2] = input[index + 2];
            }
            else
            {
                // Zero padding at image boundaries
                tile[y][x][0] = 0;
                tile[y][x][1] = 0;
                tile[y][x][2] = 0;
            }
        }
    }

    // Step 2: Wait until all threads finish loading
    __syncthreads();

    // Step 3: Calculate output image coordinates
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if(x < width && y < height)
    {
        // Corresponding center position in shared memory
        int sx = tx + halo_pixel;
        int sy = ty + halo_pixel;

        int fx, fy;

        int blue_sum = 0;
        int green_sum = 0;
        int red_sum = 0;

        // Step 4: Apply 7x7 box blur
        for(fy = 0; fy < filter_size; fy++)
        {
            for(fx = 0; fx < filter_size; fx++)
            {
                blue_sum += tile[sy + fy - halo_pixel][sx + fx - halo_pixel][0];

                green_sum += tile[sy + fy - halo_pixel][sx + fx - halo_pixel][1];

                red_sum += tile[sy + fy - halo_pixel][sx + fx - halo_pixel][2];
            }
        }

        // Step 5: Calculate average intensity
        int blue_avg = blue_sum / (filter_size * filter_size);
        int green_avg = green_sum / (filter_size * filter_size);
        int red_avg = red_sum / (filter_size * filter_size);

        // Step 6: Write blurred pixel into output image
        int index = (y * width + x) * 3;

        output[index] = blue_avg;
        output[index + 1] = green_avg;
        output[index + 2] = red_avg;
    }
}
BoxBlur::BoxBlur()
{
    d_input = nullptr;

    imgWidth = 0;
    imgHeight = 0;

    startEvent = nullptr;
    stopEvent = nullptr;
}

BoxBlur::~BoxBlur()
{
    cleanup();
}

bool BoxBlur::initialize(int width, int height)
{
    if (width <= 0 || height <= 0)
    {
        std::cerr << "Invalid image dimensions\n";
        return false;
    }

    cleanup();

    imgWidth = width;
    imgHeight = height;

    size_t size = width * height * 3;

    if (cudaMalloc(&d_input, size) != cudaSuccess)
    {
        std::cerr << "Failed to allocate input memory\n";
        cleanup();
        return false;
    }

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

    std::cout << "BoxBlur initialized successfully\n";

    return true;
}

bool BoxBlur::process(unsigned char* input, unsigned char* pboOutput, int width, int height)
{
    if (input == nullptr || pboOutput == nullptr || d_input == nullptr ||
        width != imgWidth || height != imgHeight)
    {
        std::cerr << "Invalid input or image dimensions\n";
        return false;
    }

    size_t size = width * height * 3;

    if (cudaMemcpy(d_input, input, size, cudaMemcpyHostToDevice) != cudaSuccess)
    {
        std::cerr << "Host to device copy failed\n";
        return false;
    }

    dim3 block(16, 16);

    dim3 grid((width + block.x - 1) / block.x,
              (height + block.y - 1) / block.y);

    cudaEventRecord(startEvent);

    boxBlurKernel<<<grid, block>>>(d_input, pboOutput, width, height);

    if (cudaGetLastError() != cudaSuccess)
    {
        std::cerr << "BoxBlur kernel launch failed\n";
        return false;
    }

    cudaEventRecord(stopEvent);

    if (cudaEventSynchronize(stopEvent) != cudaSuccess)
    {
        std::cerr << "CUDA event synchronization failed\n";
        return false;
    }

    float elapsedTime = 0.0f;

    cudaEventElapsedTime(&elapsedTime, startEvent, stopEvent);

    std::cout << "BoxBlur kernel time: " << elapsedTime << " ms\n";

    return true;
}

void BoxBlur::cleanup()
{
if (d_input != nullptr)
{
cudaFree(d_input);
d_input = nullptr;
}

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

}
