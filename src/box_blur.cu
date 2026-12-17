#include <iostream>
#include <cstddef>

#include "box_blur.h"

#define MAX_BLUR_RADIUS 7

__global__ void boxBlurKernel(unsigned char *input, unsigned char *output, int width, int height,int radius)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if(x < width && y < height)
    {
        int sumB = 0;
        int sumG = 0;
        int sumR = 0;

        int count = 0;

        for(int dy = -radius; dy <= radius; dy++)
        {
            for(int dx = -radius; dx <= radius; dx++)
            {
                int sx = x + dx;
                int sy = y + dy;

                if(sx >= 0 && sx < width && sy >= 0 && sy < height)
                {
                    int index = (sy * width + sx) * 3;

                    sumB += input[index];
                    sumG += input[index + 1];
                    sumR += input[index + 2];

                    count++;
                }
            }
        }

        int index = (y * width + x) * 3;

        output[index]     = sumB / count;
        output[index + 1] = sumG / count;
        output[index + 2] = sumR / count;
    }
}

/*

__global__ void boxBlurKernel(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height,
    int radius)
{
    int filter_size = 2 * radius + 1;

    // Maximum halo is 7 pixels.
    int halo_pixel = MAX_BLUR_RADIUS;

    // Block size 16 + maximum halo 14 = 30.
    int tile_size = blockDim.x + 2 * MAX_BLUR_RADIUS;

    // Shared memory for 30 x 30 pixels, 3 BGR channels.
    __shared__ unsigned char tile[30][30][3];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Step 1: Load pixels into shared memory.
    for (int y = ty; y < tile_size; y += blockDim.y)
    {
        for (int x = tx; x < tile_size; x += blockDim.x)
        {
            int globalx =
                blockIdx.x * blockDim.x + x - halo_pixel;

            int globaly =
                blockIdx.y * blockDim.y + y - halo_pixel;

            if (globalx >= 0 && globalx < width &&
                globaly >= 0 && globaly < height)
            {
                size_t index =
                    ((size_t)globaly * width + globalx) * 3;

                tile[y][x][0] = input[index];
                tile[y][x][1] = input[index + 1];
                tile[y][x][2] = input[index + 2];
            }
            else
            {
                // Zero padding at image boundaries.
                tile[y][x][0] = 0;
                tile[y][x][1] = 0;
                tile[y][x][2] = 0;
            }
        }
    }

    // Step 2: Synchronize all threads.
    __syncthreads();

    // Step 3: Calculate output coordinates.
    int x = blockIdx.x * blockDim.x + tx;
    int y = blockIdx.y * blockDim.y + ty;

    if (x < width && y < height)
    {
        // Center position in shared memory.
        int sx = tx + halo_pixel;
        int sy = ty + halo_pixel;

        int blue_sum = 0;
        int green_sum = 0;
        int red_sum = 0;

        // Step 4: Apply selected blur radius.
        for (int fy = -radius; fy <= radius; fy++)
        {
            for (int fx = -radius; fx <= radius; fx++)
            {
                blue_sum += tile[sy + fy][sx + fx][0];

                green_sum += tile[sy + fy][sx + fx][1];

                red_sum += tile[sy + fy][sx + fx][2];
            }
        }

        // Step 5: Calculate average.
        int total_pixels = filter_size * filter_size;

        int blue_avg = blue_sum / total_pixels;
        int green_avg = green_sum / total_pixels;
        int red_avg = red_sum / total_pixels;

        // Step 6: Write output to OpenGL PBO.
        size_t index = ((size_t)y * width + x) * 3;

        output[index] = blue_avg;
        output[index + 1] = green_avg;
        output[index + 2] = red_avg;
    }
}

*/
// --------------------------------
// Constructor
// --------------------------------

BoxBlur::BoxBlur()
{
    imgWidth = 0;
    imgHeight = 0;

    startEvent = nullptr;
    stopEvent = nullptr;

    kernelTimeMs = 0.0f;
}


// --------------------------------
// Destructor
// --------------------------------

BoxBlur::~BoxBlur()
{
    cleanup();
}


// --------------------------------
// Initialize BoxBlur
// --------------------------------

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

    cudaError_t status = cudaEventCreate(&startEvent);

    if (status != cudaSuccess)
    {
        std::cerr << "Failed to create start event: "
                  << cudaGetErrorString(status) << "\n";

        cleanup();
        return false;
    }

    status = cudaEventCreate(&stopEvent);

    if (status != cudaSuccess)
    {
        std::cerr << "Failed to create stop event: "
                  << cudaGetErrorString(status) << "\n";

        cleanup();
        return false;
    }

    std::cout << "BoxBlur initialized successfully\n";

    return true;
}


// --------------------------------
// Process Image
// --------------------------------

bool BoxBlur::process(
    unsigned char* d_input,
    unsigned char* pboOutput,
    int width,
    int height,
    int radius)
{
    if (d_input == nullptr ||
        pboOutput == nullptr ||
        width != imgWidth ||
        height != imgHeight)
    {
        std::cerr << "Invalid input or image dimensions\n";
        return false;
    }

    if (radius < 1 || radius > MAX_BLUR_RADIUS)
    {
        std::cerr << "Invalid blur radius. Supported range: 1 to 7\n";
        return false;
    }

    // Configure CUDA block and grid.
    dim3 block(16, 16);

    dim3 grid(
        (width + block.x - 1) / block.x,
        (height + block.y - 1) / block.y
    );

    kernelTimeMs = 0.0f;

    // Record kernel start time.
    cudaError_t status = cudaEventRecord(startEvent);

    if (status != cudaSuccess)
    {
        std::cerr << "Failed to record start event: "
                  << cudaGetErrorString(status) << "\n";

        return false;
    }

    // Execute CUDA box blur kernel.
    boxBlurKernel<<<grid, block>>>(
        d_input,
        pboOutput,
        width,
        height,
        radius
    );

    status = cudaGetLastError();

    if (status != cudaSuccess)
    {
        std::cerr << "BoxBlur kernel launch failed: "
                  << cudaGetErrorString(status) << "\n";

        return false;
    }

    // Record kernel completion.
    status = cudaEventRecord(stopEvent);

    if (status != cudaSuccess)
    {
        std::cerr << "Failed to record stop event: "
                  << cudaGetErrorString(status) << "\n";

        return false;
    }

    // Wait for kernel completion.
    status = cudaEventSynchronize(stopEvent);

    if (status != cudaSuccess)
    {
        std::cerr << "BoxBlur kernel execution failed: "
                  << cudaGetErrorString(status) << "\n";

        return false;
    }

    // Calculate kernel execution time.
    status = cudaEventElapsedTime(
        &kernelTimeMs,
        startEvent,
        stopEvent
    );

    if (status != cudaSuccess)
    {
        std::cerr << "Failed to calculate kernel time: "
                  << cudaGetErrorString(status) << "\n";

        return false;
    }

    return true;
}


// --------------------------------
// Get Kernel Time
// --------------------------------

float BoxBlur::getKernelTime()
{
    return kernelTimeMs;
}


// --------------------------------
// Cleanup
// --------------------------------

void BoxBlur::cleanup()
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
