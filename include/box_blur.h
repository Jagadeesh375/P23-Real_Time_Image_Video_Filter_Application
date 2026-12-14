#ifndef BOX_BLUR_H
#define BOX_BLUR_H

#include <cuda_runtime.h>

class BoxBlur
{
private:
    int imgWidth;
    int imgHeight;

    cudaEvent_t startEvent;
    cudaEvent_t stopEvent;

    float kernelTimeMs;

public:
    BoxBlur();
    ~BoxBlur();

    bool initialize(int width, int height);

    bool process(
        unsigned char* d_input,
        unsigned char* pboOutput,
        int width,
        int height,
        int radius
    );

    float getKernelTime();

    void cleanup();
};

#endif
