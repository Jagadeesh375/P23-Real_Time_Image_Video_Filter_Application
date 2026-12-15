#ifndef GRAYSCALE_H
#define GRAYSCALE_H

#include <cuda_runtime.h>

class Grayscale
{
private:

    int imgWidth;
    int imgHeight;

    cudaEvent_t startEvent;
    cudaEvent_t stopEvent;

    float kernelTimeMs;

public:

    Grayscale();

    ~Grayscale();

    bool initialize(int width, int height);

    bool process(
        unsigned char* d_input,
        unsigned char* pboOutput,
        int width,
        int height
    );

    float getKernelTime();

    void cleanup();
};

#endif
