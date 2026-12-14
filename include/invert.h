#ifndef INVERSION_H
#define INVERSION_H

#include <cuda_runtime.h>

class Inversion
{
private:

    int imgWidth;
    int imgHeight;

    cudaEvent_t startEvent;
    cudaEvent_t stopEvent;

    float kernelTimeMs;

public:

    Inversion();

    ~Inversion();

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
