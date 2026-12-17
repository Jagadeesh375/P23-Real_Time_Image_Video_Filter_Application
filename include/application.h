#ifndef APPLICATION_H
#define APPLICATION_H

#include <cstddef>
#include <chrono>

#include "camera.h"
#include "invert.h"
#include "grayscale.h"
#include "box_blur.h"
#include "opengl_render.h"

class Application
{
private:

    // Application modules
    Camera camera;

    Inversion inversion;
    Grayscale grayscale;
    BoxBlur boxBlur;

    OpenGLRenderer renderer;

    // Input frame
    cv::Mat frame;

    int imgWidth;
    int imgHeight;

    // Filter selection
    int selectedFilter;
    int previousFilter;
    int lastExecutedFilter;

    // Initialization status
    bool initialized;
    bool inversionInitialized;
    bool grayscaleInitialized;
    bool blurInitialized;

    // Pinned mapped input memory
    unsigned char* h_input;
    unsigned char* d_input;

    size_t inputBytes;

    bool cleanupDone;

    // Performance counters
    unsigned long long capturedFrames;
    unsigned long long processedFrames;
    unsigned long long renderedFrames;

    // Execution times in milliseconds
    double captureTimeMs;
    double kernelTimeMs;
    double pboMapTimeMs;
    double pboUnmapTimeMs;
    double textureUpdateTimeMs;
    double renderTimeMs;

    // FPS values
    double cameraFPS;
    double processingFPS;
    double renderingFPS;
    double applicationFPS;

    // Performance monitoring
    std::chrono::steady_clock::time_point monitorStart;
    std::chrono::steady_clock::time_point lastMonitorUpdate;

    unsigned long long previousCapturedFrames;
    unsigned long long previousProcessedFrames;
    unsigned long long previousRenderedFrames;

    // Private functions
    void executeFilter(unsigned char* pboOutput);
    void displayPerformance();

public:

    Application();
    ~Application();

    bool initialize(const char* filterName);

    void run();

    void cleanup();
};

#endif
