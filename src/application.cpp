#include <iostream>
#include <iomanip>
#include <cstring>
#include <cstdlib>
#include <cuda_runtime.h>

#include "application.h"

using namespace std;


// Return filter name
static const char* getFilterName(int filter)
{
    if (filter == 0)
        return "INVERSION";

    if (filter == 1)
        return "BOX BLUR";

    if (filter == 2)
        return "GRAYSCALE";

    return "NONE";
}


// Constructor
Application::Application()
{
    imgWidth = 0;
    imgHeight = 0;

    selectedFilter = 0;
    previousFilter = -1;
    lastExecutedFilter = -1;

    initialized = false;

    inversionInitialized = false;
    grayscaleInitialized = false;
    blurInitialized = false;

    h_input = nullptr;
    d_input = nullptr;

    inputBytes = 0;
     cleanupDone = false;

    capturedFrames = 0;//Total number of frames captured from the camera
    processedFrames = 0;//Total number of frames processed by the selected CUDA filter
    renderedFrames = 0;//Total number of frames rendered using OpenGL

    captureTimeMs = 0.0;//Time taken to capture a frame using OpenCV VideoCapture
    kernelTimeMs = 0.0;//Time taken by the selected CUDA kernel to execute
    pboMapTimeMs = 0.0;//Time taken to map the OpenGL Pixel Buffer Object (PBO) for CUDA access
    pboUnmapTimeMs = 0.0;//Time taken to unmap the PBO after CUDA processing
    textureUpdateTimeMs = 0.0;//Time taken by the OpenGL texture update
    renderTimeMs = 0.0;//	Time taken by the OpenGL rendering operation

    cameraFPS = 0.0;//Number of frames captured per second.
    processingFPS = 0.0;//Number of frames processed by CUDA per second.
    renderingFPS = 0.0;//Number of frames rendered by OpenGL per second.
    applicationFPS = 0.0;

    previousCapturedFrames = 0;
    previousProcessedFrames = 0;
    previousRenderedFrames = 0;
}


// Destructor
Application::~Application()
{
    cleanup();
}


// Initialize application
bool Application::initialize(const char* filterName)
{
    if (initialized)
        return true;

    if (strcmp(filterName, "invert") == 0)
    {
        selectedFilter = 0;
    }
    else if (strcmp(filterName, "blur") == 0)
    {
        selectedFilter = 1;
    }
    else if (strcmp(filterName, "grayscale") == 0)
    {
        selectedFilter = 2;
    }
    else
    {
        cerr << "Invalid filter name\n";
        return false;
    }


    // --------------------------------
    //  Initialize camera
    // --------------------------------

    if (!camera.initialize())
    {
        cerr << "Camera initialization failed\n";
        cleanup();
        return false;
    }

    imgWidth = camera.getFrameWidth();
    imgHeight = camera.getFrameHeight();

    if (imgWidth <= 0 || imgHeight <= 0)
    {
        cerr << "Invalid camera dimensions\n";
        cleanup();
        return false;
    }

    cout << "\nCamera initialized successfully\n";
    cout << "Width       : " << imgWidth << endl;
    cout << "Height      : " << imgHeight << endl;
    cout << "Channels    : 3 (BGR)" << endl;


    // --------------------------------
    //  Allocate pinned input memory
    // --------------------------------

    inputBytes = (size_t)imgWidth * imgHeight * 3;

    cudaError_t status = cudaHostAlloc(
        (void**)&h_input,
        inputBytes,
        cudaHostAllocMapped
    );

    if (status != cudaSuccess)
    {
        cerr << "Pinned memory allocation failed: "
             << cudaGetErrorString(status) << endl;

        cleanup();
        return false;
    }

    // Get corresponding CUDA device pointer
    status = cudaHostGetDevicePointer(
        (void**)&d_input,
        h_input,
        0
    );

    if (status != cudaSuccess)
    {
        cerr << "Getting mapped device pointer failed: "
             << cudaGetErrorString(status) << endl;

        cleanup();
        return false;
    }

    cout << "Pinned input memory allocated successfully\n";
    cout << "Input memory size: " << inputBytes << " bytes\n";


    // --------------------------------
    // Step 5: Create OpenCV Mat
    // --------------------------------

    frame = cv::Mat(
        imgHeight,
        imgWidth,
        CV_8UC3,
        h_input
    );


cout << "\n========== MEMORY INFORMATION ==========\n";

cout << "Host Pointer: "
     << static_cast<void*>(h_input) << endl;

cout << "Device Pointer: "
     << static_cast<void*>(d_input) << endl;

cout << "OpenCV Frame Pointer: "
     << static_cast<void*>(frame.data) << endl;

cout << "Allocated Memory: "
     << inputBytes << " bytes" << endl;

cout << "========================================\n";

    // --------------------------------
    // Step 6: Initialize CUDA filters
    // --------------------------------

    if (!inversion.initialize(imgWidth, imgHeight))
    {
        cerr << "Inversion initialization failed\n";
        cleanup();
        return false;
    }

    inversionInitialized = true;


    if (!grayscale.initialize(imgWidth, imgHeight))
    {
        cerr << "Grayscale initialization failed\n";
        cleanup();
        return false;
    }

    grayscaleInitialized = true;


    if (!boxBlur.initialize(imgWidth, imgHeight))
    {
        cerr << "Box blur initialization failed\n";
        cleanup();
        return false;
    }

    blurInitialized = true;


    // --------------------------------
    // Step 7: Initialize OpenGL renderer
    // --------------------------------

    if (!renderer.initialize(
            imgWidth,
            imgHeight,
            selectedFilter))
    {
        cerr << "OpenGL initialization failed\n";
        cleanup();
        return false;
    }


    // --------------------------------
    // Step 8: Initialize performance monitoring
    // --------------------------------

    monitorStart = chrono::steady_clock::now();
    lastMonitorUpdate = monitorStart;

    previousCapturedFrames = 0;
    previousProcessedFrames = 0;
    previousRenderedFrames = 0;

    initialized = true;

    cout << "\nApplication initialized successfully\n";

    cout << "Initial filter: "
         << getFilterName(selectedFilter) << endl;

    cout << "\nKeyboard controls:\n";
    cout << "I - Inversion\n";
    cout << "B - Box Blur\n";
    cout << "G - Grayscale\n";
    cout << "ESC - Exit\n";

    return true;
}


// --------------------------------
// Execute selected CUDA filter
// --------------------------------

void Application::executeFilter(unsigned char* pboOutput)
{
    if (selectedFilter == 0)
    {
        inversion.process(
            d_input,
            pboOutput,
            imgWidth,
            imgHeight
        );

        kernelTimeMs = inversion.getKernelTime();
    }
    else if (selectedFilter == 1)
    {
        boxBlur.process(
            d_input,
            pboOutput,
            imgWidth,
            imgHeight,
	    renderer.getBlurRadius()
        );

        kernelTimeMs = boxBlur.getKernelTime();
    }
    else if (selectedFilter == 2)
    {
        grayscale.process(
            d_input,
            pboOutput,
            imgWidth,
            imgHeight
        );

        kernelTimeMs = grayscale.getKernelTime();
    }
}


// --------------------------------
// Display performance information
// --------------------------------

void Application::displayPerformance()
{
    auto currentTime = chrono::steady_clock::now();

    double elapsedMs = chrono::duration<double, milli>(
        currentTime - lastMonitorUpdate
    ).count();

    if (elapsedMs < 1000.0)
        return;

    double elapsedSeconds = elapsedMs / 1000.0;

    cameraFPS =
        (capturedFrames - previousCapturedFrames) / elapsedSeconds;

    processingFPS =
        (processedFrames - previousProcessedFrames) / elapsedSeconds;

    renderingFPS =
        (renderedFrames - previousRenderedFrames) / elapsedSeconds;

    double totalElapsedSeconds =
        chrono::duration<double>(
            currentTime - monitorStart
        ).count();

    if (totalElapsedSeconds > 0.0)
    {
        applicationFPS =
            renderedFrames / totalElapsedSeconds;
    }


    previousCapturedFrames = capturedFrames;
    previousProcessedFrames = processedFrames;
    previousRenderedFrames = renderedFrames;

    lastMonitorUpdate = currentTime;


    // Clear terminal and update monitor
//    cout << "\033[2J\033[H";

    cout << "============================================\n";
    cout << "       REAL-TIME IMAGE FILTER MONITOR\n";
    cout << "============================================\n";

    cout << fixed << setprecision(2);

    cout << "\nFILTER STATUS\n";

    cout << "Current Filter  : "
         << getFilterName(lastExecutedFilter) << endl;

    cout << "Previous Filter : "
         << getFilterName(previousFilter) << endl;


    cout << "\nEXECUTION TIMES (ms)\n";

    cout << "Camera Capture  : "
         << captureTimeMs << endl;

    cout << "CUDA Kernel     : "
         << kernelTimeMs << endl;

    cout << "PBO Map         : "
         << pboMapTimeMs << endl;

    cout << "PBO Unmap       : "
         << pboUnmapTimeMs << endl;

    cout << "Texture Update  : "
         << textureUpdateTimeMs << endl;

    cout << "OpenGL Render   : "
         << renderTimeMs << endl;


    cout << "\nFRAME RATES\n";

    cout << "Camera FPS      : "
         << cameraFPS << endl;

    cout << "Processing FPS  : "
         << processingFPS << endl;

    cout << "Rendering FPS   : "
         << renderingFPS << endl;

    cout << "Application FPS : "
         << applicationFPS << endl;


    cout << "\nFRAME COUNTS\n";

    cout << "Captured Frames : "
         << capturedFrames << endl;

    cout << "Processed Frames: "
         << processedFrames << endl;

    cout << "Rendered Frames : "
         << renderedFrames << endl;
   renderer.updatePerformanceHUD(
        renderingFPS,
        kernelTimeMs,
        renderer.getGpuDrawMs());

}


// --------------------------------
// Main application loop
// --------------------------------

void Application::run()
{
    if (!initialized)
    {
        cerr << "Application is not initialized\n";
        return;
    }
//	int lastTestedFilter = -1;
//	int lastTestedRadius = -1;


    while (!renderer.windowShouldClose())
    {
        // --------------------------------
        // Step 1: Handle keyboard input
        // --------------------------------

        renderer.pollInput();

        selectedFilter = renderer.getSelectedFilter();


        // --------------------------------
        // Step 2: Capture camera frame
        // --------------------------------

        if (!camera.capture(frame))
        {
            continue;
        }

        capturedFrames++;

        captureTimeMs = camera.getCaptureTime();


        // --------------------------------
        // Step 3: Map OpenGL PBO
        // --------------------------------

        auto startTime = chrono::steady_clock::now();

        if (!renderer.mapPBO())
        {
            continue;
        }

        auto endTime = chrono::steady_clock::now();

        pboMapTimeMs =
            chrono::duration<double, milli>(
                endTime - startTime
            ).count();


        // --------------------------------
        // Step 4: Get mapped PBO pointer
        // --------------------------------

        unsigned char* pboOutput = nullptr;

        size_t pboSize = 0;

        if (!renderer.getMappedPointer(&pboOutput, &pboSize))
        {
            renderer.unmapPBO();
            continue;
        }

        if (pboSize < inputBytes)
        {
            cerr << "PBO size is smaller than input frame size\n";

            renderer.unmapPBO();
            continue;
        }


        // --------------------------------
        // Step 5: Execute selected CUDA filter
        // --------------------------------

        executeFilter(pboOutput);

        processedFrames++;

	// TP-02: CPU and GPU output validation

int blurRadius = renderer.getBlurRadius();
/*
if (lastTestedFilter != selectedFilter ||
    lastTestedRadius != blurRadius)
{
    cv::Mat gpuOutput(imgHeight, imgWidth, CV_8UC3);
    cv::Mat cpuOutput;

    // 1. Copy GPU output to CPU

    cudaError_t copyError = cudaMemcpy(
        gpuOutput.data,
        pboOutput,
        inputBytes,
        cudaMemcpyDeviceToHost
    );

    if (copyError != cudaSuccess)
    {
        cerr << "GPU output copy failed: "
             << cudaGetErrorString(copyError) << endl;

        renderer.unmapPBO();
        break;
    }

    // 2. Generate CPU reference output

    if (selectedFilter == 0)
    {
        cv::bitwise_not(frame, cpuOutput);
    }
    else if (selectedFilter == 1)
    {
        int size = 2 * blurRadius + 1;

        cv::blur(
            frame,
            cpuOutput,
            cv::Size(size, size),
            cv::Point(-1, -1),
            cv::BORDER_CONSTANT
        );
    }
    else if (selectedFilter == 2)
    {
        cv::cvtColor(frame, cpuOutput, cv::COLOR_BGR2GRAY);

  	  cv::cvtColor(
            cpuOutput,
            cpuOutput,
            cv::COLOR_GRAY2BGR
        );
    }

    // 3. Compare CPU and GPU output

    int mismatches = 0;
    int tolerance = 1;

    if (selectedFilter == 0)
        tolerance = 0;

    for (size_t i = 0; i < inputBytes; i++)
    {
        int difference = std::abs(
            (int)cpuOutput.data[i] -
            (int)gpuOutput.data[i]
        );

        if (difference > tolerance)
        {
            mismatches++;
        }
    }

    // 4. Display validation results

    cout << "\n===== TP-02 FILTER VALIDATION =====" << endl;

    cout << "Filter: " << selectedFilter << endl;
    cout << "Blur Radius: " << blurRadius << endl;
    cout << "Compared Values: " << inputBytes << endl;
    cout << "Mismatched Values: " << mismatches << endl;

    if (mismatches == 0)
        cout << "Result: PASS" << endl;
    else
        cout << "Result: FAIL" << endl;

    cout << "===================================" << endl;

    lastTestedFilter = selectedFilter;
    lastTestedRadius = blurRadius;
}*/


        // Update previous filter only when a different filter
        // has successfully executed.

        if (lastExecutedFilter != selectedFilter)
        {
            previousFilter = lastExecutedFilter;
            lastExecutedFilter = selectedFilter;
        }


        // --------------------------------
        // Step 6: Unmap PBO
        // --------------------------------

        startTime = chrono::steady_clock::now();

        if (!renderer.unmapPBO())
        {
            continue;
        }

        endTime = chrono::steady_clock::now();

        pboUnmapTimeMs =
            chrono::duration<double, milli>(
                endTime - startTime
            ).count();


        // --------------------------------
        // Step 7: Update OpenGL texture
        // --------------------------------

        startTime = chrono::steady_clock::now();

        if (!renderer.updateTexture())
        {
            continue;
        }

        endTime = chrono::steady_clock::now();

        textureUpdateTimeMs =
            chrono::duration<double, milli>(
                endTime - startTime
            ).count();


        // --------------------------------
        // Step 8: Render processed frame
        // --------------------------------

        startTime = chrono::steady_clock::now();

        renderer.render();

        endTime = chrono::steady_clock::now();

        renderTimeMs =
            chrono::duration<double, milli>(
                endTime - startTime
            ).count();

        renderedFrames++;


        // --------------------------------
        // Step 9: Update performance monitor
        // --------------------------------

        displayPerformance();
    }
}


// --------------------------------
// Cleanup application resources
// --------------------------------

void Application::cleanup()
{
    // Cleanup CUDA filters

    if (cleanupDone)
        return;

    cleanupDone = true;

    if (inversionInitialized)
    {
        inversion.cleanup();
        inversionInitialized = false;
    }

    if (grayscaleInitialized)
    {
        grayscale.cleanup();
        grayscaleInitialized = false;
    }

    if (blurInitialized)
    {
        boxBlur.cleanup();
        blurInitialized = false;
    }


    // Cleanup OpenGL and CUDA interop resources

    renderer.cleanup();


    // Release camera

    camera.cleanup();


    // Release OpenCV Mat header

    frame.release();


    // Release pinned host memory

    if (h_input != nullptr)
    {
        cudaFreeHost(h_input);

        h_input = nullptr;
        d_input = nullptr;
	cout << "CUDA pinned host memory released successfully." << endl;
    }

    inputBytes = 0;

    imgWidth = 0;
    imgHeight = 0;

    initialized = false;

cout << "\n========================================" << endl;
cout << "Application shutdown completed successfully." << endl;
cout << "All application resources released successfully." << endl;
cout << "Real-Time Image/Video Filter Application exited successfully." << endl;
cout << "========================================" << endl;
}
