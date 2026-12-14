#include <iostream>
#include <chrono>

#include "camera.h"

Camera::Camera()
{
    frameWidth = 0;
    frameHeight = 0;

    reportedFPS = 0.0;
    captureTimeMs = 0.0;

    std::cout << "Camera object created\n";
}

Camera::~Camera()
{
    cleanup();
}

bool Camera::initialize()
{
    // Open default camera using V4L2.
    if (!cap.open(0, cv::CAP_V4L2))
    {
        std::cerr << "Failed to open camera\n";
        return false;
    }

    // Capture one initial frame to determine dimensions.
    cv::Mat initialFrame;

    if (!cap.read(initialFrame))
    {
        std::cerr << "Failed to capture initial frame\n";
        return false;
    }

    if (initialFrame.empty())
    {
        std::cerr << "Initial camera frame is empty\n";
        return false;
    }

    // Get image dimensions.
    frameWidth = initialFrame.cols;
    frameHeight = initialFrame.rows;

    // Expect 8-bit, 3-channel BGR image.
    if (initialFrame.type() != CV_8UC3)
    {
        std::cerr << "Unsupported camera frame format\n";
        return false;
    }

    // Get reported camera FPS.
    reportedFPS = cap.get(cv::CAP_PROP_FPS);

    std::cout << "\n===== Camera Information =====\n";

    std::cout << "Camera Device : /dev/video0\n";
    std::cout << "Backend       : V4L2\n";

    std::cout << "Resolution    : "
              << frameWidth << " x " << frameHeight << "\n";

    std::cout << "Pixel Format  : BGR\n";
    std::cout << "Channels      : 3\n";

    std::cout << "Frame Size    : "
              << (size_t)frameWidth * frameHeight * 3
              << " bytes\n";

    std::cout << "Reported FPS  : "
              << reportedFPS << "\n";

    std::cout << "Camera initialized successfully\n";

    return true;
}

bool Camera::capture(cv::Mat& frame)
{
    // Validate the supplied image buffer.
    if (frame.empty() ||
        frame.cols != frameWidth ||
        frame.rows != frameHeight ||
        frame.type() != CV_8UC3)
    {
        std::cerr << "Invalid camera input buffer\n";
        return false;
    }

    // Remember the supplied buffer address.
    unsigned char* expectedBuffer = frame.data;

    auto start = std::chrono::steady_clock::now();

    if (!cap.read(frame))
    {
        std::cerr << "Failed to capture frame\n";
        return false;
    }

    auto end = std::chrono::steady_clock::now();

    // Calculate camera capture time.
    captureTimeMs =
        std::chrono::duration<double, std::milli>(
            end - start).count();

    if (frame.empty())
    {
        std::cerr << "Captured frame is empty\n";
        return false;
    }

    if (frame.type() != CV_8UC3)
    {
        std::cerr << "Unsupported camera frame format\n";
        return false;
    }

    // Verify that OpenCV preserved the supplied buffer.
    if (frame.data != expectedBuffer)
    {
        std::cerr << "Camera replaced the supplied input buffer!\n";
        return false;
    }

    return true;
}

int Camera::getFrameWidth()
{
    return frameWidth;
}

int Camera::getFrameHeight()
{
    return frameHeight;
}

double Camera::getCaptureTime()
{
    return captureTimeMs;
}

double Camera::getCameraFPS()
{
    if (captureTimeMs <= 0.0)
    {
        return 0.0;
    }

    return 1000.0 / captureTimeMs;
}

void Camera::cleanup()
{
    if (cap.isOpened())
    {
        cap.release();

        std::cout << "Camera released successfully\n";
    }

    frameWidth = 0;
    frameHeight = 0;
    reportedFPS = 0.0;
}
