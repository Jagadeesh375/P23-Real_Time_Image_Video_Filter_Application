#ifndef CAMERA_H
#define CAMERA_H

#include <opencv2/opencv.hpp>

class Camera
{
private:
    cv::VideoCapture cap;

    int frameWidth;
    int frameHeight;

    double reportedFPS;
    double captureTimeMs;

public:

    Camera();

    ~Camera();

    Camera(const Camera&) = delete;
    Camera& operator=(const Camera&) = delete;

    bool initialize();

    bool capture(cv::Mat& frame);

    int getFrameWidth();

    int getFrameHeight();

    double getCaptureTime();

    double getCameraFPS();

    void cleanup();
};

#endif
