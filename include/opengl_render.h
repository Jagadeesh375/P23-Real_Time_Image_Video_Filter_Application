#ifndef OPENGL_RENDER_H
#define OPENGL_RENDER_H

#include <cstddef>

#include <GL/glew.h>
#include <GLFW/glfw3.h>

#include <cuda_runtime.h>
#include <cuda_gl_interop.h>

class OpenGLRenderer
{
private:

    // GLFW window
    GLFWwindow* window;

    // OpenGL resources
    GLuint VAO;
    GLuint VBO;
    GLuint EBO;
    GLuint texture;

    // Pixel Buffer Object and shader program
    GLuint PBO;
    GLint shaderProgram;

    // CUDA graphics resource
    cudaGraphicsResource* cudaPBO;

    bool cleanupDone;

    // Image dimensions and channel count
    int imgWidth;
    int imgHeight;
    int channels;
    int selectedFilter;
GLuint timeQuery[2];
bool queryPending[2];
int current;
double gpuDrawMs;
// Performance HUD resources
GLuint hudTexture;
GLuint hudVAO;
GLuint hudVBO;    	
    int blurRadius;
bool increaseRadiusKeyPressed;
bool decreaseRadiusKeyPressed;
    // Quad transformation values
    float posX = 0.0f;
    float posY = 0.0f;
    float posZ = 0.0f;
    float rotationX = 0.0f;
    float rotationY = 0.0f;
    float rotationZ = 0.0f;
    float scaleX = 1.0f;
    float scaleY = 1.0f;


public:

    OpenGLRenderer();
    ~OpenGLRenderer();

     int getBlurRadius();

    // Initialization
    bool initialize(int width, int height, int selectedFilter);
    int getSelectedFilter(void); 
    void processInput(void);
    void pollInput(void);
    // CUDA-PBO interoperability
    bool mapPBO();
    bool getMappedPointer(unsigned char** ptr, size_t* size);
    bool unmapPBO();

    // Update texture using PBO
    bool updateTexture();
    // Update performance HUD
void updatePerformanceHUD(
    double fps,
    double kernelTimeMs,
    double gpuRenderTimeMs
);

double getGpuDrawMs() ;

    void render();

    // Window management
    bool windowShouldClose();

    // Resource cleanup
    void cleanup();
};

#endif
