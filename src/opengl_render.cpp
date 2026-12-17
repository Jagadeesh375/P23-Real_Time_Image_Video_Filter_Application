#include <iostream>
#include <cstddef>
#include<opencv2/opencv.hpp>
#include<iomanip>
#include<sstream>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#include "opengl_render.h"

using namespace std;


// Shader compilation function
static GLuint compileShader(GLenum type, const char* source)
{
    GLuint shader = glCreateShader(type);

    glShaderSource(shader, 1, &source, nullptr);
    glCompileShader(shader);

    GLint success = GL_FALSE;

    glGetShaderiv(shader, GL_COMPILE_STATUS, &success);

    if (!success)
    {
        char infoLog[512];

        glGetShaderInfoLog(shader, sizeof(infoLog), nullptr, infoLog);

        cerr << "Shader compilation failed: " << infoLog << endl;

        glDeleteShader(shader);

        return 0;
    }

    return shader;
}


// Constructor
OpenGLRenderer::OpenGLRenderer()
{
    window = nullptr;

    VAO = 0;
    VBO = 0;
    EBO=0;
    texture = 0;
    PBO = 0;
    shaderProgram = 0;

    cudaPBO = nullptr;

    imgWidth = 0;
    imgHeight = 0;
    channels = 0;
    selectedFilter=0;
	timeQuery[0] = 0;
timeQuery[1] = 0;

queryPending[0] = false;
queryPending[1] = false;

current = 0;

gpuDrawMs = 0.0;
hudTexture = 0;
hudVAO = 0;
hudVBO = 0;
    blurRadius=3;
    increaseRadiusKeyPressed=false;
    decreaseRadiusKeyPressed=false;
}


// Destructor
OpenGLRenderer::~OpenGLRenderer()
{
    cleanup();
}
double OpenGLRenderer::getGpuDrawMs()
{
    return gpuDrawMs;
}

// Initialize GLFW, OpenGL context, Texture and PBO
bool OpenGLRenderer::initialize(int width, int height, int selectedFilter)
{
    if (width <= 0 || height <= 0)
    {
        cerr << "Invalid image dimensions\n";
        return false;
    }

    imgWidth = width;
    imgHeight = height;
	channels=3;
	this->selectedFilter=selectedFilter;
    // Initialize GLFW
    if (!glfwInit())
    {
        cerr << "Failed to initialize GLFW\n";
        return false;
    }

    // Request OpenGL 3.3 Core Profile
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    // Create window
    window = glfwCreateWindow(
        640,
        480,
        "Real-Time Image and Video Filter",
        nullptr,
        nullptr
    );

    if (window == nullptr)
    {
        cerr << "Failed to create GLFW window\n";
        glfwTerminate();
        return false;
    }

    // Make OpenGL context current
    glfwMakeContextCurrent(window);

    // Initialize GLEW
    if (glewInit() != GLEW_OK)
    {
        cerr << "Failed to initialize GLEW\n";
        cleanup();
        return false;
    }
    glEnable(GL_DEPTH_TEST);
	// Create two GPU timer query objects
glGenQueries(2, timeQuery);
    // Create HUD texture
glGenTextures(1, &hudTexture);

glBindTexture(GL_TEXTURE_2D, hudTexture);

glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);

float hudVertices[] =
{
    // Position                  // Texture coordinates

    -0.97f,  0.48f, 0.0f,        0.0f, 1.0f,
    -0.02f,  0.48f, 0.0f,        1.0f, 1.0f,
    -0.97f,  0.96f, 0.0f,        0.0f, 0.0f,
    -0.02f,  0.96f, 0.0f,        1.0f, 0.0f
};

glGenVertexArrays(1, &hudVAO);
glGenBuffers(1, &hudVBO);

glBindVertexArray(hudVAO);

glBindBuffer(GL_ARRAY_BUFFER, hudVBO);

glBufferData(
    GL_ARRAY_BUFFER,
    sizeof(hudVertices),
    hudVertices,
    GL_STATIC_DRAW
);

// Position attribute
glVertexAttribPointer(
    0, 3, GL_FLOAT, GL_FALSE,
    5 * sizeof(float), (void*)0
);

glEnableVertexAttribArray(0);

// Texture coordinate attribute
glVertexAttribPointer(
    1, 2, GL_FLOAT, GL_FALSE,
    5 * sizeof(float), (void*)(3 * sizeof(float))
);

glEnableVertexAttribArray(1);

glBindBuffer(GL_ARRAY_BUFFER, 0);
glBindVertexArray(0);
// Allocate transparent HUD texture: 400 x 150 pixels
glTexImage2D(
    GL_TEXTURE_2D,
    0,
    GL_RGBA8,
    400,
    150,
    0,
    GL_BGRA,
    GL_UNSIGNED_BYTE,
    nullptr
);

glBindTexture(GL_TEXTURE_2D, 0);

    // Set viewport
    glViewport(0, 0, imgWidth, imgHeight);


    // -------------------------------
    // Vertex Shader
    // -------------------------------

    const char* vertex_shader = R"(
        #version 330 core

        layout (location=0) in vec3 Position;
        layout (location=1) in vec2 texCoord;

        out vec2 TexCoord;

        uniform mat4 MVP;

        void main()
        {
            gl_Position = MVP * vec4(Position, 1.0);
            TexCoord = texCoord;
        }
    )";


    // -------------------------------
    // Fragment Shader
    // -------------------------------

    const char* fragment_shader = R"(
        #version 330 core

        in vec2 TexCoord;

        out vec4 FragColor;

        uniform sampler2D screenTexture;

        void main()
        {
             FragColor = texture(screenTexture, TexCoord);

        }
    )";


    // Compile vertex shader
    GLuint vertexShader = compileShader(
        GL_VERTEX_SHADER,
        vertex_shader
    );

    if (vertexShader == 0)
    {
        cleanup();
        return false;
    }


    // Compile fragment shader
    GLuint fragmentShader = compileShader(
        GL_FRAGMENT_SHADER,
        fragment_shader
    );

    if (fragmentShader == 0)
    {
        glDeleteShader(vertexShader);
        cleanup();
        return false;
    }


    // -------------------------------
    // Create Shader Program
    // -------------------------------

    shaderProgram = glCreateProgram();

    glAttachShader(shaderProgram, vertexShader);
    glAttachShader(shaderProgram, fragmentShader);

    glLinkProgram(shaderProgram);

    GLint success = GL_FALSE;

    glGetProgramiv(
        shaderProgram,
        GL_LINK_STATUS,
        &success
    );

    if (!success)
    {
        char infoLog[512];

        glGetProgramInfoLog(
            shaderProgram,
            sizeof(infoLog),
            nullptr,
            infoLog
        );

        cerr << "Shader linking failed: " << infoLog << endl;

        glDeleteShader(vertexShader);
        glDeleteShader(fragmentShader);

        cleanup();

        return false;
    }

    glDeleteShader(vertexShader);
    glDeleteShader(fragmentShader);


    // Activate shader program
    glUseProgram(shaderProgram);

    GLuint texLocation = glGetUniformLocation(
        shaderProgram,
        "screenTexture"
    );

    glUniform1i(texLocation, 0);



    // -------------------------------
    // Create Quad Vertices
    // -------------------------------
// pos (3)            uv (2)
float vertices[] = {
 // Front (+Z)
 -0.5f,-0.5f, 0.5f,  0,1,
  0.5f,-0.5f, 0.5f,  1,1,
  0.5f, 0.5f, 0.5f,  1,0,
 -0.5f, 0.5f, 0.5f,  0,0,
 // Back (-Z)
  0.5f,-0.5f,-0.5f,  0,1,
 -0.5f,-0.5f,-0.5f,  1,1,
 -0.5f, 0.5f,-0.5f,  1,0,
  0.5f, 0.5f,-0.5f,  0,0,
 // Left (-X)
 -0.5f,-0.5f,-0.5f,  0,1,
 -0.5f,-0.5f, 0.5f,  1,1,
 -0.5f, 0.5f, 0.5f,  1,0,
 -0.5f, 0.5f,-0.5f,  0,0,
 // Right (+X)
  0.5f,-0.5f, 0.5f,  0,1,
  0.5f,-0.5f,-0.5f,  1,1,
  0.5f, 0.5f,-0.5f,  1,0,
  0.5f, 0.5f, 0.5f,  0,0,
 // Top (+Y)
 -0.5f, 0.5f, 0.5f,  0,1,
  0.5f, 0.5f, 0.5f,  1,1,
  0.5f, 0.5f,-0.5f,  1,0,
 -0.5f, 0.5f,-0.5f,  0,0,
 // Bottom (-Y)
 -0.5f,-0.5f,-0.5f,  0,1,
  0.5f,-0.5f,-0.5f,  1,1,
  0.5f,-0.5f, 0.5f,  1,0,
 -0.5f,-0.5f, 0.5f,  0,0,
};

unsigned int indices[] = {
     0,  1,  2,   2,  3,  0,   // front
     4,  5,  6,   6,  7,  4,   // back
     8,  9, 10,  10, 11,  8,   // left
    12, 13, 14,  14, 15, 12,   // right
    16, 17, 18,  18, 19, 16,   // top
    20, 21, 22,  22, 23, 20    // bottom
};

glGenVertexArrays(1, &VAO);
glGenBuffers(1, &VBO);
glGenBuffers(1, &EBO);               // new

glBindVertexArray(VAO);

glBindBuffer(GL_ARRAY_BUFFER, VBO);
glBufferData(GL_ARRAY_BUFFER, sizeof(vertices), vertices, GL_STATIC_DRAW);

glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, EBO);   // new
glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(indices), indices, GL_STATIC_DRAW);

// position
glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 5 * sizeof(float), (void*)0);
glEnableVertexAttribArray(0);
// texture coordinates
glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 5 * sizeof(float), (void*)(3 * sizeof(float)));
glEnableVertexAttribArray(1);

glBindBuffer(GL_ARRAY_BUFFER, 0);
glBindVertexArray(0); 

    // -------------------------------
    // Create OpenGL Texture
    // -------------------------------

    glGenTextures(1, &texture);

    glBindTexture(GL_TEXTURE_2D, texture);

    glTexParameteri(
        GL_TEXTURE_2D,
        GL_TEXTURE_MIN_FILTER,
        GL_LINEAR
    );

    glTexParameteri(
        GL_TEXTURE_2D,
        GL_TEXTURE_MAG_FILTER,
        GL_LINEAR
    );


//glPixelStorei(GL_UNPACK_ALIGNMENT, 1);


glTexImage2D(
    GL_TEXTURE_2D,
    0,
    GL_RGB8,
    imgWidth,
    imgHeight,
    0,
    GL_BGR,
    GL_UNSIGNED_BYTE,
    nullptr
);

    glBindTexture(GL_TEXTURE_2D, 0);


    // -------------------------------
    // Create Pixel Buffer Object
    // -------------------------------

    glGenBuffers(1, &PBO);

    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, PBO);

    size_t pboSize = imgWidth * imgHeight * channels;

    glBufferData(
        GL_PIXEL_UNPACK_BUFFER,
        pboSize,
        nullptr,
        GL_STREAM_DRAW
    );

    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);


    // -------------------------------
    // Register PBO with CUDA
    // -------------------------------

    cudaError_t cudaStatus = cudaGraphicsGLRegisterBuffer(
        &cudaPBO,
        PBO,
        cudaGraphicsRegisterFlagsWriteDiscard
    );

    if (cudaStatus != cudaSuccess)
    {
        cerr << "CUDA PBO registration failed: "
             << cudaGetErrorString(cudaStatus)
             << endl;

        cleanup();

        return false;
    }


    cout << "OpenGL initialized successfully\n";
    cout << "Texture created successfully\n";
    cout << "PBO created successfully\n";
    cout << "CUDA-OpenGL PBO registered successfully\n";
    cout << "Number of channels: " << channels << endl;

    return true;
}
void OpenGLRenderer::updatePerformanceHUD(
    double fps,
    double kernelTimeMs,
    double gpuRenderTimeMs)
{
    // Create transparent HUD image
    cv::Mat hudImage(
        150,
        400,
        CV_8UC4,
        cv::Scalar(0, 0, 0, 0)
    );

    // Draw semi-transparent background
    cv::rectangle(
        hudImage,
        cv::Point(0, 0),
        cv::Point(399, 149),
        cv::Scalar(25, 25, 25, 210),
        cv::FILLED
    );

    // Format FPS
    ostringstream fpsText;
    fpsText << fixed << setprecision(2)
            << "Application FPS: " << fps;

    // Format CUDA kernel time
    ostringstream kernelText;
    kernelText << fixed << setprecision(3)
               << "CUDA Kernel: " << kernelTimeMs << " ms";

    // Format GPU rendering time
    ostringstream renderText;
    renderText << fixed << setprecision(3)
               << "GPU Render: " << gpuRenderTimeMs << " ms";

    // Display HUD heading
    cv::putText(
        hudImage,
        "PERFORMANCE HUD",
        cv::Point(15, 30),
        cv::FONT_HERSHEY_SIMPLEX,
        0.65,
        cv::Scalar(100, 220, 255, 255),
        2,
        cv::LINE_AA
    );

    // Display FPS
    cv::putText(
        hudImage,
        fpsText.str(),
        cv::Point(15, 65),
        cv::FONT_HERSHEY_SIMPLEX,
        0.55,
        cv::Scalar(255, 255, 255, 255),
        1,
        cv::LINE_AA
    );

    // Display CUDA kernel latency
    cv::putText(
        hudImage,
        kernelText.str(),
        cv::Point(15, 100),
        cv::FONT_HERSHEY_SIMPLEX,
        0.55,
        cv::Scalar(255, 255, 255, 255),
        1,
        cv::LINE_AA
    );

    // Display GPU rendering time
    cv::putText(
        hudImage,
        renderText.str(),
        cv::Point(15, 135),
        cv::FONT_HERSHEY_SIMPLEX,
        0.55,
        cv::Scalar(255, 255, 255, 255),
        1,
        cv::LINE_AA
    );

    // Upload HUD image to OpenGL texture
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);

    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);

    glBindTexture(GL_TEXTURE_2D, hudTexture);

    glTexSubImage2D(
        GL_TEXTURE_2D,
        0,
        0,
        0,
        400,
        150,
        GL_BGRA,
        GL_UNSIGNED_BYTE,
        hudImage.data
    );

    glBindTexture(GL_TEXTURE_2D, 0);
}

// -------------------------------
// Map PBO for CUDA access
// -------------------------------

bool OpenGLRenderer::mapPBO()
{
    cudaError_t status = cudaGraphicsMapResources(
        1,
        &cudaPBO,
        0
    );

    if (status != cudaSuccess)
    {
        cerr << "PBO mapping failed: "
             << cudaGetErrorString(status)
             << endl;

        return false;
    }

    return true;
}


// -------------------------------
// Get mapped CUDA device pointer
// -------------------------------

bool OpenGLRenderer::getMappedPointer(
    unsigned char** ptr,
    size_t* size)
{
    if (ptr == nullptr || size == nullptr)
    {
        cerr << "Invalid pointer arguments\n";
        return false;
    }

    void* devicePointer = nullptr;

    cudaError_t status = cudaGraphicsResourceGetMappedPointer(
        &devicePointer,
        size,
        cudaPBO
    );

    if (status != cudaSuccess)
    {
        cerr << "Getting mapped pointer failed: "
             << cudaGetErrorString(status)
             << endl;

        return false;
    }

    *ptr = (unsigned char*)devicePointer;

    return true;
}


// -------------------------------
// Unmap PBO after CUDA processing
// -------------------------------

bool OpenGLRenderer::unmapPBO()
{
    cudaError_t status = cudaGraphicsUnmapResources(
        1,
        &cudaPBO,
        0
    );

    if (status != cudaSuccess)
    {
        cerr << "PBO unmapping failed: "
             << cudaGetErrorString(status)
             << endl;

        return false;
    }

    return true;
}


// -------------------------------
// Update OpenGL texture using PBO
// -------------------------------

int OpenGLRenderer::getBlurRadius()
{
    return blurRadius;
}

bool OpenGLRenderer::updateTexture()
{
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, PBO);

    glBindTexture(GL_TEXTURE_2D, texture);

        glTexSubImage2D(
            GL_TEXTURE_2D,
            0,
            0,
            0,
            imgWidth,
            imgHeight,
            GL_BGR,
            GL_UNSIGNED_BYTE,
            nullptr
        );
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);

    glBindTexture(GL_TEXTURE_2D, 0);

    return true;
}


// -------------------------------
// Handle keyboard input
// -------------------------------

void OpenGLRenderer::processInput()
{
    // Close window
    if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS)
    {
        glfwSetWindowShouldClose(window, true);
    }

    // Select Grayscale
    if (glfwGetKey(window, GLFW_KEY_G) == GLFW_PRESS)
    {
	    selectedFilter = 2;
    }

    // Select Inversion
    if (glfwGetKey(window, GLFW_KEY_I) == GLFW_PRESS)
    {
	    selectedFilter = 0;
    }

    // Select Box Blur
    if (glfwGetKey(window, GLFW_KEY_B) == GLFW_PRESS)
    {
	    selectedFilter = 1;
    }
    bool increaseKeyDown =
        glfwGetKey(window, GLFW_KEY_EQUAL) == GLFW_PRESS;
       

    bool decreaseKeyDown =
        glfwGetKey(window, GLFW_KEY_MINUS) == GLFW_PRESS; 

    if (selectedFilter == 1)
    {
        if (increaseKeyDown && !increaseRadiusKeyPressed)
        {
            if (blurRadius < 7)
            {
                blurRadius++;
                cout << "Box Blur radius: " << blurRadius
                     << " (kernel: " << (2 * blurRadius + 1)
                     << "x" << (2 * blurRadius + 1) << ")" << endl;
            }
        }

        if (decreaseKeyDown && !decreaseRadiusKeyPressed)
        {
            if (blurRadius > 1)
            {
                blurRadius--;
                cout << "Box Blur radius: " << blurRadius
                     << " (kernel: " << (2 * blurRadius + 1)
                     << "x" << (2 * blurRadius + 1) << ")" << endl;
            }
        }
    }

    increaseRadiusKeyPressed = increaseKeyDown;
    decreaseRadiusKeyPressed = decreaseKeyDown;

    // Move the quad using arrow keys
    if (glfwGetKey(window, GLFW_KEY_LEFT) == GLFW_PRESS)
        posX -= 0.01f;

    if (glfwGetKey(window, GLFW_KEY_RIGHT) == GLFW_PRESS)
        posX += 0.01f;

    if (glfwGetKey(window, GLFW_KEY_UP) == GLFW_PRESS)
        posY += 0.01f;

    if (glfwGetKey(window, GLFW_KEY_DOWN) == GLFW_PRESS)
        posY -= 0.01f;
    // Rotate around X-axis
    if (glfwGetKey(window, GLFW_KEY_1) == GLFW_PRESS)
        rotationX += 1.0f;

    if (glfwGetKey(window, GLFW_KEY_2) == GLFW_PRESS)
         rotationX -= 1.0f;


	// Rotate around Y-axis
    if (glfwGetKey(window, GLFW_KEY_3) == GLFW_PRESS)
        rotationY += 1.0f;

    if (glfwGetKey(window, GLFW_KEY_4) == GLFW_PRESS)
    	rotationY -= 1.0f;


    // Rotate around Z-axis
    if (glfwGetKey(window, GLFW_KEY_R) == GLFW_PRESS)
        rotationZ += 1.0f;

    if (glfwGetKey(window, GLFW_KEY_T) == GLFW_PRESS)
        rotationZ -= 1.0f;


    // Increase quad size
    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS)
    {
        scaleX += 0.01f;
        scaleY += 0.01f;
    }


    // Decrease quad size
    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS)
    {
        if (scaleX > 0.11f)
            scaleX -= 0.01f;

        if (scaleY > 0.11f)
            scaleY -= 0.01f;
    }
    // Move along Z-axis
if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS)
    posZ -= 0.01f;

if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS)
    posZ += 0.01f;
}


// -------------------------------
// Check whether window should close
// -------------------------------

bool OpenGLRenderer::windowShouldClose()
{
    if (window == nullptr)
    {
        return true;
    }

    return glfwWindowShouldClose(window);
}


// -------------------------------
// Render the quad
// -------------------------------

void OpenGLRenderer::render()
{
	 int queryIndex = current;

     bool measureFrame = true;

// Check whether this query has a pending result
if (queryPending[queryIndex])
{
    GLint available = GL_FALSE;

    glGetQueryObjectiv(
        timeQuery[queryIndex],
        GL_QUERY_RESULT_AVAILABLE,
        &available
    );

    if (available)
    {
        GLuint64 ns = 0;

        glGetQueryObjectui64v(
            timeQuery[queryIndex],
            GL_QUERY_RESULT,
            &ns
        );

        gpuDrawMs = ns / 1000000.0;

        queryPending[queryIndex] = false;
    }
    else
    {
        // GPU has not finished. Do not wait or reuse this query.
        measureFrame = false;
    }
}

// Start measuring if the query is available
if (measureFrame)
{
    glBeginQuery(
        GL_TIME_ELAPSED,
        timeQuery[queryIndex]
    );
}

    // Clear previous frame
glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);    



    // Activate shader program
    glUseProgram(shaderProgram);


    // -------------------------------
    // Model Matrix
    // -------------------------------

    glm::mat4 model(1.0f);

    model = glm::translate(
        model,
        glm::vec3(posX, posY, posZ)
    );
    // X-axis rotation
    model = glm::rotate(
		    model,
		    glm::radians(rotationX),
		    glm::vec3(1.0f, 0.0f, 0.0f)
		    );

    // Y-axis rotation
    model = glm::rotate(
		    model,
		    glm::radians(rotationY),
		    glm::vec3(0.0f, 1.0f, 0.0f)
		    );
    // Z-axis rotation
    model = glm::rotate(
        model,
        glm::radians(rotationZ),
        glm::vec3(0.0f, 0.0f, 1.0f)
    );

    model = glm::scale(
        model,
        glm::vec3(scaleX, scaleY, 1.0f)
    );


    // -------------------------------
    // View Matrix
    // -------------------------------

    glm::mat4 view = glm::lookAt(
        glm::vec3(0.0f, 0.0f, 3.0f),
        glm::vec3(0.0f, 0.0f, 0.0f),
        glm::vec3(0.0f, 1.0f, 0.0f)
    );


    // -------------------------------
    // Projection Matrix
    // -------------------------------

    float aspectRatio = (float)imgWidth / (float)imgHeight;

    glm::mat4 projection = glm::perspective(
        glm::radians(30.0f),
        aspectRatio,
        0.1f,
        100.0f
    );


    // -------------------------------
    // Calculate MVP Matrix
    // -------------------------------

    glm::mat4 MVP = projection * view * model;


    // Upload MVP matrix to vertex shader
    GLint mvpLocation = glGetUniformLocation(
        shaderProgram,
        "MVP"
    );

    glUniformMatrix4fv(
        mvpLocation,
        1,
        GL_FALSE,
        glm::value_ptr(MVP)
    );


    // -------------------------------
    // Bind Texture and VAO
    // -------------------------------

    glActiveTexture(GL_TEXTURE0);

    glBindTexture(GL_TEXTURE_2D, texture);

    glBindVertexArray(VAO);


    // Draw quad
glDrawElements(GL_TRIANGLES, 36, GL_UNSIGNED_INT, 0);
	if (measureFrame)
{
    glEndQuery(GL_TIME_ELAPSED);

    queryPending[queryIndex] = true;
}

// Switch to the other query
current = 1 - current;


    // Unbind resources
    glBindVertexArray(0);

    glBindTexture(GL_TEXTURE_2D, 0);
 
 // ================= HUD goes here =================
    glm::mat4 hudMVP(1.0f);

    glUniformMatrix4fv(
        mvpLocation,                 // reuse the existing variable, do NOT declare it again
        1,
        GL_FALSE,
        glm::value_ptr(hudMVP)
    );

    //glEnable(GL_BLEND);
    //glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, hudTexture);
    glBindVertexArray(hudVAO);
    glDrawArrays(
        GL_TRIANGLE_STRIP,
        0,
        4
    );
    glBindVertexArray(0);
    glBindTexture(GL_TEXTURE_2D, 0);
    //glDisable(GL_BLEND);
    glfwSwapBuffers(window);
	
}

int OpenGLRenderer::getSelectedFilter()
{
    return selectedFilter;
}

void OpenGLRenderer::pollInput()
{
    glfwPollEvents();
    processInput();
}


// -------------------------------
// Cleanup OpenGL and CUDA resources
// -------------------------------

void OpenGLRenderer::cleanup()
{
    // Unregister CUDA resource
    if (cudaPBO != nullptr)
    {
        cudaGraphicsUnregisterResource(cudaPBO);

        cudaPBO = nullptr;
    }


    if (window != nullptr)
    {
        glfwMakeContextCurrent(window);
		
        // Delete GPU timer queries
        if (timeQuery[0] != 0)
        {
            glDeleteQueries(2, timeQuery);
 
            timeQuery[0] = 0;
            timeQuery[1] = 0;
        }
if (hudTexture != 0)
{
    glDeleteTextures(1, &hudTexture);
    hudTexture = 0;
}

if (hudVBO != 0)
{
    glDeleteBuffers(1, &hudVBO);
    hudVBO = 0;
}

if (hudVAO != 0)
{
    glDeleteVertexArrays(1, &hudVAO);
    hudVAO = 0;
}
 
        // Delete PBO
        if (PBO != 0)
        {
            glDeleteBuffers(1, &PBO);

            PBO = 0;
        }


        // Delete texture
        if (texture != 0)
        {
            glDeleteTextures(1, &texture);

            texture = 0;
        }


        // Delete VBO
        if (VBO != 0)
        {
            glDeleteBuffers(1, &VBO);

            VBO = 0;
        }


        // Delete VAO
        if (VAO != 0)
        {
            glDeleteVertexArrays(1, &VAO);

            VAO = 0;
        }
if (EBO != 0)
{
    glDeleteBuffers(1, &EBO);
    EBO = 0;
}


        // Delete shader program
        if (shaderProgram != 0)
        {
            glDeleteProgram(shaderProgram);

            shaderProgram = 0;
        }


        // Destroy GLFW window
        glfwDestroyWindow(window);

        window = nullptr;

        glfwTerminate();
    }

    imgWidth = 0;
    imgHeight = 0;
    channels = 0;
}
