cmake_minimum_required(VERSION 3.18)

project(RealTimeImageFilter LANGUAGES CXX CUDA)

set(CMAKE_CUDA_ARCHITECTURES 87)

find_package(OpenCV REQUIRED)
find_package(CUDAToolkit REQUIRED)
find_package(OpenGL REQUIRED)
find_package(glfw3 REQUIRED)
find_package(GLEW REQUIRED)

add_executable(image_filter src/main.cpp src/application.cpp src/camera.cpp src/opengl_render.cpp src/inversion.cu src/grayscaler.cu src/box_blur.cu)

target_include_directories(image_filter PRIVATE include ${OpenCV_INCLUDE_DIRS})

target_link_libraries(image_filter PRIVATE ${OpenCV_LIBS} CUDA::cudart OpenGL::GL glfw GLEW::GLEW)


