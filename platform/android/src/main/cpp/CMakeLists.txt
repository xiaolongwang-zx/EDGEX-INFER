cmake_minimum_required(VERSION 3.18)
project(edgex_jni)

set(CMAKE_CXX_STANDARD 17)

# OpenCV for Android (set OPENCV_ANDROID_SDK in gradle or environment)
set(OpenCV_DIR "${OPENCV_ANDROID_SDK}/sdk/native/jni" CACHE PATH "OpenCV Android SDK")
find_package(OpenCV REQUIRED)

# EdgeX core sources
set(EDGEX_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../")

file(GLOB_RECURSE EDGEX_CORE_SRCS
    "${EDGEX_ROOT}/src/core/*.cpp"
    "${EDGEX_ROOT}/src/common/*.cpp"
    "${EDGEX_ROOT}/src/backend/cpu/*.cpp"
    "${EDGEX_ROOT}/src/task/detection/*.cpp"
    "${EDGEX_ROOT}/src/task/classification/*.cpp"
    "${EDGEX_ROOT}/src/task/segmentation/*.cpp"
)

# JNI bridge
add_library(edgex_jni SHARED
    jni_bridge.cpp
    ${EDGEX_CORE_SRCS}
)

target_include_directories(edgex_jni PRIVATE
    "${EDGEX_ROOT}/src"
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(edgex_jni
    ${OpenCV_LIBS}
    android
    jnigraphics
    log
)
