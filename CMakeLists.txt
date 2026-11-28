cmake_minimum_required(VERSION 3.20)

project(ProjectOffroad LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(SDL3 REQUIRED CONFIG)
find_package(Vulkan REQUIRED)
find_package(nlohmann_json 3.11 REQUIRED)

add_library(project_offroad_warnings INTERFACE)
target_compile_options(project_offroad_warnings
    INTERFACE
        $<$<CXX_COMPILER_ID:GNU,Clang>:
            -Wall
            -Wextra
            -Wpedantic
            -Wconversion
            -Wshadow
        >
)

add_library(project_offroad_core STATIC
    src/core/CliOptions.cpp
    src/core/CliOptions.hpp
    src/core/Config.cpp
    src/core/Config.hpp
)

target_include_directories(project_offroad_core
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_link_libraries(project_offroad_core
    PRIVATE
        nlohmann_json::nlohmann_json
        project_offroad_warnings
)

add_library(project_offroad_platform STATIC
    src/platform/Window.cpp
    src/platform/Window.hpp
)

target_include_directories(project_offroad_platform
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_link_libraries(project_offroad_platform
    PUBLIC
        project_offroad_core
    PRIVATE
        project_offroad_warnings
        SDL3::SDL3
)

add_library(project_offroad_renderer STATIC
    src/renderer/VulkanCommandPool.cpp
    src/renderer/VulkanCommandPool.hpp
    src/renderer/VulkanDevice.cpp
    src/renderer/VulkanDevice.hpp
    src/renderer/VulkanDevicePlan.cpp
    src/renderer/VulkanDevicePlan.hpp
    src/renderer/VulkanFrameExecutor.cpp
    src/renderer/VulkanFrameExecutor.hpp
    src/renderer/VulkanFrameSync.cpp
    src/renderer/VulkanFrameSync.hpp
    src/renderer/VulkanGpuSelector.cpp
    src/renderer/VulkanGpuSelector.hpp
    src/renderer/VulkanInstance.cpp
    src/renderer/VulkanInstance.hpp
    src/renderer/VulkanPhysicalDevices.cpp
    src/renderer/VulkanPhysicalDevices.hpp
    src/renderer/VulkanQueueSelector.cpp
    src/renderer/VulkanQueueSelector.hpp
    src/renderer/VulkanSurface.cpp
    src/renderer/VulkanSurface.hpp
    src/renderer/VulkanSwapchain.cpp
    src/renderer/VulkanSwapchain.hpp
    src/renderer/VulkanSwapchainImageViews.cpp
    src/renderer/VulkanSwapchainImageViews.hpp
)

target_include_directories(project_offroad_renderer
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_link_libraries(project_offroad_renderer
    PUBLIC
        project_offroad_core
        Vulkan::Vulkan
    PRIVATE
        project_offroad_warnings
        SDL3::SDL3
)

add_executable(project_offroad
    src/main.cpp
)

target_link_libraries(project_offroad
    PRIVATE
        project_offroad_core
        project_offroad_platform
        project_offroad_renderer
        project_offroad_warnings
        SDL3::SDL3
)

add_custom_command(
    TARGET project_offroad
    POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:project_offroad>/config"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/config/default_settings.json"
        "$<TARGET_FILE_DIR:project_offroad>/config/default_settings.json"
    COMMENT "Staging default configuration alongside executable"
)

include(CTest)
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
