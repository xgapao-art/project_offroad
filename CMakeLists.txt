cmake_minimum_required(VERSION 3.20)

project(ProjectOffroad LANGUAGES CXX)

find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
    set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
endif()

find_program(MOLD_LINKER mold)
find_program(LLD_LINKER ld.lld)
if(MOLD_LINKER AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_link_options("-fuse-ld=mold")
elseif(LLD_LINKER AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_link_options("-fuse-ld=lld")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(SDL3 REQUIRED CONFIG)
find_package(Vulkan REQUIRED)
find_package(PNG QUIET)
find_package(nlohmann_json 3.11 REQUIRED)
find_program(GLSLC_EXECUTABLE glslc REQUIRED)

include(FetchContent)

if(NOT PNG_FOUND)
    enable_language(C)

    find_package(ZLIB QUIET)
    if(NOT ZLIB_FOUND OR ZLIB_LIBRARY MATCHES "zlibstatic")
        set(ZLIB_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
        set(ZLIB_BUILD_TESTING OFF CACHE BOOL "" FORCE)
        set(ZLIB_BUILD_SHARED OFF CACHE BOOL "" FORCE)
        set(ZLIB_BUILD_STATIC ON CACHE BOOL "" FORCE)
        FetchContent_Declare(
            zlib
            GIT_REPOSITORY https://github.com/madler/zlib.git
            GIT_TAG        v1.3.1
            GIT_SHALLOW    TRUE
        )
        FetchContent_MakeAvailable(zlib)
        target_include_directories(zlibstatic PUBLIC
            "${zlib_SOURCE_DIR}"
            "${zlib_BINARY_DIR}"
        )
        set(ZLIB_INCLUDE_DIR "${zlib_SOURCE_DIR}" CACHE PATH "" FORCE)
        set(ZLIB_LIBRARY_DEBUG "${zlib_BINARY_DIR}/zlibstaticd.lib" CACHE FILEPATH "" FORCE)
        set(ZLIB_LIBRARY_RELEASE "${zlib_BINARY_DIR}/zlibstatic.lib" CACHE FILEPATH "" FORCE)
        if(CMAKE_BUILD_TYPE STREQUAL "Debug" AND MSVC)
            set(ZLIB_LIBRARY "${zlib_BINARY_DIR}/zlibstaticd.lib" CACHE FILEPATH "" FORCE)
        else()
            set(ZLIB_LIBRARY "${zlib_BINARY_DIR}/zlibstatic.lib" CACHE FILEPATH "" FORCE)
        endif()
        if(NOT TARGET ZLIB::ZLIB)
            add_library(ZLIB::ZLIB ALIAS zlibstatic)
        endif()
    endif()

    set(PNG_SHARED OFF CACHE BOOL "" FORCE)
    set(PNG_STATIC ON CACHE BOOL "" FORCE)
    set(PNG_TESTS OFF CACHE BOOL "" FORCE)
    set(PNG_TOOLS OFF CACHE BOOL "" FORCE)
    set(PNG_FRAMEWORK OFF CACHE BOOL "" FORCE)
    set(PNG_EXECUTABLES OFF CACHE BOOL "" FORCE)
    set(SKIP_INSTALL_ALL ON CACHE BOOL "" FORCE)
    FetchContent_Declare(
        libpng
        GIT_REPOSITORY https://github.com/pnggroup/libpng.git
        GIT_TAG        v1.6.44
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(libpng)
    if(TARGET png_static)
        target_include_directories(png_static SYSTEM PUBLIC
            "${libpng_SOURCE_DIR}"
            "${libpng_BINARY_DIR}"
        )
        if(DEFINED zlib_BINARY_DIR)
            target_include_directories(png_static SYSTEM PRIVATE
                "${zlib_SOURCE_DIR}"
                "${zlib_BINARY_DIR}"
            )
        endif()
        if(NOT TARGET PNG::PNG)
            add_library(PNG::PNG ALIAS png_static)
        endif()
    endif()
endif()

find_package(simdjson 5.2.0 EXACT CONFIG QUIET)
if(NOT simdjson_FOUND)
    set(SIMDJSON_ENABLE_DEVELOPER_MODE OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        simdjson
        GIT_REPOSITORY https://github.com/simdjson/simdjson.git
        GIT_TAG        v5.2.0
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(simdjson)
endif()

find_package(fastgltf 1.0.1 EXACT CONFIG QUIET)
if(NOT fastgltf_FOUND)
    set(FASTGLTF_DOWNLOAD_SIMDJSON OFF CACHE BOOL "" FORCE)
    set(FASTGLTF_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
    set(FASTGLTF_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
    set(FASTGLTF_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(FASTGLTF_ENABLE_DOCS OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        fastgltf
        GIT_REPOSITORY https://github.com/spnda/fastgltf.git
        GIT_TAG        v1.0.1
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(fastgltf)
endif()

if(TARGET fastgltf)
    get_target_property(FASTGLTF_INCLUDES fastgltf INTERFACE_INCLUDE_DIRECTORIES)
    if(FASTGLTF_INCLUDES)
        set_target_properties(fastgltf PROPERTIES
            INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${FASTGLTF_INCLUDES}"
        )
    endif()
    target_compile_options(fastgltf PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang>:-Wno-undef>
    )
endif()

find_package(Jolt CONFIG QUIET)
if(NOT Jolt_FOUND)
    set(TARGET_UNIT_TESTS OFF CACHE BOOL "" FORCE)
    set(TARGET_HELLO_WORLD OFF CACHE BOOL "" FORCE)
    set(TARGET_PERFORMANCE_TEST OFF CACHE BOOL "" FORCE)
    set(TARGET_SAMPLES OFF CACHE BOOL "" FORCE)
    set(TARGET_VIEWER OFF CACHE BOOL "" FORCE)
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    set(CPP_RTTI_ENABLED ON CACHE BOOL "" FORCE)
    set(CPP_EXCEPTIONS_ENABLED ON CACHE BOOL "" FORCE)
    set(USE_STATIC_MSVC_RUNTIME_LIBRARY OFF CACHE BOOL "" FORCE)
    set(OVERRIDE_CXX_FLAGS OFF CACHE BOOL "" FORCE)
    set(INTERPROCEDURAL_OPTIMIZATION OFF CACHE BOOL "" FORCE)
    set(JPH_USE_VK OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        JoltPhysics
        GIT_REPOSITORY https://github.com/jrouwe/JoltPhysics.git
        GIT_TAG        v5.7.0
        GIT_SHALLOW    TRUE
        SOURCE_SUBDIR  Build
    )
    FetchContent_MakeAvailable(JoltPhysics)
endif()

FetchContent_Declare(
    miniaudio
    GIT_REPOSITORY https://github.com/mackron/miniaudio.git
    GIT_TAG        0.11.22
    GIT_SHALLOW    TRUE
    SOURCE_SUBDIR  non_existent_subdir
)
FetchContent_MakeAvailable(miniaudio)

add_library(miniaudio_headers INTERFACE)
target_include_directories(miniaudio_headers
    SYSTEM INTERFACE
        "${miniaudio_SOURCE_DIR}"
)

FetchContent_Declare(
    imgui
    GIT_REPOSITORY https://github.com/ocornut/imgui.git
    GIT_TAG        v1.91.9b
    GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(imgui)

add_library(project_offroad_imgui STATIC
    "${imgui_SOURCE_DIR}/imgui.cpp"
    "${imgui_SOURCE_DIR}/imgui_draw.cpp"
    "${imgui_SOURCE_DIR}/imgui_tables.cpp"
    "${imgui_SOURCE_DIR}/imgui_widgets.cpp"
    "${imgui_SOURCE_DIR}/backends/imgui_impl_sdl3.cpp"
    "${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp"
)
target_include_directories(project_offroad_imgui
    SYSTEM PUBLIC
        "${imgui_SOURCE_DIR}"
        "${imgui_SOURCE_DIR}/backends"
)
target_link_libraries(project_offroad_imgui
    PUBLIC
        SDL3::SDL3
        Vulkan::Vulkan
)
target_compile_options(project_offroad_imgui
    PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang>:-w>
        $<$<CXX_COMPILER_ID:MSVC>:/w>
)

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
    src/core/Localization.cpp
    src/core/Localization.hpp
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

add_library(project_offroad_miniaudio STATIC
    src/audio/MiniaudioImpl.cpp
)

target_link_libraries(project_offroad_miniaudio
    PUBLIC
        miniaudio_headers
)

target_compile_options(project_offroad_miniaudio
    PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang>:-w>
)

add_library(project_offroad_audio STATIC
    src/audio/AudioClipLoader.cpp
    src/audio/AudioClipLoader.hpp
    src/audio/AudioSystem.cpp
    src/audio/AudioSystem.hpp
    src/audio/AudioTelemetry.hpp
    src/audio/DieselEngineSynth.cpp
    src/audio/DieselEngineSynth.hpp
    src/audio/QuadWalkerAudioSynth.cpp
    src/audio/QuadWalkerAudioSynth.hpp
    src/audio/SampledDieselEngine.cpp
    src/audio/SampledDieselEngine.hpp
    src/audio/SpscRingBuffer.hpp
)

target_include_directories(project_offroad_audio
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_link_libraries(project_offroad_audio
    PRIVATE
        project_offroad_miniaudio
        project_offroad_warnings
        $<$<PLATFORM_ID:Linux>:pthread dl m>
)

add_library(project_offroad_assets STATIC
    src/assets/AssetModel.cpp
    src/assets/AssetModel.hpp
    src/assets/AssetReport.cpp
    src/assets/AssetReport.hpp
    src/assets/GlbLoader.cpp
    src/assets/GlbLoader.hpp
)

target_include_directories(project_offroad_assets
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_link_libraries(project_offroad_assets
    PRIVATE
        fastgltf::fastgltf
        project_offroad_warnings
)

add_library(project_offroad_world STATIC
    src/world/DirtClodSystem.cpp
    src/world/DirtClodSystem.hpp
    src/world/ProceduralBoulder.cpp
    src/world/ProceduralBoulder.hpp
    src/world/ProceduralTreeMesh.cpp
    src/world/ProceduralTreeMesh.hpp
    src/world/TreeFractureSystem.cpp
    src/world/TreeFractureSystem.hpp
    src/world/SurfaceMaterial.hpp
    src/world/ExhaustSmokeSystem.cpp
    src/world/ExhaustSmokeSystem.hpp
    src/world/TireMudSystem.cpp
    src/world/TireMudSystem.hpp
    src/world/GrassSystem.cpp
    src/world/GrassSystem.hpp
    src/world/LagoonIceSystem.cpp
    src/world/LagoonIceSystem.hpp
    src/world/SnowAccumulationSystem.cpp
    src/world/SnowAccumulationSystem.hpp
    src/world/PrecipitationSystem.cpp
    src/world/PrecipitationSystem.hpp
    src/world/TerrainData.cpp
    src/world/TerrainData.hpp
    src/world/TerrainGenerator.cpp
    src/world/TerrainGenerator.hpp
    src/world/TerrainMeshBuilder.cpp
    src/world/TerrainMeshBuilder.hpp
    src/world/TireTrackSystem.cpp
    src/world/TireTrackSystem.hpp
    src/world/VehicleSurfaceCoatSystem.cpp
    src/world/VehicleSurfaceCoatSystem.hpp
    src/world/WaterMeshBuilder.cpp
    src/world/WaterMeshBuilder.hpp
    src/world/WindSystem.cpp
    src/world/WindSystem.hpp
)

target_include_directories(project_offroad_world
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_link_libraries(project_offroad_world
    PUBLIC
        project_offroad_assets
    PRIVATE
        PNG::PNG
        project_offroad_warnings
)

add_library(project_offroad_vehicle STATIC
    src/vehicle/VehicleHierarchy.cpp
    src/vehicle/VehicleHierarchy.hpp
    src/vehicle/VehicleRoster.cpp
    src/vehicle/VehicleRoster.hpp
    src/vehicle/VehicleSpec.cpp
    src/vehicle/VehicleSpec.hpp
    src/vehicle/WheelTreadBaker.cpp
    src/vehicle/WheelTreadBaker.hpp
)

target_include_directories(project_offroad_vehicle
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_link_libraries(project_offroad_vehicle
    PUBLIC
        project_offroad_assets
        project_offroad_renderer
    PRIVATE
        PNG::PNG
        project_offroad_warnings
)

add_library(project_offroad_physics STATIC
    src/physics/DestructibleTreeSystem.cpp
    src/physics/DestructibleTreeSystem.hpp
    src/physics/JoltLayers.cpp
    src/physics/JoltLayers.hpp
    src/physics/PhysicsWorld.cpp
    src/physics/PhysicsWorld.hpp
    src/physics/QuadWalkerController.cpp
    src/physics/QuadWalkerController.hpp
    src/physics/VehicleDamageState.cpp
    src/physics/VehicleDamageState.hpp
    src/physics/VehicleDriveAndTelemetry.cpp
    src/physics/VehicleDriveAndTelemetry.hpp
    src/physics/VehicleEnvironmentForces.cpp
    src/physics/VehicleEnvironmentForces.hpp
    src/physics/VehicleRigBuilder.cpp
    src/physics/VehicleRigBuilder.hpp
    src/physics/WheelTerrainInteraction.cpp
    src/physics/WheelTerrainInteraction.hpp
)

target_include_directories(project_offroad_physics
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_link_libraries(project_offroad_physics
    PUBLIC
        project_offroad_world
    PRIVATE
        Jolt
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
        PNG::PNG
)

add_library(project_offroad_renderer STATIC
    src/renderer/FpsCounter.cpp
    src/renderer/FpsCounter.hpp
    src/renderer/FreeFlyCamera.cpp
    src/renderer/FreeFlyCamera.hpp
    src/renderer/MaterialTextureManager.cpp
    src/renderer/MaterialTextureManager.hpp
    src/renderer/MeshGpuUploader.cpp
    src/renderer/MeshGpuUploader.hpp
    src/renderer/RenderContext.cpp
    src/renderer/RenderContext.hpp
    src/renderer/SceneRenderTargets.cpp
    src/renderer/SceneRenderTargets.hpp
    src/renderer/StaticMeshMath.cpp
    src/renderer/StaticMeshMath.hpp
    src/renderer/VulkanBuffer.cpp
    src/renderer/VulkanBuffer.hpp
    src/renderer/VulkanCommandPool.cpp
    src/renderer/VulkanCommandPool.hpp
    src/renderer/VulkanDepthImage.cpp
    src/renderer/VulkanDepthImage.hpp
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
    src/renderer/VulkanMeshPipeline.cpp
    src/renderer/VulkanMeshPipeline.hpp
    src/renderer/VulkanOverlayPipeline.cpp
    src/renderer/VulkanOverlayPipeline.hpp
    src/renderer/VulkanPhysicalDevices.cpp
    src/renderer/VulkanPhysicalDevices.hpp
    src/renderer/VulkanQueueSelector.cpp
    src/renderer/VulkanQueueSelector.hpp
    src/renderer/VulkanShadowMap.cpp
    src/renderer/VulkanShadowMap.hpp
    src/renderer/VulkanShadowPipeline.cpp
    src/renderer/VulkanShadowPipeline.hpp
    src/renderer/VulkanGrassDeformMask.cpp
    src/renderer/VulkanGrassDeformMask.hpp
    src/renderer/VulkanGrassPipeline.cpp
    src/renderer/VulkanGrassPipeline.hpp
    src/renderer/VulkanSmokePipeline.cpp
    src/renderer/VulkanSmokePipeline.hpp
    src/renderer/VulkanMudPipeline.cpp
    src/renderer/VulkanMudPipeline.hpp
    src/renderer/VulkanPrecipitationPipeline.cpp
    src/renderer/VulkanPrecipitationPipeline.hpp
    src/renderer/VulkanSurface.cpp
    src/renderer/VulkanSurface.hpp
    src/renderer/VulkanSwapchain.cpp
    src/renderer/VulkanSwapchain.hpp
    src/renderer/VulkanSwapchainImageViews.cpp
    src/renderer/VulkanSwapchainImageViews.hpp
    src/renderer/VulkanTrackMask.cpp
    src/renderer/VulkanTrackMask.hpp
    src/renderer/VulkanWaterPipeline.cpp
    src/renderer/VulkanWaterPipeline.hpp
    src/renderer/VulkanWaterSim.cpp
    src/renderer/VulkanWaterSim.hpp
)

target_include_directories(project_offroad_renderer
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_link_libraries(project_offroad_renderer
    PUBLIC
        project_offroad_core
        project_offroad_world
        Vulkan::Vulkan
    PRIVATE
        project_offroad_warnings
        SDL3::SDL3
        PNG::PNG
)

add_library(project_offroad_app STATIC
    src/app/BenchmarkRunner.cpp
    src/app/BenchmarkRunner.hpp
    src/app/HudController.cpp
    src/app/HudController.hpp
    src/app/InputController.cpp
    src/app/InputController.hpp
    src/app/MainMenuUi.cpp
    src/app/MainMenuUi.hpp
    src/app/StartupDiagnostics.cpp
    src/app/StartupDiagnostics.hpp
)

target_include_directories(project_offroad_app
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_link_libraries(project_offroad_app
    PUBLIC
        project_offroad_core
        project_offroad_platform
        project_offroad_renderer
    PRIVATE
        nlohmann_json::nlohmann_json
        project_offroad_imgui
        SDL3::SDL3
        Vulkan::Vulkan
        project_offroad_warnings
)

add_executable(project_offroad
    src/main.cpp
)

if(WIN32)
    target_sources(project_offroad
        PRIVATE
            res/project_offroad.rc
    )
endif()

target_compile_definitions(project_offroad
    PRIVATE
        OFFROAD_BUILD_TYPE="$<IF:$<BOOL:$<CONFIG>>,$<CONFIG>,Unknown>"
)

add_executable(offroad_asset_inspect
    tools/asset_inspect_main.cpp
)

target_link_libraries(offroad_asset_inspect
    PRIVATE
        project_offroad_assets
        project_offroad_warnings
)

target_link_libraries(project_offroad
    PRIVATE
        project_offroad_app
        project_offroad_assets
        project_offroad_audio
        project_offroad_core
        project_offroad_physics
        project_offroad_platform
        project_offroad_renderer
        project_offroad_vehicle
        project_offroad_world
        project_offroad_warnings
        SDL3::SDL3
        PNG::PNG
)

target_precompile_headers(project_offroad
    PRIVATE
        <algorithm>
        <array>
        <chrono>
        <cmath>
        <cstdint>
        <filesystem>
        <functional>
        <iomanip>
        <iostream>
        <map>
        <memory>
        <optional>
        <span>
        <string>
        <string_view>
        <vector>
        <SDL3/SDL.h>
        <vulkan/vulkan.h>
)

set(PROJECT_OFFROAD_SHADER_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/static_mesh.vert"
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/static_mesh.frag"
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/shadow_depth.vert"
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/overlay.vert"
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/overlay.frag"
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/track_mask.vert"
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/track_mask.frag"
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/track_profile.frag"
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/smoke.vert"
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/smoke.frag"
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/mud.vert"
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/mud.frag"
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/precipitation.vert"
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/precipitation.frag"
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/grass.vert"
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/grass.frag"
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/grass_wheel_dir.vert"
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/grass_wheel_dir.frag"
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/grass_body_deform.vert"
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/grass_body_deform.frag"
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/water_sim.vert"
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/water_sim.frag"
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/water.vert"
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/water.frag"
)
set(PROJECT_OFFROAD_SHADER_OUTPUTS)
foreach(SHADER_SRC IN LISTS PROJECT_OFFROAD_SHADER_SOURCES)
    get_filename_component(SHADER_NAME "${SHADER_SRC}" NAME)
    set(SHADER_SPV "${CMAKE_CURRENT_BINARY_DIR}/shaders/${SHADER_NAME}.spv")
    add_custom_command(
        OUTPUT "${SHADER_SPV}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders"
        COMMAND "${GLSLC_EXECUTABLE}" -O "${SHADER_SRC}" -o "${SHADER_SPV}"
        DEPENDS "${SHADER_SRC}"
        COMMENT "Compiling GLSL shader ${SHADER_NAME} to SPIR-V"
        VERBATIM
    )
    list(APPEND PROJECT_OFFROAD_SHADER_OUTPUTS "${SHADER_SPV}")
endforeach()

set(PROJECT_OFFROAD_STATIC_MESH_FRAG "${CMAKE_CURRENT_SOURCE_DIR}/shaders/static_mesh.frag")
set(PROJECT_OFFROAD_STATIC_MESH_VARIANTS
    "static_mesh_terrain.frag.spv:SHADER_VARIANT_TERRAIN"
    "static_mesh_vehicle_refl.frag.spv:SHADER_VARIANT_VEHICLE_REFL"
    "static_mesh_vehicle_std.frag.spv:SHADER_VARIANT_VEHICLE_STD"
    "static_mesh_prop_opaque.frag.spv:SHADER_VARIANT_PROP_OPAQUE"
    "static_mesh_prop_fade.frag.spv:SHADER_VARIANT_PROP_FADE"
)
foreach(VARIANT_ENTRY IN LISTS PROJECT_OFFROAD_STATIC_MESH_VARIANTS)
    string(REPLACE ":" ";" VARIANT_PAIR "${VARIANT_ENTRY}")
    list(GET VARIANT_PAIR 0 VARIANT_OUT_NAME)
    list(GET VARIANT_PAIR 1 VARIANT_DEFINE)
    set(VARIANT_SPV "${CMAKE_CURRENT_BINARY_DIR}/shaders/${VARIANT_OUT_NAME}")
    add_custom_command(
        OUTPUT "${VARIANT_SPV}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders"
        COMMAND "${GLSLC_EXECUTABLE}" -O "-D${VARIANT_DEFINE}=1" "${PROJECT_OFFROAD_STATIC_MESH_FRAG}" -o "${VARIANT_SPV}"
        DEPENDS "${PROJECT_OFFROAD_STATIC_MESH_FRAG}"
        COMMENT "Compiling GLSL shader variant ${VARIANT_OUT_NAME} (${VARIANT_DEFINE})"
        VERBATIM
    )
    list(APPEND PROJECT_OFFROAD_SHADER_OUTPUTS "${VARIANT_SPV}")
endforeach()

add_custom_target(project_offroad_shaders ALL
    DEPENDS ${PROJECT_OFFROAD_SHADER_OUTPUTS}
)
add_dependencies(project_offroad project_offroad_shaders)

set(PROJECT_OFFROAD_STAGED_ASSETS
    "${CMAKE_CURRENT_SOURCE_DIR}/config/default_settings.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/config/lang/en.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/config/lang/cs.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/fonts/menu_font.ttf"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/vegetation/tree_conifer_lowpoly.glb"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/vehicles/defender90_prototype01.glb"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/vehicles/kirovets_k700.glb"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/vehicles/mt_lb.glb"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/vehicles/quad_walker.glb"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/audio/diesel_candidate03_loop_81p5-87s.wav"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/audio/drive2_01_idle_0-6s.wav"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/audio/drive2_acceleration_candidate_09-16s.wav"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/audio/diesel_sustained_load_loop.wav"
)
set(PROJECT_OFFROAD_STAGE_STAMP "${CMAKE_CURRENT_BINARY_DIR}/.staged_assets.stamp")
add_custom_command(
    OUTPUT "${PROJECT_OFFROAD_STAGE_STAMP}"
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:project_offroad>/config"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/config/default_settings.json"
        "$<TARGET_FILE_DIR:project_offroad>/config/default_settings.json"
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:project_offroad>/config/lang"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/config/lang/en.json"
        "$<TARGET_FILE_DIR:project_offroad>/config/lang/en.json"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/config/lang/cs.json"
        "$<TARGET_FILE_DIR:project_offroad>/config/lang/cs.json"
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:project_offroad>/assets/fonts"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/assets/fonts/menu_font.ttf"
        "$<TARGET_FILE_DIR:project_offroad>/assets/fonts/menu_font.ttf"
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:project_offroad>/shaders"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${PROJECT_OFFROAD_SHADER_OUTPUTS}
        "$<TARGET_FILE_DIR:project_offroad>/shaders"
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:project_offroad>/assets/vegetation"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/assets/vegetation/tree_conifer_lowpoly.glb"
        "$<TARGET_FILE_DIR:project_offroad>/assets/vegetation/tree_conifer_lowpoly.glb"
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:project_offroad>/assets/vehicles"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/assets/vehicles/defender90_prototype01.glb"
        "$<TARGET_FILE_DIR:project_offroad>/assets/vehicles/defender90_prototype01.glb"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/assets/vehicles/kirovets_k700.glb"
        "$<TARGET_FILE_DIR:project_offroad>/assets/vehicles/kirovets_k700.glb"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/assets/vehicles/mt_lb.glb"
        "$<TARGET_FILE_DIR:project_offroad>/assets/vehicles/mt_lb.glb"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/assets/vehicles/quad_walker.glb"
        "$<TARGET_FILE_DIR:project_offroad>/assets/vehicles/quad_walker.glb"
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:project_offroad>/assets/audio"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/assets/audio/diesel_candidate03_loop_81p5-87s.wav"
        "$<TARGET_FILE_DIR:project_offroad>/assets/audio/diesel_candidate03_loop_81p5-87s.wav"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/assets/audio/drive2_01_idle_0-6s.wav"
        "$<TARGET_FILE_DIR:project_offroad>/assets/audio/drive2_01_idle_0-6s.wav"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/assets/audio/drive2_acceleration_candidate_09-16s.wav"
        "$<TARGET_FILE_DIR:project_offroad>/assets/audio/drive2_acceleration_candidate_09-16s.wav"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/assets/audio/diesel_sustained_load_loop.wav"
        "$<TARGET_FILE_DIR:project_offroad>/assets/audio/diesel_sustained_load_loop.wav"
    COMMAND ${CMAKE_COMMAND} -E touch "${PROJECT_OFFROAD_STAGE_STAMP}"
    DEPENDS ${PROJECT_OFFROAD_STAGED_ASSETS} ${PROJECT_OFFROAD_SHADER_OUTPUTS}
    COMMENT "Staging default configuration, shaders, and assets alongside executable"
)
add_custom_target(project_offroad_stage_assets ALL
    DEPENDS "${PROJECT_OFFROAD_STAGE_STAMP}"
)
add_dependencies(project_offroad project_offroad_stage_assets)

include(CTest)
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
