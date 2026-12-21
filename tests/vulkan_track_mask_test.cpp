#include "renderer/VulkanTrackMask.hpp"

#include <vulkan/vulkan.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

namespace {

int gFailures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << '\n';
        ++gFailures;
    }
}

std::vector<std::uint8_t> readFileBytes(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        return {};
    }
    const auto sz = file.tellg();
    if (sz <= 0) {
        return {};
    }
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(sz));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(buf.data()), sz);
    return buf;
}

void testCpuCoordinateAndQuadMapping() {
    offroad::renderer::TrackMaskConfig cfg{};
    const auto uvMin = offroad::renderer::worldXZToTrackMaskUV(-100.0f, -100.0f, cfg);
    const auto uvMid = offroad::renderer::worldXZToTrackMaskUV(0.0f, 0.0f, cfg);
    const auto uvMax = offroad::renderer::worldXZToTrackMaskUV(100.0f, 100.0f, cfg);
    check(std::abs(uvMin[0] - 0.0f) < 1e-5f && std::abs(uvMin[1] - 0.0f) < 1e-5f,
          "(-100, -100) maps to UV (0, 0)");
    check(std::abs(uvMid[0] - 0.5f) < 1e-5f && std::abs(uvMid[1] - 0.5f) < 1e-5f,
          "(0, 0) maps to UV (0.5, 0.5)");
    check(std::abs(uvMax[0] - 1.0f) < 1e-5f && std::abs(uvMax[1] - 1.0f) < 1e-5f,
          "(+100, +100) maps to UV (1, 1)");

    offroad::world::TireTrackSegment seg{};
    seg.start_pos = {0.0f, 0.0f, 0.0f};
    seg.end_pos = {0.0f, 0.0f, -1.0f};
    seg.start_lateral = {1.0f, 0.0f, 0.0f};
    seg.end_lateral = {1.0f, 0.0f, 0.0f};
    seg.width_m = 0.40f;
    seg.compaction_intensity = 0.8f;
    seg.slip_intensity = 0.5f;

    std::vector<offroad::renderer::TrackMaskVertex> verts;
    offroad::renderer::appendTrackMaskQuadVertices(seg, verts);
    check(verts.size() == 6, "segment produces 6 quad vertices (2 triangles)");
    check(std::abs(verts[0].world_x - (-0.20f)) < 1e-5f, "quad left edge respects half-width");
    check(std::abs(verts[1].world_x - 0.20f) < 1e-5f, "quad right edge respects half-width");
    check(std::abs(verts[0].compaction - 0.8f) < 1e-5f, "quad preserves compaction intensity");
    check(std::abs(verts[0].slip - 0.5f) < 1e-5f, "quad preserves slip intensity");
}

void runGpuVerificationOnDevice(
    VkPhysicalDevice physDev,
    const VkPhysicalDeviceProperties& props,
    const std::vector<std::uint8_t>& vertSpirv,
    const std::vector<std::uint8_t>& fragSpirv
) {
    std::cout << "Testing VulkanTrackMask on GPU: " << props.deviceName << '\n';

    std::uint32_t qfCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physDev, &qfCount, nullptr);
    std::vector<VkQueueFamilyProperties> qfProps(qfCount);
    vkGetPhysicalDeviceQueueFamilyProperties(physDev, &qfCount, qfProps.data());

    std::optional<std::uint32_t> graphicsFamily;
    for (std::uint32_t i = 0; i < qfCount; ++i) {
        if ((qfProps[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0) {
            graphicsFamily = i;
            break;
        }
    }
    if (!graphicsFamily.has_value()) {
        std::cout << "  Skipping GPU (no graphics queue family)\n";
        return;
    }

    float priority = 1.0f;
    VkDeviceQueueCreateInfo queueInfo{};
    queueInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queueInfo.queueFamilyIndex = *graphicsFamily;
    queueInfo.queueCount = 1;
    queueInfo.pQueuePriorities = &priority;

    VkPhysicalDeviceVulkan13Features vk13{};
    vk13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    vk13.dynamicRendering = VK_TRUE;

    VkDeviceCreateInfo devInfo{};
    devInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    devInfo.pNext = &vk13;
    devInfo.queueCreateInfoCount = 1;
    devInfo.pQueueCreateInfos = &queueInfo;

    VkDevice device = VK_NULL_HANDLE;
    if (vkCreateDevice(physDev, &devInfo, nullptr, &device) != VK_SUCCESS) {
        std::cerr << "  vkCreateDevice failed on " << props.deviceName << '\n';
        ++gFailures;
        return;
    }

    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, *graphicsFamily, 0, &queue);

    VkCommandPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    poolInfo.queueFamilyIndex = *graphicsFamily;
    VkCommandPool cmdPool = VK_NULL_HANDLE;
    check(vkCreateCommandPool(device, &poolInfo, nullptr, &cmdPool) == VK_SUCCESS,
          "vkCreateCommandPool succeeds");

    {
        offroad::renderer::TrackMaskConfig cfg{};
        cfg.frames_in_flight = 2;
        std::string err;
        auto mask = offroad::renderer::VulkanTrackMask::create(
            physDev, device, vertSpirv, fragSpirv, cfg, err);
        check(mask.has_value(), "VulkanTrackMask::create succeeds");
        if (mask.has_value()) {
            std::cout << "  " << mask->capabilityReport() << '\n';
            check(mask->format() == VK_FORMAT_R8G8_UNORM, "preferred format VK_FORMAT_R8G8_UNORM");
            check(mask->extent().width == 4096 && mask->extent().height == 4096,
                  "4096x4096 resolution");
            check(mask->image() != VK_NULL_HANDLE &&
                  mask->imageView() != VK_NULL_HANDLE &&
                  mask->sampler() != VK_NULL_HANDLE,
                  "image, view, and sampler created");

            VkCommandBufferAllocateInfo cbAlloc{};
            cbAlloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            cbAlloc.commandPool = cmdPool;
            cbAlloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            cbAlloc.commandBufferCount = 1;
            VkCommandBuffer cmd = VK_NULL_HANDLE;
            check(vkAllocateCommandBuffers(device, &cbAlloc, &cmd) == VK_SUCCESS,
                  "allocate command buffer");

            auto submitPass = [&](std::uint32_t frameIdx) {
                vkResetCommandBuffer(cmd, 0);
                VkCommandBufferBeginInfo bi{};
                bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                vkBeginCommandBuffer(cmd, &bi);
                check(mask->recordUpdate(cmd, frameIdx, err), "recordUpdate succeeds");
                vkEndCommandBuffer(cmd);

                VkSubmitInfo si{};
                si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                si.commandBufferCount = 1;
                si.pCommandBuffers = &cmd;
                check(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS, "vkQueueSubmit");
                check(vkQueueWaitIdle(queue) == VK_SUCCESS, "vkQueueWaitIdle");
            };

            // Pass 0: Initial clear
            submitPass(0);
            check(mask->isInitialized(), "mask initialized after first pass");
            check(mask->currentLayout() == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                  "layout is SHADER_READ_ONLY_OPTIMAL after update");
            auto stats0 = mask->debugReadbackStats(physDev, queue, cmdPool, err);
            check(stats0.has_value() && stats0->non_zero_texels == 0,
                  "initial cleared mask has 0 non-zero texels");

            // Pass 1: Single oriented segment
            offroad::world::TireTrackSegment seg1{};
            seg1.start_pos = {-2.0f, 0.0f, 0.0f};
            seg1.end_pos = {2.0f, 0.0f, -3.0f};
            seg1.start_lateral = {0.6f, 0.0f, 0.8f};
            seg1.end_lateral = {0.6f, 0.0f, 0.8f};
            seg1.width_m = 0.35f;
            seg1.compaction_intensity = 0.85f;
            seg1.slip_intensity = 0.45f;
            mask->enqueueSegments({&seg1, 1});
            submitPass(1);
            auto stats1 = mask->debugReadbackStats(physDev, queue, cmdPool, err);
            check(stats1.has_value() && stats1->r_non_zero_texels > 0 && stats1->g_non_zero_texels > 0,
                  "single segment rasterizes non-zero R and G texels");
            std::cout << "  After 1 segment: non_zero=" << (stats1 ? stats1->non_zero_texels : 0)
                      << " max_r=" << (stats1 ? stats1->max_r : 0.0f)
                      << " max_g=" << (stats1 ? stats1->max_g : 0.0f) << '\n';

            // Pass 2: Empty queue skips rasterization
            const auto passCountBefore = mask->updatePassCount();
            submitPass(0);
            check(mask->updatePassCount() == passCountBefore,
                  "empty segment queue skips rasterization pass");

            // Pass 3: 4 wheels + curved segments preserve prior marks
            std::vector<offroad::world::TireTrackSegment> fourWheels(4);
            for (int w = 0; w < 4; ++w) {
                const float xOff = (w % 2 == 0) ? -0.8f : 0.8f;
                const float zOff = (w < 2) ? 10.0f : 12.5f;
                fourWheels[static_cast<std::size_t>(w)].start_pos = {xOff, 0.0f, zOff};
                fourWheels[static_cast<std::size_t>(w)].end_pos = {xOff + 0.5f, 0.0f, zOff + 2.0f};
                fourWheels[static_cast<std::size_t>(w)].start_lateral = {1.0f, 0.0f, 0.0f};
                fourWheels[static_cast<std::size_t>(w)].end_lateral = {0.92f, 0.0f, -0.38f};
                fourWheels[static_cast<std::size_t>(w)].width_m = 0.30f;
                fourWheels[static_cast<std::size_t>(w)].compaction_intensity = 0.70f;
                fourWheels[static_cast<std::size_t>(w)].slip_intensity = 0.25f;
                fourWheels[static_cast<std::size_t>(w)].wheel_index = static_cast<std::uint8_t>(w);
            }
            mask->enqueueSegments(fourWheels);
            submitPass(1);
            auto stats3 = mask->debugReadbackStats(physDev, queue, cmdPool, err);
            check(stats3.has_value() && stats1.has_value() &&
                  stats3->non_zero_texels > stats1->non_zero_texels,
                  "subsequent segments preserve existing mask and add new texels");
            std::cout << "  After +4 segments: non_zero=" << (stats3 ? stats3->non_zero_texels : 0) << '\n';

            // Pass 4: Reset clears entire mask
            mask->requestClear();
            submitPass(0);
            auto stats4 = mask->debugReadbackStats(physDev, queue, cmdPool, err);
            check(stats4.has_value() && stats4->non_zero_texels == 0,
                  "requestClear resets entire mask to 0");
            std::cout << "  After clear: non_zero=" << (stats4 ? stats4->non_zero_texels : 0) << std::endl;
            vkFreeCommandBuffers(device, cmdPool, 1, &cmd);
        }

        // Fast Pass 5 (256x256): Verify GPU snowfall decay (VK_BLEND_OP_REVERSE_SUBTRACT) + shelter exclusion box
        offroad::renderer::TrackMaskConfig decayCfg{};
        decayCfg.resolution = 256;
        decayCfg.frames_in_flight = 2;
        auto decayMask = offroad::renderer::VulkanTrackMask::create(
            physDev, device, vertSpirv, fragSpirv, decayCfg, err);
        check(decayMask.has_value(), "VulkanTrackMask::create (256x256 decay) succeeds");
        if (decayMask.has_value()) {
            VkCommandBufferAllocateInfo dAlloc{};
            dAlloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            dAlloc.commandPool = cmdPool;
            dAlloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            dAlloc.commandBufferCount = 1;
            VkCommandBuffer dCmd = VK_NULL_HANDLE;
            check(vkAllocateCommandBuffers(device, &dAlloc, &dCmd) == VK_SUCCESS, "alloc decay cmd");
            auto submitDecay = [&](std::uint32_t frameIdx) {
                vkResetCommandBuffer(dCmd, 0);
                VkCommandBufferBeginInfo bi{};
                bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                vkBeginCommandBuffer(dCmd, &bi);
                check(decayMask->recordUpdate(dCmd, frameIdx, err), "decay recordUpdate succeeds");
                vkEndCommandBuffer(dCmd);
                VkSubmitInfo si{};
                si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                si.commandBufferCount = 1;
                si.pCommandBuffers = &dCmd;
                check(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS, "decay vkQueueSubmit");
                check(vkQueueWaitIdle(queue) == VK_SUCCESS, "decay vkQueueWaitIdle");
            };

            submitDecay(0); // Initial clear

            offroad::world::TireTrackSegment shelteredSeg{};
            shelteredSeg.start_pos = {-1.0f, 0.0f, 0.0f};
            shelteredSeg.end_pos = {1.0f, 0.0f, -2.0f};
            shelteredSeg.start_lateral = {1.0f, 0.0f, 0.0f};
            shelteredSeg.end_lateral = {1.0f, 0.0f, 0.0f};
            shelteredSeg.width_m = 2.0f;
            shelteredSeg.compaction_intensity = 0.85f;
            shelteredSeg.slip_intensity = 0.45f;

            offroad::world::TireTrackSegment exposedSeg{};
            exposedSeg.start_pos = {20.0f, 0.0f, 20.0f};
            exposedSeg.end_pos = {30.0f, 0.0f, 20.0f};
            exposedSeg.start_lateral = {0.0f, 0.0f, 1.0f};
            exposedSeg.end_lateral = {0.0f, 0.0f, 1.0f};
            exposedSeg.width_m = 2.0f;
            exposedSeg.compaction_intensity = 0.85f;
            exposedSeg.slip_intensity = 0.45f;

            std::array<offroad::world::TireTrackSegment, 2> bothSegs{shelteredSeg, exposedSeg};
            decayMask->enqueueSegments(bothSegs);
            submitDecay(1);
            auto statsBefore = decayMask->debugReadbackStats(physDev, queue, cmdPool, err);
            check(statsBefore.has_value() && statsBefore->non_zero_texels > 0, "decay mask stamps tracks");

            offroad::renderer::TrackDecayExcludeBox shelterBox{};
            shelterBox.valid = true;
            shelterBox.center_xz = {0.0f, -1.0f};
            shelterBox.forward_xz = {0.0f, -1.0f};
            shelterBox.right_xz = {1.0f, 0.0f};
            shelterBox.half_width_m = 3.0f;
            shelterBox.half_length_m = 3.0f;
            decayMask->enqueueSnowDecay(0.20f, &shelterBox);
            submitDecay(0);
            auto statsShelter = decayMask->debugReadbackStats(physDev, queue, cmdPool, err);
            check(statsShelter.has_value() && statsShelter->non_zero_texels > 0 &&
                  statsShelter->non_zero_texels < statsBefore->non_zero_texels,
                  "sheltered snowfall decay preserves parked box while burying exposed tracks");

            decayMask->enqueueSnowDecay(0.20f, nullptr);
            submitDecay(1);
            auto statsBuried = decayMask->debugReadbackStats(physDev, queue, cmdPool, err);
            check(statsBuried.has_value() && statsBuried->non_zero_texels == 0,
                  "exposed snowfall completely buries GPU track mask");
            std::cout << "  Decay test (256x256): before=" << (statsBefore ? statsBefore->non_zero_texels : 0)
                      << " sheltered=" << (statsShelter ? statsShelter->non_zero_texels : 0)
                      << " buried=" << (statsBuried ? statsBuried->non_zero_texels : 0) << std::endl;

            vkFreeCommandBuffers(device, cmdPool, 1, &dCmd);
        }
    }

    vkDestroyCommandPool(device, cmdPool, nullptr);
    vkDestroyDevice(device, nullptr);
}

void testHeadlessGpuValidation(const std::filesystem::path& shaderDir) {
    const auto vertSpirv = readFileBytes(shaderDir / "track_mask.vert.spv");
    const auto fragSpirv = readFileBytes(shaderDir / "track_mask.frag.spv");
    check(!vertSpirv.empty() && !fragSpirv.empty(), "compiled track_mask SPIR-V shaders found");
    if (vertSpirv.empty() || fragSpirv.empty()) {
        return;
    }

    std::uint32_t layerCount = 0;
    vkEnumerateInstanceLayerProperties(&layerCount, nullptr);
    std::vector<VkLayerProperties> layers(layerCount);
    vkEnumerateInstanceLayerProperties(&layerCount, layers.data());
    std::vector<const char*> enabledLayers;
    for (const auto& l : layers) {
        if (std::strcmp(l.layerName, "VK_LAYER_KHRONOS_validation") == 0) {
            enabledLayers.push_back("VK_LAYER_KHRONOS_validation");
            break;
        }
    }

    VkApplicationInfo appInfo{};
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName = "tire_track_mask_test";
    appInfo.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo instInfo{};
    instInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instInfo.pApplicationInfo = &appInfo;
    instInfo.enabledLayerCount = static_cast<std::uint32_t>(enabledLayers.size());
    instInfo.ppEnabledLayerNames = enabledLayers.empty() ? nullptr : enabledLayers.data();

    VkInstance instance = VK_NULL_HANDLE;
    if (vkCreateInstance(&instInfo, nullptr, &instance) != VK_SUCCESS) {
        std::cerr << "Warning: vkCreateInstance failed in headless environment; skipping GPU pass.\n";
        return;
    }

    std::uint32_t devCount = 0;
    vkEnumeratePhysicalDevices(instance, &devCount, nullptr);
    std::vector<VkPhysicalDevice> physDevs(devCount);
    vkEnumeratePhysicalDevices(instance, &devCount, physDevs.data());

    for (VkPhysicalDevice pd : physDevs) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(pd, &props);
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
            continue; // Test real hardware GPUs (RTX 4060, Radeon 890M, etc.)
        }
        runGpuVerificationOnDevice(pd, props, vertSpirv, fragSpirv);
    }

    vkDestroyInstance(instance, nullptr);
}

} // namespace

int main(int argc, char** argv) {
    testCpuCoordinateAndQuadMapping();

    std::filesystem::path shaderDir = "shaders";
    if (argc > 1) {
        shaderDir = argv[1];
    }
    testHeadlessGpuValidation(shaderDir);

    if (gFailures == 0) {
        std::cout << "ALL VULKAN TRACK MASK TESTS PASSED\n";
        return 0;
    }
    std::cerr << gFailures << " VULKAN TRACK MASK TEST(S) FAILED\n";
    return 1;
}
