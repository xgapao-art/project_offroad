#include "renderer/VulkanGpuSelector.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

using namespace offroad::core;
using namespace offroad::renderer;

namespace {

int g_failures = 0;

void check(bool condition, const char* expr, const char* file, int line) {
    if (!condition) {
        std::cerr << file << ":" << line << ": Check failed: " << expr << '\n';
        ++g_failures;
    }
}

#define CHECK(expr) check(static_cast<bool>(expr), #expr, __FILE__, __LINE__)

struct SyntheticDevice {
    PhysicalDeviceInfo info;
    DeviceSurfaceDiagnostics surface;
};

VkPhysicalDevice fakeHandle(std::uintptr_t id) {
    return reinterpret_cast<VkPhysicalDevice>(id);
}

SyntheticDevice makeSuitableDevice(
    std::uintptr_t handleId,
    const char* name,
    VkPhysicalDeviceType type,
    const char* uuid,
    bool validUuid = true,
    std::uint32_t apiVersion = VK_API_VERSION_1_3
) {
    SyntheticDevice d;
    d.info.handle = fakeHandle(handleId);
    d.info.device_name = name;
    d.info.device_type = type;
    d.info.api_version = apiVersion;
    d.info.device_uuid_str = uuid;
    d.info.has_valid_device_uuid = validUuid;
    d.info.swapchain_extension_support = DeviceExtensionSupport::Supported;

    QueueFamilyInfo qf;
    qf.index = 0;
    qf.queue_count = 1;
    qf.flags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
    qf.supports_graphics = true;
    qf.supports_compute = true;
    qf.supports_transfer = true;
    d.info.queue_families.push_back(qf);

    d.surface.physical_device = d.info.handle;
    d.surface.device_name = name;
    d.surface.any_queue_supports_present = true;

    QueueFamilyPresentInfo qfp;
    qfp.queue_family_index = 0;
    qfp.queue_count = 1;
    qfp.raw_flags = qf.flags;
    qfp.supports_graphics = true;
    qfp.supports_compute = true;
    qfp.supports_transfer = true;
    qfp.query_succeeded = true;
    qfp.supports_present = true;
    d.surface.queue_families.push_back(qfp);

    d.surface.capabilities_queried = true;
    d.surface.capabilities.minImageCount = 2;
    d.surface.capabilities.maxImageCount = 8;
    d.surface.capabilities.supportedUsageFlags = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;

    d.surface.formats_queried = true;
    d.surface.formats.push_back({VK_FORMAT_B8G8R8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR});

    d.surface.present_modes_queried = true;
    d.surface.present_modes.push_back(VK_PRESENT_MODE_FIFO_KHR);

    return d;
}

GpuSelectionResult runSelection(
    const std::vector<SyntheticDevice>& list,
    const GraphicsConfig& cfg
) {
    std::vector<PhysicalDeviceInfo> infos;
    std::vector<DeviceSurfaceDiagnostics> diags;
    infos.reserve(list.size());
    diags.reserve(list.size());
    for (const auto& item : list) {
        infos.push_back(item.info);
        diags.push_back(item.surface);
    }
    return selectPhysicalGpu(infos, diags, cfg);
}

void testAutomaticPrefersDiscreteOverIntegrated() {
    auto igpu = makeSuitableDevice(1, "AMD Radeon 890M", VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,
                                   "00000000-0000-0000-0000-000000000000", false);
    auto dgpu = makeSuitableDevice(2, "NVIDIA RTX 4060", VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
                                   "11111111-2222-3333-4444-555555555555", true);
    auto cpu = makeSuitableDevice(3, "llvmpipe", VK_PHYSICAL_DEVICE_TYPE_CPU,
                                  "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", true);

    GraphicsConfig cfg;
    cfg.gpu_selection = GpuSelection::Automatic;

    const auto res = runSelection({igpu, dgpu, cpu}, cfg);
    CHECK(res.succeeded);
    CHECK(!res.fallback_occurred);
    CHECK(res.device_name == "NVIDIA RTX 4060");
    CHECK(res.physical_device == fakeHandle(2));
}

void testAutomaticSelectsIntegratedWhenNoDiscrete() {
    auto cpu = makeSuitableDevice(1, "llvmpipe", VK_PHYSICAL_DEVICE_TYPE_CPU,
                                  "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", true);
    auto igpu = makeSuitableDevice(2, "AMD Radeon 890M", VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,
                                   "00000000-0000-0000-0000-000000000000", false);

    GraphicsConfig cfg;
    cfg.gpu_selection = GpuSelection::Automatic;

    const auto res = runSelection({cpu, igpu}, cfg);
    CHECK(res.succeeded);
    CHECK(res.device_name == "AMD Radeon 890M");
}

void testAutomaticExcludesCpuAndUnsuitableDevices() {
    auto cpu = makeSuitableDevice(1, "llvmpipe", VK_PHYSICAL_DEVICE_TYPE_CPU,
                                  "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", true);
    auto noSwapchain = makeSuitableDevice(2, "Broken Discrete", VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
                                          "11111111-2222-3333-4444-555555555555", true);
    noSwapchain.info.swapchain_extension_support = DeviceExtensionSupport::Unsupported;

    auto unknownSwapchain = makeSuitableDevice(3, "Unknown Ext Discrete", VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
                                               "44444444-2222-3333-4444-555555555555", true);
    unknownSwapchain.info.swapchain_extension_support = DeviceExtensionSupport::Unknown;
    unknownSwapchain.info.swapchain_extension_query_result = VK_ERROR_OUT_OF_HOST_MEMORY;

    auto noColorAttach = makeSuitableDevice(4, "No Color Attach", VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,
                                            "22222222-2222-3333-4444-555555555555", true);
    noColorAttach.surface.capabilities.supportedUsageFlags = VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    GraphicsConfig cfg;
    cfg.gpu_selection = GpuSelection::Automatic;

    const auto res = runSelection({cpu, noSwapchain, unknownSwapchain, noColorAttach}, cfg);
    CHECK(!res.succeeded);
    CHECK(!res.error_message.empty());
    CHECK(res.candidates[1].rejection_reason.find("missing required device extension") != std::string::npos);
    CHECK(res.candidates[2].rejection_reason.find("query failed") != std::string::npos);
    CHECK(res.candidates[2].rejection_reason.find("unknown") != std::string::npos);
}

void testPreferredMatchesValidUuidAndFallsBackWhenMissingOrUnsuitable() {
    auto dgpu = makeSuitableDevice(1, "NVIDIA RTX 4060", VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
                                   "11111111-2222-3333-4444-555555555555", true);
    auto igpu = makeSuitableDevice(2, "Intel Arc iGPU", VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,
                                   "99999999-8888-7777-6666-555555555555", true);

    // Match valid UUID (even uppercase in config)
    GraphicsConfig cfgMatch;
    cfgMatch.gpu_selection = GpuSelection::Preferred;
    cfgMatch.preferred_gpu_uuid = "99999999-8888-7777-6666-555555555555";
    const auto matched = runSelection({dgpu, igpu}, cfgMatch);
    CHECK(matched.succeeded);
    CHECK(!matched.fallback_occurred);
    CHECK(matched.device_name == "Intel Arc iGPU");

    // Missing UUID -> fallback to Automatic (NVIDIA RTX 4060)
    GraphicsConfig cfgMissing;
    cfgMissing.gpu_selection = GpuSelection::Preferred;
    cfgMissing.preferred_gpu_uuid = "deadbeef-dead-beef-dead-beefdeadbeef";
    const auto missing = runSelection({dgpu, igpu}, cfgMissing);
    CHECK(missing.succeeded);
    CHECK(missing.fallback_occurred);
    CHECK(!missing.fallback_reason.empty());
    CHECK(missing.device_name == "NVIDIA RTX 4060");

    // Matching device unsuitable -> fallback to Automatic
    igpu.surface.present_modes.clear();
    const auto unsuitable = runSelection({dgpu, igpu}, cfgMatch);
    CHECK(unsuitable.succeeded);
    CHECK(unsuitable.fallback_occurred);
    CHECK(!unsuitable.fallback_reason.empty());
    CHECK(unsuitable.device_name == "NVIDIA RTX 4060");
}

void testManualSelectionRules() {
    auto dgpu = makeSuitableDevice(1, "NVIDIA RTX 4060", VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
                                   "11111111-2222-3333-4444-555555555555", true);
    auto igpuZero = makeSuitableDevice(2, "AMD Radeon 890M", VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,
                                       "00000000-0000-0000-0000-000000000000", false);

    // 1. Exact match succeeds: no recovery, config unchanged
    GraphicsConfig cfgOk;
    cfgOk.gpu_selection = GpuSelection::Manual;
    cfgOk.preferred_gpu_uuid = "11111111-2222-3333-4444-555555555555";
    const auto ok = runSelection({igpuZero, dgpu}, cfgOk);
    CHECK(ok.succeeded);
    CHECK(!ok.fallback_occurred);
    CHECK(!ok.manual_recovery_triggered);
    CHECK(ok.device_name == "NVIDIA RTX 4060");

    // 2. Manual UUID not found: automatic recovery succeeds
    GraphicsConfig cfgMissing;
    cfgMissing.gpu_selection = GpuSelection::Manual;
    cfgMissing.preferred_gpu_uuid = "ffffffff-ffff-ffff-ffff-ffffffffffff";
    const auto missing = runSelection({igpuZero, dgpu}, cfgMissing);
    CHECK(missing.succeeded);
    CHECK(missing.fallback_occurred);
    CHECK(missing.manual_recovery_triggered);
    CHECK(missing.requested_uuid == "ffffffff-ffff-ffff-ffff-ffffffffffff");
    CHECK(missing.device_name == "NVIDIA RTX 4060");

    // 3. Zero UUID in Manual mode: recovers to Automatic without matching zero-UUID device
    GraphicsConfig cfgZero;
    cfgZero.gpu_selection = GpuSelection::Manual;
    cfgZero.preferred_gpu_uuid = "00000000-0000-0000-0000-000000000000";
    const auto zero = runSelection({igpuZero, dgpu}, cfgZero);
    CHECK(zero.succeeded);
    CHECK(zero.manual_recovery_triggered);
    CHECK(zero.device_name == "NVIDIA RTX 4060");
}

void testManualRecoveryEdgeCasesAndPersistence() {
    const auto tempRoot = std::filesystem::temp_directory_path() / "project_offroad_manual_recovery_test";
    std::error_code ec;
    std::filesystem::remove_all(tempRoot, ec);
    std::filesystem::create_directories(tempRoot, ec);

    // Manual GPU exists but is definitively unsuitable -> automatic recovery succeeds
    {
        auto unsuitableManual = makeSuitableDevice(
            1, "Old Discrete GPU", VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
            "aaaaaaaa-1111-2222-3333-444444444444", true
        );
        unsuitableManual.info.swapchain_extension_support = DeviceExtensionSupport::Unsupported;

        auto fallbackIgpu = makeSuitableDevice(
            2, "AMD Radeon 890M", VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,
            "00000000-0000-0000-0000-000000000000", false
        );

        AppConfig appCfg;
        appCfg.graphics.gpu_selection = GpuSelection::Manual;
        appCfg.graphics.preferred_gpu_uuid = "aaaaaaaa-1111-2222-3333-444444444444";
        appCfg.display.width = 2560;
        appCfg.audio.master_volume = 0.65f;

        const auto userPath = tempRoot / "recovery_ok.json";
        CHECK(Config::save(appCfg, userPath));

        const auto sel = runSelection({unsuitableManual, fallbackIgpu}, appCfg.graphics);
        CHECK(sel.succeeded);
        CHECK(sel.manual_recovery_triggered);
        CHECK(sel.requested_uuid == "aaaaaaaa-1111-2222-3333-444444444444");
        CHECK(sel.device_name == "AMD Radeon 890M");

        const auto recovery = applyManualGpuRecovery(sel, appCfg, userPath);
        CHECK(recovery.config_modified);
        CHECK(recovery.config_saved);
        CHECK(recovery.warnings.empty());
        CHECK(appCfg.graphics.gpu_selection == GpuSelection::Automatic);
        CHECK(appCfg.graphics.preferred_gpu_uuid.empty());

        // Reload and verify persistence + preservation of unrelated settings
        const auto reloaded = Config::load(tempRoot / "no_default.json", userPath);
        CHECK(reloaded.config.graphics.gpu_selection == GpuSelection::Automatic);
        CHECK(reloaded.config.graphics.preferred_gpu_uuid.empty());
        CHECK(reloaded.config.display.width == 2560);
        CHECK(reloaded.config.audio.master_volume == 0.65f);
    }

    // Automatic recovery also fails -> error returned, original config untouched
    {
        auto cpuOnly = makeSuitableDevice(
            1, "llvmpipe", VK_PHYSICAL_DEVICE_TYPE_CPU,
            "bbbbbbbb-1111-2222-3333-444444444444", true
        );

        AppConfig appCfg;
        appCfg.graphics.gpu_selection = GpuSelection::Manual;
        appCfg.graphics.preferred_gpu_uuid = "cccccccc-1111-2222-3333-444444444444";

        const auto userPath = tempRoot / "recovery_fail.json";
        CHECK(Config::save(appCfg, userPath));

        const auto sel = runSelection({cpuOnly}, appCfg.graphics);
        CHECK(!sel.succeeded);
        CHECK(!sel.error_message.empty());

        const auto recovery = applyManualGpuRecovery(sel, appCfg, userPath);
        CHECK(!recovery.config_modified);
        CHECK(!recovery.config_saved);
        CHECK(appCfg.graphics.gpu_selection == GpuSelection::Manual);
        CHECK(appCfg.graphics.preferred_gpu_uuid == "cccccccc-1111-2222-3333-444444444444");

        const auto reloaded = Config::load(tempRoot / "no_default.json", userPath);
        CHECK(reloaded.config.graphics.gpu_selection == GpuSelection::Manual);
        CHECK(reloaded.config.graphics.preferred_gpu_uuid == "cccccccc-1111-2222-3333-444444444444");
    }

    // Inconclusive Vulkan query failure -> NO automatic recovery
    {
        auto inconclusiveManual = makeSuitableDevice(
            1, "NVIDIA RTX 4060", VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
            "11111111-2222-3333-4444-555555555555", true
        );
        inconclusiveManual.info.swapchain_extension_support = DeviceExtensionSupport::Unknown;
        inconclusiveManual.info.swapchain_extension_query_result = VK_ERROR_DEVICE_LOST;

        auto otherGpu = makeSuitableDevice(
            2, "AMD Radeon 890M", VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,
            "00000000-0000-0000-0000-000000000000", false
        );

        GraphicsConfig cfg;
        cfg.gpu_selection = GpuSelection::Manual;
        cfg.preferred_gpu_uuid = "11111111-2222-3333-4444-555555555555";

        const auto sel = runSelection({inconclusiveManual, otherGpu}, cfg);
        CHECK(!sel.succeeded);
        CHECK(!sel.manual_recovery_triggered);
        CHECK(sel.error_message.find("inconclusive") != std::string::npos);
    }

    // Recovery succeeds, but saving configuration fails -> startup continues with warning
    {
        auto fallbackGpu = makeSuitableDevice(
            1, "NVIDIA RTX 4060", VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
            "11111111-2222-3333-4444-555555555555", true
        );

        AppConfig appCfg;
        appCfg.graphics.gpu_selection = GpuSelection::Manual;
        appCfg.graphics.preferred_gpu_uuid = "dddddddd-1111-2222-3333-444444444444";

        const auto sel = runSelection({fallbackGpu}, appCfg.graphics);
        CHECK(sel.succeeded);
        CHECK(sel.manual_recovery_triggered);

        // Passing a directory path forces Config::save to fail
        const auto dirPath = tempRoot / "dir_target";
        std::filesystem::create_directories(dirPath, ec);

        const auto recovery = applyManualGpuRecovery(sel, appCfg, dirPath);
        CHECK(recovery.config_modified);
        CHECK(!recovery.config_saved);
        CHECK(!recovery.save_error.empty());
        CHECK(!recovery.warnings.empty());
        CHECK(appCfg.graphics.gpu_selection == GpuSelection::Automatic);
        CHECK(appCfg.graphics.preferred_gpu_uuid.empty());
    }

    // Config::save fails when .tmp path is a directory -> existing target JSON stays untouched
    {
        AppConfig originalCfg;
        originalCfg.graphics.gpu_selection = GpuSelection::Manual;
        originalCfg.graphics.preferred_gpu_uuid = "eeeeeeee-1111-2222-3333-444444444444";
        originalCfg.display.width = 2560;

        const auto userPath = tempRoot / "tmp_fail.json";
        CHECK(Config::save(originalCfg, userPath));

        const auto tmpDirPath = std::filesystem::path(userPath.string() + ".tmp");
        std::filesystem::create_directories(tmpDirPath, ec);

        AppConfig newCfg;
        newCfg.graphics.gpu_selection = GpuSelection::Automatic;
        newCfg.graphics.preferred_gpu_uuid.clear();
        newCfg.display.width = 1920;

        std::string saveError;
        CHECK(!Config::save(newCfg, userPath, &saveError));
        CHECK(!saveError.empty());

        const auto reloaded = Config::load(tempRoot / "no_default.json", userPath);
        CHECK(reloaded.config.graphics.gpu_selection == GpuSelection::Manual);
        CHECK(reloaded.config.graphics.preferred_gpu_uuid == "eeeeeeee-1111-2222-3333-444444444444");
        CHECK(reloaded.config.display.width == 2560);
    }

    std::filesystem::remove_all(tempRoot, ec);
}

void testDeterministicTieBreakingAcrossEnumerationOrders() {
    auto gpuA = makeSuitableDevice(1, "GPU Alpha", VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
                                   "11111111-1111-1111-1111-111111111111", true);
    auto gpuB = makeSuitableDevice(2, "GPU Beta", VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
                                   "22222222-2222-2222-2222-222222222222", true);

    GraphicsConfig cfg;
    cfg.gpu_selection = GpuSelection::Automatic;

    const auto order1 = runSelection({gpuA, gpuB}, cfg);
    const auto order2 = runSelection({gpuB, gpuA}, cfg);
    CHECK(order1.succeeded && order2.succeeded);
    CHECK(order1.device_name == order2.device_name);
    CHECK(order1.device_uuid == order2.device_uuid);
}

void testSeparateGraphicsAndPresentQueuesSupported() {
    auto dev = makeSuitableDevice(1, "Split Queue GPU", VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
                                  "33333333-3333-3333-3333-333333333333", true);
    // Queue 0: graphics only (no present)
    dev.surface.queue_families[0].supports_present = false;
    // Queue 1: present only (no graphics)
    QueueFamilyInfo qf1;
    qf1.index = 1;
    qf1.queue_count = 1;
    qf1.flags = VK_QUEUE_TRANSFER_BIT;
    qf1.supports_transfer = true;
    dev.info.queue_families.push_back(qf1);

    QueueFamilyPresentInfo qfp1;
    qfp1.queue_family_index = 1;
    qfp1.queue_count = 1;
    qfp1.raw_flags = qf1.flags;
    qfp1.supports_transfer = true;
    qfp1.query_succeeded = true;
    qfp1.supports_present = true;
    dev.surface.queue_families.push_back(qfp1);

    GraphicsConfig cfg;
    cfg.gpu_selection = GpuSelection::Automatic;
    const auto res = runSelection({dev}, cfg);
    CHECK(res.succeeded);
    CHECK(res.graphics_queue_family == 0);
    CHECK(res.present_queue_family == 1);
}

void testZeroQueueCountFamiliesAreRejected() {
    GraphicsConfig cfg;
    cfg.gpu_selection = GpuSelection::Automatic;

    // 1. Graphics family with zero queues is rejected
    {
        auto dev = makeSuitableDevice(1, "Zero Graphics Queue", VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
                                      "11111111-1111-1111-1111-111111111111", true);
        dev.surface.queue_families[0].supports_present = false; // graphics-only family 0
        dev.surface.queue_families[0].queue_count = 0;

        QueueFamilyPresentInfo presentOnly;
        presentOnly.queue_family_index = 1;
        presentOnly.queue_count = 1;
        presentOnly.query_succeeded = true;
        presentOnly.supports_present = true;
        dev.surface.queue_families.push_back(presentOnly);

        const auto res = runSelection({dev}, cfg);
        CHECK(!res.succeeded);
    }

    // 2. Presentation family with zero queues is rejected
    {
        auto dev = makeSuitableDevice(2, "Zero Present Queue", VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
                                      "22222222-2222-2222-2222-222222222222", true);
        dev.surface.queue_families[0].supports_present = false; // graphics-only family 0

        QueueFamilyPresentInfo presentZero;
        presentZero.queue_family_index = 1;
        presentZero.queue_count = 0;
        presentZero.query_succeeded = true;
        presentZero.supports_present = true;
        dev.surface.queue_families.push_back(presentZero);

        const auto res = runSelection({dev}, cfg);
        CHECK(!res.succeeded);
    }

    // 3. Zero-count combined family is rejected when no other family exists
    {
        auto dev = makeSuitableDevice(3, "Zero Combined Queue", VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
                                      "33333333-3333-3333-3333-333333333333", true);
        dev.surface.queue_families[0].queue_count = 0;

        const auto res = runSelection({dev}, cfg);
        CHECK(!res.succeeded);
    }

    // 4. Valid alternative family is selected when family 0 has zero queues
    {
        auto dev = makeSuitableDevice(4, "Fallback Valid Queue", VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
                                      "44444444-4444-4444-4444-444444444444", true);
        dev.surface.queue_families[0].queue_count = 0;

        QueueFamilyPresentInfo validFamily;
        validFamily.queue_family_index = 1;
        validFamily.queue_count = 2;
        validFamily.raw_flags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
        validFamily.supports_graphics = true;
        validFamily.supports_compute = true;
        validFamily.supports_transfer = true;
        validFamily.query_succeeded = true;
        validFamily.supports_present = true;
        dev.surface.queue_families.push_back(validFamily);

        const auto res = runSelection({dev}, cfg);
        CHECK(res.succeeded);
        CHECK(res.graphics_queue_family == 1);
        CHECK(res.present_queue_family == 1);
    }
}

void testIndistinguishableAutomaticCandidatesFailDeterministically() {
    auto devA = makeSuitableDevice(10, "Identical GPU", VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
                                   "00000000-0000-0000-0000-000000000000", false);
    auto devB = makeSuitableDevice(20, "Identical GPU", VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
                                   "00000000-0000-0000-0000-000000000000", false);

    GraphicsConfig cfg;
    cfg.gpu_selection = GpuSelection::Automatic;

    const auto forward = runSelection({devA, devB}, cfg);
    const auto reversed = runSelection({devB, devA}, cfg);

    CHECK(!forward.succeeded);
    CHECK(!reversed.succeeded);
    CHECK(forward.error_message.find("indistinguishable") != std::string::npos);
    CHECK(reversed.error_message.find("indistinguishable") != std::string::npos);
}

} // namespace

int main() {
    testAutomaticPrefersDiscreteOverIntegrated();
    testAutomaticSelectsIntegratedWhenNoDiscrete();
    testAutomaticExcludesCpuAndUnsuitableDevices();
    testPreferredMatchesValidUuidAndFallsBackWhenMissingOrUnsuitable();
    testManualSelectionRules();
    testManualRecoveryEdgeCasesAndPersistence();
    testDeterministicTieBreakingAcrossEnumerationOrders();
    testSeparateGraphicsAndPresentQueuesSupported();
    testZeroQueueCountFamiliesAreRejected();
    testIndistinguishableAutomaticCandidatesFailDeterministically();

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "All GPU selector tests passed.\n";
    return 0;
}
