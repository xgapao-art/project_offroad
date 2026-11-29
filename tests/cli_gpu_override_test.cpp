#include "core/CliOptions.hpp"
#include "renderer/VulkanGpuSelector.hpp"

#include <filesystem>
#include <iostream>
#include <string>
#include <system_error>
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

VkPhysicalDevice fakeHandle(std::uintptr_t id) {
    return reinterpret_cast<VkPhysicalDevice>(id);
}

struct SyntheticDevice {
    PhysicalDeviceInfo info;
    DeviceSurfaceDiagnostics surface;
};

SyntheticDevice makeDevice(
    std::uintptr_t handleId,
    const char* name,
    VkPhysicalDeviceType type,
    const char* uuid
) {
    SyntheticDevice d;
    d.info.handle = fakeHandle(handleId);
    d.info.device_name = name;
    d.info.device_type = type;
    d.info.api_version = VK_API_VERSION_1_3;
    d.info.device_uuid_str = uuid;
    d.info.has_valid_device_uuid = !isZeroUuid(d.info.device_uuid);
    // Check string directly since synthetic fixture sets string directly:
    d.info.has_valid_device_uuid = isUsableUuidString(uuid);
    d.info.swapchain_extension_support = DeviceExtensionSupport::Supported;

    QueueFamilyInfo qf;
    qf.index = 0;
    qf.queue_count = 1;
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

GpuSelectionResult runSelect(
    const std::vector<SyntheticDevice>& list,
    const GraphicsConfig& cfg,
    const GpuSelectionOverride& cliOverride = {},
    GpuSelectionSource source = GpuSelectionSource::UserConfig
) {
    std::vector<PhysicalDeviceInfo> infos;
    std::vector<DeviceSurfaceDiagnostics> diags;
    for (const auto& item : list) {
        infos.push_back(item.info);
        diags.push_back(item.surface);
    }
    return selectPhysicalGpu(infos, diags, cfg, cliOverride, source);
}

void testCliParsing() {
    // 1. No arguments
    {
        const char* argv[] = {"project_offroad"};
        const auto res = parseCliOptions(1, argv);
        CHECK(res.succeeded);
        CHECK(!res.help_requested);
        CHECK(!res.vehicle_host_visible);
        CHECK(!res.gpu_override.specified);
    }

    // --vehicle-host-visible + --verify-buffer-readback
    {
        const char* argv[] = {"project_offroad", "--vehicle-host-visible", "--verify-buffer-readback", "--gpu", "auto"};
        const auto res = parseCliOptions(5, argv);
        CHECK(res.succeeded);
        CHECK(res.vehicle_host_visible);
        CHECK(res.verify_buffer_readback);
        CHECK(res.gpu_override.specified);
        CHECK(res.gpu_override.mode == GpuSelection::Automatic);
    }

    // --help
    {
        const char* argv[] = {"project_offroad", "--help"};
        const auto res = parseCliOptions(2, argv);
        CHECK(res.succeeded);
        CHECK(res.help_requested);
    }

    // 2. --gpu auto
    {
        const char* argv[] = {"project_offroad", "--gpu", "auto"};
        const auto res = parseCliOptions(3, argv);
        CHECK(res.succeeded);
        CHECK(res.gpu_override.specified);
        CHECK(res.gpu_override.mode == GpuSelection::Automatic);
        CHECK(!res.gpu_override.device_uuid.has_value());
    }

    // 3. Valid NVIDIA UUID
    {
        const char* argv[] = {"project_offroad", "--gpu", "f12f92e9-4d7d-b5b7-8414-6b97abbb317c"};
        const auto res = parseCliOptions(3, argv);
        CHECK(res.succeeded);
        CHECK(res.gpu_override.specified);
        CHECK(res.gpu_override.mode == GpuSelection::Manual);
        CHECK(res.gpu_override.device_uuid == "f12f92e9-4d7d-b5b7-8414-6b97abbb317c");
    }

    // 4. Valid AMD UUID
    {
        const char* argv[] = {"project_offroad", "--gpu", "00000000-6500-0000-0000-000000000000"};
        const auto res = parseCliOptions(3, argv);
        CHECK(res.succeeded);
        CHECK(res.gpu_override.specified);
        CHECK(res.gpu_override.mode == GpuSelection::Manual);
        CHECK(res.gpu_override.device_uuid == "00000000-6500-0000-0000-000000000000");
    }

    // 5. Malformed UUID & all-zero UUID
    {
        const char* argvBad[] = {"project_offroad", "--gpu", "not-a-uuid"};
        CHECK(!parseCliOptions(3, argvBad).succeeded);

        const char* argvZero[] = {"project_offroad", "--gpu", "00000000-0000-0000-0000-000000000000"};
        CHECK(!parseCliOptions(3, argvZero).succeeded);
    }

    // 6. Missing UUID value
    {
        const char* argv[] = {"project_offroad", "--gpu"};
        const auto res = parseCliOptions(2, argv);
        CHECK(!res.succeeded);
        CHECK(!res.error_message.empty());
    }

    // 7. Unknown argument
    {
        const char* argv[] = {"project_offroad", "--unknown-flag"};
        const auto res = parseCliOptions(2, argv);
        CHECK(!res.succeeded);
        CHECK(!res.error_message.empty());
    }

    // 8. Duplicate --gpu
    {
        const char* argv[] = {"project_offroad", "--gpu", "auto", "--gpu", "f12f92e9-4d7d-b5b7-8414-6b97abbb317c"};
        const auto res = parseCliOptions(5, argv);
        CHECK(!res.succeeded);
        CHECK(res.error_message.find("Duplicate") != std::string::npos);
    }

    // 9. --asset valid path
    {
        const char* argv[] = {"project_offroad", "--asset", "assets/vegetation/tree_conifer_lowpoly.glb"};
        const auto res = parseCliOptions(3, argv);
        CHECK(res.succeeded);
        CHECK(res.asset_path.has_value());
        CHECK(*res.asset_path == std::filesystem::path("assets/vegetation/tree_conifer_lowpoly.glb"));
    }

    // 10. --asset missing value, empty value, and duplicate
    {
        const char* argvMissing[] = {"project_offroad", "--asset"};
        CHECK(!parseCliOptions(2, argvMissing).succeeded);

        const char* argvEmpty[] = {"project_offroad", "--asset", ""};
        CHECK(!parseCliOptions(3, argvEmpty).succeeded);

        const char* argvDup[] = {"project_offroad", "--asset", "a.glb", "--asset", "b.glb"};
        const auto resDup = parseCliOptions(5, argvDup);
        CHECK(!resDup.succeeded);
        CHECK(resDup.error_message.find("Duplicate") != std::string::npos);
    }
}

void testCliOverrideSelectionBehavior() {
    const auto nvidia = makeDevice(1, "NVIDIA GeForce RTX 4060 Laptop GPU",
                                   VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
                                   "f12f92e9-4d7d-b5b7-8414-6b97abbb317c");
    const auto amd = makeDevice(2, "AMD Radeon 890M Graphics",
                                VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,
                                "00000000-6500-0000-0000-000000000000");

    // --gpu <AMD UUID> overrides persistent Automatic/Manual config (case-insensitive)
    {
        GraphicsConfig cfg;
        cfg.gpu_selection = GpuSelection::Manual;
        cfg.preferred_gpu_uuid = "f12f92e9-4d7d-b5b7-8414-6b97abbb317c";

        const char* argv[] = {"project_offroad", "--gpu", "00000000-6500-0000-0000-000000000000"};
        const auto cli = parseCliOptions(3, argv);
        const auto sel = runSelect({nvidia, amd}, cfg, cli.gpu_override);
        CHECK(sel.succeeded);
        CHECK(sel.selection_source == GpuSelectionSource::CommandLine);
        CHECK(sel.requested_mode == GpuSelection::Manual);
        CHECK(!sel.fallback_occurred);
        CHECK(!sel.manual_recovery_triggered);
        CHECK(sel.device_name == "AMD Radeon 890M Graphics");
    }

    // --gpu auto overrides persistent Manual config
    {
        GraphicsConfig cfg;
        cfg.gpu_selection = GpuSelection::Manual;
        cfg.preferred_gpu_uuid = "00000000-6500-0000-0000-000000000000";

        const char* argv[] = {"project_offroad", "--gpu", "auto"};
        const auto cli = parseCliOptions(3, argv);
        const auto sel = runSelect({nvidia, amd}, cfg, cli.gpu_override);
        CHECK(sel.succeeded);
        CHECK(sel.selection_source == GpuSelectionSource::CommandLine);
        CHECK(sel.requested_mode == GpuSelection::Automatic);
        CHECK(sel.device_name == "NVIDIA GeForce RTX 4060 Laptop GPU");
    }

    // 9. Explicit UUID not found -> fails without fallback
    {
        GraphicsConfig cfg;
        const char* argv[] = {"project_offroad", "--gpu", "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"};
        const auto cli = parseCliOptions(3, argv);
        const auto sel = runSelect({nvidia, amd}, cfg, cli.gpu_override);
        CHECK(!sel.succeeded);
        CHECK(!sel.fallback_occurred);
        CHECK(!sel.manual_recovery_triggered);
        CHECK(!sel.error_message.empty());
    }

    // 10 & 11. Explicit UUID matching an unsuitable device -> fails without fallback
    {
        auto unsuitableAmd = amd;
        unsuitableAmd.info.swapchain_extension_support = DeviceExtensionSupport::Unsupported;

        GraphicsConfig cfg;
        const char* argv[] = {"project_offroad", "--gpu", "00000000-6500-0000-0000-000000000000"};
        const auto cli = parseCliOptions(3, argv);
        const auto sel = runSelect({nvidia, unsuitableAmd}, cfg, cli.gpu_override);
        CHECK(!sel.succeeded);
        CHECK(!sel.fallback_occurred);
        CHECK(!sel.manual_recovery_triggered);
        CHECK(sel.error_message.find("unsuitable") != std::string::npos);
    }

    // 12. Persistent configuration remains unchanged after CLI override
    {
        const auto tempRoot = std::filesystem::temp_directory_path() / "project_offroad_cli_override_test";
        std::error_code ec;
        std::filesystem::remove_all(tempRoot, ec);
        std::filesystem::create_directories(tempRoot, ec);

        AppConfig persisted;
        persisted.graphics.gpu_selection = GpuSelection::Manual;
        persisted.graphics.preferred_gpu_uuid = "f12f92e9-4d7d-b5b7-8414-6b97abbb317c";
        const auto userPath = tempRoot / "settings.json";
        CHECK(Config::save(persisted, userPath));

        const char* argv[] = {"project_offroad", "--gpu", "00000000-6500-0000-0000-000000000000"};
        const auto cli = parseCliOptions(3, argv);
        const auto sel = runSelect({nvidia, amd}, persisted.graphics, cli.gpu_override);
        CHECK(sel.succeeded);
        CHECK(!sel.manual_recovery_triggered);

        const auto reloaded = Config::load(tempRoot / "no_default.json", userPath);
        CHECK(reloaded.config.graphics.gpu_selection == GpuSelection::Manual);
        CHECK(reloaded.config.graphics.preferred_gpu_uuid == "f12f92e9-4d7d-b5b7-8414-6b97abbb317c");

        std::filesystem::remove_all(tempRoot, ec);
    }
}

} // namespace

int main() {
    testCliParsing();
    testCliOverrideSelectionBehavior();

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "All CLI GPU override tests passed.\n";
    return 0;
}
