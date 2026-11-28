#include "renderer/VulkanSwapchain.hpp"

#include <iostream>
#include <limits>
#include <string>
#include <vector>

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

SwapchainConfigRequest makeBaseRequest() {
    SwapchainConfigRequest req;
    req.capabilities.minImageCount = 2;
    req.capabilities.maxImageCount = 8;
    req.capabilities.currentExtent = {1600, 900};
    req.capabilities.minImageExtent = {640, 480};
    req.capabilities.maxImageExtent = {3840, 2160};
    req.capabilities.currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    req.capabilities.supportedCompositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    req.capabilities.supportedUsageFlags = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    req.formats = {
        {VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
        {VK_FORMAT_B8G8R8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR}
    };
    req.present_modes = {
        VK_PRESENT_MODE_IMMEDIATE_KHR,
        VK_PRESENT_MODE_MAILBOX_KHR,
        VK_PRESENT_MODE_FIFO_KHR
    };
    req.graphics_queue_family = 0;
    req.present_queue_family = 0;
    req.drawable_width = 1600;
    req.drawable_height = 900;
    req.vsync = true;
    return req;
}

void testFormatSelectionAndFallback() {
    SwapchainSettings settings;
    std::string error;
    std::vector<std::string> warnings;

    // Preferred format regardless of driver order
    auto req = makeBaseRequest();
    CHECK(selectSwapchainSettings(req, settings, error, warnings));
    CHECK(settings.surface_format.format == VK_FORMAT_B8G8R8A8_SRGB);
    CHECK(settings.surface_format.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR);

    // Fallback when preferred is absent
    req.formats = {
        {VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
        {VK_FORMAT_R8G8B8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR}
    };
    CHECK(selectSwapchainSettings(req, settings, error, warnings));
    CHECK(settings.surface_format.format == VK_FORMAT_R8G8B8A8_SRGB);

    // Empty format list rejected
    req.formats.clear();
    CHECK(!selectSwapchainSettings(req, settings, error, warnings));
    CHECK(!error.empty());
}

void testPresentModeSelection() {
    SwapchainSettings settings;
    std::string error;
    std::vector<std::string> warnings;

    // VSync enabled -> FIFO
    auto req = makeBaseRequest();
    req.vsync = true;
    CHECK(selectSwapchainSettings(req, settings, error, warnings));
    CHECK(settings.present_mode == VK_PRESENT_MODE_FIFO_KHR);

    // Non-VSync -> MAILBOX preferred
    req.vsync = false;
    CHECK(selectSwapchainSettings(req, settings, error, warnings));
    CHECK(settings.present_mode == VK_PRESENT_MODE_MAILBOX_KHR);

    // Non-VSync without MAILBOX -> IMMEDIATE fallback
    req.present_modes = {VK_PRESENT_MODE_FIFO_KHR, VK_PRESENT_MODE_IMMEDIATE_KHR};
    CHECK(selectSwapchainSettings(req, settings, error, warnings));
    CHECK(settings.present_mode == VK_PRESENT_MODE_IMMEDIATE_KHR);

    // Non-VSync without MAILBOX or IMMEDIATE -> FIFO fallback
    req.present_modes = {VK_PRESENT_MODE_FIFO_KHR};
    CHECK(selectSwapchainSettings(req, settings, error, warnings));
    CHECK(settings.present_mode == VK_PRESENT_MODE_FIFO_KHR);
}

void testImageCountLimits() {
    SwapchainSettings settings;
    std::string error;
    std::vector<std::string> warnings;

    // minImageCount + 1 when within maxImageCount
    auto req = makeBaseRequest();
    req.capabilities.minImageCount = 2;
    req.capabilities.maxImageCount = 8;
    CHECK(selectSwapchainSettings(req, settings, error, warnings));
    CHECK(settings.image_count == 3);

    // Clamped to maxImageCount when min + 1 > max
    req.capabilities.minImageCount = 3;
    req.capabilities.maxImageCount = 3;
    CHECK(selectSwapchainSettings(req, settings, error, warnings));
    CHECK(settings.image_count == 3);

    // Unlimited maxImageCount (0) -> min + 1
    req.capabilities.minImageCount = 2;
    req.capabilities.maxImageCount = 0;
    CHECK(selectSwapchainSettings(req, settings, error, warnings));
    CHECK(settings.image_count == 3);

    // Overflow defense on UINT32_MAX
    req.capabilities.minImageCount = std::numeric_limits<std::uint32_t>::max();
    req.capabilities.maxImageCount = 0;
    CHECK(selectSwapchainSettings(req, settings, error, warnings));
    CHECK(settings.image_count == std::numeric_limits<std::uint32_t>::max());
}

void testCompositeAlphaAndSharingMode() {
    SwapchainSettings settings;
    std::string error;
    std::vector<std::string> warnings;

    auto req = makeBaseRequest();
    req.capabilities.supportedCompositeAlpha =
        VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR | VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
    req.graphics_queue_family = 0;
    req.present_queue_family = 2;
    CHECK(selectSwapchainSettings(req, settings, error, warnings));
    CHECK(settings.composite_alpha == VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR);
    CHECK(settings.sharing_mode == VK_SHARING_MODE_CONCURRENT);
    CHECK((settings.queue_family_indices == std::vector<std::uint32_t>{0, 2}));

    // Shared family -> EXCLUSIVE
    req.present_queue_family = 0;
    CHECK(selectSwapchainSettings(req, settings, error, warnings));
    CHECK(settings.sharing_mode == VK_SHARING_MODE_EXCLUSIVE);
    CHECK(settings.queue_family_indices.empty());

    // No supported composite alpha -> error
    req.capabilities.supportedCompositeAlpha = 0;
    CHECK(!selectSwapchainSettings(req, settings, error, warnings));
}

void testExtentClampingAndZeroDimensions() {
    SwapchainSettings settings;
    std::string error;
    std::vector<std::string> warnings;

    // Variable extent sentinel clamped to [min, max]
    auto req = makeBaseRequest();
    const auto u32Max = std::numeric_limits<std::uint32_t>::max();
    req.capabilities.currentExtent = {u32Max, u32Max};
    req.capabilities.minImageExtent = {800, 600};
    req.capabilities.maxImageExtent = {2560, 1440};
    req.drawable_width = 3840;
    req.drawable_height = 400;
    CHECK(selectSwapchainSettings(req, settings, error, warnings));
    CHECK(settings.extent.width == 2560);
    CHECK(settings.extent.height == 600);

    // Zero drawable dimensions rejected
    req.drawable_width = 0;
    req.drawable_height = 900;
    CHECK(!selectSwapchainSettings(req, settings, error, warnings));
    CHECK(!error.empty());

    // Zero currentExtent rejected
    req.capabilities.currentExtent = {0, 0};
    req.drawable_width = 1600;
    req.drawable_height = 900;
    CHECK(!selectSwapchainSettings(req, settings, error, warnings));
}

void testUnsupportedColorAttachmentRejected() {
    SwapchainSettings settings;
    std::string error;
    std::vector<std::string> warnings;

    auto req = makeBaseRequest();
    req.capabilities.supportedUsageFlags = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    CHECK(!selectSwapchainSettings(req, settings, error, warnings));
    CHECK(error.find("COLOR_ATTACHMENT") != std::string::npos);
}

} // namespace

int main() {
    testFormatSelectionAndFallback();
    testPresentModeSelection();
    testImageCountLimits();
    testCompositeAlphaAndSharingMode();
    testExtentClampingAndZeroDimensions();
    testUnsupportedColorAttachmentRejected();

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "All Vulkan swapchain tests passed.\n";
    return 0;
}
