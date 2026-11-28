#include "renderer/VulkanSurface.hpp"

#include <iostream>
#include <limits>
#include <string>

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

} // namespace

int main() {
    // Extent formatting (plain limits vs currentExtent sentinel)
    const auto u32Max = std::numeric_limits<std::uint32_t>::max();
    CHECK(formatExtent2D({1600, 900}) == "1600x900");
    CHECK(formatExtent2D({u32Max, u32Max}) == "4294967295x4294967295");
    CHECK(formatCurrentExtent({1600, 900}) == "1600x900");
    CHECK(formatCurrentExtent({u32Max, u32Max}) == "undefined (0xffffffff)");

    // Max image count formatting (only 0 is unlimited)
    CHECK(formatMaxImageCount(0) == "unlimited");
    CHECK(formatMaxImageCount(u32Max) == "4294967295");
    CHECK(formatMaxImageCount(8) == "8");

    // Surface format names
    CHECK(formatVkFormat(VK_FORMAT_UNDEFINED) == "VK_FORMAT_UNDEFINED");
    CHECK(formatVkFormat(VK_FORMAT_B8G8R8A8_SRGB) == "VK_FORMAT_B8G8R8A8_SRGB");
    CHECK(formatVkFormat(VK_FORMAT_B8G8R8A8_UNORM) == "VK_FORMAT_B8G8R8A8_UNORM");
    CHECK(formatVkFormat(static_cast<VkFormat>(99999)) == "VkFormat(99999)");

    // Color-space names
    CHECK(formatColorSpace(VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) == "VK_COLOR_SPACE_SRGB_NONLINEAR_KHR");
    CHECK(formatColorSpace(VK_COLOR_SPACE_HDR10_ST2084_EXT) == "VK_COLOR_SPACE_HDR10_ST2084_EXT");
    CHECK(formatColorSpace(static_cast<VkColorSpaceKHR>(88888)) == "VkColorSpaceKHR(88888)");

    // Present-mode names
    CHECK(formatPresentMode(VK_PRESENT_MODE_IMMEDIATE_KHR) == "VK_PRESENT_MODE_IMMEDIATE_KHR");
    CHECK(formatPresentMode(VK_PRESENT_MODE_MAILBOX_KHR) == "VK_PRESENT_MODE_MAILBOX_KHR");
    CHECK(formatPresentMode(VK_PRESENT_MODE_FIFO_KHR) == "VK_PRESENT_MODE_FIFO_KHR");
    CHECK(formatPresentMode(VK_PRESENT_MODE_FIFO_RELAXED_KHR) == "VK_PRESENT_MODE_FIFO_RELAXED_KHR");
    CHECK(formatPresentMode(static_cast<VkPresentModeKHR>(77777)) == "VkPresentModeKHR(77777)");

    // Transform, composite alpha, and image usage flags
    CHECK(formatSurfaceTransform(VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR) == "Identity");
    CHECK(formatCompositeAlphaFlags(VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR) == "Opaque");
    CHECK(
        formatImageUsageFlags(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT) ==
        "TransferDst | ColorAttachment"
    );

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "All Vulkan surface formatting tests passed.\n";
    return 0;
}
