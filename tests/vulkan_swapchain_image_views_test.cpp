#include "renderer/VulkanSwapchainImageViews.hpp"

#include <cstdint>
#include <iostream>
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

VkDevice fakeDevice(std::uintptr_t id) {
    return reinterpret_cast<VkDevice>(id);
}

VkImage fakeImage(std::uintptr_t id) {
    return reinterpret_cast<VkImage>(id);
}

struct MockTracker {
    int created_count = 0;
    int destroyed_count = 0;
    int fail_on_call = -1;
    std::vector<VkImageViewCreateInfo> captured_infos;

    static MockTracker*& active() {
        static MockTracker* ptr = nullptr;
        return ptr;
    }
};

VkResult mockCreateImageView(
    VkDevice /*device*/,
    const VkImageViewCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* /*pAllocator*/,
    VkImageView* pView
) {
    MockTracker* tracker = MockTracker::active();
    if (tracker->fail_on_call >= 0 && tracker->created_count == tracker->fail_on_call) {
        *pView = VK_NULL_HANDLE;
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    tracker->captured_infos.push_back(*pCreateInfo);
    ++tracker->created_count;
    *pView = reinterpret_cast<VkImageView>(static_cast<std::uintptr_t>(0x100 + tracker->created_count));
    return VK_SUCCESS;
}

void mockDestroyImageView(
    VkDevice /*device*/,
    VkImageView /*imageView*/,
    const VkAllocationCallbacks* /*pAllocator*/
) {
    ++MockTracker::active()->destroyed_count;
}

void testCreateInfoFields() {
    const VkImage img = fakeImage(42);
    const auto info = makeSwapchainImageViewCreateInfo(img, VK_FORMAT_B8G8R8A8_SRGB);

    CHECK(info.sType == VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO);
    CHECK(info.image == img);
    CHECK(info.viewType == VK_IMAGE_VIEW_TYPE_2D);
    CHECK(info.format == VK_FORMAT_B8G8R8A8_SRGB);
    CHECK(info.components.r == VK_COMPONENT_SWIZZLE_IDENTITY);
    CHECK(info.components.g == VK_COMPONENT_SWIZZLE_IDENTITY);
    CHECK(info.components.b == VK_COMPONENT_SWIZZLE_IDENTITY);
    CHECK(info.components.a == VK_COMPONENT_SWIZZLE_IDENTITY);
    CHECK(info.subresourceRange.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT);
    CHECK(info.subresourceRange.baseMipLevel == 0);
    CHECK(info.subresourceRange.levelCount == 1);
    CHECK(info.subresourceRange.baseArrayLayer == 0);
    CHECK(info.subresourceRange.layerCount == 1);
}

void testInvalidInputsRejected() {
    MockTracker tracker;
    MockTracker::active() = &tracker;
    const ImageViewOps ops{mockCreateImageView, mockDestroyImageView};
    std::string error;

    const std::vector<VkImage> threeImages = {fakeImage(1), fakeImage(2), fakeImage(3)};

    CHECK(!VulkanSwapchainImageViews::create(VK_NULL_HANDLE, threeImages, VK_FORMAT_B8G8R8A8_SRGB, error, ops).has_value());
    CHECK(!error.empty());

    CHECK(!VulkanSwapchainImageViews::create(fakeDevice(1), {}, VK_FORMAT_B8G8R8A8_SRGB, error, ops).has_value());
    CHECK(!error.empty());

    CHECK(!VulkanSwapchainImageViews::create(fakeDevice(1), threeImages, VK_FORMAT_UNDEFINED, error, ops).has_value());
    CHECK(!error.empty());

    const std::vector<VkImage> withNull = {fakeImage(1), VK_NULL_HANDLE, fakeImage(3)};
    CHECK(!VulkanSwapchainImageViews::create(fakeDevice(1), withNull, VK_FORMAT_B8G8R8A8_SRGB, error, ops).has_value());
    CHECK(tracker.created_count == 0);
}

void testSuccessAndDestruction() {
    MockTracker tracker;
    MockTracker::active() = &tracker;
    const ImageViewOps ops{mockCreateImageView, mockDestroyImageView};
    std::string error;

    const std::vector<VkImage> images = {fakeImage(1), fakeImage(2), fakeImage(3)};
    {
        auto views = VulkanSwapchainImageViews::create(
            fakeDevice(1), images, VK_FORMAT_B8G8R8A8_SRGB, error, ops
        );
        CHECK(views.has_value());
        CHECK(error.empty());
        CHECK(views->count() == 3);
        CHECK(!views->empty());
        CHECK(views->format() == VK_FORMAT_B8G8R8A8_SRGB);
        CHECK(views->views().size() == 3);
        CHECK(tracker.created_count == 3);
        CHECK(tracker.destroyed_count == 0);
        CHECK(tracker.captured_infos.size() == 3);
        CHECK(tracker.captured_infos[0].image == fakeImage(1));
        CHECK(tracker.captured_infos[1].image == fakeImage(2));
        CHECK(tracker.captured_infos[2].image == fakeImage(3));
    }
    CHECK(tracker.destroyed_count == 3);
}

void testPartialFailureCleansUpPreviouslyCreatedViews() {
    MockTracker tracker;
    tracker.fail_on_call = 2; // Fail on 3rd image view after 2 succeed
    MockTracker::active() = &tracker;
    const ImageViewOps ops{mockCreateImageView, mockDestroyImageView};
    std::string error;

    const std::vector<VkImage> images = {fakeImage(1), fakeImage(2), fakeImage(3)};
    auto views = VulkanSwapchainImageViews::create(
        fakeDevice(1), images, VK_FORMAT_B8G8R8A8_SRGB, error, ops
    );
    CHECK(!views.has_value());
    CHECK(!error.empty());
    CHECK(tracker.created_count == 2);
    CHECK(tracker.destroyed_count == 2);
}

void testMoveConstructionAndAssignment() {
    MockTracker tracker;
    MockTracker::active() = &tracker;
    const ImageViewOps ops{mockCreateImageView, mockDestroyImageView};
    std::string error;

    const std::vector<VkImage> imagesA = {fakeImage(1), fakeImage(2)};
    const std::vector<VkImage> imagesB = {fakeImage(3)};

    {
        auto a = VulkanSwapchainImageViews::create(
            fakeDevice(1), imagesA, VK_FORMAT_B8G8R8A8_SRGB, error, ops
        );
        CHECK(a.has_value());

        VulkanSwapchainImageViews movedCtor(std::move(*a));
        CHECK(a->empty());
        CHECK(movedCtor.count() == 2);
        CHECK(tracker.destroyed_count == 0);

        auto b = VulkanSwapchainImageViews::create(
            fakeDevice(1), imagesB, VK_FORMAT_R8G8B8A8_SRGB, error, ops
        );
        CHECK(b.has_value());

        movedCtor = std::move(*b);
        CHECK(b->empty());
        CHECK(movedCtor.count() == 1);
        CHECK(movedCtor.format() == VK_FORMAT_R8G8B8A8_SRGB);
        CHECK(tracker.destroyed_count == 2); // a's 2 views destroyed on move-assign
    }
    CHECK(tracker.destroyed_count == 3); // b's 1 view destroyed at scope exit
}

} // namespace

int main() {
    testCreateInfoFields();
    testInvalidInputsRejected();
    testSuccessAndDestruction();
    testPartialFailureCleansUpPreviouslyCreatedViews();
    testMoveConstructionAndAssignment();

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "All Vulkan swapchain image views tests passed.\n";
    return 0;
}
