#include "renderer/VulkanDepthImage.hpp"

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

VkPhysicalDevice fakePhysicalDevice(std::uintptr_t id) {
    return reinterpret_cast<VkPhysicalDevice>(id);
}

VkDevice fakeDevice(std::uintptr_t id) {
    return reinterpret_cast<VkDevice>(id);
}

struct DepthMockTracker {
    VkFormat supported_format = VK_FORMAT_D32_SFLOAT;
    VkPhysicalDeviceMemoryProperties mem_props{};

    int create_image_calls = 0;
    int destroy_image_calls = 0;
    int alloc_mem_calls = 0;
    int free_mem_calls = 0;
    int bind_calls = 0;
    int create_view_calls = 0;
    int destroy_view_calls = 0;

    VkImageUsageFlags last_usage = 0;
    VkImageAspectFlags last_view_aspect = 0;
    std::vector<std::string> destroy_order;

    VkResult next_create_image_result = VK_SUCCESS;
    VkResult next_alloc_result = VK_SUCCESS;
    VkResult next_bind_result = VK_SUCCESS;
    VkResult next_view_result = VK_SUCCESS;

    static DepthMockTracker*& active() {
        static DepthMockTracker* ptr = nullptr;
        return ptr;
    }
};

void initMemProps(DepthMockTracker& t) {
    t.mem_props = VkPhysicalDeviceMemoryProperties{};
    t.mem_props.memoryTypeCount = 1;
    t.mem_props.memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
}

void mockGetFormatProps(VkPhysicalDevice, VkFormat format, VkFormatProperties* pFormatProperties) {
    *pFormatProperties = VkFormatProperties{};
    if (format == DepthMockTracker::active()->supported_format) {
        pFormatProperties->optimalTilingFeatures = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT;
    }
}

void mockGetMemProps(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties* pProperties) {
    *pProperties = DepthMockTracker::active()->mem_props;
}

VkResult mockCreateImage(VkDevice, const VkImageCreateInfo* pInfo, const VkAllocationCallbacks*, VkImage* pImage) {
    auto* t = DepthMockTracker::active();
    ++t->create_image_calls;
    t->last_usage = pInfo->usage;
    if (t->next_create_image_result != VK_SUCCESS) {
        *pImage = VK_NULL_HANDLE;
        return t->next_create_image_result;
    }
    *pImage = reinterpret_cast<VkImage>(0x1101);
    return VK_SUCCESS;
}

void mockDestroyImage(VkDevice, VkImage, const VkAllocationCallbacks*) {
    auto* t = DepthMockTracker::active();
    ++t->destroy_image_calls;
    t->destroy_order.push_back("destroy_image");
}

void mockGetImageMemReqs(VkDevice, VkImage, VkMemoryRequirements* pReqs) {
    pReqs->size = 4096;
    pReqs->alignment = 16;
    pReqs->memoryTypeBits = 0x1u;
}

VkResult mockAllocMem(VkDevice, const VkMemoryAllocateInfo*, const VkAllocationCallbacks*, VkDeviceMemory* pMem) {
    auto* t = DepthMockTracker::active();
    ++t->alloc_mem_calls;
    if (t->next_alloc_result != VK_SUCCESS) {
        *pMem = VK_NULL_HANDLE;
        return t->next_alloc_result;
    }
    *pMem = reinterpret_cast<VkDeviceMemory>(0x2201);
    return VK_SUCCESS;
}

void mockFreeMem(VkDevice, VkDeviceMemory, const VkAllocationCallbacks*) {
    auto* t = DepthMockTracker::active();
    ++t->free_mem_calls;
    t->destroy_order.push_back("free_memory");
}

VkResult mockBindImageMem(VkDevice, VkImage, VkDeviceMemory, VkDeviceSize) {
    auto* t = DepthMockTracker::active();
    ++t->bind_calls;
    return t->next_bind_result;
}

VkResult mockCreateView(VkDevice, const VkImageViewCreateInfo* pInfo, const VkAllocationCallbacks*, VkImageView* pView) {
    auto* t = DepthMockTracker::active();
    ++t->create_view_calls;
    t->last_view_aspect = pInfo->subresourceRange.aspectMask;
    if (t->next_view_result != VK_SUCCESS) {
        *pView = VK_NULL_HANDLE;
        return t->next_view_result;
    }
    *pView = reinterpret_cast<VkImageView>(0x3301);
    return VK_SUCCESS;
}

void mockDestroyView(VkDevice, VkImageView, const VkAllocationCallbacks*) {
    auto* t = DepthMockTracker::active();
    ++t->destroy_view_calls;
    t->destroy_order.push_back("destroy_view");
}

DepthImageOps makeOps() {
    DepthImageOps ops{};
    ops.get_physical_device_format_properties = mockGetFormatProps;
    ops.get_physical_device_memory_properties = mockGetMemProps;
    ops.create_image = mockCreateImage;
    ops.destroy_image = mockDestroyImage;
    ops.get_image_memory_requirements = mockGetImageMemReqs;
    ops.allocate_memory = mockAllocMem;
    ops.free_memory = mockFreeMem;
    ops.bind_image_memory = mockBindImageMem;
    ops.create_image_view = mockCreateView;
    ops.destroy_image_view = mockDestroyView;
    return ops;
}

void testDepthFormatSelection() {
    DepthMockTracker tracker{};
    DepthMockTracker::active() = &tracker;

    tracker.supported_format = VK_FORMAT_D32_SFLOAT;
    CHECK(selectDepthFormat(fakePhysicalDevice(1), mockGetFormatProps) ==
          std::optional<VkFormat>(VK_FORMAT_D32_SFLOAT));
    CHECK(depthImageAspectMask(VK_FORMAT_D32_SFLOAT) == VK_IMAGE_ASPECT_DEPTH_BIT);
    CHECK(depthImageAspectMask(VK_FORMAT_D16_UNORM) == VK_IMAGE_ASPECT_DEPTH_BIT);

    tracker.supported_format = VK_FORMAT_D24_UNORM_S8_UINT;
    CHECK(selectDepthFormat(fakePhysicalDevice(1), mockGetFormatProps) ==
          std::optional<VkFormat>(VK_FORMAT_D24_UNORM_S8_UINT));
    CHECK(depthImageAspectMask(VK_FORMAT_D24_UNORM_S8_UINT) ==
          (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT));
    CHECK(depthImageAspectMask(VK_FORMAT_D32_SFLOAT_S8_UINT) ==
          (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT));

    tracker.supported_format = VK_FORMAT_UNDEFINED;
    CHECK(!selectDepthFormat(fakePhysicalDevice(1), mockGetFormatProps).has_value());
    CHECK(!selectDepthFormat(VK_NULL_HANDLE, mockGetFormatProps).has_value());
    CHECK(depthImageAspectMask(VK_FORMAT_UNDEFINED) == 0);
}

void testCreateMoveAndDestructionOrder() {
    DepthMockTracker tracker{};
    initMemProps(tracker);
    DepthMockTracker::active() = &tracker;
    std::string error = "stale";

    {
        auto depth = VulkanDepthImage::create(
            fakePhysicalDevice(1),
            fakeDevice(2),
            VkExtent2D{1280, 720},
            error,
            makeOps()
        );
        CHECK(depth.has_value());
        CHECK(error.empty());
        CHECK(depth->format() == VK_FORMAT_D32_SFLOAT);
        CHECK(depth->extent().width == 1280);
        CHECK(depth->extent().height == 720);
        CHECK(tracker.last_usage == (VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT));
        CHECK(tracker.last_view_aspect == VK_IMAGE_ASPECT_DEPTH_BIT);

        VulkanDepthImage moved(std::move(*depth));
        CHECK(depth->image() == VK_NULL_HANDLE);
        CHECK(depth->imageView() == VK_NULL_HANDLE);
        CHECK(depth->memory() == VK_NULL_HANDLE);
        CHECK(moved.image() != VK_NULL_HANDLE);

        auto* selfPtr = &moved;
        moved = std::move(*selfPtr);
        CHECK(moved.image() != VK_NULL_HANDLE);
    }

    CHECK(tracker.destroy_view_calls == 1);
    CHECK(tracker.destroy_image_calls == 1);
    CHECK(tracker.free_mem_calls == 1);
    CHECK(tracker.destroy_order.size() == 3);
    CHECK(tracker.destroy_order[0] == "destroy_view");
    CHECK(tracker.destroy_order[1] == "destroy_image");
    CHECK(tracker.destroy_order[2] == "free_memory");
}

void testPartialFailureCleanup() {
    // 1. vkCreateImage failure -> nothing destroyed
    {
        DepthMockTracker tracker{};
        initMemProps(tracker);
        tracker.next_create_image_result = VK_ERROR_OUT_OF_HOST_MEMORY;
        DepthMockTracker::active() = &tracker;
        std::string error;
        CHECK(!VulkanDepthImage::create(
            fakePhysicalDevice(1), fakeDevice(2), VkExtent2D{800, 600}, error, makeOps()
        ).has_value());
        CHECK(!error.empty());
        CHECK(tracker.destroy_image_calls == 0);
        CHECK(tracker.free_mem_calls == 0);
    }

    // 2. Zero memory requirement size -> image destroyed
    {
        DepthMockTracker tracker{};
        initMemProps(tracker);
        DepthMockTracker::active() = &tracker;
        auto ops = makeOps();
        ops.get_image_memory_requirements = [](VkDevice, VkImage, VkMemoryRequirements* pReqs) {
            *pReqs = VkMemoryRequirements{};
        };
        std::string error;
        CHECK(!VulkanDepthImage::create(
            fakePhysicalDevice(1), fakeDevice(2), VkExtent2D{800, 600}, error, ops
        ).has_value());
        CHECK(!error.empty());
        CHECK(tracker.destroy_image_calls == 1);
        CHECK(tracker.free_mem_calls == 0);
    }

    // 3. No DEVICE_LOCAL memory type -> image destroyed
    {
        DepthMockTracker tracker{};
        tracker.mem_props = VkPhysicalDeviceMemoryProperties{};
        tracker.mem_props.memoryTypeCount = 1;
        tracker.mem_props.memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
        DepthMockTracker::active() = &tracker;
        std::string error;
        CHECK(!VulkanDepthImage::create(
            fakePhysicalDevice(1), fakeDevice(2), VkExtent2D{800, 600}, error, makeOps()
        ).has_value());
        CHECK(!error.empty());
        CHECK(tracker.destroy_image_calls == 1);
        CHECK(tracker.free_mem_calls == 0);
    }

    // 4. vkAllocateMemory failure -> image destroyed, memory not freed
    {
        DepthMockTracker tracker{};
        initMemProps(tracker);
        tracker.next_alloc_result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
        DepthMockTracker::active() = &tracker;
        std::string error;
        CHECK(!VulkanDepthImage::create(
            fakePhysicalDevice(1), fakeDevice(2), VkExtent2D{800, 600}, error, makeOps()
        ).has_value());
        CHECK(!error.empty());
        CHECK(tracker.destroy_image_calls == 1);
        CHECK(tracker.free_mem_calls == 0);
    }

    // 5. vkBindImageMemory failure -> image destroyed and memory freed
    {
        DepthMockTracker tracker{};
        initMemProps(tracker);
        tracker.next_bind_result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
        DepthMockTracker::active() = &tracker;
        std::string error;
        CHECK(!VulkanDepthImage::create(
            fakePhysicalDevice(1), fakeDevice(2), VkExtent2D{800, 600}, error, makeOps()
        ).has_value());
        CHECK(!error.empty());
        CHECK(tracker.destroy_image_calls == 1);
        CHECK(tracker.free_mem_calls == 1);
    }

    // 6. vkCreateImageView failure -> image destroyed and memory freed
    {
        DepthMockTracker tracker{};
        initMemProps(tracker);
        tracker.next_view_result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
        DepthMockTracker::active() = &tracker;
        std::string error;

        CHECK(!VulkanDepthImage::create(
            fakePhysicalDevice(1), fakeDevice(2), VkExtent2D{800, 600}, error, makeOps()
        ).has_value());
        CHECK(!error.empty());
        CHECK(tracker.destroy_view_calls == 0);
        CHECK(tracker.destroy_image_calls == 1);
        CHECK(tracker.free_mem_calls == 1);
    }
}

} // namespace

int main() {
    testDepthFormatSelection();
    testCreateMoveAndDestructionOrder();
    testPartialFailureCleanup();

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "All VulkanDepthImage tests passed.\n";
    return 0;
}
