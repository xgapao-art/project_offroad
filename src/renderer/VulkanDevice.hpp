#pragma once

#include "renderer/VulkanDevicePlan.hpp"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace offroad::renderer {

struct PreparedDeviceCreateInfo {
    PreparedDeviceCreateInfo() = default;
    ~PreparedDeviceCreateInfo() = default;

    PreparedDeviceCreateInfo(const PreparedDeviceCreateInfo&) = delete;
    PreparedDeviceCreateInfo& operator=(const PreparedDeviceCreateInfo&) = delete;
    PreparedDeviceCreateInfo(PreparedDeviceCreateInfo&&) = delete;
    PreparedDeviceCreateInfo& operator=(PreparedDeviceCreateInfo&&) = delete;

    std::vector<std::vector<float>> queue_priorities;
    std::vector<VkDeviceQueueCreateInfo> queue_create_infos;
    std::vector<const char*> extension_names;
    VkPhysicalDeviceFeatures enabled_features{};
    VkPhysicalDeviceVulkan13Features vulkan13_features{};
    VkDeviceCreateInfo create_info{};
};

[[nodiscard]]
bool prepareVulkanDeviceCreateInfo(
    const VulkanDevicePlanResult& plan,
    PreparedDeviceCreateInfo& out,
    std::string& error
);

class VulkanDevice {
public:
    [[nodiscard]]
    static std::optional<VulkanDevice> create(
        const VulkanDevicePlanResult& plan,
        std::string& error
    );

    ~VulkanDevice();

    VulkanDevice(const VulkanDevice&) = delete;
    VulkanDevice& operator=(const VulkanDevice&) = delete;

    VulkanDevice(VulkanDevice&& other) noexcept;
    VulkanDevice& operator=(VulkanDevice&& other) noexcept;

    [[nodiscard]]
    VkDevice handle() const noexcept;

    [[nodiscard]]
    VkPhysicalDevice physicalDevice() const noexcept;

    [[nodiscard]]
    VkQueue graphicsQueue() const noexcept;

    [[nodiscard]]
    VkQueue presentQueue() const noexcept;

    [[nodiscard]]
    VkQueue computeQueue() const noexcept;

    [[nodiscard]]
    VkQueue transferQueue() const noexcept;

    [[nodiscard]]
    std::uint32_t graphicsQueueFamily() const noexcept;

    [[nodiscard]]
    std::uint32_t presentQueueFamily() const noexcept;

    [[nodiscard]]
    std::optional<std::uint32_t> computeQueueFamily() const noexcept;

    [[nodiscard]]
    std::optional<std::uint32_t> transferQueueFamily() const noexcept;

    [[nodiscard]]
    bool graphicsAndPresentShared() const noexcept;

    // Marks the logical device session as fatally wedged with unconfirmed
    // in-flight GPU work. Disables vkDestroyDevice() in teardown so in-flight
    // child handles are not destroyed illegally during fatal process exit.
    void markSessionFatalInFlight() noexcept;

    [[nodiscard]]
    bool isSessionFatalInFlight() const noexcept;

private:
    explicit VulkanDevice(VkDevice device) noexcept;

    void release() noexcept;

    VkDevice device_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
    VkQueue graphics_queue_ = VK_NULL_HANDLE;
    VkQueue present_queue_ = VK_NULL_HANDLE;
    VkQueue compute_queue_ = VK_NULL_HANDLE;
    VkQueue transfer_queue_ = VK_NULL_HANDLE;

    std::uint32_t graphics_family_ = 0;
    std::uint32_t present_family_ = 0;
    std::optional<std::uint32_t> compute_family_;
    std::optional<std::uint32_t> transfer_family_;
    bool graphics_and_present_shared_ = false;
    bool fatal_in_flight_ = false;
};

} // namespace offroad::renderer
