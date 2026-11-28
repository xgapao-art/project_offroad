#include "renderer/VulkanDevice.hpp"

#include <utility>

namespace offroad::renderer {

bool prepareVulkanDeviceCreateInfo(
    const VulkanDevicePlanResult& plan,
    PreparedDeviceCreateInfo& out,
    std::string& error
) {
    if (!plan.succeeded) {
        error = "Cannot prepare VkDeviceCreateInfo from a failed VulkanDevicePlanResult (" +
                plan.error_message + ").";
        return false;
    }

    if (plan.physical_device == VK_NULL_HANDLE) {
        error = "Cannot prepare VkDeviceCreateInfo with a null VkPhysicalDevice handle.";
        return false;
    }

    if (!plan.graphics_family.has_value() || !plan.present_family.has_value()) {
        error = "Cannot prepare VkDeviceCreateInfo without graphics and present queue families.";
        return false;
    }

    if (plan.queue_requests.empty()) {
        error = "Cannot prepare VkDeviceCreateInfo with no queue requests.";
        return false;
    }

    out.queue_priorities.clear();
    out.queue_create_infos.clear();
    out.extension_names.clear();

    out.queue_priorities.reserve(plan.queue_requests.size());
    for (const auto& req : plan.queue_requests) {
        if (req.queue_count == 0 || req.queue_priorities.size() != req.queue_count) {
            error = "Invalid queue request for family " +
                    std::to_string(req.queue_family_index) +
                    ": queue_count must match queue_priorities size and be > 0.";
            return false;
        }
        out.queue_priorities.push_back(req.queue_priorities);
    }

    out.extension_names.reserve(plan.enabled_extensions.size());
    for (const auto& ext : plan.enabled_extensions) {
        out.extension_names.push_back(ext.c_str());
    }

    // Wire pointers only after backing vectors have reached their final sizes.
    out.queue_create_infos.resize(plan.queue_requests.size());
    for (std::size_t i = 0; i < plan.queue_requests.size(); ++i) {
        VkDeviceQueueCreateInfo& qci = out.queue_create_infos[i];
        qci = VkDeviceQueueCreateInfo{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = plan.queue_requests[i].queue_family_index;
        qci.queueCount = plan.queue_requests[i].queue_count;
        qci.pQueuePriorities = out.queue_priorities[i].data();
    }

    out.enabled_features = plan.enabled_features;
    out.vulkan13_features = VkPhysicalDeviceVulkan13Features{};

    out.create_info = VkDeviceCreateInfo{};
    out.create_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    if (plan.enable_dynamic_rendering) {
        out.vulkan13_features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        out.vulkan13_features.dynamicRendering = VK_TRUE;
        out.create_info.pNext = &out.vulkan13_features;
    }
    out.create_info.queueCreateInfoCount =
        static_cast<std::uint32_t>(out.queue_create_infos.size());
    out.create_info.pQueueCreateInfos = out.queue_create_infos.data();
    out.create_info.enabledExtensionCount =
        static_cast<std::uint32_t>(out.extension_names.size());
    out.create_info.ppEnabledExtensionNames =
        out.extension_names.empty() ? nullptr : out.extension_names.data();
    out.create_info.pEnabledFeatures = &out.enabled_features;

    return true;
}

std::optional<VulkanDevice> VulkanDevice::create(
    const VulkanDevicePlanResult& plan,
    std::string& error
) {
    PreparedDeviceCreateInfo prepared;
    if (!prepareVulkanDeviceCreateInfo(plan, prepared, error)) {
        return std::nullopt;
    }

    VkDevice rawDevice = VK_NULL_HANDLE;
    const VkResult res = vkCreateDevice(
        plan.physical_device,
        &prepared.create_info,
        nullptr,
        &rawDevice
    );
    if (res != VK_SUCCESS || rawDevice == VK_NULL_HANDLE) {
        error = "vkCreateDevice failed for '" + plan.device_name + "' (VkResult " +
                std::to_string(static_cast<int>(res)) + ").";
        return std::nullopt;
    }

    VulkanDevice device(rawDevice);
    device.physical_device_ = plan.physical_device;
    device.graphics_family_ = *plan.graphics_family;
    device.present_family_ = *plan.present_family;
    device.compute_family_ = plan.compute_family;
    device.transfer_family_ = plan.transfer_family;
    device.graphics_and_present_shared_ = plan.graphics_and_present_shared;

    vkGetDeviceQueue(rawDevice, device.graphics_family_, 0, &device.graphics_queue_);
    if (device.graphics_queue_ == VK_NULL_HANDLE) {
        error = "vkGetDeviceQueue returned VK_NULL_HANDLE for required graphics queue family " +
                std::to_string(device.graphics_family_) + ".";
        return std::nullopt;
    }

    vkGetDeviceQueue(rawDevice, device.present_family_, 0, &device.present_queue_);
    if (device.present_queue_ == VK_NULL_HANDLE) {
        error = "vkGetDeviceQueue returned VK_NULL_HANDLE for required present queue family " +
                std::to_string(device.present_family_) + ".";
        return std::nullopt;
    }

    if (device.compute_family_.has_value()) {
        vkGetDeviceQueue(rawDevice, *device.compute_family_, 0, &device.compute_queue_);
    }

    if (device.transfer_family_.has_value()) {
        vkGetDeviceQueue(rawDevice, *device.transfer_family_, 0, &device.transfer_queue_);
    }

    return device;
}

VulkanDevice::VulkanDevice(VkDevice device) noexcept
    : device_(device) {}

VulkanDevice::~VulkanDevice() {
    release();
}

VulkanDevice::VulkanDevice(VulkanDevice&& other) noexcept
    : device_(std::exchange(other.device_, VK_NULL_HANDLE))
    , physical_device_(std::exchange(other.physical_device_, VK_NULL_HANDLE))
    , graphics_queue_(std::exchange(other.graphics_queue_, VK_NULL_HANDLE))
    , present_queue_(std::exchange(other.present_queue_, VK_NULL_HANDLE))
    , compute_queue_(std::exchange(other.compute_queue_, VK_NULL_HANDLE))
    , transfer_queue_(std::exchange(other.transfer_queue_, VK_NULL_HANDLE))
    , graphics_family_(other.graphics_family_)
    , present_family_(other.present_family_)
    , compute_family_(other.compute_family_)
    , transfer_family_(other.transfer_family_)
    , graphics_and_present_shared_(other.graphics_and_present_shared_)
    , fatal_in_flight_(std::exchange(other.fatal_in_flight_, false)) {}

VulkanDevice& VulkanDevice::operator=(VulkanDevice&& other) noexcept {
    if (this != &other) {
        release();
        device_ = std::exchange(other.device_, VK_NULL_HANDLE);
        physical_device_ = std::exchange(other.physical_device_, VK_NULL_HANDLE);
        graphics_queue_ = std::exchange(other.graphics_queue_, VK_NULL_HANDLE);
        present_queue_ = std::exchange(other.present_queue_, VK_NULL_HANDLE);
        compute_queue_ = std::exchange(other.compute_queue_, VK_NULL_HANDLE);
        transfer_queue_ = std::exchange(other.transfer_queue_, VK_NULL_HANDLE);
        graphics_family_ = other.graphics_family_;
        present_family_ = other.present_family_;
        compute_family_ = other.compute_family_;
        transfer_family_ = other.transfer_family_;
        graphics_and_present_shared_ = other.graphics_and_present_shared_;
        fatal_in_flight_ = std::exchange(other.fatal_in_flight_, false);
    }
    return *this;
}

void VulkanDevice::release() noexcept {
    if (device_ != VK_NULL_HANDLE && !fatal_in_flight_) {
        vkDestroyDevice(device_, nullptr);
    }
    device_ = VK_NULL_HANDLE;
    physical_device_ = VK_NULL_HANDLE;
    graphics_queue_ = VK_NULL_HANDLE;
    present_queue_ = VK_NULL_HANDLE;
    compute_queue_ = VK_NULL_HANDLE;
    transfer_queue_ = VK_NULL_HANDLE;
    fatal_in_flight_ = false;
}

VkDevice VulkanDevice::handle() const noexcept {
    return device_;
}

VkPhysicalDevice VulkanDevice::physicalDevice() const noexcept {
    return physical_device_;
}

VkQueue VulkanDevice::graphicsQueue() const noexcept {
    return graphics_queue_;
}

VkQueue VulkanDevice::presentQueue() const noexcept {
    return present_queue_;
}

VkQueue VulkanDevice::computeQueue() const noexcept {
    return compute_queue_;
}

VkQueue VulkanDevice::transferQueue() const noexcept {
    return transfer_queue_;
}

std::uint32_t VulkanDevice::graphicsQueueFamily() const noexcept {
    return graphics_family_;
}

std::uint32_t VulkanDevice::presentQueueFamily() const noexcept {
    return present_family_;
}

std::optional<std::uint32_t> VulkanDevice::computeQueueFamily() const noexcept {
    return compute_family_;
}

std::optional<std::uint32_t> VulkanDevice::transferQueueFamily() const noexcept {
    return transfer_family_;
}

bool VulkanDevice::graphicsAndPresentShared() const noexcept {
    return graphics_and_present_shared_;
}

void VulkanDevice::markSessionFatalInFlight() noexcept {
    fatal_in_flight_ = true;
}

bool VulkanDevice::isSessionFatalInFlight() const noexcept {
    return fatal_in_flight_;
}

} // namespace offroad::renderer
