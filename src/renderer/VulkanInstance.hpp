#pragma once

#include "core/Config.hpp"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

struct SDL_Window;

namespace offroad::renderer {

struct VulkanInstanceDiagnostics {
    std::uint32_t loader_version = 0;
    std::uint32_t requested_api_version = 0;
    std::uint32_t selected_api_version = 0;
    bool validation_requested = false;
    bool validation_enabled = false;
    bool sync_validation_enabled = false;
    bool debug_messenger_created = false;
    std::vector<std::string> enabled_extensions;
    std::vector<std::string> enabled_layers;
};

[[nodiscard]]
std::string formatVulkanVersion(std::uint32_t version);

class VulkanInstance {
public:
    [[nodiscard]]
    static std::optional<VulkanInstance> create(
        SDL_Window* window,
        const offroad::core::GraphicsConfig& config,
        std::string& error,
        std::vector<std::string>& warnings
    );

    ~VulkanInstance();

    VulkanInstance(const VulkanInstance&) = delete;
    VulkanInstance& operator=(const VulkanInstance&) = delete;

    VulkanInstance(VulkanInstance&& other) noexcept;
    VulkanInstance& operator=(VulkanInstance&& other) noexcept;

    [[nodiscard]]
    VkInstance handle() const noexcept;

    [[nodiscard]]
    const VulkanInstanceDiagnostics& diagnostics() const noexcept;

private:
    VulkanInstance(
        VkInstance instance,
        VkDebugUtilsMessengerEXT debug_messenger,
        VulkanInstanceDiagnostics diagnostics
    ) noexcept;

    void release() noexcept;

    VkInstance instance_ = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT debug_messenger_ = VK_NULL_HANDLE;
    VulkanInstanceDiagnostics diagnostics_;
};

} // namespace offroad::renderer
