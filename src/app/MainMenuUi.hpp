#pragma once

#include "core/Config.hpp"
#include "core/Localization.hpp"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

struct SDL_Window;
union SDL_Event;

namespace offroad::app {

enum class AppState {
    MainMenu,
    Paused,
    Settings,
    Playing
};

enum class MainMenuAction {
    None,
    Start,
    Continue,
    Restart,
    OpenSettings,
    ApplySettings,
    Back,
    Exit
};

struct GpuChoiceOption {
    std::string display_name;
    std::string uuid;
};

struct MainMenuVulkanInitInfo {
    SDL_Window* window = nullptr;
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    std::uint32_t graphics_queue_family = 0;
    VkQueue graphics_queue = VK_NULL_HANDLE;
    std::uint32_t min_image_count = 2;
    std::uint32_t image_count = 3;
    VkFormat color_format = VK_FORMAT_B8G8R8A8_UNORM;
    VkFormat depth_format = VK_FORMAT_D32_SFLOAT;
    std::filesystem::path fonts_dir;
};

class MainMenuUi {
public:
    MainMenuUi() = default;
    ~MainMenuUi();

    MainMenuUi(const MainMenuUi&) = delete;
    MainMenuUi& operator=(const MainMenuUi&) = delete;
    MainMenuUi(MainMenuUi&&) = delete;
    MainMenuUi& operator=(MainMenuUi&&) = delete;

    [[nodiscard]]
    bool init(const MainMenuVulkanInitInfo& info, std::string& error);

    void shutdown() noexcept;

    [[nodiscard]]
    bool isInitialized() const noexcept { return initialized_; }

    void processSdlEvent(const SDL_Event& event) noexcept;

    void setMinImageCount(std::uint32_t minImageCount) noexcept;

    void clearInputState() noexcept;

    void markPlaying() noexcept;

    void enterMenuState(AppState state) noexcept;

    /// Initializes the Settings draft copy and discovers available language files.
    void beginSettingsEdit(
        const offroad::core::AppConfig& currentConfig,
        const std::filesystem::path& langDir,
        const std::vector<GpuChoiceOption>& availableGpus = {},
        const std::string& activeGpuUuid = {}
    );

    [[nodiscard]]
    const offroad::core::AppConfig& draftConfig() const noexcept { return draft_config_; }

    void setSettingsFeedback(bool saved, bool restartRequired) noexcept;

    /// Builds the ImGui frame for MainMenu, Paused, or Settings and returns any triggered action.
    /// Does nothing and returns None when state == AppState::Playing.
    [[nodiscard]]
    MainMenuAction buildFrame(
        AppState state,
        const offroad::core::Localization& loc
    );

    /// Records the current ImGui draw data into the active dynamic rendering pass.
    void recordDrawData(VkCommandBuffer cmd) noexcept;

    [[nodiscard]]
    bool hasPendingDrawData() const noexcept { return has_draw_data_; }

private:
    void applyStyle() noexcept;
    void loadMenuFont(const std::filesystem::path& fontsDir);
    void discoverLanguages(const std::filesystem::path& langDir);
    void buildResolutionPresets(int currentW, int currentH);

    bool initialized_ = false;
    bool has_draw_data_ = false;
    VkDevice device_ = VK_NULL_HANDLE;
    VkDescriptorPool descriptor_pool_ = VK_NULL_HANDLE;

    int selected_index_ = 0;
    AppState prev_state_ = AppState::MainMenu;

    offroad::core::AppConfig draft_config_{};
    std::vector<std::string> available_languages_;
    std::vector<std::pair<int, int>> resolution_presets_;
    std::vector<GpuChoiceOption> available_gpus_;
    std::string active_gpu_uuid_;
    bool show_saved_feedback_ = false;
    bool show_restart_required_ = false;
};

} // namespace offroad::app
