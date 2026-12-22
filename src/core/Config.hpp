#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace offroad::core {

enum class GpuSelection {
    Automatic,
    Preferred,
    Manual
};

[[nodiscard]]
const char* toString(GpuSelection selection) noexcept;

struct GraphicsConfig {
    GpuSelection gpu_selection = GpuSelection::Automatic;
    std::string preferred_gpu_uuid;
    bool vsync = true;
    bool validation_layers = false;
};

struct DisplayConfig {
    int width = 1600;
    int height = 900;
    bool fullscreen = false;
    bool borderless = false;
    int monitor = 0;
};

struct PerformanceConfig {
    int max_fps = 0;
};

struct AudioConfig {
    float master_volume = 1.0f;
    float music_volume = 0.8f;
    float effects_volume = 1.0f;
};

struct AppConfig {
    int schema_version = 1;
    std::string language = "en";

    GraphicsConfig graphics;
    DisplayConfig display;
    PerformanceConfig performance;
    AudioConfig audio;
};

struct ConfigLoadResult {
    AppConfig config;
    std::vector<std::string> warnings;
    bool user_config_created = false;
};

[[nodiscard]]
std::filesystem::path getUserConfigDirectory(std::string* error = nullptr);

class Config {
public:
    [[nodiscard]]
    static ConfigLoadResult load(
        const std::filesystem::path& default_config_path,
        const std::filesystem::path& user_config_path
    );

    [[nodiscard]]
    static bool save(
        const AppConfig& config,
        const std::filesystem::path& user_config_path,
        std::string* error = nullptr
    );
};

} // namespace offroad::core
