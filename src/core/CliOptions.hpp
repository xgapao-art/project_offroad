#pragma once

#include "core/Config.hpp"

#include <filesystem>
#include <optional>
#include <string>

namespace offroad::core {

struct GpuSelectionOverride {
    bool specified = false;
    GpuSelection mode = GpuSelection::Automatic;
    std::optional<std::string> device_uuid;
};

struct CliParseResult {
    bool succeeded = false;
    bool help_requested = false;
    bool config_only = false;
    bool vehicle_host_visible = false;
    bool verify_buffer_readback = false;
    bool frame_pacing_diag = false;
    bool benchmark_mode = false;
    std::optional<std::filesystem::path> benchmark_out_path;
    bool benchmark_resolution_specified = false;
    int benchmark_width = 0;
    int benchmark_height = 0;
    GpuSelectionOverride gpu_override;
    std::optional<std::filesystem::path> asset_path;
    std::optional<std::string> vehicle_id;
    std::string error_message;
};

[[nodiscard]]
CliParseResult parseCliOptions(int argc, char const* const* argv);

[[nodiscard]]
std::string formatCliUsage(const char* programName);

} // namespace offroad::core
