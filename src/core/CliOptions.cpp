#include "core/CliOptions.hpp"

#include <algorithm>
#include <cctype>
#include <string_view>

namespace offroad::core {

namespace {

bool isHexDigit(char ch) noexcept {
    return std::isxdigit(static_cast<unsigned char>(ch)) != 0;
}

bool isValidNonZeroUuid(std::string_view uuid) noexcept {
    std::string hex;
    hex.reserve(32);

    if (uuid.size() == 32) {
        for (char ch : uuid) {
            if (!isHexDigit(ch)) {
                return false;
            }
            hex.push_back(ch);
        }
    } else if (uuid.size() == 36) {
        for (std::size_t i = 0; i < uuid.size(); ++i) {
            const char ch = uuid[i];
            if (i == 8 || i == 13 || i == 18 || i == 23) {
                if (ch != '-') {
                    return false;
                }
            } else {
                if (!isHexDigit(ch)) {
                    return false;
                }
                hex.push_back(ch);
            }
        }
    } else {
        return false;
    }

    return std::any_of(hex.begin(), hex.end(), [](char ch) {
        return ch != '0';
    });
}

} // namespace

CliParseResult parseCliOptions(int argc, char const* const* argv) {
    CliParseResult result;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);

        if (arg == "--help" || arg == "-h") {
            result.help_requested = true;
            result.succeeded = true;
            return result;
        }

        if (arg == "--config-only") {
            result.config_only = true;
            continue;
        }

        if (arg == "--vehicle-host-visible") {
            result.vehicle_host_visible = true;
            continue;
        }

        if (arg == "--verify-buffer-readback") {
            result.verify_buffer_readback = true;
            continue;
        }

        if (arg == "--frame-pacing-diag") {
            result.frame_pacing_diag = true;
            continue;
        }

        if (arg == "--benchmark") {
            result.benchmark_mode = true;
            continue;
        }

        if (arg == "--benchmark-out" || arg.rfind("--benchmark-out=", 0) == 0) {
            if (result.benchmark_out_path.has_value()) {
                result.error_message = "Duplicate --benchmark-out option.";
                return result;
            }
            std::string_view value;
            if (arg.rfind("--benchmark-out=", 0) == 0) {
                value = arg.substr(16);
            } else {
                if (i + 1 >= argc) {
                    result.error_message = "Missing value for --benchmark-out option.";
                    return result;
                }
                value = argv[++i];
            }
            if (value.empty()) {
                result.error_message = "Empty path for --benchmark-out option.";
                return result;
            }
            result.benchmark_out_path = std::filesystem::path(value);
            continue;
        }

        if (arg == "--benchmark-resolution" || arg.rfind("--benchmark-resolution=", 0) == 0) {
            std::string_view value;
            if (arg.rfind("--benchmark-resolution=", 0) == 0) {
                value = arg.substr(23);
            } else {
                if (i + 1 >= argc) {
                    result.error_message = "Missing value for --benchmark-resolution option (expected WxH).";
                    return result;
                }
                value = argv[++i];
            }
            const std::size_t sep = value.find_first_of("xX");
            if (sep == std::string_view::npos || sep == 0 || sep + 1 >= value.size()) {
                result.error_message =
                    "Invalid --benchmark-resolution value '" + std::string(value) + "' (expected WxH, e.g. 1280x720).";
                return result;
            }
            auto parsePositiveInt = [](std::string_view sv, int& out) noexcept -> bool {
                if (sv.empty() || sv.size() > 5) return false;
                int v = 0;
                for (char ch : sv) {
                    if (ch < '0' || ch > '9') return false;
                    v = v * 10 + (ch - '0');
                }
                out = v;
                return true;
            };
            int w = 0;
            int h = 0;
            if (!parsePositiveInt(value.substr(0, sep), w) ||
                !parsePositiveInt(value.substr(sep + 1), h) ||
                w < 320 || w > 7680 || h < 240 || h > 4320) {
                result.error_message =
                    "Out-of-range --benchmark-resolution value '" + std::string(value) + "' (expected 320x240..7680x4320).";
                return result;
            }
            result.benchmark_resolution_specified = true;
            result.benchmark_width = w;
            result.benchmark_height = h;
            continue;
        }

        if (arg == "--gpu") {
            if (result.gpu_override.specified) {
                result.error_message = "Duplicate --gpu option.";
                return result;
            }
            if (i + 1 >= argc) {
                result.error_message =
                    "Missing value for --gpu option (expected 'auto' or a valid GPU UUID).";
                return result;
            }

            const std::string_view value(argv[++i]);
            if (value == "auto") {
                result.gpu_override.specified = true;
                result.gpu_override.mode = GpuSelection::Automatic;
                result.gpu_override.device_uuid.reset();
                continue;
            }

            if (!isValidNonZeroUuid(value)) {
                result.error_message =
                    "Invalid --gpu value '" + std::string(value) +
                    "': expected 'auto' or a valid non-zero GPU UUID.";
                return result;
            }

            result.gpu_override.specified = true;
            result.gpu_override.mode = GpuSelection::Manual;
            result.gpu_override.device_uuid = std::string(value);
            continue;
        }

        if (arg == "--asset") {
            if (result.asset_path.has_value()) {
                result.error_message = "Duplicate --asset option.";
                return result;
            }
            if (i + 1 >= argc) {
                result.error_message = "Missing value for --asset option.";
                return result;
            }
            const std::string_view value(argv[++i]);
            if (value.empty()) {
                result.error_message = "Empty path for --asset option.";
                return result;
            }
            result.asset_path = std::filesystem::path(value);
            continue;
        }

        if (arg == "--vehicle" || arg.rfind("--vehicle=", 0) == 0) {
            if (result.vehicle_id.has_value()) {
                result.error_message = "Duplicate --vehicle option.";
                return result;
            }
            std::string_view value;
            if (arg.rfind("--vehicle=", 0) == 0) {
                value = arg.substr(10);
            } else {
                if (i + 1 >= argc) {
                    result.error_message = "Missing value for --vehicle option.";
                    return result;
                }
                value = argv[++i];
            }
            if (value.empty()) {
                result.error_message = "Empty value for --vehicle option.";
                return result;
            }
            result.vehicle_id = std::string(value);
            continue;
        }

        result.error_message =
            "Unknown command-line argument: '" + std::string(arg) +
            "' (use --help for usage).";
        return result;
    }

    result.succeeded = true;
    return result;
}

std::string formatCliUsage(const char* programName) {
    const std::string prog = (programName && programName[0] != '\0')
        ? std::string(programName)
        : "project_offroad";

    return "Usage: " + prog + " [options]\n"
           "\n"
           "Options:\n"
           "  --gpu auto      Force automatic GPU selection for this run\n"
           "  --gpu <UUID>    Explicitly select the GPU matching <UUID> for this run\n"
           "  --asset <path>              Load a specific GLB asset file instead of the default\n"
           "  --vehicle <id>              Select initial vehicle (defender90, kirovets_k700, mt_lb)\n"
           "  --config-only               Load configuration and exit without creating a window\n"
           "  --vehicle-host-visible      Diagnostic: allocate vehicle buffers as HOST_VISIBLE | HOST_COHERENT\n"
           "  --verify-buffer-readback    Diagnostic: read back GPU buffers and compare byte-for-byte\n"
           "  --frame-pacing-diag         Diagnostic: enable per-second frame pacing and Vulkan timing summary\n"
           "  --benchmark                 Run deterministic 8-phase scripted benchmark and exit\n"
           "  --benchmark-out=<path.json> Write JSON benchmark report to <path.json>\n"
           "  --benchmark-resolution=WxH  Run benchmark in windowed WxH mode (default: fullscreen)\n"
           "  --help, -h                  Display this help message and exit\n";
}

} // namespace offroad::core
