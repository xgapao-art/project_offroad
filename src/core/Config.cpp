#include "Config.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <string_view>
#include <system_error>
#include <type_traits>

namespace offroad::core {

namespace {

bool readAbsoluteEnvPath(
    const char* name,
    std::filesystem::path& outPath,
    bool& outWasSet,
    std::string& outInvalidReason
) {
    outWasSet = false;
    const char* raw = std::getenv(name);
    if (!raw || raw[0] == '\0') {
        return false;
    }

    outWasSet = true;
    std::filesystem::path candidate(raw);
    if (!candidate.is_absolute()) {
        outInvalidReason = std::string(name) + " is not an absolute path: '" + raw + "'";
        return false;
    }

    outPath = candidate.lexically_normal();
    return true;
}

} // namespace

std::filesystem::path getUserConfigDirectory(std::string* error) {
    if (error) {
        error->clear();
    }

#if defined(_WIN32)
    std::filesystem::path appData;
    bool wasSet = false;
    std::string invalidReason;
    if (readAbsoluteEnvPath("APPDATA", appData, wasSet, invalidReason)) {
        return appData / "ProjectOffroad";
    }
    if (error) {
        *error = wasSet
            ? "Cannot determine user configuration directory: " + invalidReason + "."
            : "Cannot determine user configuration directory: APPDATA is not set.";
    }
    return {};
#elif defined(__APPLE__)
    std::filesystem::path home;
    bool wasSet = false;
    std::string invalidReason;
    if (readAbsoluteEnvPath("HOME", home, wasSet, invalidReason)) {
        return home / "Library" / "Application Support" / "ProjectOffroad";
    }
    if (error) {
        *error = wasSet
            ? "Cannot determine user configuration directory: " + invalidReason + "."
            : "Cannot determine user configuration directory: HOME is not set.";
    }
    return {};
#else
    std::filesystem::path xdgConfig;
    bool xdgSet = false;
    std::string xdgInvalid;
    if (readAbsoluteEnvPath("XDG_CONFIG_HOME", xdgConfig, xdgSet, xdgInvalid)) {
        return xdgConfig / "project_offroad";
    }
    if (xdgSet) {
        if (error) {
            *error = "Cannot determine user configuration directory: " + xdgInvalid + ".";
        }
        return {};
    }

    std::filesystem::path home;
    bool homeSet = false;
    std::string homeInvalid;
    if (readAbsoluteEnvPath("HOME", home, homeSet, homeInvalid)) {
        return home / ".config" / "project_offroad";
    }
    if (error) {
        *error = homeSet
            ? "Cannot determine user configuration directory: " + homeInvalid + "."
            : "Cannot determine user configuration directory: neither XDG_CONFIG_HOME nor HOME is set.";
    }
    return {};
#endif
}

const char* toString(GpuSelection selection) noexcept {
    switch (selection) {
        case GpuSelection::Automatic: return "automatic";
        case GpuSelection::Preferred: return "preferred";
        case GpuSelection::Manual: return "manual";
    }
    return "automatic";
}

namespace {

using json = nlohmann::json;

constexpr int kSupportedSchemaVersion = 1;
constexpr int kMinDisplayWidth = 640;
constexpr int kMaxDisplayWidth = 7680;
constexpr int kMinDisplayHeight = 480;
constexpr int kMaxDisplayHeight = 4320;
constexpr int kMinMonitorIndex = 0;
constexpr int kMaxMonitorIndex = 16;
constexpr int kMinMaxFps = 0;
constexpr int kMaxMaxFps = 1000;
constexpr int kMaxBackupAttempts = 10000;

bool isHexDigit(char c) noexcept {
    return std::isxdigit(static_cast<unsigned char>(c)) != 0;
}

bool isValidGpuUuid(std::string_view uuid) noexcept {
    if (uuid.empty()) {
        return true;
    }

    // Accept 32-char raw hex or standard 36-char hyphenated UUID (8-4-4-4-12).
    if (uuid.size() == 32) {
        return std::all_of(uuid.begin(), uuid.end(), isHexDigit);
    }

    if (uuid.size() == 36) {
        for (std::size_t i = 0; i < uuid.size(); ++i) {
            if (i == 8 || i == 13 || i == 18 || i == 23) {
                if (uuid[i] != '-') {
                    return false;
                }
            } else if (!isHexDigit(uuid[i])) {
                return false;
            }
        }
        return true;
    }

    return false;
}

json toJson(const AppConfig& config) {
    return {
        {"schema_version", config.schema_version},
        {"language", config.language},
        {"graphics", {
            {"gpu_selection", toString(config.graphics.gpu_selection)},
            {"preferred_gpu_uuid", config.graphics.preferred_gpu_uuid},
            {"vsync", config.graphics.vsync},
            {"validation_layers", config.graphics.validation_layers}
        }},
        {"display", {
            {"width", config.display.width},
            {"height", config.display.height},
            {"fullscreen", config.display.fullscreen},
            {"borderless", config.display.borderless},
            {"monitor", config.display.monitor}
        }},
        {"performance", {
            {"max_fps", config.performance.max_fps}
        }},
        {"audio", {
            {"master_volume", config.audio.master_volume},
            {"music_volume", config.audio.music_volume},
            {"effects_volume", config.audio.effects_volume}
        }}
    };
}

bool readJsonFile(
    const std::filesystem::path& path,
    json& output,
    std::string& error
) {
    std::error_code ec;
    if (std::filesystem::is_directory(path, ec)) {
        error = "Path is a directory: " + path.string();
        return false;
    }

    std::ifstream file(path);

    if (!file.is_open()) {
        error = "Cannot open file: " + path.string();
        return false;
    }

    try {
        file >> output;
    } catch (const json::exception& exception) {
        error = exception.what();
        return false;
    }

    if (!output.is_object()) {
        error = "Configuration root must be a JSON object.";
        return false;
    }

    return true;
}

const json* findObject(
    const json& root,
    const char* key,
    std::vector<std::string>& warnings
) {
    const auto it = root.find(key);

    if (it == root.end()) {
        return nullptr;
    }

    if (!it->is_object()) {
        warnings.emplace_back(
            std::string("Invalid configuration section '") + key + "': expected JSON object."
        );
        return nullptr;
    }

    return &(*it);
}

template<typename T>
bool readValue(
    const json* object,
    const char* key,
    T& target,
    std::vector<std::string>& warnings
) {
    if (!object) return false;

    const auto it = object->find(key);
    if (it == object->end()) return false;

    if constexpr (std::is_same_v<T, int>) {
        if (it->is_number_unsigned()) {
            const auto value = it->get<unsigned long long>();
            if (value <= static_cast<unsigned long long>(std::numeric_limits<int>::max())) {
                target = static_cast<int>(value);
                return true;
            }
        } else if (it->is_number_integer()) {
            const auto value = it->get<long long>();
            if (value >= std::numeric_limits<int>::min() &&
                value <= std::numeric_limits<int>::max()) {
                target = static_cast<int>(value);
                return true;
            }
        }
    } else if constexpr (std::is_same_v<T, float>) {
        if (it->is_number()) {
            const double value = it->get<double>();
            if (std::isfinite(value) &&
                std::abs(value) <= static_cast<double>(std::numeric_limits<float>::max())) {
                target = static_cast<float>(value);
                return true;
            }
        }
    } else if constexpr (std::is_same_v<T, bool>) {
        if (it->is_boolean()) {
            target = it->get<bool>();
            return true;
        }
    } else if constexpr (std::is_same_v<T, std::string>) {
        if (it->is_string()) {
            target = it->get<std::string>();
            return true;
        }
    }

    warnings.emplace_back(
        std::string("Invalid configuration value: ") + key
    );
    return false;
}

void readIntInRange(
    const json* object,
    const char* key,
    int& target,
    int minValue,
    int maxValue,
    std::vector<std::string>& warnings
) {
    int candidate = target;
    if (!readValue(object, key, candidate, warnings)) {
        return;
    }

    if (candidate < minValue || candidate > maxValue) {
        warnings.emplace_back(
            std::string("Configuration value '") + key + "' out of range [" +
            std::to_string(minValue) + ", " + std::to_string(maxValue) +
            "]; keeping " + std::to_string(target) + "."
        );
        return;
    }

    target = candidate;
}

void readVolume(
    const json* object,
    const char* key,
    float& target,
    std::vector<std::string>& warnings
) {
    float candidate = target;
    if (!readValue(object, key, candidate, warnings)) {
        return;
    }

    if (candidate < 0.0f || candidate > 1.0f) {
        target = std::clamp(candidate, 0.0f, 1.0f);
        warnings.emplace_back(
            std::string(key) + " clamped to range 0-1."
        );
        return;
    }

    target = candidate;
}

void parseConfig(
    const json& root,
    AppConfig& config,
    std::vector<std::string>& warnings
) {
    int schemaVersion = config.schema_version;
    if (readValue(&root, "schema_version", schemaVersion, warnings)) {
        if (schemaVersion != kSupportedSchemaVersion) {
            warnings.emplace_back(
                "Unsupported schema version " + std::to_string(schemaVersion) +
                "; using version " + std::to_string(kSupportedSchemaVersion) + "."
            );
            config.schema_version = kSupportedSchemaVersion;
        } else {
            config.schema_version = schemaVersion;
        }
    }

    const json* graphics = findObject(root, "graphics", warnings);
    const json* display = findObject(root, "display", warnings);
    const json* performance = findObject(root, "performance", warnings);
    const json* audio = findObject(root, "audio", warnings);

    if (graphics) {
        std::string selection;
        if (readValue(graphics, "gpu_selection", selection, warnings)) {
            if (selection == "automatic") {
                config.graphics.gpu_selection = GpuSelection::Automatic;
            } else if (selection == "preferred") {
                config.graphics.gpu_selection = GpuSelection::Preferred;
            } else if (selection == "manual") {
                config.graphics.gpu_selection = GpuSelection::Manual;
            } else {
                warnings.emplace_back(
                    "Unknown GPU selection mode '" + selection + "'; keeping " +
                    toString(config.graphics.gpu_selection) + "."
                );
            }
        }

        std::string uuid;
        if (readValue(graphics, "preferred_gpu_uuid", uuid, warnings)) {
            if (isValidGpuUuid(uuid)) {
                config.graphics.preferred_gpu_uuid = std::move(uuid);
            } else {
                warnings.emplace_back(
                    "Invalid preferred_gpu_uuid format; ignoring."
                );
            }
        }

        readValue(graphics, "vsync", config.graphics.vsync, warnings);
        readValue(graphics, "validation_layers",
                  config.graphics.validation_layers, warnings);
    }

    if (root.contains("language")) {
        std::string lang;
        if (readValue(&root, "language", lang, warnings) && !lang.empty()) {
            config.language = std::move(lang);
        }
    }

    if (display) {
        readIntInRange(display, "width", config.display.width,
                       kMinDisplayWidth, kMaxDisplayWidth, warnings);
        readIntInRange(display, "height", config.display.height,
                       kMinDisplayHeight, kMaxDisplayHeight, warnings);
        readValue(display, "fullscreen", config.display.fullscreen, warnings);
        readValue(display, "borderless", config.display.borderless, warnings);
        readIntInRange(display, "monitor", config.display.monitor,
                       kMinMonitorIndex, kMaxMonitorIndex, warnings);
    }

    if (performance) {
        readIntInRange(performance, "max_fps", config.performance.max_fps,
                       kMinMaxFps, kMaxMaxFps, warnings);
    }

    if (audio) {
        readVolume(audio, "master_volume", config.audio.master_volume, warnings);
        readVolume(audio, "music_volume", config.audio.music_volume, warnings);
        readVolume(audio, "effects_volume", config.audio.effects_volume, warnings);
    }

    if (config.graphics.gpu_selection == GpuSelection::Manual &&
        config.graphics.preferred_gpu_uuid.empty()) {
        config.graphics.gpu_selection = GpuSelection::Automatic;
        warnings.emplace_back(
            "Manual GPU selection requires a valid UUID; using automatic mode."
        );
    } else if (config.graphics.gpu_selection == GpuSelection::Preferred &&
               config.graphics.preferred_gpu_uuid.empty()) {
        config.graphics.gpu_selection = GpuSelection::Automatic;
        warnings.emplace_back(
            "Preferred GPU selection has no valid UUID; using automatic mode."
        );
    }
}

bool backupCorruptFile(
    const std::filesystem::path& path,
    std::string& error
) {
    std::filesystem::path backup = path;
    backup += ".corrupt";

    std::error_code ec;

    for (int index = 1; index <= kMaxBackupAttempts; ++index) {
        const auto status = std::filesystem::symlink_status(backup, ec);
        if (ec && ec != std::errc::no_such_file_or_directory) {
            error = "Cannot inspect backup path: " + ec.message();
            return false;
        }
        ec.clear();

        if (status.type() == std::filesystem::file_type::not_found) {
            break;
        }

        if (index == kMaxBackupAttempts) {
            error = "Too many corrupt configuration backups exist.";
            return false;
        }

        backup = path;
        backup += ".corrupt." + std::to_string(index);
    }

    std::filesystem::rename(path, backup, ec);

    if (ec) {
        error = "Cannot back up corrupt configuration: " + ec.message();
        return false;
    }

    return true;
}

} // namespace

ConfigLoadResult Config::load(
    const std::filesystem::path& default_config_path,
    const std::filesystem::path& user_config_path
) {
    ConfigLoadResult result;

    json defaults;
    std::string error;

    if (readJsonFile(default_config_path, defaults, error)) {
        parseConfig(defaults, result.config, result.warnings);
    } else {
        result.warnings.emplace_back(
            "Cannot load default configuration: " + error
        );
    }

    std::error_code ec;
    const bool userExists = std::filesystem::exists(user_config_path, ec);
    if (ec) {
        result.warnings.emplace_back(
            "Cannot access user configuration: " + ec.message()
        );
        return result;
    }

    if (!userExists) {
        std::string saveError;
        if (save(result.config, user_config_path, &saveError)) {
            result.user_config_created = true;
        } else {
            result.warnings.emplace_back(
                "Cannot create user configuration: " + saveError
            );
        }
        return result;
    }

    if (std::filesystem::is_directory(user_config_path, ec)) {
        result.warnings.emplace_back(
            "User configuration path is a directory: " + user_config_path.string()
        );
        return result;
    }

    json userJson;

    if (!readJsonFile(user_config_path, userJson, error)) {
        result.warnings.emplace_back(
            "Invalid user configuration: " + error
        );

        std::string backupError;
        if (backupCorruptFile(user_config_path, backupError)) {
            result.warnings.emplace_back("Corrupt configuration backed up.");
        } else {
            result.warnings.emplace_back(backupError);
        }

        std::string saveError;
        if (save(result.config, user_config_path, &saveError)) {
            result.user_config_created = true;
        } else {
            result.warnings.emplace_back(
                "Cannot recreate configuration: " + saveError
            );
        }
        return result;
    }

    parseConfig(userJson, result.config, result.warnings);
    return result;
}

bool Config::save(
    const AppConfig& config,
    const std::filesystem::path& user_config_path,
    std::string* error
) {
    if (user_config_path.empty()) {
        if (error) *error = "User configuration path is empty.";
        return false;
    }

    std::error_code ec;
    if (std::filesystem::is_directory(user_config_path, ec)) {
        if (error) *error = "User configuration path is a directory.";
        return false;
    }
    ec.clear();

    const auto parent = user_config_path.parent_path();

    if (!parent.empty()) {
        std::filesystem::create_directories(parent, ec);
        if (ec) {
            if (error) *error = ec.message();
            return false;
        }
    }

    auto temporaryPath = user_config_path;
    temporaryPath += ".tmp";

    try {
        std::ofstream file(temporaryPath, std::ios::trunc);

        if (!file.is_open()) {
            if (error) *error = "Cannot open temporary configuration file.";
            return false;
        }

        file << toJson(config).dump(4) << '\n';
        file.flush();

        if (!file.good()) {
            if (error) *error = "Failed writing configuration.";
            file.close();
            std::filesystem::remove(temporaryPath, ec);
            return false;
        }

        file.close();
        if (file.fail()) {
            if (error) *error = "Failed closing temporary configuration file.";
            std::filesystem::remove(temporaryPath, ec);
            return false;
        }

        std::filesystem::rename(temporaryPath, user_config_path, ec);

        if (ec) {
            if (error) *error = "Cannot replace configuration: " + ec.message();
            std::filesystem::remove(temporaryPath, ec);
            return false;
        }

        return true;
    } catch (const std::exception& exception) {
        if (error) *error = exception.what();
        std::filesystem::remove(temporaryPath, ec);
        return false;
    }
}

} // namespace offroad::core
