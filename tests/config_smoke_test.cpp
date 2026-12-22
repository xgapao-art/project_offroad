#include "core/Config.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

using namespace offroad::core;

namespace {

int g_failures = 0;

void check(bool condition, const char* expr, const char* file, int line) {
    if (!condition) {
        std::cerr << file << ":" << line << ": Check failed: " << expr << '\n';
        ++g_failures;
    }
}

#define CHECK(expr) check(static_cast<bool>(expr), #expr, __FILE__, __LINE__)

struct TempDir {
    std::filesystem::path path;

    explicit TempDir(std::string_view name) {
        std::error_code ec;
        const auto base = std::filesystem::temp_directory_path(ec);
        path = base / ("project_offroad_test_" + std::string(name));
        std::filesystem::remove_all(path, ec);
        std::filesystem::create_directories(path, ec);
    }

    ~TempDir() {
        std::error_code ec;
        std::filesystem::permissions(
            path,
            std::filesystem::perms::owner_all,
            std::filesystem::perm_options::replace,
            ec
        );
        std::filesystem::remove_all(path, ec);
    }
};

bool hasWarningContaining(const ConfigLoadResult& result, std::string_view needle) {
    for (const auto& w : result.warnings) {
        if (w.find(needle) != std::string::npos) {
            return true;
        }
    }
    return false;
}

void writeTextFile(const std::filesystem::path& path, std::string_view content) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream file(path, std::ios::trunc);
    file << content;
}

void testFirstRunInitialization(const std::filesystem::path& defaults) {
    TempDir tmp("first_run");
    const auto user = tmp.path / "nested" / "settings.json";

    const auto result = Config::load(defaults, user);

    CHECK(result.user_config_created);
    CHECK(result.warnings.empty());
    CHECK(std::filesystem::exists(user));
    CHECK(result.config.schema_version == 1);
    CHECK(result.config.graphics.gpu_selection == GpuSelection::Automatic);
    CHECK(result.config.graphics.preferred_gpu_uuid.empty());
    CHECK(result.config.graphics.vsync == true);
    CHECK(result.config.graphics.validation_layers == false);
    CHECK(result.config.display.width == 1600);
    CHECK(result.config.display.height == 900);
    CHECK(result.config.display.fullscreen == false);
    CHECK(result.config.display.borderless == false);
    CHECK(result.config.display.monitor == 0);
    CHECK(result.config.performance.max_fps == 0);
    CHECK(result.config.audio.master_volume == 1.0f);
    CHECK(result.config.audio.music_volume == 0.8f);
    CHECK(result.config.audio.effects_volume == 1.0f);
}

void testSaveAndReload(const std::filesystem::path& defaults) {
    TempDir tmp("save_reload");
    const auto user = tmp.path / "settings.json";

    auto first = Config::load(defaults, user);
    CHECK(first.user_config_created);

    first.config.graphics.gpu_selection = GpuSelection::Preferred;
    first.config.graphics.preferred_gpu_uuid = "12345678-1234-1234-1234-123456789abc";
    first.config.graphics.vsync = false;
    first.config.display.width = 2560;
    first.config.display.height = 1440;
    first.config.display.fullscreen = true;
    first.config.display.monitor = 1;
    first.config.performance.max_fps = 144;
    first.config.audio.master_volume = 0.5f;

    std::string error;
    CHECK(Config::save(first.config, user, &error));
    CHECK(error.empty());

    const auto second = Config::load(defaults, user);
    CHECK(!second.user_config_created);
    CHECK(second.warnings.empty());
    CHECK(second.config.graphics.gpu_selection == GpuSelection::Preferred);
    CHECK(second.config.graphics.preferred_gpu_uuid == "12345678-1234-1234-1234-123456789abc");
    CHECK(second.config.graphics.vsync == false);
    CHECK(second.config.display.width == 2560);
    CHECK(second.config.display.height == 1440);
    CHECK(second.config.display.fullscreen == true);
    CHECK(second.config.display.monitor == 1);
    CHECK(second.config.performance.max_fps == 144);
    CHECK(second.config.audio.master_volume == 0.5f);
}

void testMissingKeys(const std::filesystem::path& defaults) {
    TempDir tmp("missing_keys");
    const auto user = tmp.path / "settings.json";

    writeTextFile(user, R"({
        "display": {
            "width": 1920
        }
    })");

    const auto result = Config::load(defaults, user);
    CHECK(!result.user_config_created);
    CHECK(result.warnings.empty());
    CHECK(result.config.display.width == 1920);
    CHECK(result.config.display.height == 900);
    CHECK(result.config.graphics.vsync == true);
    CHECK(result.config.audio.music_volume == 0.8f);
}

void testInvalidJsonTypes(const std::filesystem::path& defaults) {
    TempDir tmp("invalid_types");
    const auto user = tmp.path / "settings.json";

    writeTextFile(user, R"({
        "schema_version": "one",
        "graphics": "not_an_object",
        "display": {
            "width": "1920",
            "height": 1080,
            "fullscreen": "yes",
            "monitor": 18446744073709551615
        },
        "performance": {
            "max_fps": 120.5
        },
        "audio": {
            "master_volume": "loud",
            "music_volume": 0.4
        }
    })");

    const auto result = Config::load(defaults, user);
    CHECK(!result.user_config_created);
    CHECK(hasWarningContaining(result, "schema_version"));
    CHECK(hasWarningContaining(result, "graphics"));
    CHECK(hasWarningContaining(result, "width"));
    CHECK(hasWarningContaining(result, "fullscreen"));
    CHECK(hasWarningContaining(result, "monitor"));
    CHECK(hasWarningContaining(result, "max_fps"));
    CHECK(hasWarningContaining(result, "master_volume"));

    // Valid values in the same file must still be preserved.
    CHECK(result.config.display.height == 1080);
    CHECK(result.config.audio.music_volume == 0.4f);

    // Invalid values must retain defaults.
    CHECK(result.config.schema_version == 1);
    CHECK(result.config.display.width == 1600);
    CHECK(result.config.display.fullscreen == false);
    CHECK(result.config.display.monitor == 0);
    CHECK(result.config.performance.max_fps == 0);
    CHECK(result.config.audio.master_volume == 1.0f);
}

void testOutOfRangeValues(const std::filesystem::path& defaults) {
    TempDir tmp("out_of_range");
    const auto user = tmp.path / "settings.json";

    writeTextFile(user, R"({
        "schema_version": 99,
        "display": {
            "width": 100,
            "height": 99999,
            "monitor": -2
        },
        "performance": {
            "max_fps": 5000
        },
        "audio": {
            "master_volume": 2.5,
            "music_volume": -0.5,
            "effects_volume": 0.6
        }
    })");

    const auto result = Config::load(defaults, user);
    CHECK(hasWarningContaining(result, "Unsupported schema version"));
    CHECK(hasWarningContaining(result, "width"));
    CHECK(hasWarningContaining(result, "height"));
    CHECK(hasWarningContaining(result, "monitor"));
    CHECK(hasWarningContaining(result, "max_fps"));
    CHECK(hasWarningContaining(result, "master_volume"));
    CHECK(hasWarningContaining(result, "music_volume"));

    CHECK(result.config.schema_version == 1);
    CHECK(result.config.display.width == 1600);
    CHECK(result.config.display.height == 900);
    CHECK(result.config.display.monitor == 0);
    CHECK(result.config.performance.max_fps == 0);
    CHECK(result.config.audio.master_volume == 1.0f);
    CHECK(result.config.audio.music_volume == 0.0f);
    CHECK(result.config.audio.effects_volume == 0.6f);
}

void testInvalidGpuSelection(const std::filesystem::path& defaults) {
    TempDir tmp("invalid_gpu");
    const auto user = tmp.path / "settings.json";

    // Unknown mode
    writeTextFile(user, R"({
        "graphics": {
            "gpu_selection": "turbo_mode"
        }
    })");
    auto r1 = Config::load(defaults, user);
    CHECK(hasWarningContaining(r1, "Unknown GPU selection mode"));
    CHECK(r1.config.graphics.gpu_selection == GpuSelection::Automatic);

    // Manual without UUID
    writeTextFile(user, R"({
        "graphics": {
            "gpu_selection": "manual",
            "preferred_gpu_uuid": ""
        }
    })");
    auto r2 = Config::load(defaults, user);
    CHECK(hasWarningContaining(r2, "Manual GPU selection requires"));
    CHECK(r2.config.graphics.gpu_selection == GpuSelection::Automatic);

    // Manual with invalid UUID (GPU name instead of UUID)
    writeTextFile(user, R"({
        "graphics": {
            "gpu_selection": "manual",
            "preferred_gpu_uuid": "NVIDIA GeForce RTX 4060"
        }
    })");
    auto r3 = Config::load(defaults, user);
    CHECK(hasWarningContaining(r3, "Invalid preferred_gpu_uuid"));
    CHECK(r3.config.graphics.gpu_selection == GpuSelection::Automatic);
    CHECK(r3.config.graphics.preferred_gpu_uuid.empty());
}

void testMalformedBackupAndCollision(const std::filesystem::path& defaults) {
    TempDir tmp("malformed_backup");
    const auto user = tmp.path / "settings.json";

    writeTextFile(user, "{ invalid json");
    const auto first = Config::load(defaults, user);
    CHECK(first.user_config_created);
    CHECK(first.config.display.width == 1600);
    CHECK(hasWarningContaining(first, "backed up"));
    CHECK(std::filesystem::exists(user.string() + ".corrupt"));

    // Second corruption must not overwrite .corrupt; it must create .corrupt.1
    writeTextFile(user, "[]");
    const auto second = Config::load(defaults, user);
    CHECK(second.user_config_created);
    CHECK(std::filesystem::exists(user.string() + ".corrupt"));
    CHECK(std::filesystem::exists(user.string() + ".corrupt.1"));
}

void testMissingDefaultConfig() {
    TempDir tmp("missing_default");
    const auto missingDefaults = tmp.path / "nonexistent_default.json";
    const auto user = tmp.path / "settings.json";

    const auto result = Config::load(missingDefaults, user);
    CHECK(hasWarningContaining(result, "Cannot load default configuration"));
    CHECK(result.user_config_created);
    CHECK(result.config.display.width == 1600);
    CHECK(result.config.display.height == 900);
}

void testFilesystemFailures(const std::filesystem::path& defaults) {
    TempDir tmp("fs_failures");

    // Empty save path
    std::string error;
    AppConfig cfg;
    CHECK(!Config::save(cfg, "", &error));
    CHECK(!error.empty());

    // User path is a directory
    const auto dirAsFile = tmp.path / "dir_as_config";
    std::filesystem::create_directories(dirAsFile);
    const auto dirLoad = Config::load(defaults, dirAsFile);
    CHECK(hasWarningContaining(dirLoad, "directory"));
    CHECK(!Config::save(cfg, dirAsFile, &error));

    // Parent path is a regular file (cannot create directory)
    const auto fileAsParent = tmp.path / "regular_file";
    writeTextFile(fileAsParent, "x");
    const auto impossibleUser = fileAsParent / "settings.json";
    const auto failLoad = Config::load(defaults, impossibleUser);
    CHECK(!failLoad.user_config_created);
    CHECK(!failLoad.warnings.empty());
}

void setEnvVar(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

void unsetEnvVar(const char* name) {
#if defined(_WIN32)
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

void testUserConfigDirectory() {
    struct EnvGuard {
        std::string name;
        bool had_value = false;
        std::string old_value;

        explicit EnvGuard(const char* envName) : name(envName) {
            if (const char* val = std::getenv(envName)) {
                had_value = true;
                old_value = val;
            }
        }

        ~EnvGuard() {
            if (had_value) {
                setEnvVar(name.c_str(), old_value.c_str());
            } else {
                unsetEnvVar(name.c_str());
            }
        }
    };

    std::string error;
#if defined(_WIN32)
    EnvGuard appDataGuard("APPDATA");

    // 1. Absolute APPDATA returns APPDATA\ProjectOffroad
    setEnvVar("APPDATA", "C:\\Temp\\offroad_appdata");
    CHECK(getUserConfigDirectory(&error) == std::filesystem::path("C:\\Temp\\offroad_appdata") / "ProjectOffroad");
    CHECK(error.empty());

    // 2. Relative APPDATA is rejected safely
    setEnvVar("APPDATA", "relative\\appdata");
    CHECK(getUserConfigDirectory(&error).empty());
    CHECK(!error.empty());

    // 3. Unset/empty APPDATA returns empty path and clear error
    unsetEnvVar("APPDATA");
    CHECK(getUserConfigDirectory(&error).empty());
    CHECK(!error.empty());
#else
    EnvGuard xdgGuard("XDG_CONFIG_HOME");
    EnvGuard homeGuard("HOME");

    // 1. XDG_CONFIG_HOME takes precedence
    setEnvVar("XDG_CONFIG_HOME", "/tmp/offroad_xdg");
    setEnvVar("HOME", "/tmp/offroad_home");
    CHECK(getUserConfigDirectory(&error) == std::filesystem::path("/tmp/offroad_xdg/project_offroad"));
    CHECK(error.empty());

    // 2. Empty XDG_CONFIG_HOME falls back to HOME/.config/project_offroad
    setEnvVar("XDG_CONFIG_HOME", "");
    CHECK(getUserConfigDirectory(&error) == std::filesystem::path("/tmp/offroad_home/.config/project_offroad"));
    CHECK(error.empty());

    // 3. Unset XDG_CONFIG_HOME falls back to HOME/.config/project_offroad
    unsetEnvVar("XDG_CONFIG_HOME");
    CHECK(getUserConfigDirectory(&error) == std::filesystem::path("/tmp/offroad_home/.config/project_offroad"));
    CHECK(error.empty());

    // 4. Relative XDG_CONFIG_HOME is rejected safely
    setEnvVar("XDG_CONFIG_HOME", "relative/xdg");
    CHECK(getUserConfigDirectory(&error).empty());
    CHECK(!error.empty());

    // 5. Relative HOME with unset XDG_CONFIG_HOME is rejected safely
    unsetEnvVar("XDG_CONFIG_HOME");
    setEnvVar("HOME", "relative/home");
    CHECK(getUserConfigDirectory(&error).empty());
    CHECK(!error.empty());

    // 6. Both unset returns empty path and clear error
    unsetEnvVar("XDG_CONFIG_HOME");
    unsetEnvVar("HOME");
    CHECK(getUserConfigDirectory(&error).empty());
    CHECK(!error.empty());
#endif
}

struct TestCase {
    const char* name;
    void (*fn)(const std::filesystem::path&);
};

} // namespace

int main(int argc, char** argv) {
    std::filesystem::path defaults = "config/default_settings.json";
    std::string filter;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--default-config" && i + 1 < argc) {
            defaults = argv[++i];
        } else {
            filter = std::string(arg);
        }
    }

    const std::vector<TestCase> tests = {
        {"first_run", testFirstRunInitialization},
        {"save_reload", testSaveAndReload},
        {"missing_keys", testMissingKeys},
        {"invalid_types", testInvalidJsonTypes},
        {"out_of_range", testOutOfRangeValues},
        {"invalid_gpu", testInvalidGpuSelection},
        {"malformed_backup", testMalformedBackupAndCollision},
        {"missing_default", [](const std::filesystem::path&) { testMissingDefaultConfig(); }},
        {"filesystem_failures", testFilesystemFailures},
        {"user_config_dir", [](const std::filesystem::path&) { testUserConfigDirectory(); }},
    };

    int ran = 0;
    for (const auto& tc : tests) {
        if (!filter.empty() && filter != tc.name) {
            continue;
        }
        ++ran;
        tc.fn(defaults);
    }

    if (ran == 0) {
        std::cerr << "Unknown test case: " << filter << '\n';
        return 1;
    }

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "All configuration tests passed (" << ran << " suite(s)).\n";
    return 0;
}
