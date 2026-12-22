#include "core/Localization.hpp"

#include <nlohmann/json.hpp>

#include <fstream>
#include <system_error>

namespace offroad::core {

namespace {

using json = nlohmann::json;

bool loadStringTableFromJson(
    const std::filesystem::path& path,
    std::unordered_map<std::string, std::string>& outTable,
    std::string& error
) {
    outTable.clear();
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec) {
        error = "Localization file not found: " + path.string();
        return false;
    }
    if (std::filesystem::is_directory(path, ec) || ec) {
        error = "Localization path is a directory: " + path.string();
        return false;
    }

    std::ifstream file(path);
    if (!file.is_open()) {
        error = "Failed to open localization file: " + path.string();
        return false;
    }

    json parsed;
    try {
        file >> parsed;
    } catch (const json::parse_error& ex) {
        error = std::string("Malformed localization JSON in ") + path.string() + ": " + ex.what();
        return false;
    }

    if (!parsed.is_object()) {
        error = "Localization JSON root must be an object: " + path.string();
        return false;
    }

    auto flatten = [&](auto& self, const json& obj, const std::string& prefix) -> void {
        for (const auto& [k, v] : obj.items()) {
            const std::string fullKey = prefix.empty() ? k : (prefix + "." + k);
            if (v.is_string()) {
                outTable[fullKey] = v.get<std::string>();
            } else if (v.is_object()) {
                self(self, v, fullKey);
            }
        }
    };
    flatten(flatten, parsed, "");
    error.clear();
    return true;
}

} // namespace

bool Localization::load(
    const std::filesystem::path& lang_dir,
    std::string_view language_code,
    std::vector<std::string>* warnings
) {
    language_ = language_code.empty() ? std::string("en") : std::string(language_code);
    const std::filesystem::path fallbackPath = lang_dir / "en.json";
    const std::filesystem::path activePath = lang_dir / (language_ + ".json");
    return loadFiles(activePath, fallbackPath, warnings);
}

bool Localization::loadFiles(
    const std::filesystem::path& active_path,
    const std::filesystem::path& fallback_path,
    std::vector<std::string>* warnings
) {
    active_.clear();
    fallback_.clear();

    std::string fbErr;
    const bool fbOk = loadStringTableFromJson(fallback_path, fallback_, fbErr);
    if (!fbOk && warnings != nullptr) {
        warnings->push_back(fbErr);
    }

    if (active_path == fallback_path) {
        active_ = fallback_;
        return fbOk;
    }

    std::string actErr;
    const bool actOk = loadStringTableFromJson(active_path, active_, actErr);
    if (!actOk && warnings != nullptr) {
        warnings->push_back(actErr);
    }

    return actOk || fbOk;
}

std::string_view Localization::tr(std::string_view key) const noexcept {
    const std::string lookup(key);
    if (const auto it = active_.find(lookup); it != active_.end()) {
        return it->second;
    }
    if (const auto it = fallback_.find(lookup); it != fallback_.end()) {
        return it->second;
    }
    return key;
}

const char* Localization::trC(const char* key) const noexcept {
    if (key == nullptr) {
        return "";
    }
    const std::string lookup(key);
    if (const auto it = active_.find(lookup); it != active_.end()) {
        return it->second.c_str();
    }
    if (const auto it = fallback_.find(lookup); it != fallback_.end()) {
        return it->second.c_str();
    }
    return key;
}

} // namespace offroad::core
