#pragma once

#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace offroad::core {

class Localization {
public:
    Localization() = default;

    /// Loads the active language file and the English fallback file.
    /// Missing files or malformed JSON append warnings and leave valid tables usable.
    bool load(
        const std::filesystem::path& lang_dir,
        std::string_view language_code,
        std::vector<std::string>* warnings = nullptr
    );

    /// Loads explicit active and fallback JSON paths (useful for unit tests).
    bool loadFiles(
        const std::filesystem::path& active_path,
        const std::filesystem::path& fallback_path,
        std::vector<std::string>* warnings = nullptr
    );

    /// Lookup order: active language -> English fallback -> raw key.
    [[nodiscard]]
    std::string_view tr(std::string_view key) const noexcept;

    /// Null-terminated lookup order for C UI APIs (ImGui):
    /// active language -> English fallback -> raw key pointer.
    [[nodiscard]]
    const char* trC(const char* key) const noexcept;

    [[nodiscard]]
    const std::string& language() const noexcept { return language_; }

    [[nodiscard]]
    std::size_t activeEntryCount() const noexcept { return active_.size(); }

    [[nodiscard]]
    std::size_t fallbackEntryCount() const noexcept { return fallback_.size(); }

private:
    std::string language_ = "en";
    std::unordered_map<std::string, std::string> active_;
    std::unordered_map<std::string, std::string> fallback_;
};

} // namespace offroad::core
