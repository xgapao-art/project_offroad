#include "core/Localization.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "CHECK failed at line " << line << ": " << expr << '\n';
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

struct TempDir {
    std::filesystem::path path;

    explicit TempDir(const char* name) {
        path = std::filesystem::temp_directory_path() /
               (std::string("project_offroad_loc_test_") + name);
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
        std::filesystem::create_directories(path, ec);
    }

    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

void writeFile(const std::filesystem::path& p, const std::string& content) {
    std::ofstream out(p);
    out << content;
}

void testValidLoadAndCzechStrings() {
    TempDir tmp("valid");
    writeFile(tmp.path / "en.json", R"({
        "menu.title": "Project Offroad",
        "menu.start": "Start",
        "menu.settings": "Settings",
        "menu.exit": "Exit",
        "only.in.en": "English Fallback"
    })");
    writeFile(tmp.path / "cs.json", R"({
        "menu.title": "Project Offroad",
        "menu.start": "Start",
        "menu.settings": "Nastavení",
        "menu.exit": "Konec"
    })");

    offroad::core::Localization loc;
    std::vector<std::string> warnings;
    CHECK(loc.load(tmp.path, "cs", &warnings));
    CHECK(warnings.empty());
    CHECK(loc.language() == "cs");
    CHECK(loc.tr("menu.settings") == "Nastavení");
    CHECK(std::string(loc.trC("menu.exit")) == "Konec");
    // Missing in cs.json -> falls back to en.json
    CHECK(loc.tr("only.in.en") == "English Fallback");
    CHECK(std::string(loc.trC("only.in.en")) == "English Fallback");
    // Missing everywhere -> returns raw key
    CHECK(loc.tr("missing.token.xyz") == "missing.token.xyz");
    CHECK(std::string(loc.trC("missing.token.xyz")) == "missing.token.xyz");
}

void testMissingActiveFallsBackToEnglish() {
    TempDir tmp("missing_active");
    writeFile(tmp.path / "en.json", R"({
        "menu.start": "Start",
        "settings.back": "Back"
    })");

    offroad::core::Localization loc;
    std::vector<std::string> warnings;
    CHECK(loc.load(tmp.path, "de", &warnings));
    CHECK(!warnings.empty());
    CHECK(loc.tr("menu.start") == "Start");
    CHECK(loc.tr("settings.back") == "Back");
    CHECK(loc.tr("unknown.key") == "unknown.key");
}

void testMalformedJsonAndMissingAll() {
    TempDir tmp("malformed");
    writeFile(tmp.path / "en.json", "{ not valid json");

    offroad::core::Localization loc;
    std::vector<std::string> warnings;
    CHECK(!loc.load(tmp.path, "en", &warnings));
    CHECK(!warnings.empty());
    CHECK(loc.tr("menu.start") == "menu.start");
}

} // namespace

int main() {
    testValidLoadAndCzechStrings();
    testMissingActiveFallsBackToEnglish();
    testMalformedJsonAndMissingAll();
    if (g_failures > 0) {
        std::cerr << g_failures << " localization test check(s) failed.\n";
        return 1;
    }
    std::cout << "Localization tests passed.\n";
    return 0;
}
