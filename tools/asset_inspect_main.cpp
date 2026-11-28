#include "assets/AssetReport.hpp"
#include "assets/GlbLoader.hpp"

#include <iostream>
#include <string>
#include <string_view>

namespace {

void printUsage(std::ostream& out, const char* programName) {
    const std::string_view exe = (programName && programName[0] != '\0')
        ? std::string_view(programName)
        : std::string_view("offroad_asset_inspect");
    out << "Usage: " << exe << " <path-to-asset.glb>\n"
        << "       " << exe << " --help | -h\n";
}

} // namespace

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Error: missing asset path.\n";
        printUsage(std::cerr, argc > 0 ? argv[0] : nullptr);
        return 1;
    }

    if (argc == 2) {
        const std::string_view arg(argv[1]);
        if (arg == "--help" || arg == "-h") {
            printUsage(std::cout, argv[0]);
            return 0;
        }
        if (!arg.empty() && arg[0] == '-') {
            std::cerr << "Error: unknown option '" << arg << "'.\n";
            printUsage(std::cerr, argv[0]);
            return 1;
        }
    } else {
        std::cerr << "Error: expected exactly one asset path.\n";
        printUsage(std::cerr, argv[0]);
        return 1;
    }

    std::string error;
    const auto asset = offroad::assets::loadAssetFromFile(argv[1], error);
    if (!asset) {
        std::cerr << "Error loading asset: " << error << '\n';
        return 1;
    }

    std::cout << offroad::assets::formatAssetReport(*asset);
    return 0;
}
