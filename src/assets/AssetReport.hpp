#pragma once

#include "assets/AssetModel.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace offroad::assets {

struct AssetReportOptions {
    std::size_t max_hierarchy_nodes = 128;
};

[[nodiscard]]
std::vector<std::string> collectAssetDiagnostics(const Asset& asset);

[[nodiscard]]
std::string formatAssetReport(
    const Asset& asset,
    const AssetReportOptions& options = {}
);

} // namespace offroad::assets
