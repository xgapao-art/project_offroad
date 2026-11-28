#include "assets/AssetModel.hpp"

namespace offroad::assets {

std::array<float, 16> toLocalMatrix(const AssetTransform& transform) noexcept {
    if (const auto* mat = std::get_if<MatrixTransform>(&transform)) {
        return mat->matrix;
    }

    const auto& trs = std::get<TrsTransform>(transform);
    const float x = trs.rotation[0];
    const float y = trs.rotation[1];
    const float z = trs.rotation[2];
    const float w = trs.rotation[3];

    const float xx = x * x;
    const float yy = y * y;
    const float zz = z * z;
    const float xy = x * y;
    const float xz = x * z;
    const float yz = y * z;
    const float wx = w * x;
    const float wy = w * y;
    const float wz = w * z;

    const float r00 = 1.0f - 2.0f * (yy + zz);
    const float r01 = 2.0f * (xy + wz);
    const float r02 = 2.0f * (xz - wy);

    const float r10 = 2.0f * (xy - wz);
    const float r11 = 1.0f - 2.0f * (xx + zz);
    const float r12 = 2.0f * (yz + wx);

    const float r20 = 2.0f * (xz + wy);
    const float r21 = 2.0f * (yz - wx);
    const float r22 = 1.0f - 2.0f * (xx + yy);

    const float sx = trs.scale[0];
    const float sy = trs.scale[1];
    const float sz = trs.scale[2];

    // Column-major 4x4 matrix: M = T * R * S
    return {
        r00 * sx, r01 * sx, r02 * sx, 0.0f,
        r10 * sy, r11 * sy, r12 * sy, 0.0f,
        r20 * sz, r21 * sz, r22 * sz, 0.0f,
        trs.translation[0], trs.translation[1], trs.translation[2], 1.0f
    };
}

} // namespace offroad::assets
