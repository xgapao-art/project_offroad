#include "renderer/MaterialTextureManager.hpp"
#include "renderer/MeshGpuUploader.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

int gFailures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << '\n';
        ++gFailures;
    }
}

void testMipLevelCount() {
    check(offroad::renderer::computeMipLevelCount(0u, 0u) == 1u, "0x0 -> 1 mip");
    check(offroad::renderer::computeMipLevelCount(1u, 1u) == 1u, "1x1 -> 1 mip");
    check(offroad::renderer::computeMipLevelCount(2u, 2u) == 2u, "2x2 -> 2 mips");
    check(offroad::renderer::computeMipLevelCount(512u, 512u) == 10u, "512x512 -> 10 mips");
    check(offroad::renderer::computeMipLevelCount(1024u, 256u) == 11u, "1024x256 -> 11 mips");
}

void testPackPbrFlags() {
    const std::uint32_t fAll = offroad::renderer::packPbrFlags(1.0f, 0.5f, true, true, true);
    check((fAll & 0x20u) != 0u, "hasPbrFactors bit set");
    check((fAll & 0x4u) != 0u, "hasBaseTex bit set");
    check((fAll & 0x8u) != 0u, "hasMrTex bit set");
    check((fAll & 0x10u) != 0u, "hasNormTex bit set");
    check(((fAll >> 8u) & 0xFFu) == 255u, "roughness 1.0 -> 255");
    check(((fAll >> 16u) & 0xFFu) == 128u, "metallic 0.5 -> 128");

    const std::uint32_t fClamp = offroad::renderer::packPbrFlags(-1.0f, 2.5f, false, false, false);
    check((fClamp & (0x4u | 0x8u | 0x10u)) == 0u, "texture presence bits clear");
    check(((fClamp >> 8u) & 0xFFu) == 0u, "negative roughness clamped to 0");
    check(((fClamp >> 16u) & 0xFFu) == 255u, "metallic > 1 clamped to 255");
}

void testDecodePngRgba8() {
    // Minimal valid 1x1 RGBA PNG with pixel (255, 0, 128, 255)
    static constexpr std::array<std::uint8_t, 68> kValid1x1Png{{
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A,
        0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
        0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
        0x08, 0x06, 0x00, 0x00, 0x00, 0x1F, 0x15, 0xC4,
        0x89, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x44, 0x41,
        0x54, 0x78, 0x9C, 0x63, 0xF8, 0xCF, 0xC0, 0xF0,
        0x1F, 0x00, 0x05, 0x00, 0x01, 0xFF, 0x89, 0x99,
        0x3D, 0x1D, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45,
        0x4E, 0x44, 0xAE, 0x42
    }};
    // Note: above lacks final 2 CRC bytes of IEND; check truncated/invalid rejection first
    std::uint32_t w = 99u;
    std::uint32_t h = 99u;
    std::vector<std::uint8_t> rgba{1, 2, 3};
    std::string err;

    const std::array<std::uint8_t, 4> badSig{0x00, 0x01, 0x02, 0x03};
    check(!offroad::renderer::decodePngRgba8(badSig, w, h, rgba, err), "rejects non-PNG signature");
    check(w == 0u && h == 0u && rgba.empty() && !err.empty(), "resets outputs on bad signature");

    // Truncated PNG after signature triggers libpng setjmp safely without UB
    const std::span<const std::uint8_t> truncated(kValid1x1Png.data(), 24u);
    check(!offroad::renderer::decodePngRgba8(truncated, w, h, rgba, err), "rejects truncated PNG safely");
    check(w == 0u && h == 0u && rgba.empty() && !err.empty(), "resets outputs on truncated PNG");

    // Valid 1x1 red RGBA PNG (70 bytes, complete with IEND CRC)
    static constexpr std::array<std::uint8_t, 70> kComplete1x1RedPng{{
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A,
        0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
        0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
        0x08, 0x06, 0x00, 0x00, 0x00, 0x1F, 0x15, 0xC4,
        0x89, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x44, 0x41,
        0x54, 0x78, 0x9C, 0x63, 0xF8, 0xCF, 0xC0, 0xF0,
        0x1F, 0x00, 0x05, 0x00, 0x01, 0xFF, 0x89, 0x99,
        0x3D, 0x1D, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45,
        0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82
    }};
    check(offroad::renderer::decodePngRgba8(kComplete1x1RedPng, w, h, rgba, err), "decodes valid 1x1 RGBA PNG");
    check(w == 1u && h == 1u && rgba.size() == 4u, "decoded 1x1 dimensions and 4-byte RGBA size");
    if (rgba.size() == 4u) {
        check(rgba[0] == 255u && rgba[1] == 0u && rgba[2] == 0u && rgba[3] == 255u, "decoded pixel RGBA=(255,0,0,255)");
    }
}

void testMeshUploaderPureHelpers() {
    using offroad::renderer::VehicleLightRole;
    check(offroad::renderer::classifyVehicleLightMaterial("Mat_Headlights") == VehicleLightRole::Headlight, "Headlight role");
    check(offroad::renderer::classifyVehicleLightMaterial("Mat_Body_Olive") == VehicleLightRole::BodyPaint, "BodyPaint role");
    check(offroad::renderer::classifyVehicleLightMaterial("Mat_Glass_Dark") == VehicleLightRole::Glass, "Glass role");
    check(offroad::renderer::classifyVehicleLightMaterial("Mat_Wheel_Rim") == VehicleLightRole::ChromeRim, "ChromeRim role");
    check(offroad::renderer::classifyVehicleLightMaterial("Mat_Tire_Rubber") == VehicleLightRole::TireRubber, "TireRubber role");
    check(offroad::renderer::classifyVehicleLightMaterial("Mat_TailLights") == VehicleLightRole::BrakeTail, "BrakeTail role");
    check(offroad::renderer::classifyVehicleLightMaterial("Mat_Reverse_Light") == VehicleLightRole::Reverse, "Reverse role");
    check(offroad::renderer::classifyVehicleLightMaterial("Mat_Amber_Lights") == VehicleLightRole::AmberTurn, "AmberTurn role");
    check(offroad::renderer::classifyVehicleLightMaterial("Mat_Other") == VehicleLightRole::None, "None role");

    check(offroad::renderer::isSocketNodeName("SOCKET_Exhaust"), "uppercase SOCKET_");
    check(offroad::renderer::isSocketNodeName("socket_winch"), "lowercase socket_");
    check(!offroad::renderer::isSocketNodeName("Wheel_FL"), "non-socket node");
    check(!offroad::renderer::isSocketNodeName("SOCK"), "short name");

    offroad::assets::AssetNode leftNode{};
    {
        offroad::assets::TrsTransform trs{};
        trs.translation = {-0.8f, 0.0f, 0.0f};
        leftNode.transform = trs;
    }
    offroad::assets::AssetNode rightNode{};
    {
        offroad::assets::TrsTransform trs{};
        trs.translation = {0.8f, 0.0f, 0.0f};
        rightNode.transform = trs;
    }
    offroad::assets::AssetNode centerNode{};
    {
        offroad::assets::TrsTransform trs{};
        trs.translation = {0.0f, 0.0f, 0.0f};
        centerNode.transform = trs;
    }
    check(offroad::renderer::deriveWheelAxisMode(leftNode) == 1u, "left wheel axis mode");
    check(offroad::renderer::deriveWheelAxisMode(rightNode) == 0u, "right wheel axis mode");
    check(offroad::renderer::deriveWheelAxisMode(centerNode) == 2u, "center wheel axis mode");

    const std::string payload = "project_offroad";
    const std::span<const std::byte> payloadBytes(
        reinterpret_cast<const std::byte*>(payload.data()),
        payload.size()
    );
    check(offroad::renderer::fnv1a64(payloadBytes) == offroad::renderer::fnv1a64(payloadBytes), "fnv1a64 deterministic");
    check(offroad::renderer::fnv1a64(payloadBytes) != offroad::renderer::fnv1a64({}), "fnv1a64 distinguishes non-empty");

    check(offroad::renderer::formatMemoryPropertyFlags(0u) == "NONE", "empty memory flags -> NONE");
    check(
        offroad::renderer::formatMemoryPropertyFlags(
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
        ) == "HOST_VISIBLE|HOST_COHERENT",
        "combined memory flags formatting"
    );
}

void testEmptyAndMovedFromRaiiState() {
    offroad::renderer::MaterialTextureManager mgr1;
    check(!mgr1.isInitialized(), "default MaterialTextureManager uninitialized");
    check(mgr1.layout() == VK_NULL_HANDLE && mgr1.defaultSet() == VK_NULL_HANDLE, "null handles on default mgr");
    check(mgr1.images().empty() && mgr1.vehicleMaterialSets().empty(), "empty vectors on default mgr");
    mgr1.destroy(); // safe no-op

    offroad::renderer::MaterialTextureManager mgr2(std::move(mgr1));
    check(!mgr2.isInitialized() && !mgr1.isInitialized(), "moved MaterialTextureManager remains uninitialized");
    mgr1 = std::move(mgr2);
    check(!mgr1.isInitialized(), "move-assigned MaterialTextureManager remains uninitialized");

    offroad::renderer::TextureArray2DGpu arr1;
    check(!arr1.isInitialized(), "default TextureArray2DGpu uninitialized");
    check(arr1.image() == VK_NULL_HANDLE && arr1.imageView() == VK_NULL_HANDLE && arr1.sampler() == VK_NULL_HANDLE,
          "null handles on default TextureArray2DGpu");
    arr1.destroy(); // safe no-op

    offroad::renderer::TextureArray2DGpu arr2(std::move(arr1));
    check(!arr2.isInitialized() && !arr1.isInitialized(), "moved TextureArray2DGpu remains uninitialized");
    arr1 = std::move(arr2);
    check(!arr1.isInitialized(), "move-assigned TextureArray2DGpu remains uninitialized");

    // transitionImagesToShaderReadOneTime with empty barriers succeeds without touching Vulkan
    check(
        offroad::renderer::transitionImagesToShaderReadOneTime(VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, {}),
        "empty barrier span returns true without device"
    );
    VkImageMemoryBarrier dummyBarrier{};
    check(
        !offroad::renderer::transitionImagesToShaderReadOneTime(
            VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE,
            std::span<const VkImageMemoryBarrier>(&dummyBarrier, 1u)
        ),
        "non-empty barriers with null device rejected cleanly"
    );
}

} // namespace

int main() {
    testMipLevelCount();
    testPackPbrFlags();
    testDecodePngRgba8();
    testMeshUploaderPureHelpers();
    testEmptyAndMovedFromRaiiState();

    if (gFailures == 0) {
        std::cout << "ALL GPU UPLOAD HELPER TESTS PASSED\n";
        return 0;
    }
    std::cerr << gFailures << " GPU UPLOAD HELPER TEST(S) FAILED\n";
    return 1;
}
