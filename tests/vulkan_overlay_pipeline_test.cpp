#include "renderer/VulkanOverlayPipeline.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <array>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(expr)                                                               \
    do {                                                                          \
        if (!(expr)) {                                                            \
            std::cerr << __FILE__ << ":" << __LINE__ << ": Check failed: "        \
                      << #expr << '\n';                                           \
            ++g_failures;                                                         \
        }                                                                         \
    } while (false)

struct OverlayPipelineMockTracker {
    int create_shader_calls = 0;
    int destroy_shader_calls = 0;
    int create_layout_calls = 0;
    int destroy_layout_calls = 0;
    int create_pipeline_calls = 0;
    int destroy_pipeline_calls = 0;
    VkCullModeFlags last_cull_mode = VK_CULL_MODE_BACK_BIT;
    VkBool32 last_depth_test = VK_TRUE;
    VkBool32 last_depth_write = VK_TRUE;
    VkBool32 last_blend_enable = VK_FALSE;
    VkPushConstantRange last_push_range{};

    static OverlayPipelineMockTracker*& active() {
        static OverlayPipelineMockTracker* ptr = nullptr;
        return ptr;
    }
};

VkDevice fakeDevice(std::uintptr_t v) {
    return reinterpret_cast<VkDevice>(v);
}

VkResult mockCreateShaderModule(
    VkDevice,
    const VkShaderModuleCreateInfo*,
    const VkAllocationCallbacks*,
    VkShaderModule* pShaderModule
) {
    auto* t = OverlayPipelineMockTracker::active();
    ++t->create_shader_calls;
    *pShaderModule = reinterpret_cast<VkShaderModule>(
        static_cast<std::uintptr_t>(0x100 + t->create_shader_calls)
    );
    return VK_SUCCESS;
}

void mockDestroyShaderModule(VkDevice, VkShaderModule, const VkAllocationCallbacks*) {
    ++OverlayPipelineMockTracker::active()->destroy_shader_calls;
}

VkResult mockCreatePipelineLayout(
    VkDevice,
    const VkPipelineLayoutCreateInfo* pCreateInfo,
    const VkAllocationCallbacks*,
    VkPipelineLayout* pPipelineLayout
) {
    auto* t = OverlayPipelineMockTracker::active();
    ++t->create_layout_calls;
    if (pCreateInfo && pCreateInfo->pushConstantRangeCount > 0 && pCreateInfo->pPushConstantRanges) {
        t->last_push_range = pCreateInfo->pPushConstantRanges[0];
    }
    *pPipelineLayout = reinterpret_cast<VkPipelineLayout>(0x200);
    return VK_SUCCESS;
}

void mockDestroyPipelineLayout(VkDevice, VkPipelineLayout, const VkAllocationCallbacks*) {
    ++OverlayPipelineMockTracker::active()->destroy_layout_calls;
}

VkResult mockCreateGraphicsPipelines(
    VkDevice,
    VkPipelineCache,
    std::uint32_t,
    const VkGraphicsPipelineCreateInfo* pCreateInfos,
    const VkAllocationCallbacks*,
    VkPipeline* pPipelines
) {
    auto* t = OverlayPipelineMockTracker::active();
    ++t->create_pipeline_calls;
    if (pCreateInfos) {
        if (pCreateInfos->pRasterizationState) {
            t->last_cull_mode = pCreateInfos->pRasterizationState->cullMode;
        }
        if (pCreateInfos->pDepthStencilState) {
            t->last_depth_test = pCreateInfos->pDepthStencilState->depthTestEnable;
            t->last_depth_write = pCreateInfos->pDepthStencilState->depthWriteEnable;
        }
        if (pCreateInfos->pColorBlendState &&
            pCreateInfos->pColorBlendState->attachmentCount > 0 &&
            pCreateInfos->pColorBlendState->pAttachments) {
            t->last_blend_enable = pCreateInfos->pColorBlendState->pAttachments[0].blendEnable;
        }
    }
    *pPipelines = reinterpret_cast<VkPipeline>(0x300);
    return VK_SUCCESS;
}

void mockDestroyPipeline(VkDevice, VkPipeline, const VkAllocationCallbacks*) {
    ++OverlayPipelineMockTracker::active()->destroy_pipeline_calls;
}

offroad::renderer::MeshPipelineOps makeOps() {
    offroad::renderer::MeshPipelineOps ops{};
    ops.create_shader_module = mockCreateShaderModule;
    ops.destroy_shader_module = mockDestroyShaderModule;
    ops.create_pipeline_layout = mockCreatePipelineLayout;
    ops.destroy_pipeline_layout = mockDestroyPipelineLayout;
    ops.create_graphics_pipelines = mockCreateGraphicsPipelines;
    ops.destroy_pipeline = mockDestroyPipeline;
    return ops;
}

void testTextVertexGeneration() {
    std::array<offroad::renderer::OverlayVertex, 4096> verts{};
    const offroad::renderer::OverlayTextStyle style{};

    CHECK(offroad::renderer::buildOverlayTextVertices("", style, verts) == 0);

    const std::size_t count = offroad::renderer::buildOverlayTextVertices(
        "GPU: Test GPU\nFPS: 144",
        style,
        verts
    );
    CHECK(count > 0);
    CHECK((count % 6) == 0);

    // Capacity clamping: small buffer never overflows and stays triangle-aligned.
    std::array<offroad::renderer::OverlayVertex, 12> tiny{};
    const std::size_t clampedCount = offroad::renderer::buildOverlayTextVertices(
        "GPU: Test GPU\nFPS: 144",
        style,
        tiny
    );
    CHECK(clampedCount <= tiny.size());
    CHECK((clampedCount % 6) == 0);
}

void testOverlayPipelineStateAndLifetime() {
    OverlayPipelineMockTracker tracker{};
    OverlayPipelineMockTracker::active() = &tracker;
    const std::vector<std::uint8_t> dummySpv = {0x03, 0x02, 0x23, 0x07};
    offroad::renderer::OverlayPipelineConfig cfg{};
    cfg.color_format = VK_FORMAT_B8G8R8A8_SRGB;
    cfg.depth_format = VK_FORMAT_D32_SFLOAT;
    std::string error;

    {
        auto pipe = offroad::renderer::VulkanOverlayPipeline::create(
            fakeDevice(1), dummySpv, dummySpv, cfg, error, makeOps()
        );
        CHECK(pipe.has_value());
        CHECK(error.empty());
        CHECK(tracker.last_cull_mode == VK_CULL_MODE_NONE);
        CHECK(tracker.last_depth_test == VK_FALSE);
        CHECK(tracker.last_depth_write == VK_FALSE);
        CHECK(tracker.last_blend_enable == VK_TRUE);
        CHECK(tracker.last_push_range.size == sizeof(offroad::renderer::OverlayPushConstants));
        CHECK(tracker.last_push_range.stageFlags == VK_SHADER_STAGE_VERTEX_BIT);
    }

    CHECK(tracker.destroy_pipeline_calls == 1);
    CHECK(tracker.destroy_layout_calls == 1);
}

void testLongDiagnosticOverlayColorsAreConsistent() {
    // Regression test for F3 diagnostics truncation where Pass 2 (white foreground)
    // ran out of 65536 vertex budget, leaving DRIVE/STEER/GRASS/WIND as dark shadow-only quads.
    const std::string longDiag =
        "GPU: Test GPU\nFPS: 60\nSIMULATION RUNNING | CAM: FOLLOW (C)\n\n"
        "SUSPENSION DIAGNOSTICS (F3)\n"
        "FL len=0.290m comp=48% vel=+0.00m/s F=  4600N w=+0.0r/s HIT\n"
        "FR len=0.290m comp=48% vel=+0.00m/s F=  4600N w=+0.0r/s HIT\n"
        "RL len=0.290m comp=48% vel=+0.00m/s F=  4600N w=+0.0r/s HIT\n"
        "RR len=0.290m comp=48% vel=+0.00m/s F=  4600N w=+0.0r/s HIT\n"
        "SLIP FL(0.00,0.0d) FR(0.00,0.0d) RL(0.00,0.0d) RR(0.00,0.0d)\n"
        "CHASSIS v=0.00m/s vy=+0.00m/s\n"
        "ATTITUDE: pitch=+0.0deg roll=+0.0deg rollRate=+0.0deg/s\n"
        "DYN: comH=0.75m latA=+0.00m/s2 (+0.00g)\n"
        "TERRAIN: longitudinal=+0.0deg lateral=+0.0deg\n"
        "DRIVE thr=0.00 brk=0.00 hb=0 gear=N rpm=900\n"
        "STEER in=+0.00 FL=+0.0deg FR=+0.0deg\n"
        "GRASS chunks=24 tufts=12000 tris=450000 LOD(4/10/10)\n"
        "WIND dir=(+0.84,-0.54) base=2.50m/s gust=1.10m/s eff=3.60m/s";

    constexpr std::size_t kOverlayCap = 262144;
    std::vector<offroad::renderer::OverlayVertex> verts(kOverlayCap);
    const offroad::renderer::OverlayTextStyle style{};
    const std::size_t count = offroad::renderer::buildOverlayTextVertices(longDiag, style, verts);

    CHECK(count > 65536);
    CHECK(count < kOverlayCap);
    // Second half of vertices is the foreground pass: every vertex must have white text_color.
    const std::size_t half = count / 2;
    CHECK(count % 2 == 0);
    for (std::size_t i = half; i < count; ++i) {
        CHECK(verts[i].r == style.text_color[0]);
        CHECK(verts[i].g == style.text_color[1]);
        CHECK(verts[i].b == style.text_color[2]);
        CHECK(verts[i].a == style.text_color[3]);
    }
}

void testVehicleInstrumentHudFormattingAndLayout() {
    std::array<char, 8> buf{};
    CHECK(offroad::renderer::formatTransmissionGearLabel(-1, buf) == "R");
    CHECK(offroad::renderer::formatTransmissionGearLabel(0, buf) == "N");
    CHECK(offroad::renderer::formatTransmissionGearLabel(1, buf) == "D1");
    CHECK(offroad::renderer::formatTransmissionGearLabel(3, buf) == "D3");
    CHECK(offroad::renderer::formatTransmissionGearLabel(5, buf) == "D5");

    CHECK(offroad::renderer::speedMpsToKmhRounded(0.0f) == 0u);
    CHECK(offroad::renderer::speedMpsToKmhRounded(10.0f) == 36u);
    CHECK(offroad::renderer::speedMpsToKmhRounded(-10.0f) == 36u); // Reversing stays non-negative
    CHECK(offroad::renderer::speedMpsToKmhRounded(std::numeric_limits<float>::quiet_NaN()) == 0u);

    std::vector<offroad::renderer::OverlayVertex> verts(8192);
    std::size_t writeIdx = 0;
    offroad::renderer::appendVehicleInstrumentHudVertices(3, 11.67f, 1920.0f, 1080.0f, verts, writeIdx);
    CHECK(writeIdx > 30);
    CHECK((writeIdx % 6) == 0);
    for (std::size_t i = 0; i < writeIdx; ++i) {
        CHECK(verts[i].x >= 1500.0f && verts[i].x <= 1920.0f);
        CHECK(verts[i].y >= 950.0f && verts[i].y <= 1080.0f);
    }

    // Resized viewport anchors to new bottom-right corner
    std::size_t writeIdxSmall = 0;
    offroad::renderer::appendVehicleInstrumentHudVertices(-1, 5.0f, 1280.0f, 720.0f, verts, writeIdxSmall, false);
    CHECK(writeIdxSmall > 30);
    for (std::size_t i = 0; i < writeIdxSmall; ++i) {
        CHECK(verts[i].x >= 860.0f && verts[i].x <= 1280.0f);
        CHECK(verts[i].y >= 590.0f && verts[i].y <= 720.0f);
    }

    // Parking brake indicator: visible immediately left of HUD when engaged, hidden when released
    std::size_t writeIdxOff = 0;
    offroad::renderer::appendVehicleInstrumentHudVertices(0, 0.0f, 1920.0f, 1080.0f, verts, writeIdxOff, false);
    std::size_t writeIdxOn = 0;
    offroad::renderer::appendVehicleInstrumentHudVertices(0, 0.0f, 1920.0f, 1080.0f, verts, writeIdxOn, true);
    CHECK(writeIdxOn > writeIdxOff);

    const float panelLeftX = 1920.0f - 228.0f - 20.0f; // 1672.0f
    const float panelCenterY = 1080.0f - 74.0f - 20.0f + 37.0f; // 1023.0f
    std::size_t redLeftCount = 0;
    for (std::size_t i = 0; i < writeIdxOn; ++i) {
        if (verts[i].r > 0.90f && verts[i].g < 0.25f && verts[i].b < 0.25f) {
            ++redLeftCount;
            CHECK(verts[i].x < panelLeftX);
            CHECK(verts[i].x > panelLeftX - 70.0f);
            CHECK(std::abs(verts[i].y - panelCenterY) < 30.0f);
        }
    }
    CHECK(redLeftCount > 100);
}

void testAmbientTemperatureHudPlacementAndColors() {
    std::array<char, 24> buf{};
    CHECK(offroad::renderer::formatAmbientTemperatureLabel(10.0f, buf) == "+10.0 C");
    CHECK(offroad::renderer::formatAmbientTemperatureLabel(0.0f, buf) == "0.0 C");
    CHECK(offroad::renderer::formatAmbientTemperatureLabel(-0.02f, buf) == "0.0 C");
    CHECK(offroad::renderer::formatAmbientTemperatureLabel(-5.5f, buf) == "-5.5 C");

    std::vector<offroad::renderer::OverlayVertex> verts(4096);
    std::size_t warmIdx = 0;
    offroad::renderer::appendAmbientTemperatureHudVertices(10.0f, 1920.0f, 1080.0f, verts, warmIdx);
    CHECK(warmIdx > 30);
    CHECK((warmIdx % 6) == 0);
    std::size_t darkRedCount = 0;
    for (std::size_t i = 0; i < warmIdx; ++i) {
        CHECK(verts[i].x >= 1700.0f && verts[i].x <= 1920.0f);
        CHECK(verts[i].y >= 0.0f && verts[i].y <= 80.0f);
        if (verts[i].r > 0.70f && verts[i].g < 0.25f && verts[i].b < 0.25f) {
            ++darkRedCount;
        }
    }
    CHECK(darkRedCount > 30);

    std::size_t zeroIdx = 0;
    offroad::renderer::appendAmbientTemperatureHudVertices(0.0f, 1920.0f, 1080.0f, verts, zeroIdx);
    std::size_t blueZeroCount = 0;
    for (std::size_t i = 0; i < zeroIdx; ++i) {
        if (verts[i].b > 0.85f && verts[i].r < 0.30f) {
            ++blueZeroCount;
        }
    }
    CHECK(blueZeroCount > 30);

    std::size_t coldIdx = 0;
    offroad::renderer::appendAmbientTemperatureHudVertices(-5.0f, 1280.0f, 720.0f, verts, coldIdx);
    std::size_t blueColdCount = 0;
    for (std::size_t i = 0; i < coldIdx; ++i) {
        CHECK(verts[i].x >= 1060.0f && verts[i].x <= 1280.0f);
        CHECK(verts[i].y >= 0.0f && verts[i].y <= 80.0f);
        if (verts[i].b > 0.85f && verts[i].r < 0.30f) {
            ++blueColdCount;
        }
    }
    CHECK(blueColdCount > 30);
}

void testPrecipitationHudPlacementAndLabels() {
    using namespace offroad::world;
    CHECK(offroad::renderer::formatPrecipitationHudLabel(PrecipitationMode::Auto, 0.0f, 0.0f, 0.0f, 0.0f) == "DRY");
    CHECK(offroad::renderer::formatPrecipitationHudLabel(PrecipitationMode::Auto, 0.25f, 1.0f, 0.0f, 0.0f) == "LIGHT RAIN");
    CHECK(offroad::renderer::formatPrecipitationHudLabel(PrecipitationMode::Auto, 0.80f, 0.0f, 1.0f, 0.0f) == "HEAVY SNOW");
    CHECK(offroad::renderer::formatPrecipitationHudLabel(PrecipitationMode::Hail, 0.90f, 0.1f, 0.0f, 0.9f) == "HAILSTORM");

    std::vector<offroad::renderer::OverlayVertex> verts(4096);
    std::size_t writeIdx = 0;
    offroad::renderer::appendPrecipitationHudVertices(
        PrecipitationMode::Auto, 0.50f, 1.0f, 0.0f, 0.0f, 1920.0f, 1080.0f, verts, writeIdx
    );
    CHECK(writeIdx > 30);
    CHECK((writeIdx % 6) == 0);
    for (std::size_t i = 0; i < writeIdx; ++i) {
        CHECK(verts[i].x >= 1700.0f && verts[i].x <= 1920.0f);
        CHECK(verts[i].y >= 60.0f && verts[i].y <= 110.0f);
    }
}

void testDrivetrainHudBadge() {
    struct SchematicCounts {
        std::size_t vertCount = 0;
        std::size_t activeGold = 0;
        std::size_t inactiveSlate = 0;
        std::size_t lockOrange = 0;
    };
    auto evalState = [](bool fourWheelDrive, bool diffLocks) -> SchematicCounts {
        std::vector<offroad::renderer::OverlayVertex> verts(4096);
        std::size_t idx = 0;
        offroad::renderer::appendVehicleInstrumentHudVertices(
            1, 0.0f, 1280.0f, 720.0f, verts, idx, true, false, fourWheelDrive, diffLocks
        );
        CHECK(idx > 120);
        CHECK(idx < verts.size());
        CHECK((idx % 6) == 0);

        SchematicCounts out{};
        out.vertCount = idx;
        for (std::size_t i = 0; i < idx; ++i) {
            if (verts[i].x >= 868.0f && verts[i].x <= 966.0f && verts[i].y >= 620.0f) {
                if (verts[i].r > 0.90f && verts[i].g > 0.80f && verts[i].b > 0.35f) {
                    ++out.activeGold;
                } else if (verts[i].r < 0.38f && verts[i].g < 0.40f && verts[i].b > 0.35f) {
                    ++out.inactiveSlate;
                } else if (verts[i].r > 0.90f && verts[i].g < 0.55f && verts[i].b < 0.15f) {
                    ++out.lockOrange;
                }
            }
        }
        return out;
    };

    const auto s2hOpen = evalState(false, false);
    const auto s2hLock = evalState(false, true);
    const auto s4hOpen = evalState(true, false);
    const auto s4hLock = evalState(true, true);

    // 2H vs 4H: 4H lights up front axle + shaft + front tires in active gold and removes inactive slate
    CHECK(s2hOpen.activeGold > 30);
    CHECK(s2hOpen.inactiveSlate > 30);
    CHECK(s2hOpen.lockOrange == 0);

    CHECK(s4hOpen.activeGold > s2hOpen.activeGold + 20);
    CHECK(s4hOpen.inactiveSlate == 0);
    CHECK(s4hOpen.lockOrange > 0); // Center transfer-case hub engaged

    // OPEN vs LOCKED: glowing amber-orange locks appear on front & rear diff hubs
    CHECK(s2hLock.inactiveSlate > 20);
    CHECK(s2hLock.lockOrange > s2hOpen.lockOrange + 18);
    CHECK(s4hLock.inactiveSlate == 0);
    CHECK(s4hLock.lockOrange > s4hOpen.lockOrange + 18);
    CHECK(s4hLock.lockOrange > s2hLock.lockOrange);
}

} // namespace

int main() {
    testTextVertexGeneration();
    testOverlayPipelineStateAndLifetime();
    testLongDiagnosticOverlayColorsAreConsistent();
    testVehicleInstrumentHudFormattingAndLayout();
    testAmbientTemperatureHudPlacementAndColors();
    testPrecipitationHudPlacementAndLabels();
    testDrivetrainHudBadge();

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "All VulkanOverlayPipeline tests passed.\n";
    return 0;
}
