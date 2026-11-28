#include "renderer/VulkanQueueSelector.hpp"

#include <iostream>
#include <vector>

using namespace offroad::renderer;

namespace {

int g_failures = 0;

void check(bool condition, const char* expr, const char* file, int line) {
    if (!condition) {
        std::cerr << file << ":" << line << ": Check failed: " << expr << '\n';
        ++g_failures;
    }
}

#define CHECK(expr) check(static_cast<bool>(expr), #expr, __FILE__, __LINE__)

QueueFamilyPresentInfo makeFamily(
    std::uint32_t index,
    std::uint32_t count,
    bool graphics,
    bool compute,
    bool transfer,
    bool present,
    bool querySucceeded = true,
    VkResult queryResult = VK_SUCCESS
) {
    QueueFamilyPresentInfo qf;
    qf.queue_family_index = index;
    qf.queue_count = count;
    qf.supports_graphics = graphics;
    qf.supports_compute = compute;
    qf.supports_transfer = transfer;
    qf.query_succeeded = querySucceeded;
    qf.supports_present = present;
    qf.query_result = queryResult;
    return qf;
}

void testCombinedGraphicsAndPresentFamily() {
    const std::vector<QueueFamilyPresentInfo> families = {
        makeFamily(0, 16, true, true, true, true)
    };

    const auto res = selectQueueFamilies(families);
    CHECK(res.succeeded);
    CHECK(!res.inconclusive);
    CHECK(res.graphics_family == 0);
    CHECK(res.present_family == 0);
    CHECK(res.graphics_and_present_shared);
    CHECK(res.compute_family == 0);
    CHECK(res.transfer_family == 0);
    CHECK(res.unique_family_indices == std::vector<std::uint32_t>{0});
}

void testSeparateGraphicsAndPresentFamilies() {
    const std::vector<QueueFamilyPresentInfo> families = {
        makeFamily(0, 4, true, false, true, false),
        makeFamily(1, 2, false, false, true, true)
    };

    const auto res = selectQueueFamilies(families);
    CHECK(res.succeeded);
    CHECK(res.graphics_family == 0);
    CHECK(res.present_family == 1);
    CHECK(!res.graphics_and_present_shared);
    CHECK(!res.compute_family.has_value());
    CHECK(res.transfer_family == 1);
    CHECK((res.unique_family_indices == std::vector<std::uint32_t>{0, 1}));
}

void testDedicatedComputePreferred() {
    const std::vector<QueueFamilyPresentInfo> families = {
        makeFamily(0, 16, true, true, true, true),
        makeFamily(1, 8, false, true, true, false)
    };

    const auto res = selectQueueFamilies(families);
    CHECK(res.succeeded);
    CHECK(res.graphics_family == 0);
    CHECK(res.present_family == 0);
    CHECK(res.compute_family == 1);
    CHECK(res.transfer_family == 1);
}

void testGraphicsComputeFallbackWhenNoDedicatedCompute() {
    const std::vector<QueueFamilyPresentInfo> families = {
        makeFamily(0, 4, true, false, true, true),
        makeFamily(1, 4, true, true, true, true)
    };

    // Combined graphics+present picks index 0; compute falls back to index 1 (has graphics+compute).
    const auto res = selectQueueFamilies(families);
    CHECK(res.succeeded);
    CHECK(res.graphics_family == 0);
    CHECK(res.present_family == 0);
    CHECK(res.compute_family == 1);

    // When graphics_family itself has compute, it is reused.
    const std::vector<QueueFamilyPresentInfo> sharedCompute = {
        makeFamily(0, 4, true, true, true, true),
        makeFamily(1, 4, true, true, true, false)
    };
    const auto res2 = selectQueueFamilies(sharedCompute);
    CHECK(res2.succeeded);
    CHECK(res2.graphics_family == 0);
    CHECK(res2.compute_family == 0);
}

void testDedicatedTransferPreferred() {
    const std::vector<QueueFamilyPresentInfo> families = {
        makeFamily(0, 16, true, true, true, true),
        makeFamily(1, 2, false, false, true, false),
        makeFamily(2, 8, false, true, true, false)
    };

    const auto res = selectQueueFamilies(families);
    CHECK(res.succeeded);
    CHECK(res.graphics_family == 0);
    CHECK(res.present_family == 0);
    CHECK(res.compute_family == 2);
    CHECK(res.transfer_family == 1);
    CHECK((res.unique_family_indices == std::vector<std::uint32_t>{0, 1, 2}));
}

void testTransferFallbackToExistingFamily() {
    const std::vector<QueueFamilyPresentInfo> families = {
        makeFamily(0, 4, true, false, true, true)
    };

    const auto res = selectQueueFamilies(families);
    CHECK(res.succeeded);
    CHECK(res.graphics_family == 0);
    CHECK(res.present_family == 0);
    CHECK(!res.compute_family.has_value());
    CHECK(res.transfer_family == 0);
}

void testNoOptionalComputeOrTransferSupport() {
    const std::vector<QueueFamilyPresentInfo> families = {
        makeFamily(0, 1, true, false, false, true)
    };

    const auto res = selectQueueFamilies(families);
    CHECK(res.succeeded);
    CHECK(res.graphics_family == 0);
    CHECK(res.present_family == 0);
    CHECK(!res.compute_family.has_value());
    CHECK(!res.transfer_family.has_value());
}

void testZeroQueueFamiliesIgnored() {
    const std::vector<QueueFamilyPresentInfo> families = {
        makeFamily(0, 0, true, true, true, true),
        makeFamily(1, 0, false, true, true, false),
        makeFamily(2, 0, false, false, true, false),
        makeFamily(3, 2, true, false, true, true)
    };

    const auto res = selectQueueFamilies(families);
    CHECK(res.succeeded);
    CHECK(res.graphics_family == 3);
    CHECK(res.present_family == 3);
    CHECK(!res.compute_family.has_value());
    CHECK(res.transfer_family == 3);
}

void testMissingGraphicsSupport() {
    const std::vector<QueueFamilyPresentInfo> families = {
        makeFamily(0, 4, false, true, true, true),
        makeFamily(1, 2, false, false, true, false)
    };

    const auto res = selectQueueFamilies(families);
    CHECK(!res.succeeded);
    CHECK(!res.inconclusive);
    CHECK(!res.error_message.empty());
}

void testMissingPresentationSupport() {
    const std::vector<QueueFamilyPresentInfo> families = {
        makeFamily(0, 4, true, true, true, false),
        makeFamily(1, 2, false, false, true, false)
    };

    const auto res = selectQueueFamilies(families);
    CHECK(!res.succeeded);
    CHECK(!res.inconclusive);
    CHECK(!res.error_message.empty());
}

void testFailedPresentationQueryInconclusive() {
    const std::vector<QueueFamilyPresentInfo> families = {
        makeFamily(0, 4, true, true, true, false, false, VK_ERROR_SURFACE_LOST_KHR)
    };

    const auto res = selectQueueFamilies(families);
    CHECK(!res.succeeded);
    CHECK(res.inconclusive);
    CHECK(res.error_message.find("inconclusive") != std::string::npos);
}

void testDuplicateQueueFamilyIndicesRejected() {
    const std::vector<QueueFamilyPresentInfo> families = {
        makeFamily(0, 4, true, true, true, true),
        makeFamily(0, 2, false, false, true, false)
    };

    const auto res = selectQueueFamilies(families);
    CHECK(!res.succeeded);
    CHECK(res.error_message.find("duplicate") != std::string::npos);
}

void testDeterministicSelectionRegardlessOfOrder() {
    const std::vector<QueueFamilyPresentInfo> forward = {
        makeFamily(0, 4, true, true, true, true),
        makeFamily(1, 4, true, true, true, true),
        makeFamily(2, 2, false, true, true, false),
        makeFamily(3, 2, false, true, true, false),
        makeFamily(4, 2, false, false, true, false),
        makeFamily(5, 2, false, false, true, false)
    };
    const std::vector<QueueFamilyPresentInfo> reversed(forward.rbegin(), forward.rend());

    const auto r1 = selectQueueFamilies(forward);
    const auto r2 = selectQueueFamilies(reversed);

    CHECK(r1.succeeded && r2.succeeded);
    CHECK(r1.graphics_family == 0 && r2.graphics_family == 0);
    CHECK(r1.present_family == 0 && r2.present_family == 0);
    CHECK(r1.compute_family == 2 && r2.compute_family == 2);
    CHECK(r1.transfer_family == 4 && r2.transfer_family == 4);
}

void testNoQueueFamilies() {
    const std::vector<QueueFamilyPresentInfo> emptyFamilies;
    const auto res = selectQueueFamilies(emptyFamilies);
    CHECK(!res.succeeded);
    CHECK(!res.inconclusive);
    CHECK(!res.error_message.empty());
}

} // namespace

int main() {
    testCombinedGraphicsAndPresentFamily();
    testSeparateGraphicsAndPresentFamilies();
    testDedicatedComputePreferred();
    testGraphicsComputeFallbackWhenNoDedicatedCompute();
    testDedicatedTransferPreferred();
    testTransferFallbackToExistingFamily();
    testNoOptionalComputeOrTransferSupport();
    testZeroQueueFamiliesIgnored();
    testMissingGraphicsSupport();
    testMissingPresentationSupport();
    testFailedPresentationQueryInconclusive();
    testDuplicateQueueFamilyIndicesRejected();
    testDeterministicSelectionRegardlessOfOrder();
    testNoQueueFamilies();

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "All Vulkan queue selector tests passed.\n";
    return 0;
}
