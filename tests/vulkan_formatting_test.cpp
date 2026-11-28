#include "renderer/VulkanPhysicalDevices.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <string>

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

} // namespace

int main() {
    // UUID formatting & zero-UUID detection
    const std::array<std::uint8_t, VK_UUID_SIZE> zeroUuid{};
    CHECK(isZeroUuid(zeroUuid));
    CHECK(formatUuid(zeroUuid) == "00000000-0000-0000-0000-000000000000");

    std::array<std::uint8_t, VK_UUID_SIZE> singleByteUuid{};
    singleByteUuid[VK_UUID_SIZE - 1] = 0x01;
    CHECK(!isZeroUuid(singleByteUuid));

    const std::array<std::uint8_t, VK_UUID_SIZE> sampleUuid{
        0x12, 0x34, 0x56, 0x78,
        0x9a, 0xbc,
        0xde, 0xf0,
        0x01, 0x23,
        0x45, 0x67, 0x89, 0xab, 0xcd, 0xef
    };
    CHECK(!isZeroUuid(sampleUuid));
    CHECK(formatUuid(sampleUuid) == "12345678-9abc-def0-0123-456789abcdef");

    // Device-type formatting
    CHECK(std::string(toString(VK_PHYSICAL_DEVICE_TYPE_OTHER)) == "Other");
    CHECK(std::string(toString(VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU)) == "Integrated GPU");
    CHECK(std::string(toString(VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)) == "Discrete GPU");
    CHECK(std::string(toString(VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU)) == "Virtual GPU");
    CHECK(std::string(toString(VK_PHYSICAL_DEVICE_TYPE_CPU)) == "CPU");
    CHECK(std::string(toString(static_cast<VkPhysicalDeviceType>(999))) == "Unknown");

    // Queue-capability formatting & effective transfer capability
    CHECK(formatQueueFlags(0) == "None");
    CHECK(formatQueueFlags(VK_QUEUE_GRAPHICS_BIT) == "Graphics");
    CHECK(
        formatQueueFlags(VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT) ==
        "Graphics | Compute | Transfer"
    );
    CHECK(
        formatQueueFlags(VK_QUEUE_TRANSFER_BIT | VK_QUEUE_SPARSE_BINDING_BIT) ==
        "Transfer | SparseBinding"
    );

    CHECK(!hasTransferCapability(0));
    CHECK(!hasTransferCapability(VK_QUEUE_SPARSE_BINDING_BIT | VK_QUEUE_PROTECTED_BIT));
    CHECK(hasTransferCapability(VK_QUEUE_GRAPHICS_BIT));
    CHECK(hasTransferCapability(VK_QUEUE_COMPUTE_BIT));
    CHECK(hasTransferCapability(VK_QUEUE_TRANSFER_BIT));
    CHECK(hasTransferCapability(VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT));

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "All Vulkan formatting tests passed.\n";
    return 0;
}
