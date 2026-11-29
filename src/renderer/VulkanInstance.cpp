#include "renderer/VulkanInstance.hpp"

#include <SDL3/SDL_vulkan.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <utility>

namespace offroad::renderer {

namespace {

constexpr std::uint32_t kBaselineApiVersion = VK_API_VERSION_1_3;
constexpr const char* kValidationLayerName = "VK_LAYER_KHRONOS_validation";
constexpr int kMaxEnumerationAttempts = 8;

bool enumerateInstanceExtensions(
    const char* layerName,
    std::vector<VkExtensionProperties>& outExtensions,
    std::string& error
) {
    for (int attempt = 0; attempt < kMaxEnumerationAttempts; ++attempt) {
        std::uint32_t count = 0;
        VkResult res = vkEnumerateInstanceExtensionProperties(layerName, &count, nullptr);
        if (res != VK_SUCCESS) {
            error = "vkEnumerateInstanceExtensionProperties(count) failed (VkResult " +
                    std::to_string(static_cast<int>(res)) + ").";
            return false;
        }

        outExtensions.resize(count);
        if (count == 0) {
            return true;
        }

        res = vkEnumerateInstanceExtensionProperties(layerName, &count, outExtensions.data());
        if (res == VK_SUCCESS) {
            outExtensions.resize(count);
            return true;
        }
        if (res != VK_INCOMPLETE) {
            error = "vkEnumerateInstanceExtensionProperties(list) failed (VkResult " +
                    std::to_string(static_cast<int>(res)) + ").";
            return false;
        }
    }

    error = "vkEnumerateInstanceExtensionProperties repeatedly returned VK_INCOMPLETE.";
    return false;
}

bool enumerateInstanceLayers(
    std::vector<VkLayerProperties>& outLayers,
    std::string& error
) {
    for (int attempt = 0; attempt < kMaxEnumerationAttempts; ++attempt) {
        std::uint32_t count = 0;
        VkResult res = vkEnumerateInstanceLayerProperties(&count, nullptr);
        if (res != VK_SUCCESS) {
            error = "vkEnumerateInstanceLayerProperties(count) failed (VkResult " +
                    std::to_string(static_cast<int>(res)) + ").";
            return false;
        }

        outLayers.resize(count);
        if (count == 0) {
            return true;
        }

        res = vkEnumerateInstanceLayerProperties(&count, outLayers.data());
        if (res == VK_SUCCESS) {
            outLayers.resize(count);
            return true;
        }
        if (res != VK_INCOMPLETE) {
            error = "vkEnumerateInstanceLayerProperties(list) failed (VkResult " +
                    std::to_string(static_cast<int>(res)) + ").";
            return false;
        }
    }

    error = "vkEnumerateInstanceLayerProperties repeatedly returned VK_INCOMPLETE.";
    return false;
}

const char* severityLabel(VkDebugUtilsMessageSeverityFlagBitsEXT severity) noexcept {
    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) return "ERROR";
    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) return "WARNING";
    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT) return "INFO";
    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT) return "VERBOSE";
    return "UNKNOWN";
}

std::string formatMessageTypes(VkDebugUtilsMessageTypeFlagsEXT types) {
    std::string out;
    auto append = [&out](const char* label) {
        if (!out.empty()) out += '|';
        out += label;
    };
    if (types & VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT) append("GENERAL");
    if (types & VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT) append("VALIDATION");
    if (types & VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT) append("PERFORMANCE");
    if (out.empty()) out = "UNKNOWN";
    return out;
}

VKAPI_ATTR VkBool32 VKAPI_CALL debugMessengerCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT messageSeverity,
    VkDebugUtilsMessageTypeFlagsEXT messageTypes,
    const VkDebugUtilsMessengerCallbackDataEXT* pCallbackData,
    void* /*pUserData*/
) noexcept {
    try {
        const char* message = (pCallbackData && pCallbackData->pMessage)
            ? pCallbackData->pMessage
            : "<no message>";
        const std::string types = formatMessageTypes(messageTypes);
        std::fprintf(
            stderr,
            "[Vulkan %s][%s] %s\n",
            severityLabel(messageSeverity),
            types.c_str(),
            message
        );
    } catch (...) {
        // Never allow exceptions to escape a C Vulkan callback.
    }
    return VK_FALSE;
}

void addUniqueExtension(
    std::vector<const char*>& list,
    const char* extName
) {
    if (!extName) return;
    for (const char* existing : list) {
        if (std::strcmp(existing, extName) == 0) {
            return;
        }
    }
    list.push_back(extName);
}

bool hasExtension(
    const std::vector<VkExtensionProperties>& available,
    const char* name
) noexcept {
    return std::any_of(
        available.begin(),
        available.end(),
        [name](const VkExtensionProperties& prop) {
            return std::strcmp(prop.extensionName, name) == 0;
        }
    );
}

bool hasLayer(
    const std::vector<VkLayerProperties>& available,
    const char* name
) noexcept {
    return std::any_of(
        available.begin(),
        available.end(),
        [name](const VkLayerProperties& prop) {
            return std::strcmp(prop.layerName, name) == 0;
        }
    );
}

VkDebugUtilsMessengerCreateInfoEXT makeDebugMessengerCreateInfo() noexcept {
    VkDebugUtilsMessengerCreateInfoEXT info{};
    info.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
    info.messageSeverity =
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    info.messageType =
        VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    info.pfnUserCallback = debugMessengerCallback;
    return info;
}

} // namespace

std::string formatVulkanVersion(std::uint32_t version) {
    return std::to_string(VK_API_VERSION_MAJOR(version)) + "." +
           std::to_string(VK_API_VERSION_MINOR(version)) + "." +
           std::to_string(VK_API_VERSION_PATCH(version));
}

std::optional<VulkanInstance> VulkanInstance::create(
    SDL_Window* window,
    const offroad::core::GraphicsConfig& config,
    std::string& error,
    std::vector<std::string>& warnings
) {
    if (!window) {
        error = "Cannot create Vulkan instance without a valid SDL_Window.";
        return std::nullopt;
    }

    VulkanInstanceDiagnostics diag;
    diag.requested_api_version = kBaselineApiVersion;
    diag.validation_requested = config.validation_layers;

    std::uint32_t loaderVersion = VK_API_VERSION_1_0;
    const VkResult verResult = vkEnumerateInstanceVersion(&loaderVersion);
    if (verResult != VK_SUCCESS) {
        warnings.emplace_back(
            "vkEnumerateInstanceVersion failed (VkResult " +
            std::to_string(static_cast<int>(verResult)) + "); assuming Vulkan 1.0."
        );
        loaderVersion = VK_API_VERSION_1_0;
    }
    diag.loader_version = loaderVersion;

    if (loaderVersion >= kBaselineApiVersion) {
        diag.selected_api_version = kBaselineApiVersion;
    } else {
        diag.selected_api_version = loaderVersion;
        warnings.emplace_back(
            "Vulkan loader version " + formatVulkanVersion(loaderVersion) +
            " is older than baseline " + formatVulkanVersion(kBaselineApiVersion) +
            "; using " + formatVulkanVersion(diag.selected_api_version) + "."
        );
    }

    Uint32 sdlExtCount = 0;
    char const* const* sdlExtensions = SDL_Vulkan_GetInstanceExtensions(&sdlExtCount);
    if (!sdlExtensions || sdlExtCount == 0) {
        error = std::string("SDL_Vulkan_GetInstanceExtensions failed: ") + SDL_GetError();
        return std::nullopt;
    }

    std::vector<VkExtensionProperties> availableExtensions;
    if (!enumerateInstanceExtensions(nullptr, availableExtensions, error)) {
        return std::nullopt;
    }

    std::vector<const char*> enabledExtensions;
    enabledExtensions.reserve(sdlExtCount + 2);
    for (Uint32 i = 0; i < sdlExtCount; ++i) {
        const char* ext = sdlExtensions[i];
        if (!hasExtension(availableExtensions, ext)) {
            error = std::string("Required SDL Vulkan instance extension is unavailable: ") + ext;
            return std::nullopt;
        }
        addUniqueExtension(enabledExtensions, ext);
    }

    std::vector<const char*> enabledLayers;
    bool enableDebugUtils = false;
    bool enableSyncValidation = false;

    if (config.validation_layers) {
        std::vector<VkLayerProperties> availableLayers;
        std::string layerError;
        if (!enumerateInstanceLayers(availableLayers, layerError)) {
            warnings.emplace_back(
                "Failed to enumerate Vulkan instance layers (" + layerError +
                "); continuing without validation."
            );
        } else if (hasLayer(availableLayers, kValidationLayerName)) {
            enabledLayers.push_back(kValidationLayerName);
            diag.validation_enabled = true;
        } else {
            warnings.emplace_back(
                std::string("Validation layer '") + kValidationLayerName +
                "' is unavailable; continuing without validation."
            );
        }

        if (diag.validation_enabled) {
            if (hasExtension(availableExtensions, VK_EXT_DEBUG_UTILS_EXTENSION_NAME)) {
                addUniqueExtension(enabledExtensions, VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
                enableDebugUtils = true;
            } else {
                warnings.emplace_back(
                    std::string(VK_EXT_DEBUG_UTILS_EXTENSION_NAME) +
                    " is unavailable; continuing without Vulkan debug messenger."
                );
            }

            bool hasValidationFeatures =
                hasExtension(availableExtensions, VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME);
            if (!hasValidationFeatures) {
                std::vector<VkExtensionProperties> layerExtensions;
                std::string layerExtError;
                if (enumerateInstanceExtensions(kValidationLayerName, layerExtensions, layerExtError)) {
                    hasValidationFeatures =
                        hasExtension(layerExtensions, VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME);
                } else {
                    warnings.emplace_back(
                        std::string("Failed to enumerate extensions for '") + kValidationLayerName +
                        "' (" + layerExtError + ")."
                    );
                }
            }

            if (hasValidationFeatures) {
                addUniqueExtension(enabledExtensions, VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME);
                enableSyncValidation = true;
                diag.sync_validation_enabled = true;
            } else {
                warnings.emplace_back(
                    std::string(VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME) +
                    " is unavailable; continuing without Vulkan synchronization validation."
                );
            }
        }
    }

    for (const char* ext : enabledExtensions) {
        diag.enabled_extensions.emplace_back(ext);
    }
    for (const char* layer : enabledLayers) {
        diag.enabled_layers.emplace_back(layer);
    }

    VkApplicationInfo appInfo{};
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName = "Project Offroad";
    appInfo.applicationVersion = VK_MAKE_API_VERSION(0, 0, 1, 0);
    appInfo.pEngineName = "Project Offroad Engine";
    appInfo.engineVersion = VK_MAKE_API_VERSION(0, 0, 1, 0);
    appInfo.apiVersion = diag.selected_api_version;

    VkDebugUtilsMessengerCreateInfoEXT debugCreateInfo = makeDebugMessengerCreateInfo();

    static constexpr std::array<VkValidationFeatureEnableEXT, 1> kEnabledValidationFeatures = {
        VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT
    };
    VkValidationFeaturesEXT validationFeatures{};
    validationFeatures.sType = VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT;
    validationFeatures.enabledValidationFeatureCount =
        static_cast<std::uint32_t>(kEnabledValidationFeatures.size());
    validationFeatures.pEnabledValidationFeatures = kEnabledValidationFeatures.data();

    VkInstanceCreateInfo createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    createInfo.pApplicationInfo = &appInfo;
    createInfo.enabledLayerCount = static_cast<std::uint32_t>(enabledLayers.size());
    createInfo.ppEnabledLayerNames = enabledLayers.empty() ? nullptr : enabledLayers.data();
    createInfo.enabledExtensionCount = static_cast<std::uint32_t>(enabledExtensions.size());
    createInfo.ppEnabledExtensionNames = enabledExtensions.empty() ? nullptr : enabledExtensions.data();
    if (enableSyncValidation) {
        validationFeatures.pNext = enableDebugUtils ? static_cast<const void*>(&debugCreateInfo) : nullptr;
        createInfo.pNext = &validationFeatures;
    } else if (enableDebugUtils) {
        createInfo.pNext = &debugCreateInfo;
    }

    VkInstance rawInstance = VK_NULL_HANDLE;
    const VkResult res = vkCreateInstance(&createInfo, nullptr, &rawInstance);
    if (res != VK_SUCCESS || rawInstance == VK_NULL_HANDLE) {
        error = "vkCreateInstance failed (VkResult " +
                std::to_string(static_cast<int>(res)) + ").";
        return std::nullopt;
    }

    VkDebugUtilsMessengerEXT rawMessenger = VK_NULL_HANDLE;
    if (enableDebugUtils) {
        const auto createMessengerFn = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(rawInstance, "vkCreateDebugUtilsMessengerEXT")
        );
        if (!createMessengerFn) {
            warnings.emplace_back(
                "vkGetInstanceProcAddr failed to load vkCreateDebugUtilsMessengerEXT; "
                "continuing without debug messenger."
            );
        } else {
            const VkResult msgRes = createMessengerFn(
                rawInstance, &debugCreateInfo, nullptr, &rawMessenger
            );
            if (msgRes != VK_SUCCESS || rawMessenger == VK_NULL_HANDLE) {
                warnings.emplace_back(
                    "vkCreateDebugUtilsMessengerEXT failed (VkResult " +
                    std::to_string(static_cast<int>(msgRes)) +
                    "); continuing without debug messenger."
                );
                rawMessenger = VK_NULL_HANDLE;
            } else {
                diag.debug_messenger_created = true;
            }
        }
    }

    return VulkanInstance(rawInstance, rawMessenger, std::move(diag));
}

VulkanInstance::VulkanInstance(
    VkInstance instance,
    VkDebugUtilsMessengerEXT debug_messenger,
    VulkanInstanceDiagnostics diagnostics
) noexcept
    : instance_(instance)
    , debug_messenger_(debug_messenger)
    , diagnostics_(std::move(diagnostics)) {}

VulkanInstance::~VulkanInstance() {
    release();
}

VulkanInstance::VulkanInstance(VulkanInstance&& other) noexcept
    : instance_(std::exchange(other.instance_, VK_NULL_HANDLE))
    , debug_messenger_(std::exchange(other.debug_messenger_, VK_NULL_HANDLE))
    , diagnostics_(std::move(other.diagnostics_)) {}

VulkanInstance& VulkanInstance::operator=(VulkanInstance&& other) noexcept {
    if (this != &other) {
        release();
        instance_ = std::exchange(other.instance_, VK_NULL_HANDLE);
        debug_messenger_ = std::exchange(other.debug_messenger_, VK_NULL_HANDLE);
        diagnostics_ = std::move(other.diagnostics_);
    }
    return *this;
}

void VulkanInstance::release() noexcept {
    if (instance_ != VK_NULL_HANDLE && debug_messenger_ != VK_NULL_HANDLE) {
        const auto destroyMessengerFn = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance_, "vkDestroyDebugUtilsMessengerEXT")
        );
        if (destroyMessengerFn) {
            destroyMessengerFn(instance_, debug_messenger_, nullptr);
        }
        debug_messenger_ = VK_NULL_HANDLE;
    }

    if (instance_ != VK_NULL_HANDLE) {
        vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
}

VkInstance VulkanInstance::handle() const noexcept {
    return instance_;
}

const VulkanInstanceDiagnostics& VulkanInstance::diagnostics() const noexcept {
    return diagnostics_;
}

} // namespace offroad::renderer
