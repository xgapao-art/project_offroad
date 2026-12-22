#include "app/MainMenuUi.hpp"

#include <imgui.h>
#include <imgui_impl_sdl3.h>
#include <imgui_impl_vulkan.h>

#include <SDL3/SDL.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <iostream>
#include <system_error>

namespace offroad::app {

namespace {

constexpr const char* kCzechExtraGlyphs = "áéíóúůýčďěňřšťžÁÉÍÓÚŮÝČĎĚŇŘŠŤŽ";

constexpr std::array<std::pair<int, int>, 5> kDefaultResolutionPresets{{
    {1280, 720},
    {1600, 900},
    {1920, 1080},
    {2560, 1440},
    {3840, 2160}
}};

void buildCzechGlyphRanges(ImVector<ImWchar>& outRanges) {
    ImFontGlyphRangesBuilder builder;
    builder.AddRanges(ImGui::GetIO().Fonts->GetGlyphRangesDefault());
    builder.AddText(kCzechExtraGlyphs);
    builder.BuildRanges(&outRanges);
}

std::filesystem::path findFontFile(const std::filesystem::path& fontsDir) {
    if (fontsDir.empty()) {
        return {};
    }
    std::error_code ec;
    if (!std::filesystem::exists(fontsDir, ec) || !std::filesystem::is_directory(fontsDir, ec)) {
        return {};
    }
    const std::filesystem::path preferred = fontsDir / "menu_font.ttf";
    if (std::filesystem::is_regular_file(preferred, ec)) {
        return preferred;
    }
    for (const auto& entry : std::filesystem::directory_iterator(fontsDir, ec)) {
        if (ec) {
            break;
        }
        if (!entry.is_regular_file(ec)) {
            continue;
        }
        const auto ext = entry.path().extension().string();
        if (ext == ".ttf" || ext == ".TTF") {
            return entry.path();
        }
    }
    return {};
}

} // namespace

MainMenuUi::~MainMenuUi() {
    shutdown();
}

bool MainMenuUi::init(const MainMenuVulkanInitInfo& info, std::string& error) {
    shutdown();

    if (!info.window || info.instance == VK_NULL_HANDLE ||
        info.physical_device == VK_NULL_HANDLE || info.device == VK_NULL_HANDLE ||
        info.graphics_queue == VK_NULL_HANDLE) {
        error = "Invalid Vulkan or SDL3 handles provided to MainMenuUi::init().";
        return false;
    }

    constexpr std::array<VkDescriptorPoolSize, 1> kPoolSizes{{
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 16}
    }};
    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    poolInfo.maxSets = 16;
    poolInfo.poolSizeCount = static_cast<std::uint32_t>(kPoolSizes.size());
    poolInfo.pPoolSizes = kPoolSizes.data();

    const VkResult poolRes = vkCreateDescriptorPool(info.device, &poolInfo, nullptr, &descriptor_pool_);
    if (poolRes != VK_SUCCESS || descriptor_pool_ == VK_NULL_HANDLE) {
        error = "vkCreateDescriptorPool failed for MainMenuUi (VkResult " +
                std::to_string(static_cast<int>(poolRes)) + ").";
        return false;
    }
    device_ = info.device;

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.LogFilename = nullptr;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;

    applyStyle();
    loadMenuFont(info.fonts_dir);

    if (!ImGui_ImplSDL3_InitForVulkan(info.window)) {
        error = "ImGui_ImplSDL3_InitForVulkan failed.";
        shutdown();
        return false;
    }

    const VkFormat colorFormat = info.color_format;
    ImGui_ImplVulkan_InitInfo vkInfo{};
    vkInfo.ApiVersion = VK_API_VERSION_1_3;
    vkInfo.Instance = info.instance;
    vkInfo.PhysicalDevice = info.physical_device;
    vkInfo.Device = info.device;
    vkInfo.QueueFamily = info.graphics_queue_family;
    vkInfo.Queue = info.graphics_queue;
    vkInfo.DescriptorPool = descriptor_pool_;
    vkInfo.MinImageCount = std::max(2u, info.min_image_count);
    vkInfo.ImageCount = std::max(vkInfo.MinImageCount, info.image_count);
    vkInfo.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    vkInfo.UseDynamicRendering = true;
    vkInfo.PipelineRenderingCreateInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    vkInfo.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
    vkInfo.PipelineRenderingCreateInfo.pColorAttachmentFormats = &colorFormat;
    vkInfo.PipelineRenderingCreateInfo.depthAttachmentFormat = info.depth_format;

    if (!ImGui_ImplVulkan_Init(&vkInfo)) {
        error = "ImGui_ImplVulkan_Init failed.";
        ImGui_ImplSDL3_Shutdown();
        ImGui::DestroyContext();
        vkDestroyDescriptorPool(device_, descriptor_pool_, nullptr);
        descriptor_pool_ = VK_NULL_HANDLE;
        device_ = VK_NULL_HANDLE;
        return false;
    }

    initialized_ = true;
    has_draw_data_ = false;
    selected_index_ = 0;
    prev_state_ = AppState::MainMenu;
    error.clear();
    return true;
}

void MainMenuUi::shutdown() noexcept {
    if (initialized_) {
        ImGui_ImplVulkan_Shutdown();
        ImGui_ImplSDL3_Shutdown();
        ImGui::DestroyContext();
        initialized_ = false;
    }
    if (descriptor_pool_ != VK_NULL_HANDLE && device_ != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(device_, descriptor_pool_, nullptr);
        descriptor_pool_ = VK_NULL_HANDLE;
    }
    device_ = VK_NULL_HANDLE;
    has_draw_data_ = false;
}

void MainMenuUi::processSdlEvent(const SDL_Event& event) noexcept {
    if (!initialized_ || prev_state_ == AppState::Playing) {
        return;
    }
    // Never forward auto-repeated Esc presses to ImGui menu navigation.
    if (event.type == SDL_EVENT_KEY_DOWN &&
        event.key.repeat &&
        event.key.scancode == SDL_SCANCODE_ESCAPE) {
        return;
    }
    ImGui_ImplSDL3_ProcessEvent(&event);
}

void MainMenuUi::clearInputState() noexcept {
    if (!initialized_) {
        return;
    }
    ImGuiIO& io = ImGui::GetIO();
    io.ClearEventsQueue();
    io.ClearInputKeys();
    io.ClearInputMouse();
}

void MainMenuUi::markPlaying() noexcept {
    prev_state_ = AppState::Playing;
    has_draw_data_ = false;
    clearInputState();
}

void MainMenuUi::enterMenuState(AppState state) noexcept {
    prev_state_ = state;
    selected_index_ = 0;
    has_draw_data_ = false;
    clearInputState();
}

void MainMenuUi::discoverLanguages(const std::filesystem::path& langDir) {
    available_languages_.clear();
    std::error_code ec;
    if (!langDir.empty() && std::filesystem::exists(langDir, ec) &&
        std::filesystem::is_directory(langDir, ec)) {
        for (const auto& entry : std::filesystem::directory_iterator(langDir, ec)) {
            if (ec) {
                break;
            }
            if (!entry.is_regular_file(ec)) {
                continue;
            }
            if (entry.path().extension() == ".json") {
                const std::string code = entry.path().stem().string();
                if (!code.empty()) {
                    available_languages_.push_back(code);
                }
            }
        }
    }
    if (available_languages_.empty()) {
        available_languages_.push_back("en");
        available_languages_.push_back("cs");
    }
    std::sort(available_languages_.begin(), available_languages_.end());
    available_languages_.erase(
        std::unique(available_languages_.begin(), available_languages_.end()),
        available_languages_.end()
    );
    if (std::find(available_languages_.begin(), available_languages_.end(), draft_config_.language) ==
        available_languages_.end()) {
        available_languages_.push_back(draft_config_.language);
    }
}

void MainMenuUi::buildResolutionPresets(int currentW, int currentH) {
    resolution_presets_.assign(kDefaultResolutionPresets.begin(), kDefaultResolutionPresets.end());
    const auto curPair = std::make_pair(currentW, currentH);
    if (currentW > 0 && currentH > 0 &&
        std::find(resolution_presets_.begin(), resolution_presets_.end(), curPair) ==
            resolution_presets_.end()) {
        resolution_presets_.push_back(curPair);
        std::sort(resolution_presets_.begin(), resolution_presets_.end());
    }
}

void MainMenuUi::beginSettingsEdit(
    const offroad::core::AppConfig& currentConfig,
    const std::filesystem::path& langDir,
    const std::vector<GpuChoiceOption>& availableGpus,
    const std::string& activeGpuUuid
) {
    draft_config_ = currentConfig;
    discoverLanguages(langDir);
    buildResolutionPresets(currentConfig.display.width, currentConfig.display.height);
    available_gpus_ = availableGpus;
    active_gpu_uuid_ = activeGpuUuid;
    show_saved_feedback_ = false;
    show_restart_required_ = false;
}

void MainMenuUi::setSettingsFeedback(bool saved, bool restartRequired) noexcept {
    show_saved_feedback_ = saved;
    show_restart_required_ = restartRequired;
}

void MainMenuUi::setMinImageCount(std::uint32_t minImageCount) noexcept {
    if (!initialized_) {
        return;
    }
    ImGui_ImplVulkan_SetMinImageCount(std::max(2u, minImageCount));
}

void MainMenuUi::applyStyle() noexcept {
    ImGui::StyleColorsDark();
    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowRounding = 14.0f;
    style.FrameRounding = 8.0f;
    style.WindowPadding = ImVec2(36.0f, 30.0f);
    style.FramePadding = ImVec2(14.0f, 10.0f);
    style.ItemSpacing = ImVec2(10.0f, 12.0f);
    style.WindowBorderSize = 1.0f;
    style.FrameBorderSize = 0.0f;

    ImVec4* c = style.Colors;
    c[ImGuiCol_WindowBg] = ImVec4(0.06f, 0.08f, 0.11f, 0.84f);
    c[ImGuiCol_PopupBg] = ImVec4(0.08f, 0.10f, 0.14f, 0.96f);
    c[ImGuiCol_Border] = ImVec4(0.85f, 0.90f, 0.96f, 0.16f);
    c[ImGuiCol_Text] = ImVec4(0.94f, 0.96f, 0.98f, 1.0f);
    c[ImGuiCol_FrameBg] = ImVec4(0.13f, 0.17f, 0.22f, 0.90f);
    c[ImGuiCol_FrameBgHovered] = ImVec4(0.18f, 0.25f, 0.32f, 0.95f);
    c[ImGuiCol_FrameBgActive] = ImVec4(0.22f, 0.36f, 0.30f, 1.0f);
    c[ImGuiCol_Header] = ImVec4(0.20f, 0.42f, 0.32f, 0.88f);
    c[ImGuiCol_HeaderHovered] = ImVec4(0.24f, 0.48f, 0.36f, 0.95f);
    c[ImGuiCol_HeaderActive] = ImVec4(0.19f, 0.40f, 0.29f, 1.0f);
    c[ImGuiCol_CheckMark] = ImVec4(0.38f, 0.82f, 0.58f, 1.0f);
    c[ImGuiCol_SliderGrab] = ImVec4(0.32f, 0.68f, 0.49f, 0.95f);
    c[ImGuiCol_SliderGrabActive] = ImVec4(0.42f, 0.80f, 0.58f, 1.0f);
    c[ImGuiCol_Button] = ImVec4(0.14f, 0.18f, 0.23f, 0.88f);
    c[ImGuiCol_ButtonHovered] = ImVec4(0.24f, 0.48f, 0.36f, 0.95f);
    c[ImGuiCol_ButtonActive] = ImVec4(0.19f, 0.40f, 0.29f, 1.0f);
}

void MainMenuUi::loadMenuFont(const std::filesystem::path& fontsDir) {
    ImGuiIO& io = ImGui::GetIO();
    const std::filesystem::path fontPath = findFontFile(fontsDir);
    if (fontPath.empty()) {
        std::cout << "[MainMenu] No .ttf font found in '" << fontsDir.string()
                  << "'; using built-in ImGui font.\n";
        ImFontConfig cfg;
        cfg.SizePixels = 20.0f;
        io.Fonts->AddFontDefault(&cfg);
        return;
    }

    static ImVector<ImWchar> sCzechRanges;
    sCzechRanges.clear();
    buildCzechGlyphRanges(sCzechRanges);
    const std::string fontPathStr = fontPath.string();
    ImFont* loaded = io.Fonts->AddFontFromFileTTF(fontPathStr.c_str(), 22.0f, nullptr, sCzechRanges.Data);
    if (!loaded) {
        std::cout << "[MainMenu] Failed to load font '" << fontPathStr
                  << "'; falling back to built-in ImGui font.\n";
        ImFontConfig cfg;
        cfg.SizePixels = 20.0f;
        io.Fonts->AddFontDefault(&cfg);
        return;
    }
    std::cout << "[MainMenu] Loaded menu font: " << fontPathStr << '\n';
}

MainMenuAction MainMenuUi::buildFrame(
    AppState state,
    const offroad::core::Localization& loc
) {
    has_draw_data_ = false;
    if (!initialized_ || state == AppState::Playing) {
        prev_state_ = state;
        return MainMenuAction::None;
    }

    const bool justTransitioned = (state != prev_state_);
    if (justTransitioned) {
        selected_index_ = 0;
        prev_state_ = state;
        clearInputState();
    }

    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplSDL3_NewFrame();
    ImGui::NewFrame();

    MainMenuAction action = MainMenuAction::None;

    if (!justTransitioned) {
        if (state == AppState::Settings) {
            if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
                action = MainMenuAction::Back;
            }
        } else {
            const int itemCount = (state == AppState::Paused) ? 4 : 3;
            if (ImGui::IsKeyPressed(ImGuiKey_UpArrow, false) || ImGui::IsKeyPressed(ImGuiKey_W, false)) {
                selected_index_ = (selected_index_ + itemCount - 1) % itemCount;
            }
            if (ImGui::IsKeyPressed(ImGuiKey_DownArrow, false) || ImGui::IsKeyPressed(ImGuiKey_S, false)) {
                selected_index_ = (selected_index_ + 1) % itemCount;
            }
            if (state == AppState::Paused && ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
                action = MainMenuAction::Continue;
            }
        }
    }
    const bool enterPressed = !justTransitioned &&
        (state != AppState::Settings) &&
        (ImGui::IsKeyPressed(ImGuiKey_Enter, false) ||
         ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false));

    const ImGuiIO& io = ImGui::GetIO();
    const ImVec2 displaySize = io.DisplaySize;
    const ImVec2 center(displaySize.x * 0.5f, displaySize.y * 0.5f);
    const float windowWidth = (state == AppState::Settings) ? 580.0f : 360.0f;
    ImGui::SetNextWindowPos(center, ImGuiCond_Always, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSize(ImVec2(windowWidth, 0.0f), ImGuiCond_Always);

    constexpr ImGuiWindowFlags kMenuFlags =
        ImGuiWindowFlags_NoTitleBar |
        ImGuiWindowFlags_NoResize |
        ImGuiWindowFlags_NoMove |
        ImGuiWindowFlags_NoCollapse |
        ImGuiWindowFlags_NoSavedSettings |
        ImGuiWindowFlags_AlwaysAutoResize |
        ImGuiWindowFlags_NoScrollbar |
        ImGuiWindowFlags_NoScrollWithMouse;

    if (ImGui::Begin("##ProjectOffroadMainMenu", nullptr, kMenuFlags)) {
        const char* titleText = (state == AppState::Settings)
            ? loc.trC("settings.title")
            : loc.trC("menu.title");

        ImGui::SetWindowFontScale(1.35f);
        const float titleWidth = ImGui::CalcTextSize(titleText).x;
        const float availWidth = ImGui::GetContentRegionAvail().x;
        if (titleWidth < availWidth) {
            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + (availWidth - titleWidth) * 0.5f);
        }
        ImGui::TextUnformatted(titleText);
        ImGui::SetWindowFontScale(1.0f);
        ImGui::Dummy(ImVec2(0.0f, 10.0f));

        const float buttonWidth = ImGui::GetContentRegionAvail().x;
        const ImVec2 buttonSize(buttonWidth, 44.0f);
        const ImVec4 accentFocused(0.24f, 0.48f, 0.36f, 0.95f);

        auto menuButton = [&](int idx, const char* label) -> bool {
            const bool isSelected = (selected_index_ == idx);
            if (isSelected) {
                ImGui::PushStyleColor(ImGuiCol_Button, accentFocused);
            }
            const bool clicked = ImGui::Button(label, buttonSize);
            if (ImGui::IsItemHovered()) {
                selected_index_ = idx;
            }
            if (isSelected) {
                ImGui::PopStyleColor();
            }
            return clicked;
        };

        if (state == AppState::MainMenu) {
            if (menuButton(0, loc.trC("menu.start")) || (enterPressed && selected_index_ == 0)) {
                action = MainMenuAction::Start;
            } else if (menuButton(1, loc.trC("menu.settings")) || (enterPressed && selected_index_ == 1)) {
                action = MainMenuAction::OpenSettings;
            } else if (menuButton(2, loc.trC("menu.exit")) || (enterPressed && selected_index_ == 2)) {
                action = MainMenuAction::Exit;
            }
        } else if (state == AppState::Paused) {
            if (menuButton(0, loc.trC("menu.continue")) || (enterPressed && selected_index_ == 0)) {
                action = MainMenuAction::Continue;
            } else if (menuButton(1, loc.trC("menu.restart")) || (enterPressed && selected_index_ == 1)) {
                action = MainMenuAction::Restart;
            } else if (menuButton(2, loc.trC("menu.settings")) || (enterPressed && selected_index_ == 2)) {
                action = MainMenuAction::OpenSettings;
            } else if (menuButton(3, loc.trC("menu.exit")) || (enterPressed && selected_index_ == 3)) {
                action = MainMenuAction::Exit;
            }
        } else {
            // Interactive Settings panel backed by draft_config_.
            float maxLabelW = 0.0f;
            for (const char* key : {
                "settings.language",
                "settings.resolution",
                "settings.window_mode",
                "settings.vsync",
                "settings.max_fps",
                "settings.gpu"
            }) {
                maxLabelW = std::max(maxLabelW, ImGui::CalcTextSize(loc.trC(key)).x);
            }
            const float labelColW = std::max(210.0f, maxLabelW + 28.0f);
            const float fieldW = std::max(180.0f, availWidth - labelColW);

            auto rowLabel = [&](const char* label) {
                ImGui::AlignTextToFramePadding();
                ImGui::TextUnformatted(label);
                ImGui::SameLine(labelColW);
                ImGui::SetNextItemWidth(fieldW);
            };

            // Language
            rowLabel(loc.trC("settings.language"));
            if (ImGui::BeginCombo("##lang", draft_config_.language.c_str())) {
                for (const auto& code : available_languages_) {
                    const bool isSel = (code == draft_config_.language);
                    if (ImGui::Selectable(code.c_str(), isSel)) {
                        draft_config_.language = code;
                        show_saved_feedback_ = false;
                    }
                    if (isSel) {
                        ImGui::SetItemDefaultFocus();
                    }
                }
                ImGui::EndCombo();
            }

            // Resolution
            char curResBuf[64]{};
            std::snprintf(curResBuf, sizeof(curResBuf), "%dx%d",
                          draft_config_.display.width, draft_config_.display.height);
            rowLabel(loc.trC("settings.resolution"));
            if (ImGui::BeginCombo("##resolution", curResBuf)) {
                for (const auto& res : resolution_presets_) {
                    char buf[64]{};
                    std::snprintf(buf, sizeof(buf), "%dx%d", res.first, res.second);
                    const bool isSel =
                        (res.first == draft_config_.display.width &&
                         res.second == draft_config_.display.height);
                    if (ImGui::Selectable(buf, isSel)) {
                        draft_config_.display.width = res.first;
                        draft_config_.display.height = res.second;
                        show_saved_feedback_ = false;
                    }
                    if (isSel) {
                        ImGui::SetItemDefaultFocus();
                    }
                }
                ImGui::EndCombo();
            }

            // Display Mode (Windowed / Borderless / Fullscreen)
            int modeIdx = 0;
            if (draft_config_.display.fullscreen) {
                modeIdx = 2;
            } else if (draft_config_.display.borderless) {
                modeIdx = 1;
            }
            const char* modeLabels[3] = {
                loc.trC("settings.mode.windowed"),
                loc.trC("settings.mode.borderless"),
                loc.trC("settings.mode.fullscreen")
            };
            rowLabel(loc.trC("settings.window_mode"));
            if (ImGui::BeginCombo("##window_mode", modeLabels[modeIdx])) {
                for (int i = 0; i < 3; ++i) {
                    const bool isSel = (i == modeIdx);
                    if (ImGui::Selectable(modeLabels[i], isSel)) {
                        draft_config_.display.fullscreen = (i == 2);
                        draft_config_.display.borderless = (i == 1);
                        show_saved_feedback_ = false;
                    }
                    if (isSel) {
                        ImGui::SetItemDefaultFocus();
                    }
                }
                ImGui::EndCombo();
            }

            // VSync
            rowLabel(loc.trC("settings.vsync"));
            if (ImGui::Checkbox("##vsync", &draft_config_.graphics.vsync)) {
                show_saved_feedback_ = false;
            }

            // Max FPS (0 = Unlimited, range [0, 1000])
            rowLabel(loc.trC("settings.max_fps"));
            int maxFps = std::clamp(draft_config_.performance.max_fps, 0, 1000);
            const char* fpsFmt = (maxFps == 0) ? loc.trC("settings.max_fps.unlimited") : "%d";
            const float inputW = 90.0f;
            const float sliderW = std::max(80.0f, fieldW - inputW - 8.0f);
            ImGui::SetNextItemWidth(sliderW);
            if (ImGui::SliderInt("##max_fps_slider", &maxFps, 0, 240, fpsFmt)) {
                draft_config_.performance.max_fps = std::clamp(maxFps, 0, 1000);
                show_saved_feedback_ = false;
            }
            ImGui::SameLine();
            ImGui::SetNextItemWidth(inputW);
            if (ImGui::InputInt("##max_fps_input", &maxFps, 0, 0)) {
                draft_config_.performance.max_fps = std::clamp(maxFps, 0, 1000);
                show_saved_feedback_ = false;
            }

            // Preferred Graphics Card (shown only on multi-GPU systems; requires restart)
            if (available_gpus_.size() > 1) {
                const bool isAuto =
                    (draft_config_.graphics.gpu_selection == offroad::core::GpuSelection::Automatic) ||
                    draft_config_.graphics.preferred_gpu_uuid.empty();
                std::string currentGpuLabel = loc.trC("settings.gpu.auto");
                bool foundInList = isAuto;
                if (!isAuto) {
                    for (const auto& gpu : available_gpus_) {
                        if (gpu.uuid == draft_config_.graphics.preferred_gpu_uuid) {
                            currentGpuLabel = gpu.display_name;
                            foundInList = true;
                            break;
                        }
                    }
                    if (!foundInList) {
                        currentGpuLabel = draft_config_.graphics.preferred_gpu_uuid;
                    }
                }

                rowLabel(loc.trC("settings.gpu"));
                if (ImGui::BeginCombo("##gpu", currentGpuLabel.c_str())) {
                    if (ImGui::Selectable(loc.trC("settings.gpu.auto"), isAuto)) {
                        draft_config_.graphics.gpu_selection = offroad::core::GpuSelection::Automatic;
                        draft_config_.graphics.preferred_gpu_uuid.clear();
                        show_saved_feedback_ = false;
                    }
                    if (isAuto) {
                        ImGui::SetItemDefaultFocus();
                    }
                    for (const auto& gpu : available_gpus_) {
                        const bool isSel = (!isAuto && gpu.uuid == draft_config_.graphics.preferred_gpu_uuid);
                        if (ImGui::Selectable(gpu.display_name.c_str(), isSel)) {
                            draft_config_.graphics.gpu_selection = offroad::core::GpuSelection::Preferred;
                            draft_config_.graphics.preferred_gpu_uuid = gpu.uuid;
                            show_saved_feedback_ = false;
                        }
                        if (isSel) {
                            ImGui::SetItemDefaultFocus();
                        }
                    }
                    if (!foundInList) {
                        if (ImGui::Selectable(draft_config_.graphics.preferred_gpu_uuid.c_str(), true)) {
                            show_saved_feedback_ = false;
                        }
                        ImGui::SetItemDefaultFocus();
                    }
                    ImGui::EndCombo();
                }
            }

            if (show_saved_feedback_) {
                ImGui::Dummy(ImVec2(0.0f, 4.0f));
                ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.45f, 0.88f, 0.62f, 1.0f));
                ImGui::TextUnformatted(loc.trC("settings.saved"));
                ImGui::PopStyleColor();
            }
            if (show_restart_required_) {
                ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.95f, 0.78f, 0.38f, 1.0f));
                ImGui::TextUnformatted(loc.trC("settings.restart_required"));
                ImGui::PopStyleColor();
            }

            ImGui::Dummy(ImVec2(0.0f, 10.0f));
            const float halfW = (availWidth - 12.0f) * 0.5f;
            ImGui::PushStyleColor(ImGuiCol_Button, accentFocused);
            if (ImGui::Button(loc.trC("settings.apply"), ImVec2(halfW, 42.0f))) {
                action = MainMenuAction::ApplySettings;
            }
            ImGui::PopStyleColor();
            ImGui::SameLine(0.0f, 12.0f);
            if (ImGui::Button(loc.trC("settings.back"), ImVec2(halfW, 42.0f))) {
                action = MainMenuAction::Back;
            }
        }
    }
    ImGui::End();

    ImGui::Render();
    has_draw_data_ = (ImGui::GetDrawData() != nullptr);
    return action;
}

void MainMenuUi::recordDrawData(VkCommandBuffer cmd) noexcept {
    if (!initialized_ || !has_draw_data_ || cmd == VK_NULL_HANDLE) {
        return;
    }
    if (ImDrawData* drawData = ImGui::GetDrawData()) {
        ImGui_ImplVulkan_RenderDrawData(drawData, cmd);
    }
}

} // namespace offroad::app
