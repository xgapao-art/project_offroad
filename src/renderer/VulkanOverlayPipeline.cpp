#include "renderer/VulkanOverlayPipeline.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <utility>
#include <vector>

namespace offroad::renderer {
namespace {

// Compact 5x7 ASCII bitmap font (columns=5, rows=7; each byte is a row, bits 4..0 left-to-right).
constexpr std::array<std::array<std::uint8_t, 7>, 95> kFont5x7 = {{
    {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, // ' ' (32)
    {0x04, 0x04, 0x04, 0x04, 0x00, 0x00, 0x04}, // '!'
    {0x0A, 0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00}, // '"'
    {0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A}, // '#'
    {0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04}, // '$'
    {0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03}, // '%'
    {0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D}, // '&'
    {0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00}, // '\''
    {0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02}, // '('
    {0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08}, // ')'
    {0x00, 0x04, 0x15, 0x0E, 0x15, 0x04, 0x00}, // '*'
    {0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00}, // '+'
    {0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08}, // ','
    {0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00}, // '-'
    {0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C}, // '.'
    {0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x00}, // '/'
    {0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E}, // '0'
    {0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E}, // '1'
    {0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F}, // '2'
    {0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E}, // '3'
    {0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02}, // '4'
    {0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E}, // '5'
    {0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E}, // '6'
    {0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08}, // '7'
    {0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E}, // '8'
    {0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C}, // '9'
    {0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00}, // ':'
    {0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x04, 0x08}, // ';'
    {0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02}, // '<'
    {0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00}, // '='
    {0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08}, // '>'
    {0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04}, // '?'
    {0x0E, 0x11, 0x01, 0x0D, 0x15, 0x15, 0x0E}, // '@'
    {0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11}, // 'A'
    {0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E}, // 'B'
    {0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E}, // 'C'
    {0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C}, // 'D'
    {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F}, // 'E'
    {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10}, // 'F'
    {0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F}, // 'G'
    {0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11}, // 'H'
    {0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E}, // 'I'
    {0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C}, // 'J'
    {0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11}, // 'K'
    {0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F}, // 'L'
    {0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11}, // 'M'
    {0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11}, // 'N'
    {0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E}, // 'O'
    {0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10}, // 'P'
    {0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D}, // 'Q'
    {0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11}, // 'R'
    {0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E}, // 'S'
    {0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04}, // 'T'
    {0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E}, // 'U'
    {0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04}, // 'V'
    {0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11}, // 'W'
    {0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11}, // 'X'
    {0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04}, // 'Y'
    {0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F}, // 'Z'
    {0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E}, // '['
    {0x00, 0x10, 0x08, 0x04, 0x02, 0x01, 0x00}, // '\'
    {0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E}, // ']'
    {0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00}, // '^'
    {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F}, // '_'
    {0x08, 0x04, 0x02, 0x00, 0x00, 0x00, 0x00}, // '`'
    {0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F}, // 'a'
    {0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x1E}, // 'b'
    {0x00, 0x00, 0x0E, 0x11, 0x10, 0x11, 0x0E}, // 'c'
    {0x01, 0x01, 0x0F, 0x11, 0x11, 0x11, 0x0F}, // 'd'
    {0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E}, // 'e'
    {0x06, 0x09, 0x08, 0x1C, 0x08, 0x08, 0x08}, // 'f'
    {0x00, 0x00, 0x0F, 0x11, 0x0F, 0x01, 0x0E}, // 'g'
    {0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x11}, // 'h'
    {0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E}, // 'i'
    {0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C}, // 'j'
    {0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12}, // 'k'
    {0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E}, // 'l'
    {0x00, 0x00, 0x1A, 0x15, 0x15, 0x11, 0x11}, // 'm'
    {0x00, 0x00, 0x1E, 0x11, 0x11, 0x11, 0x11}, // 'n'
    {0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E}, // 'o'
    {0x00, 0x00, 0x1E, 0x11, 0x1E, 0x10, 0x10}, // 'p'
    {0x00, 0x00, 0x0F, 0x11, 0x0F, 0x01, 0x01}, // 'q'
    {0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10}, // 'r'
    {0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E}, // 's'
    {0x08, 0x08, 0x1C, 0x08, 0x08, 0x09, 0x06}, // 't'
    {0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D}, // 'u'
    {0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04}, // 'v'
    {0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A}, // 'w'
    {0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11}, // 'x'
    {0x00, 0x00, 0x11, 0x11, 0x0F, 0x01, 0x0E}, // 'y'
    {0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F}, // 'z'
    {0x02, 0x04, 0x04, 0x08, 0x04, 0x04, 0x02}, // '{'
    {0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04}, // '|'
    {0x08, 0x04, 0x04, 0x02, 0x04, 0x04, 0x08}, // '}'
    {0x00, 0x08, 0x15, 0x02, 0x00, 0x00, 0x00}  // '~'
}};

bool readSpirvBytes(
    const std::filesystem::path& path,
    std::vector<std::uint8_t>& outBytes,
    std::string& error
) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        error = "Failed to open SPIR-V shader file '" + path.string() + "'.";
        return false;
    }

    const std::ifstream::pos_type endPos = file.tellg();
    if (endPos <= 0) {
        error = "SPIR-V shader file '" + path.string() + "' is empty.";
        return false;
    }

    outBytes.resize(static_cast<std::size_t>(endPos));
    file.seekg(0, std::ios::beg);
    if (!file.read(reinterpret_cast<char*>(outBytes.data()), endPos)) {
        error = "Failed to read SPIR-V shader file '" + path.string() + "'.";
        return false;
    }

    return true;
}

struct ScopedShaderModule {
    VkDevice device = VK_NULL_HANDLE;
    VkShaderModule module = VK_NULL_HANDLE;
    MeshPipelineOps::DestroyShaderModuleFn destroy = nullptr;

    ~ScopedShaderModule() {
        if (device != VK_NULL_HANDLE && module != VK_NULL_HANDLE && destroy) {
            destroy(device, module, nullptr);
        }
    }
};

void emitQuad(
    float x0,
    float y0,
    float x1,
    float y1,
    const std::array<float, 4>& color,
    std::span<OverlayVertex> outVertices,
    std::size_t& writeIndex
) noexcept {
    if (writeIndex + 6 > outVertices.size()) {
        return;
    }
    const OverlayVertex v00{x0, y0, color[0], color[1], color[2], color[3]};
    const OverlayVertex v10{x1, y0, color[0], color[1], color[2], color[3]};
    const OverlayVertex v11{x1, y1, color[0], color[1], color[2], color[3]};
    const OverlayVertex v01{x0, y1, color[0], color[1], color[2], color[3]};
    outVertices[writeIndex++] = v00;
    outVertices[writeIndex++] = v10;
    outVertices[writeIndex++] = v11;
    outVertices[writeIndex++] = v00;
    outVertices[writeIndex++] = v11;
    outVertices[writeIndex++] = v01;
}

void emitArcRing(
    float cx,
    float cy,
    float innerRadius,
    float outerRadius,
    float startAngleRad,
    float endAngleRad,
    int segments,
    const std::array<float, 4>& color,
    std::span<OverlayVertex> outVertices,
    std::size_t& writeIndex
) noexcept {
    if (segments <= 0 || writeIndex + static_cast<std::size_t>(segments) * 6 > outVertices.size()) {
        return;
    }
    const float step = (endAngleRad - startAngleRad) / static_cast<float>(segments);
    for (int i = 0; i < segments; ++i) {
        const float a0 = startAngleRad + static_cast<float>(i) * step;
        const float a1 = a0 + step;
        const float c0 = std::cos(a0);
        const float s0 = std::sin(a0);
        const float c1 = std::cos(a1);
        const float s1 = std::sin(a1);

        const OverlayVertex i0{cx + c0 * innerRadius, cy + s0 * innerRadius, color[0], color[1], color[2], color[3]};
        const OverlayVertex o0{cx + c0 * outerRadius, cy + s0 * outerRadius, color[0], color[1], color[2], color[3]};
        const OverlayVertex o1{cx + c1 * outerRadius, cy + s1 * outerRadius, color[0], color[1], color[2], color[3]};
        const OverlayVertex i1{cx + c1 * innerRadius, cy + s1 * innerRadius, color[0], color[1], color[2], color[3]};

        outVertices[writeIndex++] = i0;
        outVertices[writeIndex++] = o0;
        outVertices[writeIndex++] = o1;
        outVertices[writeIndex++] = i0;
        outVertices[writeIndex++] = o1;
        outVertices[writeIndex++] = i1;
    }
}

enum class DiacriticMark : std::uint8_t {
    None = 0,
    Acute,
    Caron,
    Ring
};

struct DecodedGlyph {
    char base = '?';
    DiacriticMark mark = DiacriticMark::None;
};

DecodedGlyph decodeUtf8Glyph(std::string_view text, std::size_t& idx) noexcept {
    const unsigned char b0 = static_cast<unsigned char>(text[idx++]);
    if (b0 < 0x80u) {
        return DecodedGlyph{static_cast<char>(b0), DiacriticMark::None};
    }
    if ((b0 & 0xE0u) == 0xC0u && idx < text.size()) {
        const unsigned char b1 = static_cast<unsigned char>(text[idx]);
        if ((b1 & 0xC0u) == 0x80u) {
            ++idx;
            const std::uint32_t cp =
                ((static_cast<std::uint32_t>(b0 & 0x1Fu)) << 6u) |
                static_cast<std::uint32_t>(b1 & 0x3Fu);
            switch (cp) {
                case 0x00C1: return {'A', DiacriticMark::Acute}; // Á
                case 0x00E1: return {'a', DiacriticMark::Acute}; // á
                case 0x00C9: return {'E', DiacriticMark::Acute}; // É
                case 0x00E9: return {'e', DiacriticMark::Acute}; // é
                case 0x00CD: return {'I', DiacriticMark::Acute}; // Í
                case 0x00ED: return {'i', DiacriticMark::Acute}; // í
                case 0x00D3: return {'O', DiacriticMark::Acute}; // Ó
                case 0x00F3: return {'o', DiacriticMark::Acute}; // ó
                case 0x00DA: return {'U', DiacriticMark::Acute}; // Ú
                case 0x00FA: return {'u', DiacriticMark::Acute}; // ú
                case 0x00DD: return {'Y', DiacriticMark::Acute}; // Ý
                case 0x00FD: return {'y', DiacriticMark::Acute}; // ý
                case 0x010C: return {'C', DiacriticMark::Caron}; // Č
                case 0x010D: return {'c', DiacriticMark::Caron}; // č
                case 0x010E: return {'D', DiacriticMark::Caron}; // Ď
                case 0x010F: return {'d', DiacriticMark::Caron}; // ď
                case 0x011A: return {'E', DiacriticMark::Caron}; // Ě
                case 0x011B: return {'e', DiacriticMark::Caron}; // ě
                case 0x0147: return {'N', DiacriticMark::Caron}; // Ň
                case 0x0148: return {'n', DiacriticMark::Caron}; // ň
                case 0x0158: return {'R', DiacriticMark::Caron}; // Ř
                case 0x0159: return {'r', DiacriticMark::Caron}; // ř
                case 0x0160: return {'S', DiacriticMark::Caron}; // Š
                case 0x0161: return {'s', DiacriticMark::Caron}; // š
                case 0x0164: return {'T', DiacriticMark::Caron}; // Ť
                case 0x0165: return {'t', DiacriticMark::Caron}; // ť
                case 0x016E: return {'U', DiacriticMark::Ring};  // Ů
                case 0x016F: return {'u', DiacriticMark::Ring};  // ů
                case 0x017D: return {'Z', DiacriticMark::Caron}; // Ž
                case 0x017E: return {'z', DiacriticMark::Caron}; // ž
                default: return {'?', DiacriticMark::None};
            }
        }
    } else if ((b0 & 0xF0u) == 0xE0u) {
        idx = std::min(idx + 2u, text.size());
    } else if ((b0 & 0xF8u) == 0xF0u) {
        idx = std::min(idx + 3u, text.size());
    }
    return DecodedGlyph{'?', DiacriticMark::None};
}

void emitDiacriticMark(
    DiacriticMark mark,
    float cursorX,
    float cursorY,
    float scale,
    const std::array<float, 4>& color,
    std::span<OverlayVertex> outVertices,
    std::size_t& writeIndex
) noexcept {
    if (mark == DiacriticMark::Acute) {
        emitQuad(cursorX + 3.0f * scale, cursorY - 2.0f * scale, cursorX + 4.0f * scale, cursorY - 1.0f * scale, color, outVertices, writeIndex);
        emitQuad(cursorX + 2.0f * scale, cursorY - 1.0f * scale, cursorX + 3.0f * scale, cursorY, color, outVertices, writeIndex);
    } else if (mark == DiacriticMark::Caron) {
        emitQuad(cursorX + 1.0f * scale, cursorY - 2.0f * scale, cursorX + 2.0f * scale, cursorY - 1.0f * scale, color, outVertices, writeIndex);
        emitQuad(cursorX + 3.0f * scale, cursorY - 2.0f * scale, cursorX + 4.0f * scale, cursorY - 1.0f * scale, color, outVertices, writeIndex);
        emitQuad(cursorX + 2.0f * scale, cursorY - 1.0f * scale, cursorX + 3.0f * scale, cursorY, color, outVertices, writeIndex);
    } else if (mark == DiacriticMark::Ring) {
        emitQuad(cursorX + 1.5f * scale, cursorY - 2.0f * scale, cursorX + 3.5f * scale, cursorY - 1.0f * scale, color, outVertices, writeIndex);
        emitQuad(cursorX + 1.5f * scale, cursorY - 0.5f * scale, cursorX + 3.5f * scale, cursorY, color, outVertices, writeIndex);
    }
}

void emitTextPass(
    std::string_view text,
    float originX,
    float originY,
    float scale,
    const std::array<float, 4>& color,
    std::span<OverlayVertex> outVertices,
    std::size_t& writeIndex
) noexcept {
    const float glyphAdvanceX = 6.0f * scale;
    const float lineAdvanceY = 10.0f * scale;
    float cursorX = originX;
    float cursorY = originY;

    std::size_t idx = 0;
    while (idx < text.size()) {
        const DecodedGlyph glyph = decodeUtf8Glyph(text, idx);
        if (glyph.base == '\n') {
            cursorX = originX;
            cursorY += lineAdvanceY;
            continue;
        }
        if (glyph.base == '\r') {
            continue;
        }

        const unsigned char uch = static_cast<unsigned char>(glyph.base);
        const std::size_t glyphIndex = (uch >= 32 && uch <= 126)
            ? static_cast<std::size_t>(uch - 32)
            : static_cast<std::size_t>('?' - 32);
        const auto& rows = kFont5x7[glyphIndex];

        if (glyph.mark != DiacriticMark::None) {
            emitDiacriticMark(glyph.mark, cursorX, cursorY, scale, color, outVertices, writeIndex);
        }

        for (std::size_t row = 0; row < rows.size(); ++row) {
            const std::uint8_t bits = rows[row];
            if (bits == 0) {
                continue;
            }
            const float y0 = cursorY + static_cast<float>(row) * scale;
            const float y1 = y0 + scale;

            int col = 0;
            while (col < 5) {
                const bool lit = (bits & (1u << (4 - col))) != 0;
                if (!lit) {
                    ++col;
                    continue;
                }
                const int runStart = col;
                while (col < 5 && ((bits & (1u << (4 - col))) != 0)) {
                    ++col;
                }
                const float x0 = cursorX + static_cast<float>(runStart) * scale;
                const float x1 = cursorX + static_cast<float>(col) * scale;
                emitQuad(x0, y0, x1, y1, color, outVertices, writeIndex);
            }
        }

        cursorX += glyphAdvanceX;
    }
}

void emitRoundedTireRect(
    float cx,
    float cy,
    float halfW,
    float halfH,
    const std::array<float, 4>& fillCol,
    const std::array<float, 4>& coreCol,
    std::span<OverlayVertex> outVertices,
    std::size_t& writeIndex
) noexcept {
    // Chamfered vertical tire silhouette (main body + top/bottom narrower tread caps + subtle inner rim core)
    emitQuad(cx - halfW, cy - halfH + 2.0f, cx + halfW, cy + halfH - 2.0f, fillCol, outVertices, writeIndex);
    emitQuad(cx - halfW + 1.5f, cy - halfH, cx + halfW - 1.5f, cy + halfH, fillCol, outVertices, writeIndex);
    emitQuad(cx - halfW + 2.2f, cy - halfH + 3.0f, cx + halfW - 2.2f, cy + halfH - 3.0f, coreCol, outVertices, writeIndex);
}

void emitDiffHubDiamond(
    float cx,
    float cy,
    float halfSize,
    bool locked,
    const std::array<float, 4>& outlineCol,
    const std::array<float, 4>& fillCol,
    std::span<OverlayVertex> outVertices,
    std::size_t& writeIndex
) noexcept {
    if (writeIndex + 18 > outVertices.size()) {
        return;
    }
    auto emitDiamond = [&](float r, const std::array<float, 4>& c) {
        if (writeIndex + 6 > outVertices.size()) {
            return;
        }
        const OverlayVertex top{cx, cy - r, c[0], c[1], c[2], c[3]};
        const OverlayVertex right{cx + r, cy, c[0], c[1], c[2], c[3]};
        const OverlayVertex bottom{cx, cy + r, c[0], c[1], c[2], c[3]};
        const OverlayVertex left{cx - r, cy, c[0], c[1], c[2], c[3]};
        outVertices[writeIndex++] = top;
        outVertices[writeIndex++] = right;
        outVertices[writeIndex++] = bottom;
        outVertices[writeIndex++] = top;
        outVertices[writeIndex++] = bottom;
        outVertices[writeIndex++] = left;
    };
    if (locked) {
        emitDiamond(halfSize + 1.6f, {fillCol[0], fillCol[1], fillCol[2], 0.40f});
    }
    emitDiamond(halfSize, outlineCol);
    emitDiamond(std::max(1.5f, halfSize - 2.0f), fillCol);
}

void emitDrivetrainSchematicHud(
    float panelX,
    float panelY,
    float panelH,
    float margin,
    bool fourWheelDrive,
    bool diffLocksEnabled,
    std::span<OverlayVertex> outVertices,
    std::size_t& writeIndex
) noexcept {
    constexpr float kDtW = 92.0f;
    constexpr float kDtGapFromPanel = 70.0f;
    const float dtX = panelX - kDtGapFromPanel - kDtW;
    if (dtX < margin) {
        return;
    }

    constexpr std::array<float, 4> kBgColor{0.04f, 0.05f, 0.07f, 0.64f};
    constexpr std::array<float, 4> kBorderColor{0.78f, 0.82f, 0.86f, 0.28f};
    constexpr std::array<float, 4> kInactiveSlate{0.30f, 0.34f, 0.40f, 0.78f};
    constexpr std::array<float, 4> kInactiveTireCore{0.14f, 0.16f, 0.20f, 0.90f};
    constexpr std::array<float, 4> kPoweredGold{0.96f, 0.86f, 0.42f, 1.0f};
    constexpr std::array<float, 4> kPoweredTireCore{0.42f, 0.34f, 0.14f, 0.92f};
    constexpr std::array<float, 4> kLockOrange{0.98f, 0.46f, 0.08f, 1.0f};
    constexpr std::array<float, 4> kHollowDark{0.07f, 0.09f, 0.12f, 0.94f};

    const auto dtBorder = diffLocksEnabled
        ? std::array<float, 4>{kLockOrange[0], kLockOrange[1], kLockOrange[2], 0.68f}
        : kBorderColor;
    emitQuad(dtX, panelY, dtX + kDtW, panelY + panelH, kBgColor, outVertices, writeIndex);
    emitQuad(dtX, panelY, dtX + kDtW, panelY + 1.0f, dtBorder, outVertices, writeIndex);
    emitQuad(dtX, panelY + panelH - 1.0f, dtX + kDtW, panelY + panelH, dtBorder, outVertices, writeIndex);
    emitQuad(dtX, panelY + 1.0f, dtX + 1.0f, panelY + panelH - 1.0f, dtBorder, outVertices, writeIndex);
    emitQuad(dtX + kDtW - 1.0f, panelY + 1.0f, dtX + kDtW, panelY + panelH - 1.0f, dtBorder, outVertices, writeIndex);

    const float cx = dtX + kDtW * 0.5f;
    const float cy = panelY + panelH * 0.5f;
    const float frontY = panelY + 18.0f;
    const float rearY = panelY + 56.0f;
    const float leftX = cx - 23.0f;
    const float rightX = cx + 23.0f;

    const auto& frontDriveCol = fourWheelDrive ? kPoweredGold : kInactiveSlate;
    const auto& frontCoreCol = fourWheelDrive ? kPoweredTireCore : kInactiveTireCore;

    // Propshafts (front half disconnected/dim in 2H, active gold in 4H; rear half always powered)
    emitQuad(cx - 2.0f, frontY + 2.0f, cx + 2.0f, cy - 2.0f, frontDriveCol, outVertices, writeIndex);
    emitQuad(cx - 2.0f, cy + 2.0f, cx + 2.0f, rearY - 2.0f, kPoweredGold, outVertices, writeIndex);

    // Front and rear solid axles
    emitQuad(leftX + 3.0f, frontY - 2.0f, rightX - 3.0f, frontY + 2.0f, frontDriveCol, outVertices, writeIndex);
    emitQuad(leftX + 3.0f, rearY - 2.0f, rightX - 3.0f, rearY + 2.0f, kPoweredGold, outVertices, writeIndex);

    // Four vertical rounded wheels (FL, FR, RL, RR)
    emitRoundedTireRect(leftX,  frontY, 5.2f, 9.5f, frontDriveCol, frontCoreCol, outVertices, writeIndex);
    emitRoundedTireRect(rightX, frontY, 5.2f, 9.5f, frontDriveCol, frontCoreCol, outVertices, writeIndex);
    emitRoundedTireRect(leftX,  rearY,  5.2f, 9.5f, kPoweredGold,  kPoweredTireCore, outVertices, writeIndex);
    emitRoundedTireRect(rightX, rearY,  5.2f, 9.5f, kPoweredGold,  kPoweredTireCore, outVertices, writeIndex);

    // Center transfer-case coupling hub (locked amber-orange when 4H engaged, hollow slate in 2H)
    emitDiffHubDiamond(
        cx, cy, 5.8f,
        fourWheelDrive,
        fourWheelDrive ? kPoweredGold : kInactiveSlate,
        fourWheelDrive ? kLockOrange : kHollowDark,
        outVertices, writeIndex
    );

    // Front & rear axle differential lock hubs (solid glowing amber-orange when LOCKED, hollow outline when OPEN)
    emitDiffHubDiamond(
        cx, frontY, 6.2f,
        diffLocksEnabled,
        diffLocksEnabled ? kLockOrange : frontDriveCol,
        diffLocksEnabled ? kLockOrange : kHollowDark,
        outVertices, writeIndex
    );
    emitDiffHubDiamond(
        cx, rearY, 6.2f,
        diffLocksEnabled,
        diffLocksEnabled ? kLockOrange : kPoweredGold,
        diffLocksEnabled ? kLockOrange : kHollowDark,
        outVertices, writeIndex
    );
}

} // namespace

std::size_t measureOverlayTextColumns(std::string_view text) noexcept {
    std::size_t maxCols = 0;
    std::size_t curCols = 0;
    std::size_t idx = 0;
    while (idx < text.size()) {
        const DecodedGlyph glyph = decodeUtf8Glyph(text, idx);
        if (glyph.base == '\n') {
            maxCols = std::max(maxCols, curCols);
            curCols = 0;
        } else if (glyph.base != '\r') {
            ++curCols;
        }
    }
    return std::max(maxCols, curCols);
}

void appendOverlayTextVertices(
    std::string_view text,
    const OverlayTextStyle& style,
    std::span<OverlayVertex> outVertices,
    std::size_t& inOutWriteIndex
) noexcept {
    if (text.empty() || inOutWriteIndex + 6 > outVertices.size() || style.pixel_scale <= 0.0f) {
        return;
    }

    if (style.backdrop_color[3] > 0.0f) {
        std::size_t maxCols = 0;
        std::size_t curCols = 0;
        std::size_t lineCount = 1;
        std::size_t idx = 0;
        while (idx < text.size()) {
            const DecodedGlyph glyph = decodeUtf8Glyph(text, idx);
            if (glyph.base == '\n') {
                maxCols = std::max(maxCols, curCols);
                curCols = 0;
                ++lineCount;
            } else if (glyph.base != '\r') {
                ++curCols;
            }
        }
        maxCols = std::max(maxCols, curCols);
        if (maxCols > 0) {
            const float pad = std::max(0.0f, style.backdrop_padding_px);
            const float boxW = static_cast<float>(maxCols) * 6.0f * style.pixel_scale;
            const float boxH = (static_cast<float>(lineCount - 1) * 10.0f + 7.0f) * style.pixel_scale;
            emitQuad(
                style.origin_x - pad,
                style.origin_y - pad,
                style.origin_x + boxW + pad,
                style.origin_y + boxH + pad,
                style.backdrop_color,
                outVertices,
                inOutWriteIndex
            );
        }
    }
    if (style.shadow_offset_px != 0.0f && style.shadow_color[3] > 0.0f) {
        emitTextPass(
            text,
            style.origin_x + style.shadow_offset_px,
            style.origin_y + style.shadow_offset_px,
            style.pixel_scale,
            style.shadow_color,
            outVertices,
            inOutWriteIndex
        );
    }
    emitTextPass(
        text,
        style.origin_x,
        style.origin_y,
        style.pixel_scale,
        style.text_color,
        outVertices,
        inOutWriteIndex
    );
}

std::size_t buildOverlayTextVertices(
    std::string_view text,
    const OverlayTextStyle& style,
    std::span<OverlayVertex> outVertices
) noexcept {
    std::size_t writeIndex = 0;
    appendOverlayTextVertices(text, style, outVertices, writeIndex);
    return writeIndex;
}

std::string_view formatTransmissionGearLabel(
    int currentGear,
    std::span<char> outBuf,
    bool lowRange
) noexcept {
    if (outBuf.empty()) {
        return {};
    }
    int n = 0;
    if (currentGear < 0) {
        n = std::snprintf(outBuf.data(), outBuf.size(), lowRange ? "LR" : "R");
    } else if (currentGear == 0) {
        n = std::snprintf(outBuf.data(), outBuf.size(), "N");
    } else if (lowRange) {
        n = std::snprintf(outBuf.data(), outBuf.size(), "L1");
    } else {
        n = std::snprintf(outBuf.data(), outBuf.size(), "D%d", currentGear);
    }
    if (n <= 0) {
        return {};
    }
    const std::size_t len = std::min(static_cast<std::size_t>(n), outBuf.size() - 1);
    return std::string_view(outBuf.data(), len);
}

std::uint32_t speedMpsToKmhRounded(float speedMps) noexcept {
    if (!std::isfinite(speedMps)) {
        return 0u;
    }
    const float kmh = std::abs(speedMps) * 3.6f;
    if (!std::isfinite(kmh) || kmh <= 0.0f) {
        return 0u;
    }
    const long rounded = std::lround(kmh);
    return (rounded > 0) ? static_cast<std::uint32_t>(rounded) : 0u;
}

void appendVehicleInstrumentHudVertices(
    int currentGear,
    float speedMps,
    float viewportWidth,
    float viewportHeight,
    std::span<OverlayVertex> outVertices,
    std::size_t& inOutWriteIndex,
    bool parkingBrakeEngaged,
    bool lowRange,
    bool fourWheelDrive,
    bool diffLocksEnabled
) noexcept {
    if (viewportWidth < 320.0f || viewportHeight < 120.0f || inOutWriteIndex + 256 > outVertices.size()) {
        return;
    }

    constexpr float kPanelW = 228.0f;
    constexpr float kPanelH = 74.0f;
    constexpr float kMargin = 20.0f;
    const float panelX = viewportWidth - kPanelW - kMargin;
    const float panelY = viewportHeight - kPanelH - kMargin;

    constexpr std::array<float, 4> kBgColor{0.04f, 0.05f, 0.07f, 0.64f};
    constexpr std::array<float, 4> kBorderColor{0.78f, 0.82f, 0.86f, 0.28f};
    constexpr std::array<float, 4> kShadowCol{0.0f, 0.0f, 0.0f, 0.85f};

    // SnowRunner-style top-down drivetrain schematic immediately left of the handbrake lamp
    emitDrivetrainSchematicHud(
        panelX, panelY, kPanelH, kMargin,
        fourWheelDrive, diffLocksEnabled,
        outVertices, inOutWriteIndex
    );

    if (parkingBrakeEngaged) {
        constexpr float kPi = 3.14159265358979323846f;
        constexpr float kDegToRad = kPi / 180.0f;
        const float cx = panelX - 34.0f;
        const float cy = panelY + kPanelH * 0.5f;
        constexpr std::array<float, 4> kLampBg{0.04f, 0.05f, 0.07f, 0.60f};
        constexpr std::array<float, 4> kBrakeRed{0.96f, 0.16f, 0.14f, 1.0f};

        // Compact circular backing + automotive ( ! ) parking brake symbol
        emitArcRing(cx, cy, 0.0f, 26.0f, 0.0f, 2.0f * kPi, 24, kLampBg, outVertices, inOutWriteIndex);
        emitArcRing(cx, cy, 13.0f, 16.0f, 0.0f, 2.0f * kPi, 24, kBrakeRed, outVertices, inOutWriteIndex);
        emitArcRing(cx, cy, 18.5f, 21.5f, -52.0f * kDegToRad, 52.0f * kDegToRad, 10, kBrakeRed, outVertices, inOutWriteIndex);
        emitArcRing(cx, cy, 18.5f, 21.5f, 128.0f * kDegToRad, 232.0f * kDegToRad, 10, kBrakeRed, outVertices, inOutWriteIndex);
        emitQuad(cx - 1.7f, cy - 8.5f, cx + 1.7f, cy + 2.5f, kBrakeRed, outVertices, inOutWriteIndex);
        emitQuad(cx - 1.7f, cy + 5.0f, cx + 1.7f, cy + 8.5f, kBrakeRed, outVertices, inOutWriteIndex);
    }

    // Subtle dark translucent instrument backing + crisp 1px border
    emitQuad(panelX, panelY, panelX + kPanelW, panelY + kPanelH, kBgColor, outVertices, inOutWriteIndex);
    emitQuad(panelX, panelY, panelX + kPanelW, panelY + 1.0f, kBorderColor, outVertices, inOutWriteIndex);
    emitQuad(panelX, panelY + kPanelH - 1.0f, panelX + kPanelW, panelY + kPanelH, kBorderColor, outVertices, inOutWriteIndex);
    emitQuad(panelX, panelY + 1.0f, panelX + 1.0f, panelY + kPanelH - 1.0f, kBorderColor, outVertices, inOutWriteIndex);
    emitQuad(panelX + kPanelW - 1.0f, panelY + 1.0f, panelX + kPanelW, panelY + kPanelH - 1.0f, kBorderColor, outVertices, inOutWriteIndex);

    std::array<char, 16> gearBuf{};
    const std::string_view gearLabel = formatTransmissionGearLabel(currentGear, gearBuf, lowRange);

    std::array<char, 16> speedBuf{};
    const std::uint32_t speedKmh = speedMpsToKmhRounded(speedMps);
    const int speedWritten = std::snprintf(speedBuf.data(), speedBuf.size(), "%u", speedKmh);
    const std::string_view speedLabel = (speedWritten > 0)
        ? std::string_view(speedBuf.data(), std::min(static_cast<std::size_t>(speedWritten), speedBuf.size() - 1))
        : std::string_view("0");

    constexpr float kMainScale = 4.5f;
    constexpr float kSubScale = 1.5f;
    constexpr float kPadX = 18.0f;
    constexpr float kMainY = 12.0f;
    constexpr float kSubY = 51.0f;
    constexpr std::array<float, 4> kSubCol{0.68f, 0.72f, 0.78f, 0.94f};

    std::array<float, 4> gearCol{0.96f, 0.98f, 1.0f, 1.0f};
    if (currentGear < 0) {
        gearCol = {1.0f, 0.68f, 0.28f, 1.0f};
    } else if (currentGear == 0) {
        gearCol = {0.80f, 0.84f, 0.88f, 1.0f};
    } else if (lowRange) {
        gearCol = {0.98f, 0.82f, 0.28f, 1.0f};
    }
    constexpr std::array<float, 4> kSpeedCol{0.96f, 0.98f, 1.0f, 1.0f};

    // Left: Gear + "GEAR"
    const float gearX = panelX + kPadX;
    emitTextPass(gearLabel, gearX + 1.5f, panelY + kMainY + 1.5f, kMainScale, kShadowCol, outVertices, inOutWriteIndex);
    emitTextPass(gearLabel, gearX, panelY + kMainY, kMainScale, gearCol, outVertices, inOutWriteIndex);
    emitTextPass("GEAR", gearX, panelY + kSubY, kSubScale, kSubCol, outVertices, inOutWriteIndex);

    // Right: Speed (right-aligned) + "km/h"
    const float speedAdvance = 6.0f * kMainScale;
    const float speedWidth = (speedLabel.empty() ? 0.0f : (static_cast<float>(speedLabel.size()) * speedAdvance - kMainScale));
    const float rightEdge = panelX + kPanelW - kPadX;
    const float speedX = rightEdge - speedWidth;
    emitTextPass(speedLabel, speedX + 1.5f, panelY + kMainY + 1.5f, kMainScale, kShadowCol, outVertices, inOutWriteIndex);
    emitTextPass(speedLabel, speedX, panelY + kMainY, kMainScale, kSpeedCol, outVertices, inOutWriteIndex);

    const std::string_view unitLabel = "km/h";
    const float unitWidth = static_cast<float>(unitLabel.size()) * (6.0f * kSubScale) - kSubScale;
    emitTextPass(unitLabel, rightEdge - unitWidth, panelY + kSubY, kSubScale, kSubCol, outVertices, inOutWriteIndex);
}

std::string_view formatAmbientTemperatureLabel(
    float temperatureC,
    std::span<char> outBuf
) noexcept {
    if (outBuf.empty()) {
        return {};
    }
    const float clean = std::isfinite(temperatureC) ? temperatureC : 0.0f;
    float rounded = std::round(clean * 10.0f) * 0.1f;
    if (std::abs(rounded) < 0.05f) {
        rounded = 0.0f;
    }
    int n = 0;
    if (rounded > 0.0f) {
        n = std::snprintf(outBuf.data(), outBuf.size(), "+%.1f C", rounded);
    } else if (rounded < 0.0f) {
        n = std::snprintf(outBuf.data(), outBuf.size(), "%.1f C", rounded);
    } else {
        n = std::snprintf(outBuf.data(), outBuf.size(), "0.0 C");
    }
    if (n <= 0) {
        return {};
    }
    const std::size_t len = std::min(static_cast<std::size_t>(n), outBuf.size() - 1);
    return std::string_view(outBuf.data(), len);
}

namespace {

std::array<float, 4> damageSeverityColor(float damage01, float alpha) noexcept {
    const float d = std::clamp(damage01, 0.0f, 1.0f);
    if (d < 0.33f) {
        const float t = d / 0.33f;
        return {0.22f + 0.72f * t, 0.80f + 0.08f * t, 0.30f - 0.14f * t, alpha};
    }
    if (d < 0.66f) {
        const float t = (d - 0.33f) / 0.33f;
        return {0.94f + 0.04f * t, 0.88f - 0.36f * t, 0.16f - 0.04f * t, alpha};
    }
    const float t = (d - 0.66f) / 0.34f;
    return {0.98f, 0.52f - 0.36f * t, 0.12f, alpha};
}

void emitThinLineSegment(
    float x0, float y0, float x1, float y1, float halfThick,
    const std::array<float, 4>& col,
    std::span<OverlayVertex> outVertices,
    std::size_t& inOutWriteIndex
) noexcept {
    const float dx = x1 - x0;
    const float dy = y1 - y0;
    const float len = std::hypot(dx, dy);
    if (len < 1.0e-4f || inOutWriteIndex + 6 > outVertices.size()) {
        return;
    }
    const float nx = (-dy / len) * halfThick;
    const float ny = (dx / len) * halfThick;
    const OverlayVertex v0{x0 + nx, y0 + ny, col[0], col[1], col[2], col[3]};
    const OverlayVertex v1{x1 + nx, y1 + ny, col[0], col[1], col[2], col[3]};
    const OverlayVertex v2{x1 - nx, y1 - ny, col[0], col[1], col[2], col[3]};
    const OverlayVertex v3{x0 - nx, y0 - ny, col[0], col[1], col[2], col[3]};
    outVertices[inOutWriteIndex++] = v0;
    outVertices[inOutWriteIndex++] = v1;
    outVertices[inOutWriteIndex++] = v2;
    outVertices[inOutWriteIndex++] = v0;
    outVertices[inOutWriteIndex++] = v2;
    outVertices[inOutWriteIndex++] = v3;
}

} // namespace

void appendVehicleDamageHudVertices(
    const VehicleDamageHudState& state,
    float viewportWidth,
    float viewportHeight,
    std::span<OverlayVertex> outVertices,
    std::size_t& inOutWriteIndex
) noexcept {
    if (viewportWidth < 200.0f || viewportHeight < 200.0f) {
        return;
    }
    const bool anyDamage = state.engine_disabled ||
        state.zone_front > 0.01f || state.zone_rear > 0.01f ||
        state.zone_left > 0.01f || state.zone_right > 0.01f ||
        state.track_damage[0] > 0.01f || state.track_damage[1] > 0.01f ||
        state.wheel_health[0] < 0.99f || state.wheel_health[1] < 0.99f ||
        state.wheel_health[2] < 0.99f || state.wheel_health[3] < 0.99f;
    const float alpha = anyDamage ? 0.94f : 0.42f;

    constexpr float kMargin = 20.0f;
    constexpr float kLowerPanelH = 74.0f;
    constexpr float kGap = 10.0f;
    constexpr float kPanelW = 86.0f;
    constexpr float kPanelH = 92.0f;
    const float px = viewportWidth - kMargin - kPanelW;
    const float py = viewportHeight - kMargin - kLowerPanelH - kGap - kPanelH;

    const std::array<float, 4> bgCol{0.04f, 0.05f, 0.07f, anyDamage ? 0.72f : 0.36f};
    const std::array<float, 4> borderCol{0.50f, 0.56f, 0.64f, anyDamage ? 0.58f : 0.25f};
    emitQuad(px, py, px + kPanelW, py + kPanelH, bgCol, outVertices, inOutWriteIndex);
    emitQuad(px, py, px + kPanelW, py + 1.0f, borderCol, outVertices, inOutWriteIndex);
    emitQuad(px, py + kPanelH - 1.0f, px + kPanelW, py + kPanelH, borderCol, outVertices, inOutWriteIndex);
    emitQuad(px, py + 1.0f, px + 1.0f, py + kPanelH - 1.0f, borderCol, outVertices, inOutWriteIndex);
    emitQuad(px + kPanelW - 1.0f, py + 1.0f, px + kPanelW, py + kPanelH - 1.0f, borderCol, outVertices, inOutWriteIndex);

    const float cx = px + kPanelW * 0.5f;
    const float cy = py + kPanelH * 0.5f;
    const float bodyHW = 16.0f;
    const float bodyHL = 28.0f;

    // 4 directional body zones: front (top), rear (bottom), left, right
    emitQuad(cx - bodyHW, cy - bodyHL, cx + bodyHW, cy - bodyHL + 8.0f, damageSeverityColor(state.zone_front, alpha), outVertices, inOutWriteIndex);
    emitQuad(cx - bodyHW, cy + bodyHL - 8.0f, cx + bodyHW, cy + bodyHL, damageSeverityColor(state.zone_rear, alpha), outVertices, inOutWriteIndex);
    emitQuad(cx - bodyHW, cy - bodyHL + 9.0f, cx - bodyHW + 7.0f, cy + bodyHL - 9.0f, damageSeverityColor(state.zone_left, alpha), outVertices, inOutWriteIndex);
    emitQuad(cx + bodyHW - 7.0f, cy - bodyHL + 9.0f, cx + bodyHW, cy + bodyHL - 9.0f, damageSeverityColor(state.zone_right, alpha), outVertices, inOutWriteIndex);

    // Central engine block indicator (turns red + X when engine_disabled)
    const float engDmg = state.engine_disabled ? 1.0f : (1.0f - std::clamp(state.engine_health, 0.0f, 1.0f));
    const auto engCol = state.engine_disabled
        ? std::array<float, 4>{0.98f, 0.16f, 0.12f, 1.0f}
        : damageSeverityColor(engDmg, alpha * 0.90f);
    emitQuad(cx - 7.0f, cy - 11.0f, cx + 7.0f, cy + 1.0f, engCol, outVertices, inOutWriteIndex);
    if (state.engine_disabled) {
        const std::array<float, 4> xCol{1.0f, 0.96f, 0.92f, 1.0f};
        emitThinLineSegment(cx - 5.0f, cy - 9.0f, cx + 5.0f, cy - 1.0f, 1.2f, xCol, outVertices, inOutWriteIndex);
        emitThinLineSegment(cx + 5.0f, cy - 9.0f, cx - 5.0f, cy - 1.0f, 1.2f, xCol, outVertices, inOutWriteIndex);
    }

    if (state.is_tracked) {
        // 2 continuous track bars for MT-LB
        const float trkW = 9.0f;
        const float trkHL = 29.0f;
        emitQuad(cx - bodyHW - 12.0f, cy - trkHL, cx - bodyHW - 12.0f + trkW, cy + trkHL,
                 damageSeverityColor(state.track_damage[0], alpha), outVertices, inOutWriteIndex);
        emitQuad(cx + bodyHW + 3.0f, cy - trkHL, cx + bodyHW + 3.0f + trkW, cy + trkHL,
                 damageSeverityColor(state.track_damage[1], alpha), outVertices, inOutWriteIndex);
    } else {
        // 4 wheel rectangles (FL, FR, RL, RR) with flat-tire X & bent highlight
        const std::array<std::pair<float, float>, 4> wCenters{{
            {cx - bodyHW - 8.0f, cy - 17.0f},
            {cx + bodyHW + 8.0f, cy - 17.0f},
            {cx - bodyHW - 8.0f, cy + 17.0f},
            {cx + bodyHW + 8.0f, cy + 17.0f}
        }};
        for (std::size_t wi = 0; wi < 4; ++wi) {
            const float wx = wCenters[wi].first;
            const float wy = wCenters[wi].second;
            const float wDmg = 1.0f - std::clamp(state.wheel_health[wi], 0.0f, 1.0f);
            const auto wCol = damageSeverityColor(wDmg, alpha);
            const float shiftX = state.wheel_bent[wi] ? ((wi % 2 == 0) ? -1.5f : 1.5f) : 0.0f;
            emitQuad(wx - 4.5f + shiftX, wy - 9.0f, wx + 4.5f + shiftX, wy + 9.0f, wCol, outVertices, inOutWriteIndex);
            if (state.wheel_deflation[wi] > 0.30f) {
                const std::array<float, 4> flatX{1.0f, 0.95f, 0.95f, 1.0f};
                emitThinLineSegment(wx - 4.0f + shiftX, wy - 7.5f, wx + 4.0f + shiftX, wy + 7.5f, 1.0f, flatX, outVertices, inOutWriteIndex);
                emitThinLineSegment(wx + 4.0f + shiftX, wy - 7.5f, wx - 4.0f + shiftX, wy + 7.5f, 1.0f, flatX, outVertices, inOutWriteIndex);
            }
        }
    }
}

void appendAmbientTemperatureHudVertices(
    float temperatureC,
    float viewportWidth,
    float viewportHeight,
    std::span<OverlayVertex> outVertices,
    std::size_t& inOutWriteIndex
) noexcept {
    if (viewportWidth < 240.0f || viewportHeight < 120.0f || inOutWriteIndex + 30 > outVertices.size()) {
        return;
    }

    constexpr float kPanelW = 164.0f;
    constexpr float kPanelH = 42.0f;
    constexpr float kMargin = 20.0f;
    const float panelX = viewportWidth - kPanelW - kMargin;
    const float panelY = 16.0f;

    constexpr std::array<float, 4> kBgColor{0.04f, 0.05f, 0.07f, 0.64f};
    constexpr std::array<float, 4> kBorderColor{0.78f, 0.82f, 0.86f, 0.28f};
    emitQuad(panelX, panelY, panelX + kPanelW, panelY + kPanelH, kBgColor, outVertices, inOutWriteIndex);
    emitQuad(panelX, panelY, panelX + kPanelW, panelY + 1.0f, kBorderColor, outVertices, inOutWriteIndex);
    emitQuad(panelX, panelY + kPanelH - 1.0f, panelX + kPanelW, panelY + kPanelH, kBorderColor, outVertices, inOutWriteIndex);
    emitQuad(panelX, panelY + 1.0f, panelX + 1.0f, panelY + kPanelH - 1.0f, kBorderColor, outVertices, inOutWriteIndex);
    emitQuad(panelX + kPanelW - 1.0f, panelY + 1.0f, panelX + kPanelW, panelY + kPanelH - 1.0f, kBorderColor, outVertices, inOutWriteIndex);

    std::array<char, 24> tempBuf{};
    const float cleanTemp = std::isfinite(temperatureC) ? temperatureC : 0.0f;
    const std::string_view tempLabel = formatAmbientTemperatureLabel(cleanTemp, tempBuf);

    constexpr std::array<float, 4> kWarmDarkRed{0.78f, 0.14f, 0.14f, 1.0f};
    constexpr std::array<float, 4> kColdBlue{0.20f, 0.58f, 0.96f, 1.0f};
    constexpr std::array<float, 4> kShadowCol{0.0f, 0.0f, 0.0f, 0.85f};
    constexpr std::array<float, 4> kSubCol{0.68f, 0.72f, 0.78f, 0.94f};
    const std::array<float, 4>& tempColor = (cleanTemp > 0.0f) ? kWarmDarkRed : kColdBlue;

    constexpr float kSubScale = 1.5f;
    constexpr float kValScale = 2.4f;
    constexpr float kPadX = 12.0f;
    const float textY = panelY + 13.0f;
    const float subY = panelY + 16.0f;

    emitTextPass("AIR", panelX + kPadX + 1.0f, subY + 1.0f, kSubScale, kShadowCol, outVertices, inOutWriteIndex);
    emitTextPass("AIR", panelX + kPadX, subY, kSubScale, kSubCol, outVertices, inOutWriteIndex);

    const float valAdvance = 6.0f * kValScale;
    const float valWidth = tempLabel.empty() ? 0.0f : (static_cast<float>(tempLabel.size()) * valAdvance - kValScale);
    const float valX = panelX + kPanelW - kPadX - valWidth;
    emitTextPass(tempLabel, valX + 1.5f, textY + 1.5f, kValScale, kShadowCol, outVertices, inOutWriteIndex);
    emitTextPass(tempLabel, valX, textY, kValScale, tempColor, outVertices, inOutWriteIndex);
}

std::string_view formatPrecipitationHudLabel(
    offroad::world::PrecipitationMode mode,
    float intensity,
    float rainWeight,
    float snowWeight,
    float hailWeight
) noexcept {
    if (!std::isfinite(intensity) || intensity <= 1.0e-4f) {
        return "DRY";
    }
    if (mode == offroad::world::PrecipitationMode::Hail || hailWeight >= 0.5f) {
        return "HAILSTORM";
    }
    if (rainWeight > 0.15f && snowWeight > 0.15f) {
        if (intensity < 0.35f) return "LIGHT SLEET";
        if (intensity < 0.70f) return "SLEET";
        return "HEAVY SLEET";
    }
    if (snowWeight >= rainWeight) {
        if (intensity < 0.35f) return "LIGHT SNOW";
        if (intensity < 0.65f) return "MOD SNOW";
        if (intensity < 0.90f) return "HEAVY SNOW";
        return "BLIZZARD";
    }
    if (intensity < 0.35f) return "LIGHT RAIN";
    if (intensity < 0.65f) return "MOD RAIN";
    if (intensity < 0.90f) return "HEAVY RAIN";
    return "STORM RAIN";
}

void appendPrecipitationHudVertices(
    offroad::world::PrecipitationMode mode,
    float intensity,
    float rainWeight,
    float snowWeight,
    float hailWeight,
    float viewportWidth,
    float viewportHeight,
    std::span<OverlayVertex> outVertices,
    std::size_t& inOutWriteIndex
) noexcept {
    if (viewportWidth < 240.0f || viewportHeight < 160.0f || inOutWriteIndex + 30 > outVertices.size()) {
        return;
    }

    constexpr float kPanelW = 164.0f;
    constexpr float kPanelH = 32.0f;
    constexpr float kMargin = 20.0f;
    const float panelX = viewportWidth - kPanelW - kMargin;
    const float panelY = 64.0f;

    constexpr std::array<float, 4> kBgColor{0.04f, 0.05f, 0.07f, 0.64f};
    constexpr std::array<float, 4> kBorderColor{0.78f, 0.82f, 0.86f, 0.28f};
    emitQuad(panelX, panelY, panelX + kPanelW, panelY + kPanelH, kBgColor, outVertices, inOutWriteIndex);
    emitQuad(panelX, panelY, panelX + kPanelW, panelY + 1.0f, kBorderColor, outVertices, inOutWriteIndex);
    emitQuad(panelX, panelY + kPanelH - 1.0f, panelX + kPanelW, panelY + kPanelH, kBorderColor, outVertices, inOutWriteIndex);
    emitQuad(panelX, panelY + 1.0f, panelX + 1.0f, panelY + kPanelH - 1.0f, kBorderColor, outVertices, inOutWriteIndex);
    emitQuad(panelX + kPanelW - 1.0f, panelY + 1.0f, panelX + kPanelW, panelY + kPanelH - 1.0f, kBorderColor, outVertices, inOutWriteIndex);

    const std::string_view label = formatPrecipitationHudLabel(mode, intensity, rainWeight, snowWeight, hailWeight);

    std::array<float, 4> labelCol{0.74f, 0.78f, 0.84f, 1.0f};
    if (intensity > 1.0e-4f) {
        if (mode == offroad::world::PrecipitationMode::Hail || hailWeight >= 0.5f) {
            labelCol = {0.98f, 0.84f, 0.38f, 1.0f};
        } else if (rainWeight > 0.15f && snowWeight > 0.15f) {
            labelCol = {0.62f, 0.84f, 0.98f, 1.0f};
        } else if (snowWeight >= rainWeight) {
            labelCol = {0.94f, 0.97f, 1.00f, 1.0f};
        } else {
            labelCol = {0.35f, 0.74f, 0.98f, 1.0f};
        }
    }

    constexpr std::array<float, 4> kShadowCol{0.0f, 0.0f, 0.0f, 0.85f};
    constexpr float kScale = 1.8f;
    const float advance = 6.0f * kScale;
    const float textWidth = label.empty() ? 0.0f : (static_cast<float>(label.size()) * advance - kScale);
    const float textX = panelX + (kPanelW - textWidth) * 0.5f;
    const float textY = panelY + 10.0f;
    emitTextPass(label, textX + 1.2f, textY + 1.2f, kScale, kShadowCol, outVertices, inOutWriteIndex);
    emitTextPass(label, textX, textY, kScale, labelCol, outVertices, inOutWriteIndex);
}

std::optional<VulkanOverlayPipeline> VulkanOverlayPipeline::create(
    VkDevice device,
    std::span<const std::uint8_t> vertexSpirv,
    std::span<const std::uint8_t> fragmentSpirv,
    const OverlayPipelineConfig& config,
    std::string& error,
    MeshPipelineOps ops
) {
    error.clear();

    if (device == VK_NULL_HANDLE) {
        error = "Cannot create VulkanOverlayPipeline: device handle is null.";
        return std::nullopt;
    }

    if (vertexSpirv.empty() || (vertexSpirv.size() % sizeof(std::uint32_t)) != 0 ||
        fragmentSpirv.empty() || (fragmentSpirv.size() % sizeof(std::uint32_t)) != 0) {
        error = "Cannot create VulkanOverlayPipeline: invalid SPIR-V shader byte size.";
        return std::nullopt;
    }

    if (config.color_format == VK_FORMAT_UNDEFINED) {
        error = "Cannot create VulkanOverlayPipeline: color_format must not be VK_FORMAT_UNDEFINED.";
        return std::nullopt;
    }

    if (!ops.create_shader_module || !ops.destroy_shader_module ||
        !ops.create_pipeline_layout || !ops.destroy_pipeline_layout ||
        !ops.create_graphics_pipelines || !ops.destroy_pipeline) {
        error = "Cannot create VulkanOverlayPipeline: required Vulkan function pointer is null.";
        return std::nullopt;
    }

    auto createShader = [&](std::span<const std::uint8_t> code,
                            const char* label,
                            VkShaderModule& outMod) -> bool {
        std::vector<std::uint32_t> alignedCode(code.size() / sizeof(std::uint32_t));
        std::memcpy(alignedCode.data(), code.data(), code.size());

        VkShaderModuleCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        info.codeSize = code.size();
        info.pCode = alignedCode.data();
        const VkResult res = ops.create_shader_module(device, &info, nullptr, &outMod);
        if (res != VK_SUCCESS || outMod == VK_NULL_HANDLE) {
            error = std::string("vkCreateShaderModule failed for ") + label +
                    " (VkResult " + std::to_string(static_cast<int>(res)) + ").";
            return false;
        }
        return true;
    };

    VkShaderModule rawVert = VK_NULL_HANDLE;
    if (!createShader(vertexSpirv, "overlay vertex shader", rawVert)) {
        return std::nullopt;
    }
    ScopedShaderModule vertGuard{device, rawVert, ops.destroy_shader_module};

    VkShaderModule rawFrag = VK_NULL_HANDLE;
    if (!createShader(fragmentSpirv, "overlay fragment shader", rawFrag)) {
        return std::nullopt;
    }
    ScopedShaderModule fragGuard{device, rawFrag, ops.destroy_shader_module};

    VkPushConstantRange pushRange{};
    pushRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    pushRange.offset = 0;
    pushRange.size = sizeof(OverlayPushConstants);

    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &pushRange;

    VkPipelineLayout rawLayout = VK_NULL_HANDLE;
    const VkResult layoutRes = ops.create_pipeline_layout(device, &layoutInfo, nullptr, &rawLayout);
    if (layoutRes != VK_SUCCESS || rawLayout == VK_NULL_HANDLE) {
        error = "vkCreatePipelineLayout failed for overlay (VkResult " +
                std::to_string(static_cast<int>(layoutRes)) + ").";
        return std::nullopt;
    }

    VulkanOverlayPipeline result(device, rawLayout, VK_NULL_HANDLE, ops);

    std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = rawVert;
    stages[0].pName = "main";

    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = rawFrag;
    stages[1].pName = "main";

    VkVertexInputBindingDescription binding{};
    binding.binding = 0;
    binding.stride = sizeof(OverlayVertex);
    binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

    std::array<VkVertexInputAttributeDescription, 2> attributes{};
    attributes[0].location = 0;
    attributes[0].binding = 0;
    attributes[0].format = VK_FORMAT_R32G32_SFLOAT;
    attributes[0].offset = offsetof(OverlayVertex, x);

    attributes[1].location = 1;
    attributes[1].binding = 0;
    attributes[1].format = VK_FORMAT_R32G32B32A32_SFLOAT;
    attributes[1].offset = offsetof(OverlayVertex, r);

    VkPipelineVertexInputStateCreateInfo vertexInput{};
    vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vertexInput.vertexBindingDescriptionCount = 1;
    vertexInput.pVertexBindingDescriptions = &binding;
    vertexInput.vertexAttributeDescriptionCount = static_cast<std::uint32_t>(attributes.size());
    vertexInput.pVertexAttributeDescriptions = attributes.data();

    VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
    inputAssembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    inputAssembly.primitiveRestartEnable = VK_FALSE;

    VkPipelineViewportStateCreateInfo viewportState{};
    viewportState.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewportState.viewportCount = 1;
    viewportState.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rasterizer{};
    rasterizer.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rasterizer.depthClampEnable = VK_FALSE;
    rasterizer.rasterizerDiscardEnable = VK_FALSE;
    rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
    rasterizer.cullMode = VK_CULL_MODE_NONE;
    rasterizer.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rasterizer.depthBiasEnable = VK_FALSE;
    rasterizer.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo multisample{};
    multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo depthStencil{};
    depthStencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depthStencil.depthTestEnable = VK_FALSE;
    depthStencil.depthWriteEnable = VK_FALSE;
    depthStencil.depthCompareOp = VK_COMPARE_OP_ALWAYS;
    depthStencil.depthBoundsTestEnable = VK_FALSE;
    depthStencil.stencilTestEnable = VK_FALSE;

    VkPipelineColorBlendAttachmentState colorBlendAttachment{};
    colorBlendAttachment.colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
        VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    colorBlendAttachment.blendEnable = VK_TRUE;
    colorBlendAttachment.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    colorBlendAttachment.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    colorBlendAttachment.colorBlendOp = VK_BLEND_OP_ADD;
    colorBlendAttachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    colorBlendAttachment.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    colorBlendAttachment.alphaBlendOp = VK_BLEND_OP_ADD;

    VkPipelineColorBlendStateCreateInfo colorBlend{};
    colorBlend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    colorBlend.logicOpEnable = VK_FALSE;
    colorBlend.attachmentCount = 1;
    colorBlend.pAttachments = &colorBlendAttachment;

    static constexpr std::array<VkDynamicState, 2> kDynamicStates = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR
    };
    VkPipelineDynamicStateCreateInfo dynamicState{};
    dynamicState.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamicState.dynamicStateCount = static_cast<std::uint32_t>(kDynamicStates.size());
    dynamicState.pDynamicStates = kDynamicStates.data();

    VkPipelineRenderingCreateInfo renderingInfo{};
    renderingInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    renderingInfo.colorAttachmentCount = 1;
    renderingInfo.pColorAttachmentFormats = &config.color_format;
    renderingInfo.depthAttachmentFormat = config.depth_format;

    VkGraphicsPipelineCreateInfo pipelineInfo{};
    pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pipelineInfo.pNext = &renderingInfo;
    pipelineInfo.stageCount = static_cast<std::uint32_t>(stages.size());
    pipelineInfo.pStages = stages.data();
    pipelineInfo.pVertexInputState = &vertexInput;
    pipelineInfo.pInputAssemblyState = &inputAssembly;
    pipelineInfo.pViewportState = &viewportState;
    pipelineInfo.pRasterizationState = &rasterizer;
    pipelineInfo.pMultisampleState = &multisample;
    pipelineInfo.pDepthStencilState = &depthStencil;
    pipelineInfo.pColorBlendState = &colorBlend;
    pipelineInfo.pDynamicState = &dynamicState;
    pipelineInfo.layout = rawLayout;
    pipelineInfo.renderPass = VK_NULL_HANDLE;
    pipelineInfo.subpass = 0;

    VkPipeline rawPipeline = VK_NULL_HANDLE;
    const VkResult pipeRes = ops.create_graphics_pipelines(
        device,
        VK_NULL_HANDLE,
        1,
        &pipelineInfo,
        nullptr,
        &rawPipeline
    );
    if (pipeRes != VK_SUCCESS || rawPipeline == VK_NULL_HANDLE) {
        error = "vkCreateGraphicsPipelines failed for overlay (VkResult " +
                std::to_string(static_cast<int>(pipeRes)) + ").";
        return std::nullopt;
    }

    result.pipeline_ = rawPipeline;
    return result;
}

std::optional<VulkanOverlayPipeline> VulkanOverlayPipeline::createFromFiles(
    VkDevice device,
    const std::filesystem::path& vertexSpirvPath,
    const std::filesystem::path& fragmentSpirvPath,
    const OverlayPipelineConfig& config,
    std::string& error,
    MeshPipelineOps ops
) {
    std::vector<std::uint8_t> vertBytes;
    if (!readSpirvBytes(vertexSpirvPath, vertBytes, error)) {
        return std::nullopt;
    }

    std::vector<std::uint8_t> fragBytes;
    if (!readSpirvBytes(fragmentSpirvPath, fragBytes, error)) {
        return std::nullopt;
    }

    return create(device, vertBytes, fragBytes, config, error, ops);
}

VulkanOverlayPipeline::VulkanOverlayPipeline(
    VkDevice device,
    VkPipelineLayout layout,
    VkPipeline pipeline,
    MeshPipelineOps ops
) noexcept
    : device_(device)
    , layout_(layout)
    , pipeline_(pipeline)
    , ops_(ops) {}

VulkanOverlayPipeline::~VulkanOverlayPipeline() {
    release();
}

VulkanOverlayPipeline::VulkanOverlayPipeline(VulkanOverlayPipeline&& other) noexcept
    : device_(std::exchange(other.device_, VK_NULL_HANDLE))
    , layout_(std::exchange(other.layout_, VK_NULL_HANDLE))
    , pipeline_(std::exchange(other.pipeline_, VK_NULL_HANDLE))
    , ops_(other.ops_) {}

VulkanOverlayPipeline& VulkanOverlayPipeline::operator=(VulkanOverlayPipeline&& other) noexcept {
    if (this != &other) {
        release();
        device_ = std::exchange(other.device_, VK_NULL_HANDLE);
        layout_ = std::exchange(other.layout_, VK_NULL_HANDLE);
        pipeline_ = std::exchange(other.pipeline_, VK_NULL_HANDLE);
        ops_ = other.ops_;
    }
    return *this;
}

VkPipeline VulkanOverlayPipeline::handle() const noexcept {
    return pipeline_;
}

VkPipelineLayout VulkanOverlayPipeline::layout() const noexcept {
    return layout_;
}

VkDevice VulkanOverlayPipeline::device() const noexcept {
    return device_;
}

void VulkanOverlayPipeline::release() noexcept {
    if (device_ != VK_NULL_HANDLE) {
        if (pipeline_ != VK_NULL_HANDLE && ops_.destroy_pipeline) {
            ops_.destroy_pipeline(device_, pipeline_, nullptr);
        }
        if (layout_ != VK_NULL_HANDLE && ops_.destroy_pipeline_layout) {
            ops_.destroy_pipeline_layout(device_, layout_, nullptr);
        }
    }
    device_ = VK_NULL_HANDLE;
    layout_ = VK_NULL_HANDLE;
    pipeline_ = VK_NULL_HANDLE;
}

} // namespace offroad::renderer
