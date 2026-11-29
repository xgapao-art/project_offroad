#version 450

layout(location = 0) in vec2 inPositionPx;
layout(location = 1) in vec4 inColor;

layout(push_constant) uniform OverlayPushConstants {
    vec2 viewportSize;
} pc;

layout(location = 0) out vec4 outColor;

void main() {
    vec2 ndc = (inPositionPx / pc.viewportSize) * 2.0 - 1.0;
    gl_Position = vec4(ndc, 0.0, 1.0);
    outColor = inColor;
}
