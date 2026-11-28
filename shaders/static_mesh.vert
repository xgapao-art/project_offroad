#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;

layout(push_constant) uniform PushConstants {
    mat4 mvp;
    vec4 baseColor;
} pc;

layout(location = 0) out vec3 outNormal;
layout(location = 1) out vec4 outBaseColor;

void main() {
    gl_Position = pc.mvp * vec4(inPosition, 1.0);
    outNormal = inNormal;
    outBaseColor = pc.baseColor;
}
