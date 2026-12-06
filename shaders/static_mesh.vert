#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;

layout(set = 0, binding = 1) uniform SceneUniforms {
    mat4 viewProj;
    mat4 lightViewProj;
} scene;

layout(push_constant) uniform PushConstants {
    mat4 model;
    vec4 baseColor;
    uvec4 flags;
    vec4 emissiveColor;
} pc;

layout(location = 0) out vec3 outNormal;
layout(location = 1) out vec4 outBaseColor;
layout(location = 2) out vec4 outShadowCoord;
layout(location = 3) out vec3 outWorldPos;
layout(location = 4) out vec3 outLocalPos;

void main() {
    vec4 worldPos = pc.model * vec4(inPosition, 1.0);
    gl_Position = scene.viewProj * worldPos;
    outNormal = mat3(pc.model) * inNormal;
    outBaseColor = pc.baseColor;
    outShadowCoord = scene.lightViewProj * worldPos;
    outWorldPos = worldPos.xyz;
    outLocalPos = inPosition;
}
