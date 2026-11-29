#version 450

layout(location = 0) in vec3 inNormal;
layout(location = 1) in vec4 inBaseColor;
layout(location = 2) in vec4 inShadowCoord;

layout(set = 0, binding = 0) uniform sampler2DShadow shadowMap;

layout(push_constant) uniform PushConstants {
    mat4 model;
    vec4 baseColor;
    uvec4 flags;
} pc;

layout(location = 0) out vec4 outColor;

float computeShadowFactor(vec4 shadowCoord, vec3 n, vec3 lightDir) {
    vec3 proj = shadowCoord.xyz / shadowCoord.w;
    vec2 uv = proj.xy * 0.5 + 0.5;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 ||
        proj.z < 0.0 || proj.z > 1.0) {
        return 1.0;
    }

    float ndotl = max(dot(n, lightDir), 0.0);
    float bias = max(0.0012 * (1.0 - ndotl), 0.00025);
    vec2 texelSize = 1.0 / vec2(textureSize(shadowMap, 0));

    float sum = 0.0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            sum += texture(shadowMap, vec3(uv + vec2(dx, dy) * texelSize, proj.z - bias));
        }
    }
    return sum / 9.0;
}

void main() {
    vec3 n = normalize(inNormal);
    if (pc.flags.x != 0u && !gl_FrontFacing) {
        n = -n;
    }

    vec3 lightDir = normalize(vec3(-0.75, 0.40, 0.52));
    float ndotl = max(dot(n, lightDir), 0.0);

    // Linear-space hemisphere ambient (warm ground bounce + cool sky fill)
    float hemi = clamp(n.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 groundAmbient = vec3(0.09, 0.08, 0.06);
    vec3 skyAmbient = vec3(0.11, 0.13, 0.16);
    vec3 ambient = mix(groundAmbient, skyAmbient, hemi);

    // Subtle slope contrast to accentuate steeper terrain walls without crushing detail
    float slope = 1.0 - clamp(n.y, 0.0, 1.0);
    float slopeFactor = 1.0 - 0.18 * slope;

    float shadow = (ndotl > 0.0) ? computeShadowFactor(inShadowCoord, n, lightDir) : 1.0;

    vec3 sunColor = vec3(0.95, 0.92, 0.86);
    vec3 lit = inBaseColor.rgb * (ambient + sunColor * (0.90 * ndotl * shadow)) * slopeFactor;
    outColor = vec4(lit, inBaseColor.a);
}
