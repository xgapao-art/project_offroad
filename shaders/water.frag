#version 450

layout(location = 0) in vec3 inWorldPos;
layout(location = 1) in float inTerrainY;
layout(location = 2) in vec2 inWaveUV;
layout(location = 3) in float inWaveH;
layout(location = 4) in vec4 inShadowCoord;

layout(set = 0, binding = 0) uniform sampler2DShadow shadowMap;
layout(set = 0, binding = 2) uniform sampler2D waterWaveMap;

layout(push_constant) uniform WaterPushConstants {
    vec4 waterParams;   // x = water_level_y, y = world_min_x, z = world_min_z, w = inv_world_size_x
    vec4 domainAndTime; // x = inv_world_size_z, y = time_sec, z = foam_scale, w = unused
    vec4 cameraPos;     // xyz = camera world pos
    vec4 sunDir;        // xyz = normalized sun dir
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
    float depth = max(0.0, pc.waterParams.x + inWaveH - inTerrainY);
    if (depth <= 0.001) {
        discard;
    }

    vec2 texel = 1.0 / vec2(textureSize(waterWaveMap, 0));
    float worldStepX = 1.0 / max(pc.waterParams.w * float(textureSize(waterWaveMap, 0).x), 0.01);
    float worldStepZ = 1.0 / max(pc.domainAndTime.x * float(textureSize(waterWaveMap, 0).y), 0.01);

    float hL = texture(waterWaveMap, inWaveUV - vec2(texel.x, 0.0)).r;
    float hR = texture(waterWaveMap, inWaveUV + vec2(texel.x, 0.0)).r;
    float hB = texture(waterWaveMap, inWaveUV - vec2(0.0, texel.y)).r;
    float hT = texture(waterWaveMap, inWaveUV + vec2(0.0, texel.y)).r;
    float waveVel = texture(waterWaveMap, inWaveUV).g;

    float t = pc.domainAndTime.y;
    float microDx = 0.025 * cos(inWorldPos.x * 2.1 + t * 1.8) * sin(inWorldPos.z * 1.7 - t * 1.3);
    float microDz = 0.025 * sin(inWorldPos.x * 1.6 - t * 1.5) * cos(inWorldPos.z * 2.3 + t * 1.9);

    vec3 n = normalize(vec3(
        (hL - hR) / (2.0 * worldStepX) + microDx,
        1.0,
        (hB - hT) / (2.0 * worldStepZ) + microDz
    ));

    vec3 lightDir = normalize(pc.sunDir.xyz);
    vec3 viewDir = normalize(pc.cameraPos.xyz - inWorldPos);
    float ndotl = max(dot(n, lightDir), 0.0);
    float shadow = (ndotl > 0.0) ? computeShadowFactor(inShadowCoord, n, lightDir) : 1.0;

    // Fresnel (Schlick)
    float fresnel = 0.03 + 0.97 * pow(1.0 - max(dot(n, viewDir), 0.0), 5.0);

    // Depth-based water absorption (shallow clear olive-teal -> deeper cool teal)
    float absorb = 1.0 - exp(-depth * 1.65);
    vec3 shallowColor = vec3(0.11, 0.23, 0.21);
    vec3 deepColor = vec3(0.03, 0.09, 0.11);
    vec3 waterBody = mix(shallowColor, deepColor, absorb);

    vec3 skyReflect = vec3(0.32, 0.44, 0.56);
    vec3 halfVec = normalize(lightDir + viewDir);
    float spec = pow(max(dot(n, halfVec), 0.0), 72.0) * shadow * 0.65;

    vec3 litBody = waterBody * (vec3(0.14, 0.17, 0.18) + vec3(0.95, 0.92, 0.86) * (0.85 * ndotl * shadow));
    vec3 color = mix(litBody, skyReflect, fresnel * 0.72) + vec3(1.0, 0.96, 0.88) * spec;

    // Shoreline & wake foam
    float shoreFoam = (1.0 - smoothstep(0.0, 0.13, depth)) * 0.45;
    float wakeFoam = smoothstep(0.18, 0.75, abs(waveVel)) * 0.55;
    float foam = clamp((shoreFoam + wakeFoam) * pc.domainAndTime.z, 0.0, 0.85);
    vec3 foamColor = vec3(0.76, 0.80, 0.82) * (0.28 + 0.72 * ndotl * shadow);
    color = mix(color, foamColor, foam);

    float shoreAlpha = smoothstep(0.0, 0.06, depth);
    float alpha = clamp(mix(0.42, 0.90, max(absorb, fresnel * 0.6)) + foam * 0.35, 0.0, 0.96) * shoreAlpha;
    outColor = vec4(color, alpha);
}
