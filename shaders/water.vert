#version 450

layout(location = 0) in vec2 inWorldXZ;
layout(location = 1) in float inTerrainY;

layout(set = 0, binding = 1) uniform SceneUniforms {
    mat4 viewProj;
    mat4 lightViewProj;
} scene;

layout(set = 0, binding = 2) uniform sampler2D waterWaveMap;
layout(set = 0, binding = 4) uniform sampler2D iceStateMap;
layout(set = 0, binding = 5) uniform sampler2D snowMaskMap;

layout(push_constant) uniform WaterPushConstants {
    vec4 waterParams;   // x = water_level_y, y = world_min_x, z = world_min_z, w = inv_world_size_x
    vec4 domainAndTime; // x = inv_world_size_z, y = time_sec, z = foam_scale, w = unused
    vec4 cameraPos;     // xyz = camera world pos
    vec4 sunDir;           // xyz = normalized sun dir
    vec4 windParams;       // x = wind_dir_x, y = wind_dir_z, z = wind_speed_mps, w = unused
    vec4 windRippleOffset; // xy = integrated 2D ripple phase offset, zw = unused
} pc;

layout(location = 0) out vec3 outWorldPos;
layout(location = 1) out float outTerrainY;
layout(location = 2) out vec2 outWaveUV;
layout(location = 3) out float outWaveH;
layout(location = 4) out vec4 outShadowCoord;

void main() {
    vec2 uv = (inWorldXZ - pc.waterParams.yz) * vec2(pc.waterParams.w, pc.domainAndTime.x);
    float rawDepth = max(0.0, pc.waterParams.x - inTerrainY);
    float shoreMask = smoothstep(0.0, 0.15, rawDepth);
    vec2 iceSample = textureLod(iceStateMap, uv, 0.0).rg;
    float iceCover = smoothstep(0.004, 0.025, iceSample.r * 0.25) * iceSample.g;
    float waveH = textureLod(waterWaveMap, uv, 0.0).r * shoreMask * (1.0 - iceCover);

    float snowDispIce = 0.0;
    float snowDepth = pc.windRippleOffset.z;
    if (snowDepth > 0.002 && iceSample.g > 0.35) {
        vec2 snowUV = clamp((inWorldXZ - vec2(-100.0)) / 200.0, 0.0, 1.0);
        float du = 0.18 / 200.0;
        float cC = textureLod(snowMaskMap, snowUV, 0.0).r;
        float cL = textureLod(snowMaskMap, snowUV - vec2(du, 0.0), 0.0).r;
        float cR = textureLod(snowMaskMap, snowUV + vec2(du, 0.0), 0.0).r;
        float cT = textureLod(snowMaskMap, snowUV - vec2(0.0, du), 0.0).r;
        float cB = textureLod(snowMaskMap, snowUV + vec2(0.0, du), 0.0).r;
        float cleared = cC * 0.40 + (cL + cR + cT + cB) * 0.15;
        float dB = 0.34 / 200.0;
        float pushedBerm = 0.25 * (
            textureLod(snowMaskMap, snowUV + vec2(-dB, -dB), 0.0).b +
            textureLod(snowMaskMap, snowUV + vec2( dB, -dB), 0.0).b +
            textureLod(snowMaskMap, snowUV + vec2(-dB,  dB), 0.0).b +
            textureLod(snowMaskMap, snowUV + vec2( dB,  dB), 0.0).b
        );
        float h = snowDepth * (1.0 - cleared * 0.92) + pushedBerm * 0.90;
        snowDispIce = h * smoothstep(0.45, 0.78, iceSample.g) * shoreMask;
    }

    vec3 worldPos = vec3(inWorldXZ.x, pc.waterParams.x + waveH + snowDispIce, inWorldXZ.y);
    gl_Position = scene.viewProj * vec4(worldPos, 1.0);

    outWorldPos = worldPos;
    outTerrainY = inTerrainY;
    outWaveUV = uv;
    outWaveH = waveH;
    outShadowCoord = scene.lightViewProj * vec4(worldPos, 1.0);
}
