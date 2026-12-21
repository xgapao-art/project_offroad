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
layout(location = 5) out float outFrozenShore;

void main() {
    vec2 uv = (inWorldXZ - pc.waterParams.yz) * vec2(pc.waterParams.w, pc.domainAndTime.x);
    float rawDepth = max(0.0, pc.waterParams.x - inTerrainY);
    float shoreMask = smoothstep(0.0, 0.15, rawDepth);
    vec2 iceSample = textureLod(iceStateMap, uv, 0.0).rg;
    float iceCov = smoothstep(0.003, 0.032, iceSample.r * 0.90) * iceSample.g;
    float waveH = textureLod(waterWaveMap, uv, 0.0).r * shoreMask * (1.0 - iceCov);

    float snowDispIce = 0.0;
    float snowDepth = pc.windRippleOffset.z;
    // Once snow reaches >= 4-6 cm on frozen ice, static_mesh renders the unified C1 snow blanket
    // seamlessly above water_level_y. Keep the ice plane cleanly at water_level_y underneath so
    // it only shows bare/lightly-dusted ice, broken wake holes, or deep cleared ruts down to ice.
    float lightDustOnly = 1.0 - smoothstep(0.025, 0.065, snowDepth);
    float frozenShore = smoothstep(0.28, 0.72, iceSample.g);
    if (snowDepth > 0.002 && frozenShore > 0.001 && lightDustOnly > 0.001) {
        vec2 snowUV = clamp((inWorldXZ - vec2(-100.0)) / 200.0, 0.0, 1.0);
        float cleared = textureLod(snowMaskMap, snowUV, 0.0).r;
        snowDispIce = min(snowDepth, 0.030) * (1.0 - cleared * 0.92) * frozenShore * shoreMask * lightDustOnly;
    }

    vec3 worldPos = vec3(inWorldXZ.x, pc.waterParams.x + waveH + snowDispIce, inWorldXZ.y);
    gl_Position = scene.viewProj * vec4(worldPos, 1.0);

    outWorldPos = worldPos;
    outTerrainY = inTerrainY;
    outWaveUV = uv;
    outWaveH = waveH;
    outShadowCoord = scene.lightViewProj * vec4(worldPos, 1.0);
    outFrozenShore = frozenShore * lightDustOnly;
}
