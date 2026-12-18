#version 450

layout(location = 0) in vec2 inWorldXZ;
layout(location = 1) in float inTerrainY;

layout(set = 0, binding = 1) uniform SceneUniforms {
    mat4 viewProj;
    mat4 lightViewProj;
} scene;

layout(set = 0, binding = 2) uniform sampler2D waterWaveMap;
layout(set = 0, binding = 4) uniform sampler2D iceStateMap;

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

    vec3 worldPos = vec3(inWorldXZ.x, pc.waterParams.x + waveH, inWorldXZ.y);
    gl_Position = scene.viewProj * vec4(worldPos, 1.0);

    outWorldPos = worldPos;
    outTerrainY = inTerrainY;
    outWaveUV = uv;
    outWaveH = waveH;
    outShadowCoord = scene.lightViewProj * vec4(worldPos, 1.0);
}
