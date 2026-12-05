#version 450

layout(location = 0) in vec2 inUV;

layout(set = 0, binding = 0) uniform sampler2D prevWave;

layout(push_constant) uniform WaterSimPushConstants {
    vec4 worldBounds;        // xy = min_xz, zw = size_xz
    vec4 simParams;          // x = dt_sec, y = wave_speed_c, z = damping, w = water_level_y
    vec4 chassisParams;      // x = center_x, y = center_z, z = submersion, w = speed_mps
    vec4 wheelPosSubSpeed[4]; // xy = wheel_xz, z = submersion, w = speed_mps
} pc;

layout(location = 0) out vec4 outWave;

void main() {
    vec2 texel = 1.0 / vec2(textureSize(prevWave, 0));
    vec2 c = texture(prevWave, inUV).rg;
    float hC = c.r;
    float vC = c.g;

    float hL = texture(prevWave, inUV - vec2(texel.x, 0.0)).r;
    float hR = texture(prevWave, inUV + vec2(texel.x, 0.0)).r;
    float hB = texture(prevWave, inUV - vec2(0.0, texel.y)).r;
    float hT = texture(prevWave, inUV + vec2(0.0, texel.y)).r;

    float dt = clamp(pc.simParams.x, 0.0, 1.0 / 30.0);
    float dx = max(pc.worldBounds.z * texel.x, 0.02);
    float cWave = pc.simParams.y;
    // Clamp Courant number c^2 * dt^2 / dx^2 <= 0.22 for unconditional 2D stability
    float alpha = min((cWave * cWave * dt * dt) / (dx * dx), 0.22);
    float accel = (hL + hR + hB + hT - 4.0 * hC) * (alpha / max(dt * dt, 1.0e-6));

    float vNext = vC + accel * dt;

    // Inject wave impulses from submerged chassis and 4 wheels
    vec2 worldXZ = pc.worldBounds.xy + inUV * pc.worldBounds.zw;

    if (pc.chassisParams.z > 0.01 && pc.chassisParams.w > 0.08) {
        float dChassis = length(worldXZ - pc.chassisParams.xy);
        float wChassis = exp(-(dChassis * dChassis) / (2.0 * 1.15 * 1.15));
        float amp = clamp(pc.chassisParams.w / 6.0, 0.0, 1.0) * pc.chassisParams.z;
        vNext -= wChassis * amp * 1.45 * dt * 60.0;
    }

    for (int i = 0; i < 4; ++i) {
        float subW = pc.wheelPosSubSpeed[i].z;
        float spdW = pc.wheelPosSubSpeed[i].w;
        if (subW > 0.01 && spdW > 0.05) {
            float dWheel = length(worldXZ - pc.wheelPosSubSpeed[i].xy);
            float wWheel = exp(-(dWheel * dWheel) / (2.0 * 0.42 * 0.42));
            float ampW = clamp(spdW / 5.0, 0.0, 1.0) * subW;
            vNext -= wWheel * ampW * 1.90 * dt * 60.0;
        }
    }

    // Damping + boundary sponge layer (outer 6% of domain)
    float edgeDist = min(min(inUV.x, 1.0 - inUV.x), min(inUV.y, 1.0 - inUV.y));
    float sponge = smoothstep(0.0, 0.06, edgeDist);
    float damp = exp(-pc.simParams.z * dt) * mix(0.85, 1.0, sponge);

    vNext = clamp(vNext * damp, -2.5, 2.5);
    float hNext = clamp(hC + vNext * dt, -0.35, 0.35) * mix(0.85, 1.0, sponge);

    outWave = vec4(hNext, vNext, 0.0, 1.0);
}
