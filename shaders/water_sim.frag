#version 450

layout(location = 0) in vec2 inUV;

layout(set = 0, binding = 0) uniform sampler2D prevWave;
layout(set = 0, binding = 1) uniform sampler2D waterDepthMap;

layout(push_constant) uniform WaterSimPushConstants {
    vec4 worldBounds;         // xy = min_xz, zw = size_xz
    vec4 simParams;           // x = dt_sec, y = wave_speed_c, z = damping, w = water_level_y
    vec4 chassisParams;       // x = center_x, y = center_z, z = submersion, w = speed_mps
    vec4 wheelPosSubSpeed[4]; // xy = wheel_xz, z = submersion, w = speed_mps
    vec4 bubbleParams;        // xy = bubble_surface_xz, z = intensity, w = unused
} pc;

layout(location = 0) out vec4 outWave;

float hash21(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

float simValueNoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

void main() {
    float depthC = texture(waterDepthMap, inUV).r;
    if (depthC <= 0.005) {
        // Dry land: zero displacement and zero vertical velocity
        outWave = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    vec2 texel = 1.0 / vec2(textureSize(prevWave, 0));
    vec3 c = texture(prevWave, inUV).rgb;
    float etaC = c.r;
    float velC = c.g;
    float foamC = c.b;

    vec2 uvL = clamp(inUV - vec2(texel.x, 0.0), vec2(0.0), vec2(1.0));
    vec2 uvR = clamp(inUV + vec2(texel.x, 0.0), vec2(0.0), vec2(1.0));
    vec2 uvB = clamp(inUV - vec2(0.0, texel.y), vec2(0.0), vec2(1.0));
    vec2 uvT = clamp(inUV + vec2(0.0, texel.y), vec2(0.0), vec2(1.0));

    // Neumann reflective boundary at shorelines (d(eta)/dn = 0 when neighbor is dry land)
    float etaL = (texture(waterDepthMap, uvL).r > 0.001) ? texture(prevWave, uvL).r : etaC;
    float etaR = (texture(waterDepthMap, uvR).r > 0.001) ? texture(prevWave, uvR).r : etaC;
    float etaB = (texture(waterDepthMap, uvB).r > 0.001) ? texture(prevWave, uvB).r : etaC;
    float etaT = (texture(waterDepthMap, uvT).r > 0.001) ? texture(prevWave, uvT).r : etaC;

    float velL = (texture(waterDepthMap, uvL).r > 0.001) ? texture(prevWave, uvL).g : velC;
    float velR = (texture(waterDepthMap, uvR).r > 0.001) ? texture(prevWave, uvR).g : velC;
    float velB = (texture(waterDepthMap, uvB).r > 0.001) ? texture(prevWave, uvB).g : velC;
    float velT = (texture(waterDepthMap, uvT).r > 0.001) ? texture(prevWave, uvT).g : velC;

    float foamL = texture(prevWave, uvL).b;
    float foamR = texture(prevWave, uvR).b;
    float foamB = texture(prevWave, uvB).b;
    float foamT = texture(prevWave, uvT).b;

    float dt = clamp(pc.simParams.x, 0.0, 1.0 / 30.0);
    float dx = max(pc.worldBounds.z * texel.x, 0.02);
    float cWave = pc.simParams.y;
    // Clamp Courant number c^2 * dt^2 / dx^2 <= 0.22 for unconditional 2D stability
    float alpha = min((cWave * cWave * dt * dt) / (dx * dx), 0.22);
    float accel = (etaL + etaR + etaB + etaT - 4.0 * etaC) * (alpha / max(dt * dt, 1.0e-6));

    // Gentle Laplacian velocity viscosity to suppress 1-texel high-frequency grid ringing
    // while allowing broad waves to reflect and interfere for longer.
    float velVisc = (velL + velR + velB + velT - 4.0 * velC) * 0.011 * clamp(dt * 120.0, 0.0, 1.5);
    float velNext = velC + accel * dt + velVisc;

    // Volume-neutral impulse injection (2D difference of Gaussians with zero area integral):
    // Broad, smooth profile (~4-8 texels) to avoid thin high-frequency concentric rings.
    vec2 worldXZ = pc.worldBounds.xy + inUV * pc.worldBounds.zw;
    float foamNoiseGen = simValueNoise(worldXZ * 2.3 + vec2(etaC * 4.5, velC * 0.7)) * 0.65
                       + simValueNoise(worldXZ * 5.1 - vec2(velC * 0.4, etaC * 3.0)) * 0.35;
    float foamJitter = mix(0.45, 1.35, foamNoiseGen);
    float foamGen = 0.0;

    if (pc.chassisParams.z > 0.01 && pc.chassisParams.w > 0.08) {
        float d2 = dot(worldXZ - pc.chassisParams.xy, worldXZ - pc.chassisParams.xy);
        float wInner = exp(-d2 / (2.0 * 1.10 * 1.10));
        float wOuter = exp(-d2 / (2.0 * 1.90 * 1.90));
        float betaChassis = (1.10 * 1.10) / (1.90 * 1.90);
        float amp = clamp(pc.chassisParams.w / 5.0, 0.0, 1.0) * pc.chassisParams.z;
        velNext += (-wInner + betaChassis * wOuter) * amp * 16.0 * dt;

        float hullFoam = exp(-d2 / (2.0 * 1.15 * 1.15)) * pc.chassisParams.z * smoothstep(0.35, 4.5, pc.chassisParams.w);
        foamGen += hullFoam * foamJitter * 0.62 * dt;
    }

    for (int i = 0; i < 4; ++i) {
        float subW = pc.wheelPosSubSpeed[i].z;
        float spdW = pc.wheelPosSubSpeed[i].w;
        if (subW > 0.01 && spdW > 0.05) {
            vec2 diff = worldXZ - pc.wheelPosSubSpeed[i].xy;
            float d2 = dot(diff, diff);
            float wInner = exp(-d2 / (2.0 * 0.48 * 0.48));
            float wOuter = exp(-d2 / (2.0 * 0.96 * 0.96));
            float betaWheel = (0.48 * 0.48) / (0.96 * 0.96); // 0.25 -> exact zero 2D integral
            float ampW = clamp(spdW / 4.5, 0.0, 1.0) * subW;
            velNext += (-wInner + betaWheel * wOuter) * ampW * 24.0 * dt;

            float wheelChurn = exp(-d2 / (2.0 * 0.52 * 0.52)) * subW * smoothstep(0.10, 2.8, spdW);
            foamGen += wheelChurn * foamJitter * 2.45 * dt;
        }
    }

    // Steep wave-crest foam (negative Laplacian + vertical velocity, not flat positive eta)
    float laplacian = etaL + etaR + etaB + etaT - 4.0 * etaC;
    float crestCurvature = max(0.0, -laplacian);
    float crestFoam = smoothstep(0.012, 0.045, crestCurvature) * smoothstep(0.08, 0.55, abs(velNext));
    foamGen += crestFoam * 0.75 * dt;

    // Damping + subtle outer-domain sponge (outer 2%)
    float edgeDist = min(min(inUV.x, 1.0 - inUV.x), min(inUV.y, 1.0 - inUV.y));
    float sponge = smoothstep(0.0, 0.02, edgeDist);
    float damp = exp(-pc.simParams.z * dt) * mix(0.90, 1.0, sponge);

    velNext = clamp(velNext * damp, -2.5, 2.5);
    float etaNext = (etaC + velNext * dt) * mix(0.90, 1.0, sponge);
    // Keep displacement physical relative to rest water depth
    etaNext = clamp(etaNext, -min(0.22, depthC * 0.70), 0.25);

    // Persistent foam diffusion & irregular noise-modulated decay (keep shallow water foam alive)
    float foamAvg = 0.25 * (foamL + foamR + foamB + foamT);
    float foamDiffused = mix(foamC, foamAvg, 0.04 * clamp(dt * 120.0, 0.0, 1.5));
    float decayNoise = simValueNoise(worldXZ * 1.7 + vec2(0.37, 0.83));
    float decayRate = 0.20 * mix(0.65, 1.45, decayNoise);
    float shoreFade = smoothstep(0.005, 0.025, depthC);
    float foamNext = clamp(max(0.0, foamDiffused - decayRate * dt) + foamGen, 0.0, 0.70);
    foamNext *= shoreFade * mix(0.90, 1.0, sponge);

    outWave = vec4(etaNext, velNext, foamNext, 1.0);
}
