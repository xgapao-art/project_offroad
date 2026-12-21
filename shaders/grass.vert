#version 450

// Per-vertex tuft-local attributes (binding 0)
layout(location = 0) in vec3 inLocalPos;
layout(location = 1) in vec3 inLocalNormal;
layout(location = 2) in float inHeightNorm;
layout(location = 3) in float inBladeSeed;

// Per-instance world attributes (binding 1)
layout(location = 4) in vec3 inInstPos;
layout(location = 5) in vec3 inInstYawScaleTint; // x = yaw_rad, y = scale, z = tint
layout(location = 6) in vec2 inInstStiffnessPhase; // x = stiffness, y = phase

layout(set = 0, binding = 1) uniform SceneUniforms {
    mat4 viewProj;
    mat4 lightViewProj;
    vec4 cameraPos;
    mat4 view;
    mat4 proj;
    mat4 invProj;
    mat4 vehicleInvWorld;
    vec4 vehicleBoundsMin;
    vec4 vehicleBoundsMax;
    vec4 wheelInnerMud;
    vec4 wheelOuterMud;
    vec4 wheelWetness;
    vec4 wheelCleanInnerR;
    vec4 wheelCenterLocal[4];
    vec4 sandDust;
    vec4 snowParams; // x=depth_m, y=wetness, z=vehicle_snow_scale, w=water_level_y
    vec4 snowCoat;
    vec4 lagoonBounds;
} scene;

layout(set = 0, binding = 2) uniform sampler2D trackMask;
layout(set = 0, binding = 3) uniform sampler2D grassWheelDirMask;
layout(set = 0, binding = 4) uniform sampler2D grassBodyMask;
layout(set = 0, binding = 9) uniform sampler2D snowMaskMap;
layout(set = 0, binding = 12) uniform sampler2D iceStateMap;

layout(push_constant) uniform GrassPushConstants {
    vec4 cameraPosMaxDist; // xyz = camera world pos, w = fade-out max distance
    vec4 windVelTime;      // x = wind_x, y = wind_z, z = accumulated_time_sec, w = turbulence
    vec4 windParams;       // x = base_speed_mps, y = gust_strength_mps, z = cold_frost_factor, w = reserved
} pc;

layout(location = 0) out vec3 outWorldNormal;
layout(location = 1) out float outHeightNorm;
layout(location = 2) out float outTint;
layout(location = 3) out float outBladeSeed;
layout(location = 4) out vec4 outShadowCoord;
layout(location = 5) out float outColdFrost;
layout(location = 6) out vec3 outWorldPos;
layout(location = 7) out vec2 outIceFade; // x = clip_y, y = hide_factor [0..1]

// Asymmetric gust envelope in [0, 1]: fast rise (0..0.22), slow damped recovery (0.22..1.0).
float asymmetricGustPulse(float phase) {
    float u = fract(phase * 0.15915494);
    float rise = smoothstep(0.0, 0.22, u);
    float fall = pow(1.0 - smoothstep(0.22, 1.0, u), 1.65);
    return rise * fall;
}

void main() {
    float yaw = inInstYawScaleTint.x;
    float baseScale = inInstYawScaleTint.y;
    float c = cos(yaw);
    float s = sin(yaw);

    // Smoothly shrink tufts between 86% and 100% of max distance to prevent popping.
    float distToCam = length(inInstPos - pc.cameraPosMaxDist.xyz);
    float maxDist = max(pc.cameraPosMaxDist.w, 1.0);
    float distFade = 1.0 - smoothstep(maxDist * 0.86, maxDist, distToCam);
    float snowCompaction = 1.0 - 0.14 * smoothstep(0.08, 0.34, scene.snowParams.x);
    float scale = baseScale * distFade * snowCompaction;

    // Lagoon water & ice state at this tuft's root position.
    float waterLevelY = scene.snowParams.w;
    vec2 lagoonSpan = scene.lagoonBounds.zw - scene.lagoonBounds.xy;
    bool inLagoon = (waterLevelY > -50.0) &&
                    (lagoonSpan.x > 0.01) && (lagoonSpan.y > 0.01) &&
                    (inInstPos.x >= scene.lagoonBounds.x) && (inInstPos.x <= scene.lagoonBounds.z) &&
                    (inInstPos.z >= scene.lagoonBounds.y) && (inInstPos.z <= scene.lagoonBounds.w);
    vec2 iceUV = inLagoon ? clamp((inInstPos.xz - scene.lagoonBounds.xy) / lagoonSpan, 0.0, 1.0) : vec2(0.0);
    vec2 iceSample = inLagoon ? textureLod(iceStateMap, iceUV, 0.0).rg : vec2(0.0);
    float iceThickM = iceSample.r * 0.90;
    float iceIntact = iceSample.g;
    // Smooth opacity ramp matched to water.frag (0 cm open water -> ~5.5 cm opaque ice; no binary pop-in/out).
    float iceHideFactor = inLagoon
        ? (smoothstep(0.004, 0.055, iceThickM) * smoothstep(0.18, 0.55, iceIntact))
        : 0.0;
    float iceTopY = waterLevelY;
    if (inLagoon && scene.snowParams.x > 0.002 && iceIntact > 0.18) {
        vec2 snowUV = clamp((inInstPos.xz - vec2(-100.0)) / 200.0, 0.0, 1.0);
        vec4 snowSample = textureLod(snowMaskMap, snowUV, 0.0);
        float snowOnIce = scene.snowParams.x * (1.0 - snowSample.r * 0.92) + snowSample.b * 0.90;
        iceTopY += snowOnIce * smoothstep(0.35, 0.78, iceIntact);
    }
    bool tuftInIceZone = inLagoon && (inInstPos.y < iceTopY + 0.02);
    float iceClipY = tuftInIceZone ? (iceTopY + 0.005) : -1.0e6;
    if (tuftInIceZone && iceHideFactor >= 0.999 && (inInstPos.y + baseScale * 0.65) <= iceTopY) {
        scale = 0.0;
    }

    vec3 localPos = inLocalPos * scale;
    vec3 rotatedPos = vec3(
        localPos.x * c - localPos.z * s,
        localPos.y,
        localPos.x * s + localPos.z * c
    );

    // 1. Permanent wheel flattening (intensity from trackMask, travel direction from grassWheelDirMask)
    vec2 trackUV = (inInstPos.xz - vec2(-100.0)) / 200.0;
    float tapStepUV = 0.09 / 200.0;
    vec2 sC = textureLod(trackMask, trackUV, 0.0).rg;
    vec2 sL = textureLod(trackMask, trackUV - vec2(tapStepUV, 0.0), 0.0).rg;
    vec2 sR = textureLod(trackMask, trackUV + vec2(tapStepUV, 0.0), 0.0).rg;
    vec2 sB = textureLod(trackMask, trackUV - vec2(0.0, tapStepUV), 0.0).rg;
    vec2 sT = textureLod(trackMask, trackUV + vec2(0.0, tapStepUV), 0.0).rg;

    float vC = max(sC.r, sC.g * 0.90);
    float vL = max(sL.r, sL.g * 0.90);
    float vR = max(sR.r, sR.g * 0.90);
    float vB = max(sB.r, sB.g * 0.90);
    float vT = max(sT.r, sT.g * 0.90);

    float trackIntensity = 0.48 * vC + 0.13 * (vL + vR + vB + vT);
    float wheelFlatten = smoothstep(0.03, 0.35, trackIntensity);

    vec4 wheelDirSample = textureLod(grassWheelDirMask, trackUV, 0.0);
    vec2 decodedWheelDir = wheelDirSample.rg * 2.0 - 1.0;
    vec2 gradOut = vec2(vL - vR, vB - vT);
    float fallbackAngle = yaw + inBladeSeed * 6.2831853;
    vec2 fallbackDir = vec2(cos(fallbackAngle), sin(fallbackAngle));
    vec2 wheelDir = (wheelDirSample.a > 0.05 && length(decodedWheelDir) > 0.1)
        ? normalize(decodedWheelDir)
        : ((length(gradOut) > 0.02) ? normalize(gradOut) : fallbackDir);

    // 2. Temporary body bending (front bumper approach + sides, slow recovery)
    vec4 bodySample = textureLod(grassBodyMask, trackUV, 0.0);
    float bodyBend = clamp(bodySample.r, 0.0, 1.0);
    vec2 bodyDir = (length(bodySample.gb) > 0.05) ? normalize(bodySample.gb) : fallbackDir;

    // 3. Priority combination: permanent wheel deformation overrides temporary body bending
    float wheelPriority = smoothstep(0.15, 0.65, wheelFlatten);
    float combinedDeform = max(wheelFlatten, bodyBend);
    vec2 deformDir = normalize(mix(bodyDir, wheelDir, wheelPriority));

    // Wind response: coherent meadow waves, asymmetric gusts, and subtle blade variation.
    // Tire-flattened grass is shielded from wind; body-bent grass still responds gently.
    vec2 windVelXZ = pc.windVelTime.xy;
    float windSpeed = length(windVelXZ);
    float windTime = pc.windVelTime.z;
    float turbulence = pc.windVelTime.w;
    float stiffness = max(inInstStiffnessPhase.x, 0.25);
    float tuftPhase = inInstStiffnessPhase.y;

    float windMask = (1.0 - wheelFlatten) * (1.0 - bodyBend * 0.65);
    if (inLagoon && inInstPos.y < max(waterLevelY, iceTopY) + 0.02) {
        // Zero open-air wind sway below waterline/ice top, and smoothly damp emerging stems as ice forms.
        float surfY = max(waterLevelY, iceTopY);
        float aboveSurface = smoothstep(surfY, surfY + 0.08, inInstPos.y + rotatedPos.y);
        windMask *= aboveSurface * (1.0 - iceHideFactor);
    }
    float bendWeight = pow(clamp(inHeightNorm, 0.0, 1.0), 1.70) / stiffness;
    vec2 windOffsetXZ = vec2(0.0);
    float windDropY = 0.0;
    if (windSpeed > 1.0e-4 && windMask > 0.01) {
        vec2 windDir = windVelXZ / windSpeed;
        vec2 windPerp = vec2(-windDir.y, windDir.x);

        float tuftRand = fract(sin(dot(inInstPos.xz, vec2(12.9898, 78.233))) * 43758.5453);
        float waveCoord = dot(inInstPos.xz, windDir) * 0.12 - windTime * (0.80 + 0.12 * windSpeed)
                        + dot(inInstPos.xz, windPerp) * 0.04 + tuftRand * 1.4;
        float gustPulse = 0.68 * asymmetricGustPulse(waveCoord)
                        + 0.32 * asymmetricGustPulse(waveCoord * 0.63 + 2.1);

        float bladeFreq = 0.95 + 0.28 * inBladeSeed;
        float bladePhase = windTime * bladeFreq + tuftPhase + inBladeSeed * 6.2831853 + tuftRand * 3.1415926;
        float bladeMod = 0.86 + 0.14 * sin(bladePhase);
        float latFlutter = (0.010 + 0.016 * turbulence) * sin(bladePhase * 0.85 + 1.3);

        float steadyLean = windSpeed * 0.032;
        float gustLean = (0.024 * windSpeed + 0.030 * pc.windParams.y) * gustPulse;
        float heightScale = clamp(rotatedPos.y / 0.35, 0.35, 2.2);

        windOffsetXZ = (windDir * ((steadyLean + gustLean) * bladeMod) + windPerp * latFlutter)
                     * (bendWeight * heightScale * windMask);
        windDropY = min(dot(windOffsetXZ, windOffsetXZ) * 0.45, rotatedPos.y * 0.40);
    }

    // Continuous bending from upright -> moderate body bend -> full wheel flattening (roots stay at y=0)
    float bodyScaleY = mix(1.0, 0.34, bodyBend);
    float wheelScaleY = mix(1.0, 0.06, wheelFlatten);
    float finalScaleY = min(bodyScaleY, wheelScaleY);

    float bodyReach = rotatedPos.y * 0.62 * bodyBend;
    float wheelReach = rotatedPos.y * 0.88 * wheelFlatten;
    float bendReach = max(bodyReach, wheelReach) * pow(clamp(inHeightNorm, 0.0, 1.0), 0.70);

    vec3 worldPos = inInstPos + vec3(
        rotatedPos.x + deformDir.x * bendReach + windOffsetXZ.x,
        rotatedPos.y * finalScaleY - windDropY,
        rotatedPos.z + deformDir.y * bendReach + windOffsetXZ.y
    );
    vec3 rotatedNormal = normalize(mix(
        vec3(inLocalNormal.x * c - inLocalNormal.z * s, inLocalNormal.y, inLocalNormal.x * s + inLocalNormal.z * c),
        vec3(0.0, 1.0, 0.0),
        combinedDeform * 0.85
    ));

    gl_Position = scene.viewProj * vec4(worldPos, 1.0);
    outWorldNormal = rotatedNormal;
    outHeightNorm = inHeightNorm;
    outTint = inInstYawScaleTint.z;
    outBladeSeed = inBladeSeed;
    outShadowCoord = scene.lightViewProj * vec4(worldPos, 1.0);
    outColdFrost = clamp(pc.windParams.z, 0.0, 1.0);
    outWorldPos = worldPos;
    outIceFade = vec2(iceClipY, iceHideFactor);
}
