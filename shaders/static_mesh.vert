#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec4 inTangent;
layout(location = 3) in vec2 inTexCoord0;
layout(location = 4) in vec4 inColor0;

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
    vec4 lagoonBounds; // min_x, min_z, max_x, max_z
    vec4 treadParams[3];
    vec4 trackUvScroll; // x=left_v_offset, y=right_v_offset
    vec4 damageImpactPosRad[8]; // xyz=chassis-local pos, w=radius_m
    vec4 damageImpactDirStr[8]; // xyz=chassis-local inward dir, w=strength [0..1]
    vec4 damageWheelDeflation;  // xyzw=per-wheel tire_deflation [0..1]
    vec4 treeWindParams;        // xy=dir_xz, z=eff_speed_mps, w=time_sec
} scene;
layout(set = 0, binding = 2) uniform sampler2D trackMask;
layout(set = 0, binding = 9) uniform sampler2D snowMaskMap;
layout(set = 0, binding = 12) uniform sampler2D iceStateMap;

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
layout(location = 5) out vec4 outTangent;
layout(location = 6) out vec2 outTexCoord0;
layout(location = 7) out float outBaseNormalY;
layout(location = 8) out float outDamageScuff;

float evaluateSandFactorVert(vec2 worldXZ) {
    float mx = smoothstep(-23.0, -18.0, worldXZ.x) * (1.0 - smoothstep(18.0, 23.0, worldXZ.x));
    float mz = smoothstep(-78.0, -73.0, worldXZ.y) * (1.0 - smoothstep(-37.0, -32.0, worldXZ.y));
    return clamp(mx * mz, 0.0, 1.0);
}

float sampleTrackDepthVert(vec2 uv) {
    vec2 s = textureLod(trackMask, uv, 0.0).rg;
    return max(smoothstep(0.02, 0.78, s.r), smoothstep(0.03, 0.80, s.g) * 0.90);
}

float evaluateRutDisplacement(vec2 worldXZ, float sandF) {
    vec2 uv = (worldXZ - vec2(-100.0)) / 200.0;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
        return 0.0;
    }
    // 5-tap inner filter (~0.16 m) for smooth trough displacement on 0.5 m terrain grid
    float du = 0.16 / 200.0;
    float dC = sampleTrackDepthVert(uv);
    float dL = sampleTrackDepthVert(uv + vec2(-du, 0.0));
    float dR = sampleTrackDepthVert(uv + vec2( du, 0.0));
    float dT = sampleTrackDepthVert(uv + vec2(0.0, -du));
    float dB = sampleTrackDepthVert(uv + vec2(0.0,  du));
    float centerDepth = dC * 0.40 + (dL + dR + dT + dB) * 0.15;

    // Wider ring (~0.42 m) detects adjacent rut to raise a 3D displaced sand berm along edges
    float duW = 0.42 / 200.0;
    float wMax = max(
        max(sampleTrackDepthVert(uv + vec2(-duW, 0.0)), sampleTrackDepthVert(uv + vec2(duW, 0.0))),
        max(sampleTrackDepthVert(uv + vec2(0.0, -duW)), sampleTrackDepthVert(uv + vec2(0.0, duW)))
    );

    float trough = smoothstep(0.06, 0.82, centerDepth);
    float berm = smoothstep(0.18, 0.65, wMax) * (1.0 - smoothstep(0.05, 0.35, centerDepth));

    float maxTroughDepth = mix(0.08, 0.17, sandF);
    float maxBermHeight = mix(0.012, 0.038, sandF);
    return -trough * maxTroughDepth + berm * maxBermHeight;
}

float evaluateRutHeightFast(vec2 worldXZ, float sandF) {
    vec2 uv = (worldXZ - vec2(-100.0)) / 200.0;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
        return 0.0;
    }
    float d = sampleTrackDepthVert(uv);
    float trough = smoothstep(0.06, 0.82, d);
    return -trough * mix(0.08, 0.17, sandF);
}

float smaxC1(float a, float b, float k) {
    float h = max(k - abs(a - b), 0.0) / k;
    return max(a, b) + h * h * k * 0.25;
}

float evaluateFrozenLagoonSupportVert(vec2 worldXZ, float baseWorldY) {
    float waterY = scene.snowParams.w;
    vec2 lagoonSpan = scene.lagoonBounds.zw - scene.lagoonBounds.xy;
    if (waterY <= -50.0 || lagoonSpan.x <= 0.01 || lagoonSpan.y <= 0.01) {
        return 0.0;
    }
    float inLagoonX = smoothstep(scene.lagoonBounds.x, scene.lagoonBounds.x + 1.0, worldXZ.x)
                    * (1.0 - smoothstep(scene.lagoonBounds.z - 1.0, scene.lagoonBounds.z, worldXZ.x));
    float inLagoonZ = smoothstep(scene.lagoonBounds.y, scene.lagoonBounds.y + 1.0, worldXZ.y)
                    * (1.0 - smoothstep(scene.lagoonBounds.w - 1.0, scene.lagoonBounds.w, worldXZ.y));
    float inLagoon = inLagoonX * inLagoonZ;
    if (inLagoon <= 0.001) {
        return 0.0;
    }
    vec2 iceUV = clamp((worldXZ - scene.lagoonBounds.xy) / lagoonSpan, 0.0, 1.0);
    vec2 iceC = textureLod(iceStateMap, iceUV, 0.0).rg;
    float centerFrozen = smoothstep(0.003, 0.032, iceC.r * 0.90) * smoothstep(0.28, 0.75, iceC.g);

    // On dry/shallow shoreline banks (within the C1 smax rounding band above waterline),
    // extend frozen support smoothly from adjacent ice cells while keeping broken interior wake holes open.
    float bankZone = smoothstep(waterY - 0.18, waterY + 0.02, baseWorldY);
    if (bankZone > 0.001) {
        vec2 stepUV = vec2(1.40) / lagoonSpan;
        vec2 sL = textureLod(iceStateMap, clamp(iceUV - vec2(stepUV.x, 0.0), 0.0, 1.0), 0.0).rg;
        vec2 sR = textureLod(iceStateMap, clamp(iceUV + vec2(stepUV.x, 0.0), 0.0, 1.0), 0.0).rg;
        vec2 sT = textureLod(iceStateMap, clamp(iceUV - vec2(0.0, stepUV.y), 0.0, 1.0), 0.0).rg;
        vec2 sB = textureLod(iceStateMap, clamp(iceUV + vec2(0.0, stepUV.y), 0.0, 1.0), 0.0).rg;
        float fL = smoothstep(0.003, 0.032, sL.r * 0.90) * smoothstep(0.28, 0.75, sL.g);
        float fR = smoothstep(0.003, 0.032, sR.r * 0.90) * smoothstep(0.28, 0.75, sR.g);
        float fT = smoothstep(0.003, 0.032, sT.r * 0.90) * smoothstep(0.28, 0.75, sT.g);
        float fB = smoothstep(0.003, 0.032, sB.r * 0.90) * smoothstep(0.28, 0.75, sB.g);
        float nearFrozen = max(max(fL, fR), max(fT, fB));
        centerFrozen = mix(centerFrozen, max(centerFrozen, nearFrozen), bankZone);
    }
    return centerFrozen * inLagoon;
}

float evaluateSnowAboveWaterVert(vec2 worldXZ, float baseWorldY) {
    if (scene.lagoonBounds.z <= scene.lagoonBounds.x || scene.lagoonBounds.w <= scene.lagoonBounds.y) {
        return 1.0;
    }
    float inLagoonX = smoothstep(scene.lagoonBounds.x, scene.lagoonBounds.x + 1.0, worldXZ.x)
                    * (1.0 - smoothstep(scene.lagoonBounds.z - 1.0, scene.lagoonBounds.z, worldXZ.x));
    float inLagoonZ = smoothstep(scene.lagoonBounds.y, scene.lagoonBounds.y + 1.0, worldXZ.y)
                    * (1.0 - smoothstep(scene.lagoonBounds.w - 1.0, scene.lagoonBounds.w, worldXZ.y));
    float inLagoon = inLagoonX * inLagoonZ;
    float underWater = 1.0 - smoothstep(scene.snowParams.w - 0.08, scene.snowParams.w + 0.04, baseWorldY);
    return 1.0 - inLagoon * underWater;
}

float evaluateSnowDisplacement(vec2 worldXZ, float snowDepth, float slopeSnow, float aboveWater) {
    if (snowDepth <= 0.002 || slopeSnow <= 0.001 || aboveWater <= 0.001) {
        return 0.0;
    }
    vec2 snowUV = clamp((worldXZ - vec2(-100.0)) / 200.0, 0.0, 1.0);
    // Soften trench-wall bevels proportionally in deep snow (> 0.35 m) to avoid razor-sharp vertical cliffs.
    float deepWallSoft = clamp(snowDepth * 0.45, 0.0, 0.60);
    float du = (0.18 + deepWallSoft) / 200.0;
    float cC = textureLod(snowMaskMap, snowUV, 0.0).r;
    float cL = textureLod(snowMaskMap, snowUV - vec2(du, 0.0), 0.0).r;
    float cR = textureLod(snowMaskMap, snowUV + vec2(du, 0.0), 0.0).r;
    float cT = textureLod(snowMaskMap, snowUV - vec2(0.0, du), 0.0).r;
    float cB = textureLod(snowMaskMap, snowUV + vec2(0.0, du), 0.0).r;
    float cleared = cC * 0.40 + (cL + cR + cT + cB) * 0.15;

    // 4-corner diagonal bilinear tent filter (~0.34 m half-span) on pushed berm so curved ridges
    // span terrain triangles smoothly with zero diagonal sawtooth spikes.
    float dB = (0.34 + deepWallSoft * 0.40) / 200.0;
    float pushedBerm = 0.25 * (
        textureLod(snowMaskMap, snowUV + vec2(-dB, -dB), 0.0).b +
        textureLod(snowMaskMap, snowUV + vec2( dB, -dB), 0.0).b +
        textureLod(snowMaskMap, snowUV + vec2(-dB,  dB), 0.0).b +
        textureLod(snowMaskMap, snowUV + vec2( dB,  dB), 0.0).b
    );

    float duW = (0.46 + deepWallSoft * 0.45) / 200.0;
    float wMax = max(
        max(textureLod(snowMaskMap, snowUV - vec2(duW, 0.0), 0.0).r, textureLod(snowMaskMap, snowUV + vec2(duW, 0.0), 0.0).r),
        max(textureLod(snowMaskMap, snowUV - vec2(0.0, duW), 0.0).r, textureLod(snowMaskMap, snowUV + vec2(0.0, duW), 0.0).r)
    );
    float rutRim = smoothstep(0.18, 0.65, wMax) * (1.0 - smoothstep(0.05, 0.38, cleared));

    // Actual snowpack depth minus carved swath/ruts plus bumper-pushed bow wave & trench berms
    float h = snowDepth * (1.0 - cleared * 0.92) + pushedBerm * 0.90 + rutRim * min(snowDepth * 0.22, 0.055);
    return h * slopeSnow * aboveWater;
}

// Single-tap neighbor height for finite-difference normals (cuts snow vertex fetches from 65 -> 17)
float evaluateSnowHeightFast(vec2 worldXZ, float snowDepth, float slopeSnow, float aboveWater) {
    vec2 snowUV = clamp((worldXZ - vec2(-100.0)) / 200.0, 0.0, 1.0);
    vec3 s = textureLod(snowMaskMap, snowUV, 0.0).rgb;
    float h = snowDepth * (1.0 - s.r * 0.92) + s.b * 0.90;
    return h * slopeSnow * aboveWater;
}

void main() {
    vec4 worldPos = pc.model * vec4(inPosition, 1.0);
    vec3 worldNormal = normalize(mat3(pc.model) * inNormal);
    float baseNormalY = worldNormal.y;
    float damageScuff = 0.0;

    // Real 3D terrain vertex displacement for carved tire ruts, displaced side berms, and 3D snow depth
    if (pc.flags.y != 0u) {
        float sandF = evaluateSandFactorVert(worldPos.xz);
        float snowDepth = scene.snowParams.x;
        float origBaseY = worldPos.y;
        float frozenSupport = (snowDepth > 0.005) ? evaluateFrozenLagoonSupportVert(worldPos.xz, origBaseY) : 0.0;
        float unifiedSnowBlend = smoothstep(0.025, 0.065, snowDepth) * frozenSupport;
        if (unifiedSnowBlend > 0.001) {
            // C1 smooth-maximum lifts terrain snow seamlessly across frozen lagoons with zero shoreline crease
            // and an exact analytical blended base normal (gPrime = d/dy smax(y, waterY, k)).
            float waterY = scene.snowParams.w;
            const float kShoreRound = 0.55;
            float smoothBaseY = smaxC1(origBaseY, waterY, kShoreRound);
            float gPrime = clamp(0.5 + (origBaseY - waterY) / (2.0 * kShoreRound), 0.0, 1.0);
            float slopeScale = mix(1.0, gPrime, unifiedSnowBlend);
            worldNormal = normalize(vec3(worldNormal.x * slopeScale, worldNormal.y, worldNormal.z * slopeScale));
            baseNormalY = worldNormal.y;
            worldPos.y = mix(origBaseY, smoothBaseY, unifiedSnowBlend);
        }

        float aboveWater = mix(evaluateSnowAboveWaterVert(worldPos.xz, origBaseY), 1.0, unifiedSnowBlend);
        float slopeSnow = smoothstep(0.42, 0.72, baseNormalY);

        // If snow was completely melted/cleared over frozen ice (e.g. broken & refrozen wake with snow=0),
        // recess smoothly below water_level_y so water.frag reveals bare refrozen ice; once ~4.5 cm of
        // fresh snow accumulates inside the furrow, lift seamlessly into the unified snow blanket.
        float bareIceExpose = 0.0;
        if (unifiedSnowBlend > 0.001 && snowDepth > 0.002) {
            vec2 snowUVC = clamp((worldPos.xz - vec2(-100.0)) / 200.0, 0.0, 1.0);
            float clearRaw = textureLod(snowMaskMap, snowUVC, 0.0).r;
            float furrowSnowM = snowDepth * (1.0 - clearRaw);
            float edgeWarpM = (sin(worldPos.x * 2.7 + worldPos.z * 1.9) * 0.004 + cos(worldPos.x * 5.3 - worldPos.z * 4.1) * 0.0025) * smoothstep(0.20, 0.65, clearRaw);
            bareIceExpose = (1.0 - smoothstep(0.004, 0.045, max(0.0, furrowSnowM + edgeWarpM))) * smoothstep(0.50, 0.85, clearRaw) * unifiedSnowBlend;
        }

        float landSnowHide = smoothstep(0.015, 0.085, snowDepth);
        float rutWeight = (1.0 - unifiedSnowBlend) * (1.0 - landSnowHide);
        bool rutActive = (rutWeight > 0.001);
        bool snowActive = (snowDepth > 0.002 && slopeSnow > 0.001 && aboveWater > 0.001);
        float rutDisp = rutActive ? (evaluateRutDisplacement(worldPos.xz, sandF) * rutWeight) : 0.0;
        float snowDisp = snowActive ? (evaluateSnowDisplacement(worldPos.xz, snowDepth, slopeSnow, aboveWater) * (1.0 - bareIceExpose)) : 0.0;
        float disp = rutDisp + snowDisp - bareIceExpose * 0.045;
        if (abs(disp) > 1.0e-4) {
            worldPos.y += disp;
            float eps = 0.25 + clamp(snowDepth * 0.20, 0.0, 0.30);
            float dX0 = (rutActive ? evaluateRutHeightFast(worldPos.xz + vec2(-eps, 0.0), sandF) * rutWeight : 0.0)
                      + (snowActive ? evaluateSnowHeightFast(worldPos.xz + vec2(-eps, 0.0), snowDepth, slopeSnow, aboveWater) : 0.0);
            float dX1 = (rutActive ? evaluateRutHeightFast(worldPos.xz + vec2( eps, 0.0), sandF) * rutWeight : 0.0)
                      + (snowActive ? evaluateSnowHeightFast(worldPos.xz + vec2( eps, 0.0), snowDepth, slopeSnow, aboveWater) : 0.0);
            float dZ0 = (rutActive ? evaluateRutHeightFast(worldPos.xz + vec2(0.0, -eps), sandF) * rutWeight : 0.0)
                      + (snowActive ? evaluateSnowHeightFast(worldPos.xz + vec2(0.0, -eps), snowDepth, slopeSnow, aboveWater) : 0.0);
            float dZ1 = (rutActive ? evaluateRutHeightFast(worldPos.xz + vec2(0.0,  eps), sandF) * rutWeight : 0.0)
                      + (snowActive ? evaluateSnowHeightFast(worldPos.xz + vec2(0.0,  eps), snowDepth, slopeSnow, aboveWater) : 0.0);
            vec3 gradWorld = vec3((dX1 - dX0) / (2.0 * eps), 0.0, (dZ1 - dZ0) / (2.0 * eps));
            vec3 tangentGrad = gradWorld - worldNormal * dot(worldNormal, gradWorld);
            worldNormal = normalize(worldNormal - tangentGrad);
        }
    } else if (pc.emissiveColor.w > 0.5 && (pc.flags.z == 0u || pc.flags.z == 1u) &&
               (scene.snowParams.x > 0.02 || scene.vehicleBoundsMin.w > 0.05 || scene.wheelCenterLocal[0].w > 0.05)) {
        // Crack-free position-only snow cap cushion on Defender roof, bonnet, wing tops, and bumper top bar
        // (uses inPosition strictly so split-normal corners stay watertight; excludes wheels, glass, lights, COL_*/SOCKET_*)
        float roofCov = smoothstep(0.02, 0.14, scene.snowParams.x) * smoothstep(0.15, 0.85, scene.snowParams.z);
        float roofInterior = smoothstep(1.92, 1.98, inPosition.y)
                           * (1.0 - smoothstep(0.55, 0.74, abs(inPosition.x)))
                           * smoothstep(-0.34, -0.10, inPosition.z)
                           * (1.0 - smoothstep(1.52, 1.78, inPosition.z));

        float hoodCov = max(roofCov, smoothstep(0.12, 0.85, scene.wheelCenterLocal[0].w));
        float bonnetInterior = smoothstep(1.12, 1.17, inPosition.y)
                             * (1.0 - smoothstep(1.24, 1.30, inPosition.y))
                             * (1.0 - smoothstep(0.42, 0.72, abs(inPosition.x)))
                             * smoothstep(-1.78, -1.56, inPosition.z)
                             * (1.0 - smoothstep(-0.74, -0.52, inPosition.z));

        float bumperCov = smoothstep(0.12, 0.88, scene.vehicleBoundsMin.w);
        float bumperTopCap = smoothstep(0.47, 0.51, inPosition.y)
                           * (1.0 - smoothstep(0.525, 0.56, inPosition.y))
                           * (1.0 - smoothstep(0.55, 0.82, abs(inPosition.x)))
                           * smoothstep(-1.98, -1.91, inPosition.z)
                           * (1.0 - smoothstep(-1.82, -1.76, inPosition.z));

        float crownLift = max(roofInterior * roofCov * 0.032,
                              max(bonnetInterior * hoodCov * 0.042,
                                  bumperTopCap * bumperCov * 0.032));
        worldPos.y += crownLift;
    }

    // Phase 1 shader-only vehicle body crumple/denting (all chassis/front sub-meshes:
    // hood, fenders, grille, bumper, bezels, glass; excludes terrain, boulder, wheels, tracked belts)
    bool isTrackedBeltV = (pc.flags.w & 0x30000000u) != 0u;
    bool isWheelNodeV = ((pc.flags.w >> 24u) & 0xFu) != 0u;
    if (pc.emissiveColor.w > 0.5 && !isWheelNodeV && !isTrackedBeltV && pc.flags.z != 3u && pc.flags.z != 4u) {
        vec3 dentDispLocal = vec3(0.0);
        float maxScuff = 0.0;
        for (int i = 0; i < 8; ++i) {
            float str = scene.damageImpactDirStr[i].w;
            float rad = scene.damageImpactPosRad[i].w;
            if (str <= 0.005 || rad <= 0.05) {
                continue;
            }
            vec3 rel = inPosition - scene.damageImpactPosRad[i].xyz;
            // Tighter localized bumper/grille crunch so boxy vehicles don't skew into a rigid wedge
            float dist = length(vec3(rel.x * 0.92, rel.y * 0.88, rel.z));
            float w = smoothstep(rad, 0.0, dist);
            if (w > 0.001) {
                float d = w * str * 0.34;
                dentDispLocal += scene.damageImpactDirStr[i].xyz * d;
                // Deterministic crumple buckling & wrinkling localized around the impact
                float wave1 = sin(inPosition.x * 11.5 + inPosition.z * 9.0 + float(i) * 2.1);
                float wave2 = cos(inPosition.z * 13.0 - inPosition.y * 10.5 + float(i) * 1.3);
                float hoodBuckle = smoothstep(0.75, 1.18, inPosition.y) * (0.09 * w * str * (0.65 + 0.35 * wave1));
                dentDispLocal.x += wave2 * 0.036 * w * str;
                dentDispLocal.y += hoodBuckle + wave1 * 0.032 * w * str;
                maxScuff = max(maxScuff, w * str);
            }
        }
        float dentLen = length(dentDispLocal);
        if (dentLen > 0.0005) {
            float clampedLen = min(dentLen, 0.34);
            dentDispLocal *= (clampedLen / dentLen);
            worldPos.xyz += mat3(pc.model) * dentDispLocal;
            // Subtle normal twist inside crumpled zone so sunlight catches buckled creases
            vec3 creaseWarp = vec3(
                sin(inPosition.y * 13.0 + inPosition.z * 9.0),
                cos(inPosition.x * 11.0 + inPosition.z * 8.0) * 0.65,
                sin(inPosition.x * 14.0 - inPosition.y * 10.0)
            );
            worldNormal = normalize(worldNormal + mat3(pc.model) * creaseWarp * (maxScuff * 0.48));
            damageScuff = clamp(maxScuff, 0.0, 1.0);
        }
    }

    // Phase 1 deflated/flat tire visual flattening in world-down direction below hub
    if ((pc.flags.z == 3u || pc.flags.z == 4u) && pc.emissiveColor.w > 0.5) {
        uint wIdx = (pc.flags.w >> 24u) & 0xFu;
        if (wIdx >= 1u && wIdx <= 4u) {
            float defl = scene.damageWheelDeflation[wIdx - 1u];
            if (defl > 0.01) {
                vec3 hubWorld = (pc.model * vec4(0.0, 0.0, 0.0, 1.0)).xyz;
                float outerR = max(scene.treadParams[0].z, 0.35);
                float below = hubWorld.y - worldPos.y;
                float flatStart = outerR * (0.88 - 0.28 * defl);
                if (below > flatStart) {
                    float squash = (below - flatStart) * (0.94 * defl);
                    worldPos.y += squash;
                    vec3 latDir = normalize(mat3(pc.model) * vec3(1.0, 0.0, 0.0));
                    float sideSign = (dot(worldPos.xyz - hubWorld, latDir) >= 0.0) ? 1.0 : -1.0;
                    worldPos.xyz += latDir * (sideSign * smoothstep(flatStart * 0.85, outerR, below) * defl * 0.068);
                }
            }
        }
    }

    // Global wind sway on procedural deciduous trees (flags.z == 6 bark, 7 canopy leaves).
    // scene.treeWindParams.w carries a CPU-integrated continuous phase (never raw time * speed)
    // so gusts ramp frequency smoothly with zero phase whipping.
    if (pc.flags.z == 6u || pc.flags.z == 7u) {
        float wSpeed = max(0.0, scene.treeWindParams.z);
        if (wSpeed > 0.01) {
            float dirLen = length(scene.treeWindParams.xy);
            vec2 wDir = (dirLen > 1.0e-4) ? (scene.treeWindParams.xy / dirLen) : vec2(1.0, 0.0);
            vec2 wPerp = vec2(-wDir.y, wDir.x);
            float wPhase = scene.treeWindParams.w;
            // Anchor trunk root rigidly at y = 0; bend gently toward the upper crown
            float heightMask = smoothstep(0.5, 8.0, inPosition.y);
            float treePhase = dot(pc.model[3].xz, vec2(0.37, 0.61));
            float swayWave = sin(wPhase * 1.0 + treePhase);
            float swaySpeed = min(wSpeed, 6.0);
            float swayAmp = swaySpeed * 0.026 * heightMask * heightMask;
            worldPos.xz += wDir * (swayWave * swayAmp + swaySpeed * 0.015 * heightMask);
            if (pc.flags.z == 7u) {
                // Restrained per-leaf flutter driven solely by continuous phase (constant frequency multipliers)
                float leafPhase = dot(inPosition, vec3(11.3, 7.9, 13.7)) + treePhase * 2.1;
                float flutterAmp = min(0.042, 0.006 + wSpeed * 0.006) * heightMask;
                float fAlong = sin(wPhase * 2.30 + leafPhase);
                float fPerp  = cos(wPhase * 2.92 + leafPhase * 1.31);
                float fVert  = sin(wPhase * 2.05 + leafPhase * 0.77);
                worldPos.xz += wDir * (fAlong * flutterAmp) + wPerp * (fPerp * flutterAmp * 0.80);
                worldPos.y  += fVert * flutterAmp * 0.42;
            }
        }
    }

    gl_Position = scene.viewProj * worldPos;
    outNormal = worldNormal;
    outBaseColor = pc.baseColor * inColor0;
    outShadowCoord = scene.lightViewProj * worldPos;
    outWorldPos = worldPos.xyz;
    outLocalPos = inPosition;
    float tanLenSq = dot(inTangent.xyz, inTangent.xyz);
    vec3 worldTangent = (tanLenSq > 1.0e-6) ? normalize(mat3(pc.model) * inTangent.xyz) : vec3(0.0);
    outTangent = vec4(worldTangent, inTangent.w);
    vec2 uv = inTexCoord0;
    if ((pc.flags.w & 0x10000000u) != 0u) {
        uv.y += scene.trackUvScroll.x;
    } else if ((pc.flags.w & 0x20000000u) != 0u) {
        uv.y += scene.trackUvScroll.y;
    }
    outTexCoord0 = uv;
    outBaseNormalY = baseNormalY;
    outDamageScuff = damageScuff;
}
