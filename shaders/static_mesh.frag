#version 450

layout(location = 0) in vec3 inNormal;
layout(location = 1) in vec4 inBaseColor;
layout(location = 2) in vec4 inShadowCoord;
layout(location = 3) in vec3 inWorldPos;
layout(location = 4) in vec3 inLocalPos;
layout(location = 5) in vec4 inTangent;
layout(location = 6) in vec2 inTexCoord0;

layout(set = 0, binding = 0) uniform sampler2DShadow shadowMap;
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
} scene;
layout(set = 0, binding = 2) uniform sampler2D trackMask;
layout(set = 0, binding = 5) uniform sampler2D sceneColorSampler;
layout(set = 0, binding = 6) uniform sampler2D sceneDepthSampler;
layout(set = 0, binding = 7) uniform samplerCube envCubemapSampler;
layout(set = 0, binding = 8) uniform sampler3D vehicleWetnessSampler;
layout(set = 1, binding = 0) uniform sampler2D baseColorMap;
layout(set = 1, binding = 1) uniform sampler2D metallicRoughnessMap;
layout(set = 1, binding = 2) uniform sampler2D normalMap;

layout(push_constant) uniform PushConstants {
    mat4 model;
    vec4 baseColor;
    uvec4 flags;
    vec4 emissiveColor;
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
    float bias = max(0.0009 * (1.0 - ndotl), 0.00018);
    vec2 texelSize = 1.0 / vec2(textureSize(shadowMap, 0));

    // 16-tap rotated Poisson disk PCF (radius ~1.8 texels) for smooth, shimmer-free shadow edges
    const vec2 poissonDisk[16] = vec2[](
        vec2(-0.94201624, -0.39906216), vec2( 0.94558609, -0.76890725),
        vec2(-0.09418410, -0.92938870), vec2( 0.34495938,  0.29387760),
        vec2(-0.91588581,  0.45771432), vec2(-0.81544232, -0.87912464),
        vec2(-0.38277543,  0.27676845), vec2( 0.97484398,  0.75648379),
        vec2( 0.44323325, -0.97511554), vec2( 0.53742981, -0.47373420),
        vec2(-0.26496911, -0.41893023), vec2( 0.79197514,  0.19090188),
        vec2(-0.24188840,  0.99706507), vec2(-0.81409955,  0.91437590),
        vec2( 0.19984126,  0.78641367), vec2( 0.14383161, -0.14100790)
    );
    float angle = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) * 6.28318530;
    float ca = cos(angle);
    float sa = sin(angle);
    mat2 rot = mat2(ca, -sa, sa, ca);
    vec2 radius = texelSize * 1.80;

    float sum = 0.0;
    for (int i = 0; i < 16; ++i) {
        sum += texture(shadowMap, vec3(uv + (rot * poissonDisk[i]) * radius, proj.z - bias));
    }
    return sum / 16.0;
}

float hash21(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

float valueNoise2D(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);

    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));

    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// Analytic 2D value noise: returns vec3(value, dVal/dx, dVal/dy)
vec3 valueNoise2DGrad(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    vec2 du = 30.0 * f * f * (f * (f - 2.0) + 1.0);

    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));

    float k0 = a;
    float k1 = b - a;
    float k2 = c - a;
    float k3 = a - b - c + d;

    float val = k0 + k1 * u.x + k2 * u.y + k3 * u.x * u.y;
    vec2 grad = du * vec2(k1 + k3 * u.y, k2 + k3 * u.x);
    return vec3(val, grad);
}

vec2 hash22(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
}

// Lightweight 2D cellular stone: outputs vec3(dist, cellIdX, cellIdY) and vector from cell center to p
vec3 cellularStone2D(vec2 p, out vec2 outFromCenter) {
    vec2 n = floor(p);
    vec2 f = fract(p);
    float minDist = 8.0;
    vec2 cellId = vec2(0.0);
    vec2 bestR = vec2(0.0);

    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            vec2 g = vec2(float(i), float(j));
            vec2 o = hash22(n + g);
            vec2 r = g + (0.16 + 0.68 * o) - f;
            float d = dot(r, r);
            if (d < minDist) {
                minDist = d;
                cellId = o;
                bestR = r;
            }
        }
    }
    outFromCenter = -bestR;
    return vec3(sqrt(minDist), cellId);
}

float evaluateSandFactor(vec2 worldXZ) {
    float edgeWarp = (valueNoise2D(worldXZ * 0.18 + vec2(3.1, 7.7)) - 0.5) * 2.2;
    vec2 p = worldXZ + vec2(edgeWarp, -edgeWarp * 0.7);
    float mx = smoothstep(-23.0, -18.0, p.x) * (1.0 - smoothstep(18.0, 23.0, p.x));
    float mz = smoothstep(-78.0, -73.0, p.y) * (1.0 - smoothstep(-37.0, -32.0, p.y));
    return clamp(mx * mz, 0.0, 1.0);
}

void evaluateProceduralTerrainMaterial(
    vec2 worldXZ,
    vec3 geomNormal,
    out vec3 outAlbedo,
    out vec3 outShadingNormal
) {
    const mat2 rot1 = mat2(0.80, -0.60, 0.60, 0.80);
    const mat2 rot2 = mat2(0.60, 0.80, -0.80, 0.60);
    const mat2 rot1T = transpose(rot1);
    const mat2 rot2T = transpose(rot2);

    float normalY = geomNormal.y;

    // Gentle domain warping (~25 m macro + ~4 m medium break-up) to avoid repetition
    vec2 warpMacro = vec2(
        valueNoise2D(worldXZ * 0.040 + vec2(3.7, 9.2)),
        valueNoise2D(worldXZ * 0.040 + vec2(11.4, 2.8))
    ) - 0.5;
    vec2 warpMed = vec2(
        valueNoise2D((rot1 * worldXZ) * 0.24 + vec2(5.1, 1.9)),
        valueNoise2D((rot1 * worldXZ) * 0.24 + vec2(8.3, 6.4))
    ) - 0.5;
    vec2 pMacro = worldXZ + warpMacro * 3.8;
    vec2 pMed = worldXZ + warpMacro * 3.0 + warpMed * 0.9;

    // Large-scale variation (~11-22 m features), restrained contrast
    float macro = 0.60 * valueNoise2D(pMacro * 0.045)
                + 0.40 * valueNoise2D((rot1 * pMacro) * 0.090);

    // Medium-scale dirt structure (~0.9-2.2 m features), with analytic gradient
    vec2 qMed = rot1 * pMed;
    vec3 medN1 = valueNoise2DGrad(qMed * 0.45);
    vec3 medN2 = valueNoise2DGrad((rot2 * pMed) * 1.15);
    float medium = 0.58 * medN1.x + 0.42 * medN2.x;
    vec2 medGradXZ = 0.58 * 0.45 * (rot1T * medN1.yz)
                   + 0.42 * 1.15 * (rot2T * medN2.yz);

    // Fine-scale granular dirt detail (~0.13-0.31 m), filtered by world-space footprint
    float footprint = max(length(fwidth(worldXZ)), 1e-4);
    float medFade = 1.0 - smoothstep(0.35, 1.40, footprint);
    float fineWeight = 1.0 - smoothstep(0.08, 0.30, footprint);
    float microWeight = 1.0 - smoothstep(0.035, 0.14, footprint);

    vec2 qFine = rot2 * pMed;
    vec3 fineN = valueNoise2DGrad(qFine * 3.20);
    vec3 microN = valueNoise2DGrad((rot1 * qFine) * 7.50);
    float fineGrain = fineN.x;
    float microGrain = microN.x;
    float grain = 0.5 + (fineGrain - 0.5) * 0.62 * fineWeight
                      + (microGrain - 0.5) * 0.38 * microWeight;

    vec2 fineGradXZ = 3.20 * (rot2T * fineN.yz);
    vec2 microGradXZ = 7.50 * (rot2T * (rot1T * microN.yz));

    // Natural warm forest dirt palette (linear RGB)
    vec3 warmSoilBase = vec3(0.235, 0.175, 0.108);
    vec3 dryLoam      = vec3(0.285, 0.215, 0.132);
    vec3 darkEarth    = vec3(0.112, 0.085, 0.054);
    vec3 humusPatch   = vec3(0.155, 0.118, 0.074);

    // Restrained macro patches (less dominant, less blurred)
    vec3 soil = mix(warmSoilBase, dryLoam, smoothstep(0.48, 0.72, macro) * 0.55);
    soil = mix(soil, darkEarth, smoothstep(0.44, 0.24, macro) * 0.50);

    // Defined medium-scale clumping and earth variation
    float medMask = smoothstep(0.30, 0.72, medium);
    soil = mix(humusPatch, soil, 0.45 + 0.55 * medMask);
    soil *= (0.86 + 0.28 * medMask);
    soil = mix(soil, dryLoam, smoothstep(0.68, 0.88, medium) * 0.35);

    // Subtle fine-grained dirt structure (crumb/grit contrast without sand/static look)
    soil *= (0.84 + 0.32 * grain);
    soil = mix(soil, darkEarth, smoothstep(0.38, 0.18, grain) * 0.22 * fineWeight);

    // Subtle slope-based rocky/darker earth transition on steeper slopes
    float slopeAmount = smoothstep(0.96, 0.78, clamp(normalY, 0.0, 1.0));
    vec3 slopeRockSoil = vec3(0.145, 0.128, 0.105) * (0.85 + 0.30 * medium) * (0.92 + 0.16 * grain);
    vec3 baseSoil = mix(soil, slopeRockSoil, slopeAmount * 0.65);

    // --- Stage 2B: Spatial distribution masks ---
    float gravelZone = smoothstep(0.46, 0.74, valueNoise2D((rot1 * pMacro) * 0.060 + vec2(19.1, 4.3)));
    float gravelCluster = smoothstep(0.38, 0.68, valueNoise2D((rot2 * pMed) * 0.72 + vec2(2.7, 13.5)));
    float gravelMask = clamp(gravelZone * gravelCluster + slopeAmount * 0.28 * gravelCluster, 0.0, 1.0);

    // Distance-filtered procedural gravel and small stones (~0.085 m and ~0.19 m cells)
    float pebbleFade = 1.0 - smoothstep(0.030, 0.140, footprint);
    float gritFade = 1.0 - smoothstep(0.012, 0.060, footprint);

    vec3 ground = baseSoil;
    vec2 gravelGradXZ = vec2(0.0);
    float stoneCoverage = 0.0;
    float sandFactor = evaluateSandFactor(worldXZ);

    if (gravelMask * pebbleFade > 0.01) {
        vec2 stoneWarp = (vec2(fineGrain, microGrain) - 0.5) * 0.42;
        vec2 pebbleFromCenter = vec2(0.0);
        vec3 pebble = cellularStone2D(qFine * 5.20 + stoneWarp, pebbleFromCenter);
        float pebbleRadius = 0.19 + 0.13 * pebble.z;
        float pebblePresent = step(0.34, pebble.y);
        float pebbleCore = smoothstep(pebbleRadius, pebbleRadius * 0.62, pebble.x) * pebblePresent;
        float pebbleRim = smoothstep(pebbleRadius * 1.28, pebbleRadius * 0.85, pebble.x) * pebblePresent;

        vec3 stoneLight = vec3(0.295, 0.272, 0.232);
        vec3 stoneGrey  = vec3(0.205, 0.190, 0.168);
        vec3 stoneOchre = vec3(0.255, 0.205, 0.140);
        vec3 stoneDark  = vec3(0.095, 0.088, 0.078);
        vec3 pebbleCol = mix(stoneDark, stoneGrey, smoothstep(0.34, 0.62, pebble.y));
        pebbleCol = mix(pebbleCol, stoneOchre, smoothstep(0.62, 0.84, pebble.y));
        pebbleCol = mix(pebbleCol, stoneLight, smoothstep(0.84, 0.98, pebble.y));
        pebbleCol *= (0.86 + 0.24 * microGrain);

        ground *= (1.0 - pebbleRim * gravelMask * pebbleFade * 0.28);
        ground = mix(ground, pebbleCol, pebbleCore * gravelMask * pebbleFade * 0.90);

        // Localized dome normal gradient pointing inward toward each stone center
        float domeBand = smoothstep(pebbleRadius * 1.08, pebbleRadius * 0.80, pebble.x)
                       * (1.0 - smoothstep(pebbleRadius * 0.60, pebbleRadius * 0.15, pebble.x) * 0.65)
                       * pebblePresent;
        vec2 pebbleDirXZ = rot2T * (pebbleFromCenter / max(pebble.x, 1e-3));
        gravelGradXZ -= pebbleDirXZ * (domeBand * 0.42 * gravelMask * pebbleFade);
        stoneCoverage = pebbleCore * gravelMask * pebbleFade;

        if (gritFade > 0.01) {
            vec2 gritFromCenter = vec2(0.0);
            vec3 grit = cellularStone2D((rot1 * qFine) * 11.50 + stoneWarp * 0.7 + vec2(4.1, 7.3), gritFromCenter);
            float gritRadius = 0.18 + 0.11 * grit.z;
            float gritPresent = step(0.42, grit.y);
            float gritShape = smoothstep(gritRadius, gritRadius * 0.55, grit.x) * gritPresent;
            vec3 gritCol = mix(stoneDark, stoneLight, grit.y);
            ground = mix(ground, gritCol, gritShape * gravelMask * gritFade * 0.72);

            float gritSlope = smoothstep(gritRadius * 1.05, gritRadius * 0.50, grit.x) * gritPresent;
            vec2 gritDirXZ = rot2T * (rot1T * (gritFromCenter / max(grit.x, 1e-3)));
            gravelGradXZ -= gritDirXZ * (gritSlope * 0.14 * gravelMask * gritFade);
        }
    }

    // Sample persistent world-space tire track mask (R = compaction, G = slip/skid)
    const float kTrackCompactionDarken = 0.52;
    const float kTrackCompactionDesat  = 0.42;
    const float kTrackSlipDarken       = 0.78;
    const float kTrackGrooveDepth      = 0.52;
    const float kTrackShoulderLift     = 0.14;
    const float kTrackTroughAO         = 0.24;

    vec2 trackUV = (worldXZ - vec2(-100.0)) / 200.0;
    vec2 trackSample = texture(trackMask, trackUV).rg;
    float trackCompaction = smoothstep(0.02, 0.72, trackSample.r);
    float trackSlip = smoothstep(0.03, 0.75, trackSample.g);
    float trackDepth = max(trackCompaction, trackSlip * 0.85);

    // Sparse moss and grass tufts (smaller, defined patches; suppressed on steep slopes, dense gravel, & compacted tracks)
    float flatness = smoothstep(0.86, 0.965, clamp(normalY, 0.0, 1.0));
    float vegZone = smoothstep(0.54, 0.78, valueNoise2D((rot2 * pMacro) * 0.085 + vec2(31.2, 7.9)));
    vec3 vegMicroN = valueNoise2DGrad((rot1 * qFine) * 3.80 + vec2(12.6, 4.8));
    float vegMicro = vegMicroN.x;

    float trackVegSuppress = smoothstep(0.05, 0.62, trackDepth);

    // Moss: compact irregular woodland pockets with crisp organic edges
    float mossField = 0.58 * valueNoise2D(qMed * 1.35 + vec2(9.4, 21.1))
                    + 0.42 * vegMicro;
    float mossPatch = smoothstep(0.52, 0.66, mossField) * (0.45 + 0.55 * fineWeight);
    float mossMask = vegZone * mossPatch * flatness * (1.0 - gravelMask * 0.75)
                   * (1.0 - trackVegSuppress * 0.96) * (1.0 - sandFactor);

    vec3 mossDark  = vec3(0.068, 0.102, 0.045);
    vec3 mossOlive = vec3(0.112, 0.148, 0.068);
    vec3 mossCol = mix(mossDark, mossOlive, smoothstep(0.32, 0.74, vegMicro));
    ground = mix(ground, mossCol, mossMask * 0.68);

    // Grass: small, sparse, irregular tufts distinct from moss
    float tuftCluster = smoothstep(0.58, 0.74, valueNoise2D((rot2 * qMed) * 1.80 + vec2(4.2, 16.7)));
    float tuftBlades = smoothstep(0.46, 0.72, valueNoise2D((rot1 * qFine) * 8.50) * 0.65
                                            + valueNoise2D(qFine * 4.20) * 0.35);
    float grassMask = vegZone * tuftCluster * mix(0.35, tuftBlades, fineWeight)
                    * flatness * (1.0 - gravelMask * 0.90)
                    * (1.0 - trackVegSuppress * 0.98) * (1.0 - sandFactor);

    vec3 grassGreen = vec3(0.135, 0.188, 0.068);
    vec3 grassDry   = vec3(0.215, 0.200, 0.092);
    vec3 grassCol = mix(grassGreen, grassDry, smoothstep(0.35, 0.78, medium));
    ground = mix(ground, grassCol, grassMask * 0.80);

    // Dedicated sand dune surface: warm ochre sand, wind ripples, and subtle quartz grain glint
    vec2 sandRippleGradXZ = vec2(0.0);
    if (sandFactor > 0.001) {
        vec2 sandWindP = vec2(worldXZ.x * 0.85 + worldXZ.y * 0.52, -worldXZ.x * 0.52 + worldXZ.y * 0.85);
        float rippleWarp = (valueNoise2D(sandWindP * 0.65 + vec2(4.3, 9.1)) - 0.5) * 1.6;
        float ripplePhase = sandWindP.x * 7.8 + rippleWarp;
        float rippleWave = sin(ripplePhase);
        float rippleSlope = cos(ripplePhase) * 7.8;
        float rippleFade = 1.0 - smoothstep(0.06, 0.28, footprint);

        vec3 sandCrest = vec3(0.76, 0.64, 0.44);
        vec3 sandHollow = vec3(0.68, 0.56, 0.37);
        float duneTone = clamp(0.5 + 0.5 * (macro - 0.5) + 0.25 * (geomNormal.y - 0.92) * 8.0, 0.0, 1.0);
        vec3 sandCol = mix(sandHollow, sandCrest, duneTone);
        sandCol *= (0.94 + 0.12 * grain);
        sandCol *= (1.0 - 0.055 * (1.0 - rippleWave) * rippleFade);

        // Subtle silica quartz grain sparkle on direct sunlight
        float glintHash = valueNoise2D(worldXZ * 29.0 + vec2(17.3, 5.1));
        float glint = smoothstep(0.91, 0.99, glintHash) * microWeight * max(dot(geomNormal, normalize(vec3(-0.75, 0.40, 0.52))), 0.0);
        sandCol += vec3(0.28, 0.25, 0.20) * glint;

        ground = mix(ground, sandCol, sandFactor);
        stoneCoverage *= (1.0 - sandFactor);
        sandRippleGradXZ = vec2(0.85, 0.52) * (rippleSlope * 0.016 * rippleFade * sandFactor);
    }

    // Sculpted 3D furrow + raised side berm directional relief & compaction/slip shading
    vec2 trackGradXZ = vec2(0.0);
    float trackReliefFade = 1.0 - smoothstep(0.25, 0.85, footprint);
    if (trackDepth > 0.001) {
        // Compute analytic heightfield gradient of trough + raised displaced side berms
        vec2 trackTexel = 1.0 / vec2(textureSize(trackMask, 0));
        vec2 uvStep = max(trackTexel * 1.5, vec2(footprint * 0.25 / 200.0));
        vec2 sL = texture(trackMask, trackUV - vec2(uvStep.x, 0.0)).rg;
        vec2 sR = texture(trackMask, trackUV + vec2(uvStep.x, 0.0)).rg;
        vec2 sT = texture(trackMask, trackUV - vec2(uvStep.y, 0.0).yx).rg;
        vec2 sB = texture(trackMask, trackUV + vec2(uvStep.y, 0.0).yx).rg;
        float dL = max(smoothstep(0.02, 0.78, sL.r), smoothstep(0.03, 0.80, sL.g) * 0.90);
        float dR = max(smoothstep(0.02, 0.78, sR.r), smoothstep(0.03, 0.80, sR.g) * 0.90);
        float dT = max(smoothstep(0.02, 0.78, sT.r), smoothstep(0.03, 0.80, sT.g) * 0.90);
        float dB = max(smoothstep(0.02, 0.78, sB.r), smoothstep(0.03, 0.80, sB.g) * 0.90);

        float troughDepthScale = 0.08 + 0.24 * sandFactor;
        float bermHeightScale  = 0.025 + 0.11 * sandFactor;
        float hL = -smoothstep(0.22, 0.92, dL) * troughDepthScale
                 + smoothstep(0.02, 0.24, dL) * (1.0 - smoothstep(0.28, 0.62, dL)) * bermHeightScale;
        float hR = -smoothstep(0.22, 0.92, dR) * troughDepthScale
                 + smoothstep(0.02, 0.24, dR) * (1.0 - smoothstep(0.28, 0.62, dR)) * bermHeightScale;
        float hT = -smoothstep(0.22, 0.92, dT) * troughDepthScale
                 + smoothstep(0.02, 0.24, dT) * (1.0 - smoothstep(0.28, 0.62, dT)) * bermHeightScale;
        float hB = -smoothstep(0.22, 0.92, dB) * troughDepthScale
                 + smoothstep(0.02, 0.24, dB) * (1.0 - smoothstep(0.28, 0.62, dB)) * bermHeightScale;

        float worldStep = max(uvStep.x * 200.0, 1e-3);
        vec2 heightGrad = vec2(hR - hL, hB - hT) / (2.0 * worldStep);
        // outShadingNormal = normalize(geomNormal - tangentGrad) corresponds to heightfield normal (-dH/dx, 1, -dH/dz)
        trackGradXZ = heightGrad * (trackReliefFade * (1.0 - stoneCoverage * 0.70));

        // Preserve recognizable stones while darkening/desaturating compacted soil
        float trackSoilMask = 1.0 - stoneCoverage * 0.55;
        float lum = dot(ground, vec3(0.299, 0.587, 0.114));
        vec3 compactedSoil = mix(ground, vec3(lum), trackCompaction * kTrackCompactionDesat)
                           * vec3(0.64, 0.61, 0.58);
        ground = mix(ground, compactedSoil, trackCompaction * kTrackCompactionDarken * trackSoilMask * (1.0 - 0.65 * sandFactor));

        // Natural shadowing in deep ruts (no artificial bright outline; berm highlight comes from 3D normal & sun)
        float centerTrough = smoothstep(0.28, 0.88, trackDepth);
        float troughAO = mix(kTrackTroughAO, 0.28, sandFactor);
        ground *= (1.0 - centerTrough * troughAO * trackSoilMask);
        if (sandFactor > 0.01) {
            vec3 dampSubSand = vec3(0.49, 0.38, 0.23);
            ground = mix(ground, dampSubSand, centerTrough * sandFactor * 0.44);
        }

        // Darker scuffed appearance for G-channel slip/skid marks (warmer shadowed ochre on sand)
        vec3 skidSoil = mix(ground, vec3(lum * 0.82), 0.35) * mix(vec3(0.46, 0.43, 0.40), vec3(0.72, 0.64, 0.52), sandFactor);
        ground = mix(ground, skidSoil, trackSlip * kTrackSlipDarken * trackSoilMask * (1.0 - 0.45 * sandFactor));
    }

    // --- Stage 3: Material-specific tangent-plane normal perturbation ---
    // Preserve soil micro-relief inside tire tracks so compacted soil retains granular texture
    float soilReliefAtten = (1.0 - mossMask * 0.65)
                          * (1.0 - grassMask * 0.80)
                          * (1.0 - stoneCoverage * 0.75)
                          * (1.0 - sandFactor * 0.75);
    vec2 soilGradXZ = (medGradXZ * (0.14 * medFade)
                    + fineGradXZ * (0.045 * fineWeight)
                    + microGradXZ * (0.015 * microWeight)) * soilReliefAtten;

    vec2 mossGradXZ = (rot2T * (rot1T * vegMicroN.yz)) * (0.035 * mossMask * fineWeight);
    vec2 totalGradXZ = soilGradXZ + gravelGradXZ * (1.0 - sandFactor) + mossGradXZ + trackGradXZ + sandRippleGradXZ * (1.0 - clamp(trackDepth * 1.4, 0.0, 1.0));

    vec3 gradWorld = vec3(totalGradXZ.x, 0.0, totalGradXZ.y);
    vec3 tangentGrad = gradWorld - geomNormal * dot(geomNormal, gradWorld);
    outShadingNormal = normalize(geomNormal - tangentGrad);
    outAlbedo = ground;
}

float hash31(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}

float noise3D(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    vec3 u = f * f * (3.0 - 2.0 * f);
    float n000 = hash31(i + vec3(0.0, 0.0, 0.0));
    float n100 = hash31(i + vec3(1.0, 0.0, 0.0));
    float n010 = hash31(i + vec3(0.0, 1.0, 0.0));
    float n110 = hash31(i + vec3(1.0, 1.0, 0.0));
    float n001 = hash31(i + vec3(0.0, 0.0, 1.0));
    float n101 = hash31(i + vec3(1.0, 0.0, 1.0));
    float n011 = hash31(i + vec3(0.0, 1.0, 1.0));
    float n111 = hash31(i + vec3(1.0, 1.0, 1.0));
    return mix(
        mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y),
        mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y),
        u.z
    );
}

float fbm3D(vec3 p) {
    float v = 0.0;
    float a = 0.5;
    for (int i = 0; i < 3; ++i) {
        v += a * noise3D(p);
        p = p * 2.03 + vec3(13.7, 29.1, 7.3);
        a *= 0.5;
    }
    return v;
}

void main() {
    vec3 geomNormal = normalize(inNormal);
    if (pc.flags.x != 0u && !gl_FrontFacing) {
        geomNormal = -geomNormal;
    }

    vec3 lightDir = normalize(vec3(-0.75, 0.40, 0.52));
    float geomNdotL = max(dot(geomNormal, lightDir), 0.0);

    // Keep shadow bias and slope contrast anchored to the true geometric normal
    float slope = 1.0 - clamp(geomNormal.y, 0.0, 1.0);
    float slopeFactor = 1.0 - 0.18 * slope;
    float shadow = (geomNdotL > 0.0) ? computeShadowFactor(inShadowCoord, geomNormal, lightDir) : 1.0;

    uint wheelAxisMode = pc.flags.w & 0x3u;
    bool hasBaseTex = (pc.flags.w & 0x4u) != 0u;
    bool hasMrTex = (pc.flags.w & 0x8u) != 0u;
    bool hasNormTex = (pc.flags.w & 0x10u) != 0u;
    bool hasPbrFactors = (pc.flags.w & 0x20u) != 0u;
    float pbrRoughness = hasPbrFactors ? (float((pc.flags.w >> 8u) & 0xFFu) / 255.0) : 0.45;
    float pbrMetallic = hasPbrFactors ? (float((pc.flags.w >> 16u) & 0xFFu) / 255.0) : 0.0;

    vec3 baseAlbedo = inBaseColor.rgb;
    vec3 shadingNormal = geomNormal;

    if (pc.flags.z == 2u) {
        // Deep dark smoked automotive privacy glass tint
        baseAlbedo = vec3(0.02, 0.03, 0.035);
    } else if (pc.flags.z == 5u) {
        // Procedural granular soil variation for shatterable dirt clods
        float clodGrain = fbm3D(inLocalPos * 5.5 + inBaseColor.rgb * 19.0);
        float clodSpeck = noise3D(inLocalPos * 16.0);
        baseAlbedo *= mix(0.76, 1.20, clodGrain * 0.75 + clodSpeck * 0.25);
    } else {
        if (hasBaseTex && pc.flags.z != 3u) {
            baseAlbedo *= texture(baseColorMap, inTexCoord0).rgb;
        }
        if (hasMrTex) {
            vec2 mrSample = texture(metallicRoughnessMap, inTexCoord0).bg;
            pbrMetallic = clamp(pbrMetallic * mrSample.x, 0.0, 1.0);
            pbrRoughness = clamp(pbrRoughness * mrSample.y, 0.04, 1.0);
        }
        if (hasNormTex) {
            vec3 nTex = texture(normalMap, inTexCoord0).xyz * 2.0 - 1.0;
            vec3 T;
            vec3 B;
            if (dot(inTangent.xyz, inTangent.xyz) > 1.0e-4) {
                T = normalize(inTangent.xyz - geomNormal * dot(geomNormal, inTangent.xyz));
                B = cross(geomNormal, T) * ((inTangent.w < 0.0) ? -1.0 : 1.0);
            } else {
                vec3 dp1 = dFdx(inWorldPos);
                vec3 dp2 = dFdy(inWorldPos);
                vec2 duv1 = dFdx(inTexCoord0);
                vec2 duv2 = dFdy(inTexCoord0);
                vec3 dp2perp = cross(dp2, geomNormal);
                vec3 dp1perp = cross(geomNormal, dp1);
                vec3 rawT = dp2perp * duv1.x + dp1perp * duv2.x;
                vec3 rawB = dp2perp * duv1.y + dp1perp * duv2.y;
                float invMax = inversesqrt(max(dot(rawT, rawT), dot(rawB, rawB)));
                T = rawT * invMax;
                B = rawB * invMax;
            }
            if (all(equal(T, T)) && all(equal(B, B)) && dot(T, T) > 1.0e-4 && dot(B, B) > 1.0e-4) {
                shadingNormal = normalize(T * nTex.x + B * nTex.y + geomNormal * max(nTex.z, 0.05));
            }
        }
    }
    if (pc.flags.y != 0u) {
        evaluateProceduralTerrainMaterial(inWorldPos.xz, geomNormal, baseAlbedo, shadingNormal);
    }

    // Extract wheel-local polar coordinates when rendering wheels (pc.flags.z == 3u or 4u)
    bool isWheelRimHole = false;
    bool isWheelDarkIron = false;
    float rimRustMask = 0.0;
    float rimBoltMask = 0.0;
    float tireRoughness = hasMrTex ? pbrRoughness : 0.88;
    if (pc.flags.z == 3u || pc.flags.z == 4u) {
        vec2 wPlane = inLocalPos.yz;
        float wAxial = inLocalPos.x;
        vec3 tanLocal = vec3(0.0, -inLocalPos.z, inLocalPos.y);
        if (wheelAxisMode == 1u) {
            wAxial = -inLocalPos.x;
        } else if (wheelAxisMode == 2u) {
            wPlane = inLocalPos.xy;
            wAxial = inLocalPos.z;
            tanLocal = vec3(-inLocalPos.y, inLocalPos.x, 0.0);
        }
        float rWheel = length(wPlane);
        float aWheel = atan(wPlane.y, wPlane.x);

        if (pc.flags.z == 3u) {
            // Land Rover Defender Wolf / Modular cream-white steel wheel with 16 holes, 5 lug nuts, protruding axle hub & FBM rust
            vec3 limestonePaint = vec3(0.76, 0.74, 0.68);
            float fbm1 = valueNoise2D(wPlane * 26.0 + vec2(1.7, 3.9));
            float fbm2 = valueNoise2D(wPlane * 59.0 + vec2(7.3, 2.1));
            float fbm3 = valueNoise2D(wPlane * 127.0 + vec2(11.1, 8.7));
            float rustNoise = fbm1 * 0.52 + fbm2 * 0.33 + fbm3 * 0.15;
            vec3 rustCol = mix(vec3(0.24, 0.11, 0.05), vec3(0.46, 0.21, 0.08), fbm2);

            if (wAxial < 0.02) {
                // Rear brake drum / inner barrel: dark weathered grey-rusty iron
                isWheelDarkIron = true;
                baseAlbedo = mix(vec3(0.05, 0.05, 0.055), rustCol * 0.60, smoothstep(0.42, 0.82, rustNoise));
            } else {
                // Ambient Occlusion in tire bead, deep dish corner, and center hub base
                float ao = 1.0;
                ao *= mix(0.62, 1.0, smoothstep(0.220, 0.195, rWheel));
                ao *= mix(0.58, 1.0, smoothstep(0.0, 0.016, abs(rWheel - 0.180)));
                ao *= mix(0.55, 1.0, smoothstep(0.042, 0.058, rWheel));

                // 16 round lightening holes (r ~ 0.134)
                if (rWheel > 0.095 && rWheel < 0.172 && wAxial > 0.03) {
                    const float holeStep = 6.28318530 / 16.0;
                    float sector = floor((aWheel + 3.14159265) / holeStep + 0.5);
                    float a0 = sector * holeStep - 3.14159265;
                    vec2 holeCenter = vec2(cos(a0), sin(a0)) * 0.134;
                    vec2 toHole = wPlane - holeCenter;
                    float dHole = length(toHole);
                    const float holeR = 0.0175;
                    if (dHole < holeR) {
                        isWheelRimHole = true;
                        float innerShadow = smoothstep(0.0, holeR, holeR - dHole);
                        baseAlbedo = vec3(0.045, 0.045, 0.055) * mix(0.45, 1.0, innerShadow);
                    } else if (dHole < holeR + 0.0055) {
                        vec2 dir2 = toHole / max(dHole, 1.0e-5);
                        vec3 bumpLocal = (wheelAxisMode == 2u)
                            ? vec3(-dir2.x, -dir2.y, 0.0)
                            : vec3(0.0, -dir2.x, -dir2.y);
                        shadingNormal = normalize(shadingNormal + normalize(mat3(pc.model) * bumpLocal) * 0.65);
                    }
                }

                if (!isWheelRimHole) {
                    // 5 Land Rover Defender lug nuts in recessed pockets (r ~ 0.068)
                    bool isLugNut = false;
                    if (rWheel > 0.046 && rWheel < 0.092) {
                        const float lugStep = 6.28318530 / 5.0;
                        float lSec = floor((aWheel + 3.14159265) / lugStep + 0.5);
                        float aL = lSec * lugStep - 3.14159265;
                        vec2 lugCenter = vec2(cos(aL), sin(aL)) * 0.068;
                        vec2 toLug = wPlane - lugCenter;
                        float dLug = length(toLug);
                        if (dLug < 0.0085) {
                            isLugNut = true;
                            rimBoltMask = 1.0;
                            vec2 dirL = toLug / max(dLug, 1.0e-5);
                            vec3 bumpL = (wheelAxisMode == 2u)
                                ? vec3(dirL.x, dirL.y, 0.0)
                                : vec3(0.0, dirL.x, dirL.y);
                            shadingNormal = normalize(shadingNormal + normalize(mat3(pc.model) * bumpL) * (dLug / 0.0085) * 0.72);
                        } else if (dLug < 0.0150) {
                            ao *= mix(0.45, 1.0, smoothstep(0.0085, 0.0150, dLug));
                        }
                    }

                    // 24 outer beadlock rivets (r ~ 0.208)
                    if (rWheel > 0.194 && rWheel < 0.222 && wAxial > 0.095) {
                        const float boltStep = 6.28318530 / 24.0;
                        float bSec = floor((aWheel + 3.14159265) / boltStep + 0.5);
                        float aB = bSec * boltStep - 3.14159265;
                        vec2 boltCenter = vec2(cos(aB), sin(aB)) * 0.208;
                        vec2 toBolt = wPlane - boltCenter;
                        float dBolt = length(toBolt);
                        if (dBolt < 0.0052) {
                            rimBoltMask = 1.0;
                            vec2 dirB = toBolt / max(dBolt, 1.0e-5);
                            vec3 bumpB = (wheelAxisMode == 2u)
                                ? vec3(dirB.x, dirB.y, 0.0)
                                : vec3(0.0, dirB.x, dirB.y);
                            shadingNormal = normalize(shadingNormal + normalize(mat3(pc.model) * bumpB) * (dBolt / 0.0052) * 0.65);
                        } else if (dBolt < 0.0105) {
                            ao *= mix(0.55, 1.0, smoothstep(0.0052, 0.0105, dBolt));
                        }
                    }

                    // Irregular, asymmetric rust & brake-dust grime concentrated near bead, lug pockets & patchy holes
                    float beadBias = smoothstep(0.180, 0.218, rWheel) * 0.45;
                    float centerBias = smoothstep(0.090, 0.044, rWheel) * 0.35;
                    float patchNoise = valueNoise2D(wPlane * 13.0 + vec2(4.2, 9.1));
                    rimRustMask = smoothstep(0.52, 0.82, rustNoise * 0.72 + patchNoise * 0.32 + beadBias + centerBias - 0.18);

                    if (rWheel < 0.044 && wAxial > 0.078) {
                        // Protruding Defender axle drive-flange hub cap (dark steel with machined rim)
                        vec3 hubCol = (rWheel > 0.039) ? vec3(0.28, 0.28, 0.30) : vec3(0.08, 0.08, 0.09);
                        baseAlbedo = mix(hubCol, rustCol * 0.75, rimRustMask * 0.55) * ao;
                        isWheelDarkIron = (rWheel <= 0.039);
                    } else if (isLugNut || rimBoltMask > 0.5) {
                        vec3 steelNut = isLugNut ? vec3(0.26, 0.27, 0.29) : vec3(0.15, 0.14, 0.13);
                        baseAlbedo = mix(steelNut, rustCol * 0.85, rimRustMask * 0.60) * ao;
                    } else {
                        // Subtle brake-dust darkening toward dish center & tire bead
                        vec3 weatheredPaint = limestonePaint * mix(0.84, 1.0, smoothstep(0.05, 0.16, rWheel));
                        baseAlbedo = mix(weatheredPaint, rustCol, rimRustMask) * ao;
                    }
                }
            }
        } else if (pc.flags.z == 4u) {
            // Mud-terrain off-road tire tread & shoulder lugs
            float treadZone = smoothstep(0.312, 0.352, rWheel);
            if (treadZone > 0.01 && rWheel > 1.0e-4) {
                float lugPhase = aWheel * 26.0 + (wAxial >= 0.0 ? 0.0 : 3.14159265);
                float lugSin = sin(lugPhase);
                float lugCos = cos(lugPhase);
                float centerGroove = smoothstep(0.006, 0.024, abs(wAxial));
                float lugMask = smoothstep(-0.18, 0.22, lugSin) * centerGroove * treadZone;
                float lugSlope = lugCos * smoothstep(0.85, 0.15, abs(lugSin)) * centerGroove * treadZone;
                vec3 tanWorld = normalize(mat3(pc.model) * tanLocal);
                shadingNormal = normalize(shadingNormal - tanWorld * (lugSlope * 0.52));
                baseAlbedo = mix(baseAlbedo * 0.72, baseAlbedo * 1.18, lugMask);
                tireRoughness = mix(0.92, 0.78, lugMask);
            }
        }
    }

    float effectiveWetness = 0.0;
    float mudMask = 0.0;
    bool isEmissiveLit = max(pc.emissiveColor.r, max(pc.emissiveColor.g, pc.emissiveColor.b)) > 0.05;
    if (pc.emissiveColor.w > 0.5 && scene.vehicleBoundsMax.w > 0.5) {
        vec3 vehLocal = (scene.vehicleInvWorld * vec4(inWorldPos, 1.0)).xyz;
        vec3 boundsSpan = max(scene.vehicleBoundsMax.xyz - scene.vehicleBoundsMin.xyz, vec3(1.0e-4));
        vec3 uvw = clamp((vehLocal - scene.vehicleBoundsMin.xyz) / boundsSpan, 0.0, 1.0);
        vec2 state = texture(vehicleWetnessSampler, uvw).rg;
        bool isRotatingWheel = (pc.flags.z == 3u || pc.flags.z == 4u) && (wheelAxisMode != 2u);
        float rawWetness = state.r;
        float rawMud = state.g;
        vec3 noisePos = vehLocal;
        float sandDustLevel = 0.0;
        if (isRotatingWheel) {
            vec3 chassisPos = vehLocal;
            int wheelIdx = 0;
            vec3 d0 = chassisPos - scene.wheelCenterLocal[0].xyz;
            float bestDistSq = dot(d0, d0);
            for (int wi = 1; wi < 4; ++wi) {
                vec3 di = chassisPos - scene.wheelCenterLocal[wi].xyz;
                float dSq = dot(di, di);
                if (dSq < bestDistSq) {
                    bestDistSq = dSq;
                    wheelIdx = wi;
                }
            }
            sandDustLevel = scene.sandDust[wheelIdx];
            float r = clamp(length(chassisPos.yz - scene.wheelCenterLocal[wheelIdx].yz) / 0.39, 0.0, 1.0);
            float innerCleanR = scene.wheelCleanInnerR[wheelIdx];
            float cleanWave = (noise3D(inLocalPos * 18.0) - 0.5) * 0.04;
            float outerMud = scene.wheelOuterMud[wheelIdx];
            float innerMud = scene.wheelInnerMud[wheelIdx];
            if (outerMud < innerMud) {
                float cleanZone = smoothstep(innerCleanR - 0.06, innerCleanR + 0.06, r + cleanWave);
                rawMud = mix(innerMud, outerMud, cleanZone);
                rawWetness = scene.wheelWetness[wheelIdx] * smoothstep(innerCleanR - 0.06, innerCleanR + 0.06, r);
            } else {
                float dirtGradient = smoothstep(0.55, 0.78, r);
                rawMud = mix(innerMud, outerMud, dirtGradient);
                rawWetness = scene.wheelWetness[wheelIdx] * (1.0 - smoothstep(0.15, 0.55, outerMud));
            }
            noisePos = inLocalPos;
        } else {
            for (int wi = 0; wi < 4; ++wi) {
                float dWheel = length(vehLocal - scene.wheelCenterLocal[wi].xyz);
                float wheelWeight = 1.0 - smoothstep(0.55, 1.85, dWheel);
                sandDustLevel = max(sandDustLevel, scene.sandDust[wi] * wheelWeight);
            }
        }

        float wetNoise = fbm3D(noisePos * 5.5);
        float edgeNoise = (wetNoise - 0.5) * 0.06;
        float waterlineMask = isRotatingWheel
            ? smoothstep(0.02, 0.12, rawWetness)
            : smoothstep(0.06, 0.14, rawWetness + edgeNoise);
        float dryProgress = isRotatingWheel
            ? rawWetness
            : smoothstep(0.0, 0.75, rawWetness);
        effectiveWetness = isEmissiveLit ? 0.0 : (waterlineMask * dryProgress);

        // Organic mud clumps + diagonal wheel-flung streaks + soft dust haze (linear progression 0.0..0.95)
        float clumps = fbm3D(noisePos * 14.0) / 0.875;
        float streaks = fbm3D(vec3(noisePos.x * 22.0, noisePos.y * 28.0 - noisePos.z * 14.0, noisePos.z * 12.0)) / 0.875;
        float dustFilm = fbm3D(noisePos * 7.5) / 0.875;
        float splatterPattern = clumps * 0.55 + streaks * 0.45;
        float mudThresh = mix(0.82, 0.14, clamp(rawMud, 0.0, 0.95));
        float splatterMask = smoothstep(mudThresh - 0.16, mudThresh + 0.16, splatterPattern) * smoothstep(0.01, 0.12, rawMud);
        float dustHaze = clamp(rawMud * 0.24 * dustFilm, 0.0, 0.22);

        if (pc.flags.z == 2u) {
            // More mud splatters near lower edges of windows, softer dust higher up
            float glassHeightFade = mix(1.0, 0.35, smoothstep(1.20, 1.85, vehLocal.y));
            mudMask = clamp(splatterMask * glassHeightFade * 0.85 + dustHaze * 0.70, 0.0, 0.85);
        } else {
            mudMask = clamp(max(splatterMask, dustHaze), 0.0, 0.90);
        }
        float sandActive = clamp(sandDustLevel / 0.45, 0.0, 1.0);
        if (sandActive > 0.01) {
            // Granular sand grain noise so dust looks like fine sand particles & wheel-arch splatters
            float sandGrain = noise3D(noisePos * 42.0) * 0.60 + noise3D(noisePos * 95.0) * 0.40;
            float grainMask = smoothstep(0.28, 0.78, sandGrain);
            float sandCap = (pc.flags.z == 3u || pc.flags.z == 4u)
                ? 0.42
                : ((pc.flags.z == 2u) ? 0.05 : 0.40);
            float sandLocalMask = sandActive * sandCap * (0.35 + 0.65 * grainMask);
            mudMask = max(mudMask * (1.0 - 0.55 * sandActive), sandLocalMask);
            mudMask = min(mudMask, mix(0.90, sandCap, sandActive));
        }

        if (!isEmissiveLit) {
            if (pc.flags.z == 1u) {
                // Deep dark wet olive paint for sharp contrast against dry upper body
                baseAlbedo *= mix(1.0, 0.28, effectiveWetness);
            } else if (pc.flags.z != 2u) {
                // Wheels, black plastics, bumpers, and tires
                baseAlbedo *= mix(1.0, 0.36, effectiveWetness);
            }
        }

        float clumpCore = smoothstep(0.30, 0.85, splatterPattern * mudMask);
        vec3 dustCol = vec3(0.24, 0.18, 0.12);
        vec3 clumpCoreCol = vec3(0.14, 0.10, 0.065);
        vec3 dryMudColor = (pc.flags.z == 2u)
            ? vec3(0.22, 0.19, 0.15)
            : mix(dustCol, clumpCoreCol, clumpCore);
        vec3 sandDustColor = vec3(0.76, 0.65, 0.47);
        dryMudColor = mix(dryMudColor, sandDustColor, clamp(sandDustLevel / 0.45, 0.0, 1.0) * 0.90);
        vec3 wetMudColor = vec3(0.07, 0.05, 0.03);
        vec3 mudColor = mix(dryMudColor, wetMudColor, smoothstep(0.05, 0.45, effectiveWetness));
        baseAlbedo = mix(baseAlbedo, mudColor, mudMask);
        float mudRough = mix(0.90, 0.35, effectiveWetness);
        tireRoughness = mix(mix(tireRoughness, 0.30, effectiveWetness), mudRough, mudMask);
        pbrRoughness = mix(mix(pbrRoughness, (pc.flags.z == 1u) ? 0.14 : 0.24, effectiveWetness), mudRough, mudMask);
        pbrMetallic = mix(pbrMetallic, 0.0, mudMask);
    }

    float ndotl = max(dot(shadingNormal, lightDir), 0.0);

    // Linear-space hemisphere ambient (warm ground bounce + cool sky fill)
    float hemi = clamp(shadingNormal.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 groundAmbient = vec3(0.09, 0.08, 0.06);
    vec3 skyAmbient = vec3(0.11, 0.13, 0.16);
    vec3 ambient = mix(groundAmbient, skyAmbient, hemi);

    vec3 sunColor = vec3(0.95, 0.92, 0.86);
    float lightOcclusion = clamp(mudMask * 1.15, 0.0, 0.94);
    vec3 tintedEmissive = mix(pc.emissiveColor.rgb, pc.emissiveColor.rgb * vec3(0.75, 0.55, 0.35), lightOcclusion * 0.6);
    vec3 emissiveContrib = isEmissiveLit ? (tintedEmissive * (1.0 - lightOcclusion)) : pc.emissiveColor.rgb;
    float diffuseMetalAtten = (pc.emissiveColor.w > 0.5 && pc.flags.z != 3u) ? (1.0 - pbrMetallic * 0.82) : 1.0;
    vec3 lit = baseAlbedo * diffuseMetalAtten * (ambient + sunColor * (0.90 * ndotl * shadow)) * slopeFactor + emissiveContrib;

    if (pc.flags.z == 4u || (pc.emissiveColor.w > 0.5 && pc.flags.z == 0u && (effectiveWetness > 0.01 || pbrMetallic > 0.15 || hasMrTex || hasNormTex))) {
        // Tire lugs, wet plastics, and PBR metallic/trim/checker-plate/light-lens specular & env reflections
        vec3 V = normalize(scene.cameraPos.xyz - inWorldPos);
        vec3 H = normalize(lightDir + V);
        float NdotV = max(dot(shadingNormal, V), 0.0);
        float NdotH = max(dot(shadingNormal, H), 0.0);
        if (pc.flags.z == 4u) {
            float baseSpecPow = mix(12.0, 28.0, clamp((0.92 - tireRoughness) / 0.14, 0.0, 1.0));
            float specPow = mix(baseSpecPow, 72.0, effectiveWetness);
            float specStrength = mix(0.045, 0.22, effectiveWetness);
            lit += sunColor * (pow(NdotH, specPow) * specStrength * ndotl * shadow);
        } else {
            vec3 F0 = mix(vec3(0.04), baseAlbedo, pbrMetallic);
            vec3 F = F0 + (1.0 - F0) * pow(1.0 - NdotV, 5.0);
            float maxMip = float(max(textureQueryLevels(envCubemapSampler) - 1, 0));
            float mipLevel = clamp(pbrRoughness * maxMip * 1.15, 0.0, maxMip);
            vec3 R = reflect(-V, shadingNormal);
            vec3 envCol = textureLod(envCubemapSampler, normalize(R), mipLevel).rgb;
            float specPow = mix(16.0, 180.0, clamp(1.0 - pbrRoughness, 0.0, 1.0));
            float specStrength = mix(0.10, 0.75, clamp(1.0 - pbrRoughness, 0.0, 1.0)) * (1.0 - mudMask * 0.85);
            vec3 metalEnvWeight = F * mix(0.35, 1.0, pbrMetallic) * mix(0.45, 1.0, shadow) * (1.0 - mudMask * 0.88);
            lit = lit * (1.0 - metalEnvWeight * 0.35) + envCol * metalEnvWeight * mix(1.0, 0.35, effectiveWetness)
                + sunColor * F * (pow(NdotH, specPow) * specStrength * ndotl * shadow);
        }
    }

    if ((pc.flags.z == 1u || pc.flags.z == 2u || pc.flags.z == 3u) && !isWheelRimHole && !isWheelDarkIron) {
        bool isBodyPaint = (pc.flags.z == 1u);
        bool isGlass = (pc.flags.z == 2u);
        bool isWhiteWheel = (pc.flags.z == 3u);
        float roughness = isWhiteWheel ? mix(0.42, 0.92, rimRustMask) : (isBodyPaint ? (hasMrTex ? pbrRoughness : 0.25) : 0.045);
        if (isWhiteWheel) {
            roughness = mix(roughness, 0.28, effectiveWetness);
        } else if (isBodyPaint && !hasMrTex) {
            roughness = mix(roughness, 0.14, effectiveWetness);
        }
        float mudRough = isGlass ? 0.85 : mix(0.90, 0.35, effectiveWetness);
        if (!(isBodyPaint && hasMrTex)) {
            roughness = mix(roughness, mudRough, mudMask);
        }

        vec3 N = normalize(shadingNormal);
        vec3 V = normalize(scene.cameraPos.xyz - inWorldPos);
        float NdotV = max(dot(N, V), 0.0);
        vec3 R = reflect(-V, N);

        // 360° dynamic reflection cubemap (mip level driven by material roughness)
        float maxMip = float(max(textureQueryLevels(envCubemapSampler) - 1, 0));
        float mipLevel = clamp(roughness * maxMip * 1.15, 0.0, maxMip);
        vec3 envCol = textureLod(envCubemapSampler, normalize(R), mipLevel).rgb;
        envCol += sunColor * (pow(max(dot(R, lightDir), 0.0), 16.0) * 0.18 * mix(0.35, 1.0, shadow));

        // Screen-Space Reflection ray marching in view space
        vec3 rayOriginVS = (scene.view * vec4(inWorldPos, 1.0)).xyz;
        vec3 rayDirVS = normalize((scene.view * vec4(R, 0.0)).xyz);
        float dirFade = smoothstep(0.10, -0.25, rayDirVS.z);

        vec3 ssrCol = envCol;
        float ssrWeight = 0.0;
        if (dirFade > 0.01) {
            // Interleaved gradient noise jitter to eliminate ray-march banding
            float ign = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
            const int kSteps = 28;
            const float maxDist = 16.0;
            const float stepSize = maxDist / float(kSteps);
            float thickness = max(0.38, stepSize * 1.65);

            float prevT = 0.05;
            float t = stepSize * (0.35 + 0.65 * ign);
            bool hit = false;
            vec2 hitUV = vec2(0.0);
            float hitT = maxDist;

            for (int i = 0; i < kSteps; ++i) {
                vec3 sampleVS = rayOriginVS + rayDirVS * t;
                vec4 clip = scene.proj * vec4(sampleVS, 1.0);
                if (clip.w <= 1.0e-4) {
                    break;
                }
                vec2 uv = (clip.xy / clip.w) * 0.5 + 0.5;
                if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
                    break;
                }
                float rawDepth = texture(sceneDepthSampler, uv).r;
                if (rawDepth < 0.9999) {
                    vec4 scenePosVS = scene.invProj * vec4(uv * 2.0 - 1.0, rawDepth, 1.0);
                    float sceneZ = scenePosVS.z / scenePosVS.w;
                    float depthDiff = sceneZ - sampleVS.z;
                    if (depthDiff > 0.0 && depthDiff < thickness) {
                        // 5-step binary search refinement
                        float lo = prevT;
                        float hi = t;
                        for (int b = 0; b < 5; ++b) {
                            float mid = 0.5 * (lo + hi);
                            vec3 midVS = rayOriginVS + rayDirVS * mid;
                            vec4 midClip = scene.proj * vec4(midVS, 1.0);
                            vec2 midUV = (midClip.xy / max(midClip.w, 1.0e-4)) * 0.5 + 0.5;
                            float midDepth = texture(sceneDepthSampler, clamp(midUV, 0.0, 1.0)).r;
                            vec4 midSceneVS = scene.invProj * vec4(midUV * 2.0 - 1.0, midDepth, 1.0);
                            float midSceneZ = midSceneVS.z / midSceneVS.w;
                            if (midSceneZ - midVS.z > 0.0) {
                                hi = mid;
                            } else {
                                lo = mid;
                            }
                        }
                        float finalT = 0.5 * (lo + hi);
                        vec3 finalVS = rayOriginVS + rayDirVS * finalT;
                        vec4 finalClip = scene.proj * vec4(finalVS, 1.0);
                        hitUV = (finalClip.xy / max(finalClip.w, 1.0e-4)) * 0.5 + 0.5;
                        hitT = finalT;
                        hit = true;
                        break;
                    }
                }
                prevT = t;
                t += stepSize;
            }

            if (hit && hitUV.x >= 0.0 && hitUV.x <= 1.0 && hitUV.y >= 0.0 && hitUV.y <= 1.0) {
                vec2 edgeDist = min(hitUV, 1.0 - hitUV);
                float edgeFade = smoothstep(0.0, 0.10, min(edgeDist.x, edgeDist.y));
                float distFade = 1.0 - smoothstep(0.45, 1.0, hitT / maxDist);
                ssrWeight = edgeFade * dirFade * distFade;

                // Compact 5-tap roughness blur
                float blurRad = roughness * 0.0085 * (0.4 + 0.6 * (hitT / maxDist));
                vec3 c0 = texture(sceneColorSampler, hitUV).rgb;
                vec3 c1 = texture(sceneColorSampler, clamp(hitUV + vec2( blurRad, 0.0), 0.001, 0.999)).rgb;
                vec3 c2 = texture(sceneColorSampler, clamp(hitUV + vec2(-blurRad, 0.0), 0.001, 0.999)).rgb;
                vec3 c3 = texture(sceneColorSampler, clamp(hitUV + vec2(0.0,  blurRad), 0.001, 0.999)).rgb;
                vec3 c4 = texture(sceneColorSampler, clamp(hitUV + vec2(0.0, -blurRad), 0.001, 0.999)).rgb;
                ssrCol = (c0 * 2.0 + c1 + c2 + c3 + c4) / 6.0;
            }
        }

        vec3 finalEnv = mix(envCol, ssrCol, ssrWeight);
        vec3 H = normalize(lightDir + V);
        float NdotH = max(dot(N, H), 0.0);

        if (isWhiteWheel) {
            // Dielectric semi-gloss Limestone white steel paint + matte rust suppression
            float paintMask = (1.0 - rimRustMask) * (1.0 - rimBoltMask * 0.55) * (1.0 - mudMask * 0.90);
            float fresnel = 0.04 + 0.96 * pow(1.0 - NdotV, 5.0);
            float envWeight = min(0.16, fresnel * 0.45) * paintMask * mix(0.45, 1.0, shadow);
            float specPaint = pow(NdotH, 32.0) * 0.18 * paintMask;
            float specBolt = pow(NdotH, 48.0) * 0.22 * rimBoltMask * (1.0 - rimRustMask) * (1.0 - mudMask * 0.90);
            vec3 sunSpec = sunColor * ((specPaint + specBolt) * ndotl * shadow);
            lit = lit * (1.0 - envWeight * 0.35) + finalEnv * envWeight * mix(1.0, 0.28, effectiveWetness) + sunSpec;
        } else if (isGlass) {
            // Tinted reflective automotive glass: crisp SSR + high grazing Fresnel + sharp GGX sun glint
            float fresnel = 0.06 + 0.94 * pow(1.0 - NdotV, 5.0);
            float envWeight = clamp(0.18 + fresnel * 0.72, 0.18, 0.82) * mix(0.55, 1.0, shadow) * (1.0 - mudMask * 0.92);
            float specGlass = pow(NdotH, 420.0) * 1.65 * (1.0 - mudMask * 0.92);
            vec3 sunSpec = sunColor * (specGlass * ndotl * shadow);
            lit = lit * (1.0 - envWeight * 0.85) + finalEnv * envWeight + sunSpec;
        } else {
            // Body paint + bare metallic hardware (hinges, rivets, badges) + matte panel seams
            vec3 F0 = mix(vec3(0.04), baseAlbedo, pbrMetallic);
            vec3 fresnel = F0 + (1.0 - F0) * pow(1.0 - NdotV, 5.0);
            float seamMatte = smoothstep(0.58, 0.88, roughness) * (1.0 - effectiveWetness);
            vec3 envWeight = mix(min(vec3(0.32), fresnel * (0.95 - 0.35 * roughness)), fresnel, pbrMetallic);
            envWeight *= (1.0 - seamMatte * 0.85) * mix(0.45, 1.0, shadow);
            envWeight *= mix(1.0, 0.28, effectiveWetness) * (1.0 - mudMask * 0.90);

            // Dual-lobe directional sun specular (matte-damped in panel seams, metallic-tinted on hinges)
            float specBase = pow(NdotH, mix(48.0, 96.0, pbrMetallic)) * mix(0.22, 0.58, pbrMetallic);
            float specCoat = pow(NdotH, mix(180.0, 320.0, effectiveWetness)) * mix(0.48, 0.72, effectiveWetness);
            vec3 specTint = mix(vec3(1.0), baseAlbedo, pbrMetallic);
            vec3 sunSpec = sunColor * specTint * ((specBase + specCoat) * ndotl * shadow) * (1.0 - seamMatte * 0.85) * (1.0 - mudMask * 0.85);

            lit = lit * (1.0 - envWeight * 0.50) + finalEnv * envWeight + sunSpec;
        }
    }

    outColor = vec4(lit, inBaseColor.a);
}
