#version 450

#if defined(SHADER_VARIANT_TERRAIN)
    #define ENABLE_DISCARD 0
    #define ENABLE_TERRAIN 1
    #define ENABLE_VEHICLE 0
    #define ENABLE_SSR     0
    #define ENABLE_PROPS   0
#elif defined(SHADER_VARIANT_VEHICLE_REFL)
    #define ENABLE_DISCARD 0
    #define ENABLE_TERRAIN 0
    #define ENABLE_VEHICLE 1
    #define ENABLE_SSR     1
    #define ENABLE_PROPS   0
#elif defined(SHADER_VARIANT_VEHICLE_STD)
    #define ENABLE_DISCARD 0
    #define ENABLE_TERRAIN 0
    #define ENABLE_VEHICLE 1
    #define ENABLE_SSR     0
    #define ENABLE_PROPS   0
#elif defined(SHADER_VARIANT_PROP_OPAQUE)
    #define ENABLE_DISCARD 0
    #define ENABLE_TERRAIN 0
    #define ENABLE_VEHICLE 0
    #define ENABLE_SSR     0
    #define ENABLE_PROPS   1
#elif defined(SHADER_VARIANT_PROP_FADE)
    #define ENABLE_DISCARD 1
    #define ENABLE_TERRAIN 0
    #define ENABLE_VEHICLE 0
    #define ENABLE_SSR     0
    #define ENABLE_PROPS   1
#else
    #define ENABLE_DISCARD 1
    #define ENABLE_TERRAIN 1
    #define ENABLE_VEHICLE 1
    #define ENABLE_SSR     1
    #define ENABLE_PROPS   1
#endif

layout(location = 0) in vec3 inNormal;
layout(location = 1) in vec4 inBaseColor;
layout(location = 2) in vec4 inShadowCoord;
layout(location = 3) in vec3 inWorldPos;
layout(location = 4) in vec3 inLocalPos;
layout(location = 5) in vec4 inTangent;
layout(location = 6) in vec2 inTexCoord0;
layout(location = 7) in float inBaseNormalY;
layout(location = 8) in float inDamageScuff;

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
    vec4 snowParams; // x=depth_m, y=wetness, z=vehicle_snow_scale, w=water_level_y
    vec4 snowCoat;
    vec4 lagoonBounds; // min_x, min_z, max_x, max_z
    vec4 treadParams[3]; // x = 1/circumference_m, y = tread_width_m, z = outer_radius_m
    vec4 trackUvScroll; // x=left_v_offset, y=right_v_offset
    vec4 damageImpactPosRad[8]; // xyz=chassis-local pos, w=radius_m
    vec4 damageImpactDirStr[8]; // xyz=chassis-local inward dir, w=strength [0..1]
    vec4 damageWheelDeflation;  // xyzw=per-wheel tire_deflation [0..1]
    vec4 treeWindParams;        // xy=dir_xz, z=smoothed_speed_mps, w=continuous_phase
    vec4 treeFrostParams;       // x=cold_frost_factor [0..1] (matches grass)
    vec4 walkerLegWater[4];      // walker-only: x=live_sub_h_m, y=wet_h_m, z=exposed_wetness, w=rain_wetness
    vec4 walkerLegUpperWater[4]; // walker-only: x=u_live_start_y, y=u_wet_start_y, z=u_exposed_wet, w=u_wash_start_y
    vec4 walkerLegSnow[4];       // walker-only: x=snow_pack, y=snow_h_m, z=u_snow_start_y_m, w=travel_sign
    vec4 walkerHullSnow;         // walker-only: x=splash, y=height_m, z=fall_coat, w=travel_sign
} scene;
layout(set = 0, binding = 2) uniform sampler2D trackMask;
layout(set = 0, binding = 5) uniform sampler2D sceneColorSampler;
layout(set = 0, binding = 6) uniform sampler2D sceneDepthSampler;
layout(set = 0, binding = 7) uniform samplerCube envCubemapSampler;
layout(set = 0, binding = 8) uniform sampler3D vehicleWetnessSampler;
layout(set = 0, binding = 9) uniform sampler2D snowMaskMap;
layout(set = 0, binding = 10) uniform sampler2D trackProfileMask;
layout(set = 0, binding = 11) uniform sampler2DArray treadHeightMaps;
layout(set = 0, binding = 12) uniform sampler2D iceStateMap;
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

void computeTrackTangentTensor(
    float c, float l, float r, float t, float b,
    float lt, float rt, float lb, float rb,
    out vec2 outT,
    out vec2 outN
) {
    vec2 gl = vec2(c - l, 0.5 * (lb - lt));
    vec2 gr = vec2(r - c, 0.5 * (rb - rt));
    vec2 gt = vec2(0.5 * (rt - lt), c - t);
    vec2 gb = vec2(0.5 * (rb - lb), b - c);
    float Jxx = gl.x * gl.x + gr.x * gr.x + gt.x * gt.x + gb.x * gb.x;
    float Jyy = gl.y * gl.y + gr.y * gr.y + gt.y * gt.y + gb.y * gb.y;
    float Jxy = gl.x * gl.y + gr.x * gr.y + gt.x * gt.y + gb.x * gb.y;
    float trace = Jxx + Jyy;
    if (trace <= 1.0e-6) {
        outN = vec2(1.0, 0.0);
        outT = vec2(0.0, 1.0);
        return;
    }
    float diff = Jxx - Jyy;
    float disc = sqrt(max(diff * diff + 4.0 * Jxy * Jxy, 0.0));
    outN = normalize((diff >= 0.0) ? vec2(diff + disc, 2.0 * Jxy) : vec2(2.0 * Jxy, -diff + disc));
    outT = vec2(-outN.y, outN.x);
}

float evaluateBakedTreadImprint(
    vec2 worldXZ,
    vec2 trackUV,
    vec2 T,
    vec2 N,
    out vec2 outGradXZ
) {
    vec4 prof = texture(trackProfileMask, trackUV);
    int layer = clamp(int(floor(prof.r * 255.0 + 0.5)), 0, 2);
    float invCirc = max(scene.treadParams[layer].x, 0.05);
    float widthM = max(prof.g > 0.05 ? prof.g : scene.treadParams[layer].y, 0.18);

    // Prefer exact per-texel segment travel direction encoded in prof.ba (keeps grousers
    // strictly transverse across all headings and inside saturated track centers).
    vec2 segDir = prof.ba * 2.0 - 1.0;
    float segLen = length(segDir);
    if (segLen > 0.25) {
        T = segDir / segLen;
        N = vec2(-T.y, T.x);
    }

    float u = fract(dot(worldXZ, N) / widthM);
    float v = fract(dot(worldXZ, T) * invCirc);
    const float du = 1.0 / 128.0;
    const float dv = 1.0 / 256.0;

    float hC = texture(treadHeightMaps, vec3(u, v, float(layer))).r;
    float hU = texture(treadHeightMaps, vec3(min(1.0 - 0.5 * du, u + du), v, float(layer))).r;
    float hV = texture(treadHeightMaps, vec3(u, fract(v + dv), float(layer))).r;

    float dHdU = (hU - hC) / (du * widthM);
    float dHdV = (hV - hC) * invCirc / dv;
    outGradXZ = -(N * dHdU + T * dHdV) * 0.045;
    return hC;
}

float evaluateLongitudinalScrape(vec2 worldXZ, vec2 T, vec2 N, out vec2 outGradXZ) {
    float along = dot(worldXZ, T);
    float across = dot(worldXZ, N);
    float wander = (valueNoise2D(vec2(across * 6.5, along * 1.4)) - 0.5) * 0.22;
    float p1 = (across + wander) * 38.0;
    float p2 = (across - wander * 0.7) * 76.0 + 1.9;
    float streak = valueNoise2D(vec2(across * 24.0, along * 2.2));
    float g1 = sin(p1);
    float g2 = sin(p2);
    float groove = clamp(0.48 + 0.28 * g1 + 0.14 * g2 + 0.18 * (streak - 0.5), 0.0, 1.0);
    float derivN = cos(p1) * 0.28 * 38.0 * 0.011 + cos(p2) * 0.14 * 76.0 * 0.006;
    outGradXZ = N * clamp(derivN, -0.35, 0.35);
    return groove;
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
    float snowGroundSuppress,
    out vec3 outAlbedo,
    out vec3 outShadingNormal,
    out vec4 outTrackData,
    out vec2 outTrackGradXZ,
    out vec2 outTrackSmearData,
    out float outMudSlipGloss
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
    float lugRecess = 0.0;
    float treadBand = 0.0;
    float smearBandActive = 0.0;
    float scrapeGroove = 0.5;
    float treadFade = 1.0 - smoothstep(0.045, 0.22, footprint);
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

        // Progressive slip-based tread transition: crisp lugs at low slip -> longitudinal scrape grooves at high slip
        float trackPrintBand = smoothstep(0.14, 0.58, max(trackCompaction, trackSlip));
        float lugKeep = 1.0 - smoothstep(0.15, 0.55, trackSlip);
        float smearBand = smoothstep(0.22, 0.72, trackSlip);
        treadBand = trackPrintBand * lugKeep;
        smearBandActive = trackPrintBand * smearBand;
        if (trackPrintBand > 0.01 && treadFade > 0.01 && trackDepth > 0.05) {
            vec2 sLT = texture(trackMask, trackUV + vec2(-uvStep.x, -uvStep.y)).rg;
            vec2 sRT = texture(trackMask, trackUV + vec2( uvStep.x, -uvStep.y)).rg;
            vec2 sLB = texture(trackMask, trackUV + vec2(-uvStep.x,  uvStep.y)).rg;
            vec2 sRB = texture(trackMask, trackUV + vec2( uvStep.x,  uvStep.y)).rg;
            float dC = max(smoothstep(0.02, 0.78, trackSample.r), smoothstep(0.03, 0.80, trackSample.g) * 0.90);
            float dLT = max(smoothstep(0.02, 0.78, sLT.r), smoothstep(0.03, 0.80, sLT.g) * 0.90);
            float dRT = max(smoothstep(0.02, 0.78, sRT.r), smoothstep(0.03, 0.80, sRT.g) * 0.90);
            float dLB = max(smoothstep(0.02, 0.78, sLB.r), smoothstep(0.03, 0.80, sLB.g) * 0.90);
            float dRB = max(smoothstep(0.02, 0.78, sRB.r), smoothstep(0.03, 0.80, sRB.g) * 0.90);
            vec2 trackT, trackN;
            computeTrackTangentTensor(dC, dL, dR, dT, dB, dLT, dRT, dLB, dRB, trackT, trackN);
            float surfaceMask = 1.0 - stoneCoverage * 0.75 * (1.0 - snowGroundSuppress);
            if (lugKeep > 0.01) {
                vec2 treadGrad = vec2(0.0);
                lugRecess = evaluateBakedTreadImprint(worldXZ, trackUV, trackT, trackN, treadGrad);
                float reliefStr = treadBand * treadFade * surfaceMask * mix(0.24, 0.34, max(sandFactor, snowGroundSuppress * 0.65));
                trackGradXZ += treadGrad * reliefStr;
            }
            if (smearBand > 0.01) {
                vec2 scrapeGrad = vec2(0.0);
                scrapeGroove = evaluateLongitudinalScrape(worldXZ, trackT, trackN, scrapeGrad);
                float smearReliefStr = smearBandActive * treadFade * surfaceMask * mix(0.22, 0.14, sandFactor);
                trackGradXZ += scrapeGrad * smearReliefStr;
            }
        }

        // Preserve recognizable stones while darkening/desaturating compacted soil (disabled when snow covers ground)
        float mudTintKeep = 1.0 - snowGroundSuppress;
        float trackSoilMask = (1.0 - stoneCoverage * 0.55) * mudTintKeep;
        float lum = dot(ground, vec3(0.299, 0.587, 0.114));
        vec3 compactedSoil = mix(ground, vec3(lum), trackCompaction * kTrackCompactionDesat)
                           * vec3(0.64, 0.61, 0.58);
        ground = mix(ground, compactedSoil, trackCompaction * kTrackCompactionDarken * trackSoilMask * (1.0 - 0.92 * sandFactor));

        // Natural shadowing in deep ruts (no artificial bright outline; berm highlight comes from 3D normal & sun)
        float centerTrough = smoothstep(0.28, 0.88, trackDepth);
        float troughAO = mix(kTrackTroughAO, 0.14, sandFactor);
        ground *= (1.0 - centerTrough * troughAO * trackSoilMask);
        ground *= (1.0 - lugRecess * treadBand * treadFade * trackSoilMask * mix(0.20, 0.12, sandFactor));
        if (smearBandActive > 0.01 && treadFade > 0.01) {
            float mudScrapeShade = mix(0.84, 1.03, scrapeGroove);
            ground *= mix(1.0, mudScrapeShade, smearBandActive * treadFade * trackSoilMask * (1.0 - 0.65 * sandFactor));
        }
        if (sandFactor > 0.01 && mudTintKeep > 0.01) {
            // Dry disturbed sand stays matte beige/tan (slightly warmer/deeper than surface crust, never wet dark mud)
            vec3 disturbedDrySand = vec3(0.64, 0.52, 0.34);
            ground = mix(ground, disturbedDrySand, centerTrough * sandFactor * 0.22 * mudTintKeep);
        }

        // Darker scuffed appearance for G-channel slip/skid marks (warm matte tan on dry sand)
        vec3 skidSoil = mix(ground, vec3(lum * 0.88), 0.25) * mix(vec3(0.46, 0.43, 0.40), vec3(0.86, 0.80, 0.70), sandFactor);
        ground = mix(ground, skidSoil, trackSlip * kTrackSlipDarken * trackSoilMask * (1.0 - 0.70 * sandFactor));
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
    outTrackData = vec4(trackDepth, trackCompaction, lugRecess, treadBand * treadFade);
    outTrackGradXZ = trackGradXZ;
    outTrackSmearData = vec2(smearBandActive * treadFade, scrapeGroove);
    outMudSlipGloss = smearBandActive * treadFade * (1.0 - sandFactor) * (1.0 - snowGroundSuppress) * (1.0 - stoneCoverage * 0.65);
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
#if ENABLE_DISCARD
    if ((pc.flags.w & 0x40u) != 0u) {
        float fadeAlpha = float((pc.flags.w >> 24u) & 0xFFu) / 255.0;
        const mat4 bayer4 = mat4(
            vec4( 0.0 / 16.0,  8.0 / 16.0,  2.0 / 16.0, 10.0 / 16.0),
            vec4(12.0 / 16.0,  4.0 / 16.0, 14.0 / 16.0,  6.0 / 16.0),
            vec4( 3.0 / 16.0, 11.0 / 16.0,  1.0 / 16.0,  9.0 / 16.0),
            vec4(15.0 / 16.0,  7.0 / 16.0, 13.0 / 16.0,  5.0 / 16.0)
        );
        ivec2 pix = ivec2(mod(gl_FragCoord.xy, 4.0));
        float threshold = bayer4[pix.x][pix.y] + (0.5 / 16.0);
        if (fadeAlpha <= threshold) {
            discard;
        }
    }
#endif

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
    } else if (pc.flags.z == 10u) {
        // Fractured lagoon ice chunks: translucent glacial blue-cyan fractured sides,
        // crisp frosted pale-blue top faces, crystalline internal variation, and optional snow dusting.
        float crystalNoise = fbm3D(inLocalPos * 4.8 + inWorldPos * 1.35);
        float crackSpeck = noise3D(inLocalPos * 14.0 + inWorldPos * 3.0);
        float topFace = smoothstep(0.35, 0.85, geomNormal.y);
        float edgeRim = smoothstep(0.28, 0.52, length(inLocalPos.xz));
        vec3 deepIceCore = vec3(0.36, 0.56, 0.68);
        vec3 frostedIceTop = vec3(0.74, 0.85, 0.93);
        vec3 iceCol = mix(deepIceCore, frostedIceTop, clamp(topFace * 0.65 + edgeRim * 0.28 + crystalNoise * 0.22, 0.0, 1.0));
        iceCol = mix(iceCol, vec3(0.88, 0.94, 0.98), smoothstep(0.62, 0.88, crackSpeck) * 0.35);
        float snowDust = smoothstep(0.015, 0.14, scene.snowParams.x) * topFace * smoothstep(0.28, 0.72, crystalNoise);
        baseAlbedo = mix(iceCol, vec3(0.92, 0.95, 0.98), snowDust * 0.72);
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
    float terrainSnowMask = 0.0;
    float terrainSnowWet = scene.snowParams.y;
    float terrainSnowCompacted = 0.0;
    float terrainMudSlipGloss = 0.0;
#if ENABLE_TERRAIN
    if (pc.flags.y != 0u) {
        float snowDepth = scene.snowParams.x;
        float aboveWater = 1.0;
        vec2 snowUV = (inWorldPos.xz - vec2(-100.0)) / 200.0;
        bool inSnowGrid = (snowUV.x >= 0.0 && snowUV.x <= 1.0 && snowUV.y >= 0.0 && snowUV.y <= 1.0);
        vec3 snowCell = (snowDepth > 0.001 && inSnowGrid) ? texture(snowMaskMap, snowUV).rgb : vec3(0.0);
        float cleared = snowCell.r;
        float compacted = snowCell.g;
        float bermNorm = snowCell.b;
        // Use undisplaced bare-terrain slope so steep carved snow trench walls remain shaded snow
        // instead of exposing bare dark brown dirt/soil.
        float slopeCover = smoothstep(0.42, 0.72, inBaseNormalY);
        // Match vertex-shader snow displacement (1.0 - cleared * 0.92) on land so cleared
        // deep-snow walls/floors never paint brown dirt onto remaining 3D snow geometry.
        float effDepth = snowDepth * (1.0 - cleared * 0.92) + bermNorm * 0.90;
        float frozenSubstrateMask = 0.0;
        if (snowDepth > 0.001) {
            float inLagoon = 0.0;
            float frozenSupport = 0.0;
            vec2 lagoonSpan = scene.lagoonBounds.zw - scene.lagoonBounds.xy;
            if (lagoonSpan.x > 0.01 && lagoonSpan.y > 0.01) {
                float inLagoonX = smoothstep(scene.lagoonBounds.x, scene.lagoonBounds.x + 1.0, inWorldPos.x)
                                * (1.0 - smoothstep(scene.lagoonBounds.z - 1.0, scene.lagoonBounds.z, inWorldPos.x));
                float inLagoonZ = smoothstep(scene.lagoonBounds.y, scene.lagoonBounds.y + 1.0, inWorldPos.z)
                                * (1.0 - smoothstep(scene.lagoonBounds.w - 1.0, scene.lagoonBounds.w, inWorldPos.z));
                inLagoon = inLagoonX * inLagoonZ;
                if (inLagoon > 0.001 && scene.snowParams.w > -50.0) {
                    vec2 iceUV = clamp((inWorldPos.xz - scene.lagoonBounds.xy) / lagoonSpan, 0.0, 1.0);
                    vec2 iceC = texture(iceStateMap, iceUV).rg;
                    frozenSupport = smoothstep(0.003, 0.032, iceC.r * 0.90) * smoothstep(0.28, 0.75, iceC.g) * inLagoon;
                }
            }
            if (inLagoon > 0.001 && scene.snowParams.w > -50.0) {
                // Smooth channel edge breakup without abrupt 0.10/0.98 threshold cliffs
                float clearWallEdgeW = smoothstep(0.05, 0.28, cleared)
                                     * (1.0 - smoothstep(0.78, 0.98, cleared))
                                     * smoothstep(0.015, 0.08, snowDepth);
                float edgeNoise = (noise3D(vec3(inWorldPos.xz * 2.4, 1.7)) - 0.5) * 0.20
                                + (noise3D(vec3(inWorldPos.xz * 7.2, 4.1)) - 0.5) * 0.10;
                float effClearedWall = clamp(cleared + edgeNoise * clearWallEdgeW * inLagoon, 0.0, 1.0);
                effDepth = max(0.0, snowDepth * (1.0 - effClearedWall) + bermNorm * 0.90);
            }
            float unifiedSnowBlend = smoothstep(0.025, 0.065, snowDepth) * frozenSupport;
            float underWater = 1.0 - smoothstep(scene.snowParams.w - 0.08, scene.snowParams.w + 0.04, inWorldPos.y);
            aboveWater = mix(1.0 - inLagoon * underWater, 1.0, unifiedSnowBlend);
            frozenSubstrateMask = unifiedSnowBlend;
        }
        float snowGroundSuppress = (snowDepth > 0.001)
            ? (smoothstep(0.014, 0.055, effDepth) * slopeCover * aboveWater)
            : 0.0;

        float snowBlanket = 0.0;
        float snowTrackPresence = 0.0;
        if (snowDepth > 0.001) {
            float patchNoise = noise3D(vec3(inWorldPos.xz * 2.1, 0.0)) * 0.65
                             + noise3D(vec3(inWorldPos.xz * 8.5, 1.0)) * 0.35;
            // Full smooth coverage by ~8-10 cm while thin dusting reveals high spots & deep cleared ruts reveal ground
            snowBlanket = smoothstep(0.010, 0.100, effDepth) * slopeCover * aboveWater;
            terrainSnowMask = smoothstep(0.004, 0.042 + (1.0 - patchNoise) * 0.024, effDepth) * slopeCover * aboveWater;
            snowTrackPresence = smoothstep(0.06, 0.34, compacted)
                              * (1.0 - smoothstep(0.35, 0.85, max(0.0, snowDepth * (1.0 - cleared))));
        }

        vec4 terrainTrackData = vec4(0.0);
        vec2 terrainTrackGradXZ = vec2(0.0);
        vec2 terrainTrackSmearData = vec2(0.0);
        // Early-out dry ground splatting (Voronoi pebbles, moss/grass/sand FBM, trackMask)
        // when deep opaque snow completely blankets the pixel with no compacted track imprint.
        bool opaqueDeepSnow = (snowGroundSuppress >= 0.995 &&
                               snowBlanket >= 0.995 &&
                               terrainSnowMask >= 0.995 &&
                               snowTrackPresence <= 0.005);
        if (!opaqueDeepSnow) {
            evaluateProceduralTerrainMaterial(
                inWorldPos.xz,
                geomNormal,
                snowGroundSuppress,
                baseAlbedo,
                shadingNormal,
                terrainTrackData,
                terrainTrackGradXZ,
                terrainTrackSmearData,
                terrainMudSlipGloss
            );

            // Over frozen lagoon surfaces, replace bare soil/gravel/mud substrate with cold blue-grey ice
            // so thinning snow during re-snowing never exposes brown mud confetti speckles.
            if (frozenSubstrateMask > 0.001) {
                baseAlbedo = mix(baseAlbedo, vec3(0.16, 0.28, 0.37), frozenSubstrateMask);
                shadingNormal = normalize(mix(shadingNormal, geomNormal, frozenSubstrateMask));
                terrainMudSlipGloss *= (1.0 - frozenSubstrateMask);
            }
        } else {
            baseAlbedo = vec3(0.0);
            shadingNormal = geomNormal;
            terrainMudSlipGloss = 0.0;
        }

        if (snowDepth > 0.001) {
            // Multi-scale world-space procedural snow normal: macro wind-blown sastrugi drifts,
            // medium pillowy waves, and distance-faded fine crystalline grain (flattened inside compacted ruts).
            float snowCamDist = length(scene.cameraPos.xyz - inWorldPos);
            float snowMidFade = 1.0 - smoothstep(22.0, 80.0, snowCamDist);
            float snowFineFade = 1.0 - smoothstep(7.0, 32.0, snowCamDist);
            float snowSparkleFade = 1.0 - smoothstep(3.0, 26.0, snowCamDist);
            float snowRutFlatten = clamp(max(smoothstep(0.05, 0.45, terrainTrackData.x) * snowTrackPresence, compacted * 0.85), 0.0, 1.0);
            float snowPowderWeight = 1.0 - snowRutFlatten * 0.72;
            float snowDriftHeight = 0.5;
            float snowGrainHeight = 0.5;
            if (snowBlanket > 0.001) {
                // Anisotropic sastrugi ripples aligned gently along a natural prevailing breeze axis
                const mat2 kSnowWindRot = mat2(0.866, -0.500, 0.500, 0.866);
                const mat2 kSnowWindRotT = mat2(0.866, 0.500, -0.500, 0.866);
                vec2 windXZ = kSnowWindRot * inWorldPos.xz;
                vec2 sScale1 = vec2(0.18, 0.58);
                vec2 sScale2 = vec2(0.42, 1.35);
                vec3 s1 = valueNoise2DGrad(windXZ * sScale1 + vec2(3.1, 7.9));
                vec3 s2 = valueNoise2DGrad(windXZ * sScale2 + vec2(11.7, 2.3));
                vec2 sastrugiGradXZ = kSnowWindRotT * (s1.yz * sScale1 * 0.095 + s2.yz * sScale2 * 0.036);

                float d2Val = 0.5;
                vec2 pillowGradXZ = vec2(0.0);
                if (snowMidFade > 0.005) {
                    vec3 d2 = valueNoise2DGrad(inWorldPos.xz * 0.85 + vec2(4.7, 11.3));
                    d2Val = d2.x;
                    pillowGradXZ = d2.yz * (0.85 * 0.028 * snowMidFade);
                }

                vec2 grainGradXZ = vec2(0.0);
                if (snowFineFade > 0.005) {
                    vec3 g1 = valueNoise2DGrad(inWorldPos.xz * 9.5 + vec2(1.9, 5.3));
                    vec3 g2 = valueNoise2DGrad(inWorldPos.xz * 23.0 + vec2(8.4, 14.1));
                    grainGradXZ = (g1.yz * 9.5 * 0.0065 + g2.yz * 23.0 * 0.0030) * snowFineFade * (0.60 + 0.40 * snowPowderWeight);
                    snowGrainHeight = clamp(g1.x * 0.60 + g2.x * 0.40, 0.0, 1.0);
                }

                snowDriftHeight = clamp(s1.x * 0.55 + s2.x * 0.25 + d2Val * 0.20, 0.0, 1.0);

                vec2 totalSnowGradXZ = (sastrugiGradXZ + pillowGradXZ) * snowPowderWeight + grainGradXZ;
                vec3 driftGradWorld = vec3(totalSnowGradXZ.x, 0.0, totalSnowGradXZ.y);
                vec3 softSnowNormal = normalize(geomNormal - (driftGradWorld - geomNormal * dot(geomNormal, driftGradWorld)));
                shadingNormal = normalize(mix(shadingNormal, softSnowNormal, snowBlanket));
            }

            // Use snowMaskMap strictly for macro 3D swath walls & pushed bumper berms
            if (inSnowGrid && (cleared > 0.01 || bermNorm > 0.005)) {
                vec2 snowTexel = 1.0 / vec2(textureSize(snowMaskMap, 0));
                vec2 uvStep = snowTexel * 1.4;
                vec2 uvStepB = snowTexel * 2.4;
                vec2 cL = texture(snowMaskMap, snowUV - vec2(uvStep.x, 0.0)).rg;
                vec2 cR = texture(snowMaskMap, snowUV + vec2(uvStep.x, 0.0)).rg;
                vec2 cT = texture(snowMaskMap, snowUV - vec2(0.0, uvStep.y)).rg;
                vec2 cB = texture(snowMaskMap, snowUV + vec2(0.0, uvStep.y)).rg;
                float bL = texture(snowMaskMap, snowUV - vec2(uvStepB.x, 0.0)).b;
                float bR = texture(snowMaskMap, snowUV + vec2(uvStepB.x, 0.0)).b;
                float bT = texture(snowMaskMap, snowUV - vec2(0.0, uvStepB.y)).b;
                float bB = texture(snowMaskMap, snowUV + vec2(0.0, uvStepB.y)).b;

                float reliefDepth = min(snowDepth, 0.65) * 1.65;
                float hL = -cL.r * reliefDepth;
                float hR = -cR.r * reliefDepth;
                float hT = -cT.r * reliefDepth;
                float hB = -cB.r * reliefDepth;
                float worldStep = max(uvStep.x * 200.0, 1.0e-3);
                float worldStepB = max(uvStepB.x * 200.0, 1.0e-3);
                vec3 snowGrad = vec3((hR - hL) / (2.0 * worldStep), 0.0, (hB - hT) / (2.0 * worldStep));
                vec3 bermGrad = vec3(((bR - bL) * 0.90) / (2.0 * worldStepB), 0.0, ((bB - bT) * 0.90) / (2.0 * worldStepB));
                vec3 combinedGrad = snowGrad + bermGrad * 0.72;
                vec3 tanGrad = combinedGrad - shadingNormal * dot(shadingNormal, combinedGrad);
                shadingNormal = normalize(shadingNormal - tanGrad * slopeCover * aboveWater);
                if (bermNorm > 0.02) {
                    vec3 bNoise = valueNoise2DGrad(inWorldPos.xz * 2.2 + vec2(9.1, 3.7));
                    vec3 softBermN = normalize(shadingNormal - vec3(bNoise.y, 0.0, bNoise.z) * (0.045 * min(bermNorm * 2.0, 1.0)));
                    shadingNormal = normalize(mix(shadingNormal, softBermN, min(bermNorm * 1.8, 0.65)));
                }
            }

            // Crisp tire channel & staggered mud-terrain tread imprints driven strictly by high-res trackMask,
            // gated by snowMaskMap compaction so fresh snowfall (~3-6 cm) buries sharp tread stamps
            // while cleared leaves a soft macro furrow depression until filled in.
            float crispTrack = smoothstep(0.08, 0.62, terrainTrackData.x) * snowTrackPresence * slopeCover * aboveWater;
            if (crispTrack > 0.005) {
                vec3 crispGradW = vec3(terrainTrackGradXZ.x, 0.0, terrainTrackGradXZ.y) * snowTrackPresence;
                vec3 crispTanGrad = crispGradW - shadingNormal * dot(shadingNormal, crispGradW);
                shadingNormal = normalize(shadingNormal - crispTanGrad * slopeCover * aboveWater);
            }

            if (terrainSnowMask > 0.001) {
                float snowWet = scene.snowParams.y;
                vec3 dryCrestCol  = vec3(0.95, 0.97, 1.00);
                vec3 dryTroughCol = vec3(0.76, 0.83, 0.92);
                vec3 wetCrestCol  = vec3(0.72, 0.76, 0.82);
                vec3 wetTroughCol = vec3(0.56, 0.62, 0.69);
                float driftTintT = smoothstep(0.22, 0.82, snowDriftHeight) * (0.40 + 0.60 * snowPowderWeight);
                float microGrainTint = (snowGrainHeight - 0.5) * 0.055 * snowFineFade * (1.0 - snowWet * 0.55);
                vec3 dryPowderCol = mix(dryTroughCol, dryCrestCol, clamp(0.25 + 0.75 * driftTintT + microGrainTint, 0.0, 1.0));
                vec3 wetSlushCol  = mix(wetTroughCol, wetCrestCol, clamp(0.25 + 0.75 * driftTintT + microGrainTint, 0.0, 1.0));
                vec3 snowCol = mix(dryPowderCol, wetSlushCol, snowWet);

                // Subtle cavity AO in cleared rut walls and soft shadowed troughs of pushed berms
                float rutWallAO = smoothstep(0.08, 0.65, cleared) * (1.0 - smoothstep(0.72, 1.0, cleared)) * 0.10;
                float bermBaseAO = smoothstep(0.02, 0.18, bermNorm) * (1.0 - smoothstep(0.18, 0.45, bermNorm)) * 0.07;
                snowCol *= (1.0 - (rutWallAO + bermBaseAO) * (1.0 - snowWet * 0.30));

                // Baseline compaction/sheen: untouched powder is matte, wind-crust crests & compacted snow have slight sheen
                terrainSnowCompacted = clamp(compacted * 0.60 + smoothstep(0.68, 0.96, snowDriftHeight) * 0.16 * (1.0 - snowWet), 0.0, 1.0);

                if (crispTrack > 0.005) {
                    float lugRecess = terrainTrackData.z;
                    float treadActive = crispTrack * terrainTrackData.w;
                    float smearActive = crispTrack * terrainTrackSmearData.x;
                    float scrapeGroove = terrainTrackSmearData.y;
                    vec3 snowPressedCol = mix(vec3(0.75, 0.81, 0.89), vec3(0.51, 0.57, 0.65), snowWet);
                    vec3 snowRidgeCol   = mix(vec3(0.85, 0.90, 0.96), vec3(0.60, 0.66, 0.73), snowWet);
                    vec3 snowPocketCol  = mix(vec3(0.56, 0.64, 0.75), vec3(0.37, 0.43, 0.51), snowWet);
                    snowCol = mix(snowCol, snowPressedCol, crispTrack * 0.52);
                    vec3 treadPrintCol = mix(snowRidgeCol, snowPocketCol, lugRecess);
                    snowCol = mix(snowCol, treadPrintCol, treadActive * 0.76);
                    vec3 snowSmearedCol = mix(snowPressedCol * 0.92, snowRidgeCol * 0.97, scrapeGroove);
                    snowCol = mix(snowCol, snowSmearedCol, smearActive * 0.72);
                    terrainSnowCompacted = max(terrainSnowCompacted, clamp((mix(0.45, 0.92, lugRecess) * treadActive + 0.96 * smearActive) * crispTrack, 0.0, 1.0));
                }

                // Sparse view-dependent crystalline micro-glints (attenuated in shadow, wet slush, ruts, and with distance)
                if (snowSparkleFade > 0.005 && shadow > 0.05 && snowWet < 0.85) {
                    vec3 Vsp = normalize(scene.cameraPos.xyz - inWorldPos);
                    vec3 Hsp = normalize(lightDir + Vsp);
                    vec2 cellA = floor(inWorldPos.xz * 38.0);
                    float rndA1 = hash21(cellA + vec2(1.7, 9.2));
                    float rndA2 = hash21(cellA + vec2(13.3, 4.1));
                    float rndA3 = hash21(cellA + vec2(5.9, 17.8));
                    vec3 microNA = normalize(shadingNormal + vec3(rndA1 - 0.5, (rndA2 - 0.5) * 0.35, rndA3 - 0.5) * 1.15);
                    float glintA = pow(max(dot(microNA, Hsp), 0.0), 72.0) * step(0.76, rndA1);

                    vec2 cellB = floor(inWorldPos.xz * 21.0 + vec2(7.3, 3.1));
                    float rndB1 = hash21(cellB + vec2(2.4, 11.7));
                    float rndB2 = hash21(cellB + vec2(15.1, 6.8));
                    vec3 microNB = normalize(shadingNormal + vec3(rndB1 - 0.5, 0.15, rndB2 - 0.5) * 0.95);
                    float glintB = pow(max(dot(microNB, Hsp), 0.0), 56.0) * step(0.84, rndB2);

                    float sparkle = (glintA * 0.85 + glintB * 0.55) * max(dot(shadingNormal, lightDir), 0.0) * shadow;
                    snowCol += vec3(0.28, 0.31, 0.35) * sparkle * snowSparkleFade * (1.0 - snowWet * 0.80) * (1.0 - crispTrack * 0.55);
                }
                // Darken exposed ground slightly right along rut walls where moisture/snow mix meets soil
                // (suppressed over frozen lagoon ice where no brown soil exists).
                float dampRim = smoothstep(0.15, 0.65, cleared) * (1.0 - terrainSnowMask) * aboveWater * (1.0 - frozenSubstrateMask);
                baseAlbedo *= (1.0 - 0.22 * dampRim);
                // Suppress pebble/cavity color bleed completely once snow cover approaches full blanket
                baseAlbedo = mix(baseAlbedo, snowCol, terrainSnowMask);
            }
        }
    }
#endif

    // Extract wheel-local polar coordinates when rendering wheels (pc.flags.z == 3u or 4u)
    bool isWheelRimHole = false;
    bool isWheelDarkIron = false;
    float rimRustMask = 0.0;
    float rimBoltMask = 0.0;
    float tireRoughness = hasMrTex ? pbrRoughness : 0.88;
#if ENABLE_VEHICLE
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
        // Articulated rear frame (flag bit 0x80) and quad_walker legs evaluate
        // dirt/wetness/snow in their own local geometry space so coatings stay glued.
        bool isRearArticulated = ((pc.flags.w & 0x80u) != 0u);
        bool isWalkerLeg = isRearArticulated && ((pc.flags.w & 0xC0000000u) == 0xC0000000u);
        vec3 vehLocal = isRearArticulated
            ? inLocalPos
            : (scene.vehicleInvWorld * vec4(inWorldPos, 1.0)).xyz;
        vec3 boundsSpan = max(scene.vehicleBoundsMax.xyz - scene.vehicleBoundsMin.xyz, vec3(1.0e-4));
        vec3 uvw = clamp((vehLocal - scene.vehicleBoundsMin.xyz) / boundsSpan, 0.0, 1.0);
        vec2 state = texture(vehicleWetnessSampler, uvw).rg;
        uint packedWheel = (!isWalkerLeg && (pc.flags.w & 0x40u) == 0u) ? ((pc.flags.w >> 24u) & 0xFu) : 0u;
        bool isRotatingWheel = !isWalkerLeg && ((packedWheel >= 1u && packedWheel <= 4u) || pc.flags.z == 3u || pc.flags.z == 4u) && (wheelAxisMode != 2u);
        float rawWetness = state.r;
        float rawMud = state.g;
        vec3 noisePos = vehLocal;
        float sandDustLevel = 0.0;
        float snowCoatLevel = 0.0;
        bool isTrackedBelt = (!isWalkerLeg && !isRotatingWheel) && ((pc.flags.w & 0x30000000u) != 0u);
        float beltBand = 0.0;
        float beltClumps = 0.0;
        float beltStreaks = 0.0;
        float beltLinkRecess = 1.0;
        float walkerLegPackedSnow = 0.0;
        if (isWalkerLeg) {
            uint wLegIdx = (pc.flags.w >> 24u) & 0x3u;
            uint wSegIdx = (pc.flags.w >> 26u) & 0x3u; // 0=hip, 1=upper, 2=lower, 3=foot
            // Offset noise uniquely per leg & segment in node-local space (zero swimming).
            noisePos = inLocalPos + vec3(float(wLegIdx) * 3.17, float(wSegIdx) * 2.31, 0.0);
            // Rigid segment-local height above sole (exact joint match at 0.1400, 1.1193, 1.4800 m)
            // so both the mud gradient and wet/washed waterline stay glued to the leg mesh during stepping.
            float segBaseY = (wSegIdx == 3u) ? 0.1400 : ((wSegIdx == 2u) ? 1.1193 : 1.4800);
            float localLegY = max(0.0, inLocalPos.y + segBaseY);
            // For upper leg (wSegIdx == 1), project onto bone axis (hip=1.4800 -> knee=1.1193)
            // so armor thickness across the diagonal thigh slices cleanly along the inverted-V waterline.
            float legAxisY = localLegY;
            if (wSegIdx == 1u) {
                float kneeSign = (wLegIdx < 2u) ? -1.0 : 1.0;
                vec3 upperAxis = vec3(0.0, -0.360728, kneeSign * 0.878849);
                float uAlong = clamp(dot(inLocalPos, upperAxis) / dot(upperAxis, upperAxis), 0.0, 1.0);
                legAxisY = mix(1.4800, 1.1193, uAlong);
            }
            float heightGrad = mix(1.0, 0.34, smoothstep(0.05, 1.65, localLegY));
            // Permanent washed zone below washedH (wheelOuterMud / wheelCleanInnerR) vs.
            // preserved unwashed upper leg (wheelInnerMud / sandDust); temporary wetness dries slowly.
            float washedH = scene.snowCoat[wLegIdx];
            float lineNoise = (washedH > 0.01) ? ((fbm3D(noisePos * 5.0) - 0.5) * 0.05) : 0.0;
            float underWaterline = (washedH > 0.01)
                ? (1.0 - smoothstep(washedH - 0.04, washedH + 0.04, legAxisY + lineNoise))
                : 0.0;
            float liveSubH = scene.walkerLegWater[wLegIdx].x;
            float wetH = scene.walkerLegWater[wLegIdx].y;
            float exposedWet = scene.walkerLegWater[wLegIdx].z;
            float legRainWet = scene.walkerLegWater[wLegIdx].w;
            float wetLineNoise = (wetH > 0.01) ? ((fbm3D(noisePos * 5.0) - 0.5) * 0.05) : 0.0;
            float liveWetMask = (liveSubH > 0.01)
                ? (1.0 - smoothstep(liveSubH - 0.04, liveSubH + 0.04, legAxisY + wetLineNoise))
                : 0.0;
            float wetBandMask = (wetH > 0.01)
                ? (1.0 - smoothstep(wetH - 0.04, wetH + 0.04, legAxisY + wetLineNoise))
                : 0.0;
            float exposedBandMask = max(0.0, wetBandMask - liveWetMask);
            float legWaterWet = clamp(liveWetMask + exposedWet * exposedBandMask, 0.0, 1.0);

            // Top-down hip/upper-leg interval for inverted-V crouch (hip < water < knee).
            // Gated strictly to hip (0) and upper (1) so dry knee caps on lower (2) stay dry.
            if (wSegIdx <= 1u) {
                float uLiveStart = scene.walkerLegUpperWater[wLegIdx].x;
                float uWetStart = scene.walkerLegUpperWater[wLegIdx].y;
                float uExposedWet = scene.walkerLegUpperWater[wLegIdx].z;
                float uWashStart = scene.walkerLegUpperWater[wLegIdx].w;
                if (wSegIdx == 0u) {
                    float uWashHip = (uWashStart < 1.70) ? 1.0 : 0.0;
                    float uLiveHip = (uLiveStart < 1.70) ? 1.0 : 0.0;
                    float uWetHip = (uWetStart < 1.70) ? 1.0 : 0.0;
                    underWaterline = max(underWaterline, uWashHip);
                    float uExpHip = max(0.0, uWetHip - uLiveHip);
                    legWaterWet = clamp(max(legWaterWet, uLiveHip + uExposedWet * uExpHip), 0.0, 1.0);
                } else {
                    float uNoise = (uWashStart < 1.70 || uWetStart < 1.70)
                        ? ((fbm3D(noisePos * 5.0) - 0.5) * 0.015)
                        : 0.0;
                    float uWashMask = (uWashStart < 1.70)
                        ? smoothstep(uWashStart - 0.02, uWashStart + 0.02, legAxisY + uNoise)
                        : 0.0;
                    float uLiveMask = (uLiveStart < 1.70)
                        ? smoothstep(uLiveStart - 0.02, uLiveStart + 0.02, legAxisY + uNoise)
                        : 0.0;
                    float uWetMask = (uWetStart < 1.70)
                        ? smoothstep(uWetStart - 0.02, uWetStart + 0.02, legAxisY + uNoise)
                        : 0.0;
                    underWaterline = max(underWaterline, uWashMask);
                    float uExpMask = max(0.0, uWetMask - uLiveMask);
                    legWaterWet = clamp(max(legWaterWet, uLiveMask + uExposedWet * uExpMask), 0.0, 1.0);
                }
            }

            float legDirt = mix(scene.wheelInnerMud[wLegIdx], scene.wheelOuterMud[wLegIdx], underWaterline);
            float legSand = mix(scene.sandDust[wLegIdx], scene.wheelCleanInnerR[wLegIdx], underWaterline);
            rawMud = clamp(legDirt * heightGrad, 0.0, 1.0);
            rawWetness = clamp(max(legWaterWet, legRainWet), 0.0, 1.0);
            sandDustLevel = clamp(legSand * heightGrad, 0.0, 1.0);
            snowCoatLevel = 0.0;

            // Dynamic packed snow clinging to vertical sides, leading plowing edges, joints & hip/upper during crouch.
            float legSnowPack = scene.walkerLegSnow[wLegIdx].x;
            if (legSnowPack > 0.005) {
                float legSnowH = scene.walkerLegSnow[wLegIdx].y;
                float legSnowUpStart = scene.walkerLegSnow[wLegIdx].z;
                float legSnowTravelSign = clamp(scene.walkerLegSnow[wLegIdx].w, -1.0, 1.0);
                float sEdgeNoise = (fbm3D(noisePos * 6.5) - 0.5) * 0.11;
                float sBotMask = (legSnowH > 0.03)
                    ? (1.0 - smoothstep(legSnowH - 0.09, legSnowH + 0.07, legAxisY + sEdgeNoise))
                    : 0.0;
                float sUpMask = 0.0;
                if (wSegIdx == 0u) {
                    sUpMask = (legSnowUpStart < 1.70) ? 1.0 : 0.0;
                } else if (wSegIdx == 1u) {
                    sUpMask = (legSnowUpStart < 1.70)
                        ? smoothstep(legSnowUpStart - 0.04, legSnowUpStart + 0.04, legAxisY + sEdgeNoise * 0.35)
                        : 0.0;
                }
                float sZoneMask = max(sBotMask, sUpMask);
                if (sZoneMask > 0.005) {
                    // Use strictly node-local rest normal (never world geomNormal.y) so packed snow
                    // stays glued with zero flashing during leg SWING/STANCE pitching and stop/reverse.
                    vec3 legLocalNorm = normalize(transpose(mat3(pc.model)) * geomNormal);
                    // Walker faces -Z forward (+Z rear); wrap snow around all sides (0.68 base) with boost on plow edge.
                    float leadBias = smoothstep(-0.35, 0.85, -legLocalNorm.z * legSnowTravelSign);
                    float upBias = smoothstep(-0.25, 0.65, legLocalNorm.y);
                    float sideStick = mix(0.68, 1.0, max(leadBias, upBias * 0.85));
                    float snowHTaper = mix(1.0, 0.72, smoothstep(0.08, 1.55, localLegY));
                    float sClumpA = fbm3D(noisePos * 9.5) / 0.875;
                    float sClumpB = noise3D(noisePos * 24.0);
                    float sPattern = smoothstep(0.18, 0.68, sClumpA * 0.65 + sClumpB * 0.35);
                    float footCuff = (1.0 - smoothstep(0.05, 0.42, localLegY)) * 0.45;
                    float wetSuppress = 1.0 - smoothstep(0.25, 0.80, rawWetness);
                    walkerLegPackedSnow = clamp(
                        legSnowPack * sZoneMask * sideStick * snowHTaper *
                        (0.58 + 0.68 * sPattern + footCuff) * wetSuppress,
                        0.0,
                        0.97
                    );
                }
            }
        } else if (isRotatingWheel) {
            int wheelIdx = 0;
            if (packedWheel >= 1u && packedWheel <= 4u) {
                wheelIdx = int(packedWheel - 1u);
            } else {
                vec3 chassisPos = vehLocal;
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
            }
            sandDustLevel = scene.sandDust[wheelIdx];
            snowCoatLevel = scene.snowCoat[wheelIdx];
            float wheelOuterR = (scene.treadParams[0].w > 0.10) ? scene.treadParams[0].w : 0.39;
            if ((pc.flags.w & 0x40000000u) != 0u && scene.trackUvScroll.z > 0.10) {
                wheelOuterR = scene.trackUvScroll.z;
            } else if ((pc.flags.w & 0x80000000u) != 0u && scene.trackUvScroll.w > 0.10) {
                wheelOuterR = scene.trackUvScroll.w;
            }
            float r = clamp(length(inLocalPos.yz) / wheelOuterR, 0.0, 1.0);
            float innerCleanR = scene.wheelCleanInnerR[wheelIdx];
            float cleanWave = (noise3D(inLocalPos * 18.0) - 0.5) * 0.04;
            float outerMud = scene.wheelOuterMud[wheelIdx];
            float innerMud = scene.wheelInnerMud[wheelIdx];
            if (outerMud < innerMud) {
                float cleanZone = smoothstep(innerCleanR - 0.16, innerCleanR + 0.16, r + cleanWave);
                rawMud = mix(innerMud, outerMud, cleanZone);
                float rimWetBlend = smoothstep(innerCleanR - 0.20, innerCleanR + 0.12, r + cleanWave * 0.5);
                rawWetness = scene.wheelWetness[wheelIdx] * mix(0.28, 1.0, rimWetBlend);
            } else {
                float dirtGradient = smoothstep(0.55, 0.78, r);
                rawMud = mix(innerMud, outerMud, dirtGradient);
                rawWetness = scene.wheelWetness[wheelIdx] * (1.0 - smoothstep(0.15, 0.55, outerMud));
            }
            noisePos = inLocalPos;
        } else if (isTrackedBelt) {
            // Embed scrolled track UV.y onto a periodic circle so every mud/dirt/wetness/sand/snow
            // patch travels 1:1 with the steel links with zero loop seam jump.
            const float kTwoPi = 6.28318530718;
            const float kLoopRepeats = 28.0;
            float loopAngle = inTexCoord0.y * (kTwoPi / kLoopRepeats);
            float trackUvRep = max(scene.treadParams[2].x, 0.05);
            float trackWidthM = max(scene.treadParams[2].y, 0.18);
            float loopRadius = kLoopRepeats / (kTwoPi * trackUvRep);
            noisePos = vec3(
                (inTexCoord0.x - 0.5) * trackWidthM,
                sin(loopAngle) * loopRadius,
                cos(loopAngle) * loopRadius
            );
            // Use side-uniform track accumulation (never static vehLocal 3D grid or wheelCenterLocal=(0,0,0) falloff)
            // so dirt/sand/snow bands ride cleanly around the entire belt instead of pooling at mid-hull.
            bool isLeftBelt = ((pc.flags.w & 0x10000000u) != 0u);
            int sideF = isLeftBelt ? 0 : 1;
            int sideR = isLeftBelt ? 2 : 3;
            rawWetness = max(scene.wheelWetness[sideF], scene.wheelWetness[sideR]);
            rawMud = max(scene.wheelOuterMud[sideF], scene.wheelOuterMud[sideR]);
            sandDustLevel = max(scene.sandDust[sideF], scene.sandDust[sideR]);
            snowCoatLevel = max(scene.snowCoat[sideF], scene.snowCoat[sideR]);
            beltBand = fbm3D(vec3(noisePos.x * 1.8, noisePos.y * 2.1, noisePos.z * 2.1)) / 0.875;
            beltClumps = fbm3D(vec3(noisePos.x * 5.0, noisePos.y * 5.5, noisePos.z * 5.5)) / 0.875;
            beltStreaks = fbm3D(vec3(noisePos.x * 8.5, noisePos.y * 7.2, noisePos.z * 7.2)) / 0.875;
            // Sample scrolling link/grouser crevice depth from Tex_Track_Albedo (p50=0.022 recess, p90=0.111 bar crest).
            beltLinkRecess = 1.0 - smoothstep(0.022, 0.085, dot(baseAlbedo, vec3(0.299, 0.587, 0.114)));
        } else {
            int wiStart = isRearArticulated ? 2 : 0;
            for (int wi = wiStart; wi < 4; ++wi) {
                float dWheel = length(vehLocal - scene.wheelCenterLocal[wi].xyz);
                float wheelWeight = 1.0 - smoothstep(0.55, 1.85, dWheel);
                sandDustLevel = max(sandDustLevel, scene.sandDust[wi] * wheelWeight);
                snowCoatLevel = max(snowCoatLevel, scene.snowCoat[wi] * wheelWeight);
            }
        }

        float wetNoise = (rawWetness > 0.005)
            ? (isTrackedBelt ? fbm3D(noisePos * 2.6) : fbm3D(noisePos * 5.5))
            : 0.5;
        float edgeNoise = (wetNoise - 0.5) * (isTrackedBelt ? 0.28 : 0.06);
        float waterlineMask = isRotatingWheel
            ? smoothstep(0.02, 0.12, rawWetness)
            : smoothstep(isTrackedBelt ? 0.04 : 0.06, 0.14, rawWetness + edgeNoise);
        float dryProgress = isRotatingWheel
            ? rawWetness
            : smoothstep(0.0, 0.75, rawWetness);
        effectiveWetness = isEmissiveLit ? 0.0 : (waterlineMask * dryProgress);

        // Organic mud clumps + diagonal wheel-flung streaks + soft dust haze (linear progression 0.0..0.95)
        // Skip 3x 3-octave 3D FBM evaluations when rawMud is zero (clean/dry vehicle pixels).
        float clumps = 0.0;
        float streaks = 0.0;
        float dustFilm = 0.0;
        float splatterPattern = 0.0;
        if (rawMud > 0.005) {
            clumps = isTrackedBelt ? beltClumps : (fbm3D(noisePos * 14.0) / 0.875);
            streaks = isTrackedBelt
                ? beltStreaks
                : (fbm3D(vec3(noisePos.x * 22.0, noisePos.y * 28.0 - noisePos.z * 14.0, noisePos.z * 12.0)) / 0.875);
            dustFilm = isTrackedBelt ? beltBand : (fbm3D(noisePos * 7.5) / 0.875);
            splatterPattern = isTrackedBelt
                ? (beltBand * 0.52 + beltClumps * 0.34 + beltStreaks * 0.14)
                : (clumps * 0.55 + streaks * 0.45);
        }
        float mudThresh = isTrackedBelt
            ? mix(0.80, 0.36, clamp(rawMud, 0.0, 0.95))
            : mix(0.82, 0.14, clamp(rawMud, 0.0, 0.95));
        float splatterMask = smoothstep(mudThresh - 0.16, mudThresh + 0.16, splatterPattern) * smoothstep(0.01, 0.12, rawMud);
        float dustHaze = isTrackedBelt
            ? clamp(rawMud * 0.12 * beltBand, 0.0, 0.14)
            : clamp(rawMud * 0.24 * dustFilm, 0.0, 0.22);

        if (pc.flags.z == 2u) {
            // More mud splatters near lower edges of windows, softer dust higher up
            float glassHeightFade = mix(1.0, 0.35, smoothstep(1.20, 1.85, vehLocal.y));
            mudMask = clamp(splatterMask * glassHeightFade * 0.85 + dustHaze * 0.70, 0.0, 0.85);
        } else {
            mudMask = clamp(max(splatterMask, dustHaze), 0.0, 0.90);
        }
        float sandActive = clamp(sandDustLevel / 0.45, 0.0, 1.0);
        if (sandActive > 0.01) {
            if (isTrackedBelt) {
                // Link-scale moving sand patches (avoid high-freq aliasing & flat washout floor on thin scrolling belts)
                float sandPatch = smoothstep(0.28, 0.72, beltBand * 0.65 + beltClumps * 0.35);
                float sandLocalMask = sandActive * mix(0.06, 0.82, sandPatch);
                mudMask = max(mudMask * (1.0 - 0.45 * sandActive), sandLocalMask);
                mudMask = min(mudMask, mix(0.90, 0.84, sandActive));
            } else {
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
        }

        float snowCoatActive = clamp(snowCoatLevel / 0.85, 0.0, 1.0);
        if (snowCoatActive > 0.01) {
            if (isTrackedBelt) {
                // Pack snow clearly into scrolling link recesses & edges while keeping raised steel grouser crests dark & distinct.
                float snowPatch = smoothstep(0.20, 0.62, beltBand * 0.58 + beltClumps * 0.42);
                float baseCling = mix(0.26, 0.94, snowPatch);
                float snowLocalMask = snowCoatActive * baseCling * mix(0.22, 1.0, beltLinkRecess);
                mudMask = max(mudMask, snowLocalMask);
            } else {
                float snowGrain = noise3D(noisePos * 28.0) * 0.60 + noise3D(noisePos * 72.0) * 0.40;
                float snowClumpMask = smoothstep(0.22, 0.72, snowGrain);
                bool isTrackedChainWheel = isRotatingWheel && (scene.trackUvScroll.z > 0.10);
                float snowCap = (pc.flags.z == 4u)
                    ? 0.88
                    : ((pc.flags.z == 3u) ? 0.48 : ((pc.flags.z == 2u) ? 0.06 : (isTrackedChainWheel ? 0.68 : 0.55)));
                float snowLocalMask = snowCoatActive * snowCap * (0.45 + 0.55 * snowClumpMask);
                mudMask = max(mudMask, snowLocalMask);
            }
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
        if (snowCoatActive > 0.01) {
            vec3 wheelSnowColor = mix(vec3(0.90, 0.93, 0.97), vec3(0.72, 0.76, 0.82), scene.snowParams.y);
            mudColor = mix(mudColor, wheelSnowColor, smoothstep(0.02, 0.55, snowCoatActive));
        }
        baseAlbedo = mix(baseAlbedo, mudColor, mudMask);
        float mudRough = mix(0.90, 0.35, effectiveWetness);
        mudRough = mix(mudRough, mix(0.88, 0.48, scene.snowParams.y), snowCoatActive);
        tireRoughness = mix(mix(tireRoughness, 0.30, effectiveWetness), mudRough, mudMask);
        pbrRoughness = mix(mix(pbrRoughness, (pc.flags.z == 1u) ? 0.14 : 0.24, effectiveWetness), mudRough, mudMask);
        pbrMetallic = mix(pbrMetallic, 0.0, mudMask);
        if (walkerLegPackedSnow > 0.01) {
            vec3 packedSnowCol = mix(vec3(0.93, 0.96, 0.99), vec3(0.72, 0.77, 0.84), scene.snowParams.y);
            packedSnowCol *= mix(0.90, 1.04, smoothstep(0.25, 0.85, walkerLegPackedSnow));
            baseAlbedo = mix(baseAlbedo, packedSnowCol, walkerLegPackedSnow);
            float packedRough = mix(0.90, 0.52, scene.snowParams.y);
            pbrRoughness = mix(pbrRoughness, packedRough, walkerLegPackedSnow);
            pbrMetallic = mix(pbrMetallic, 0.0, walkerLegPackedSnow);
        }
    }
#else
    float effectiveWetness = 0.0;
    float mudMask = 0.0;
    bool isEmissiveLit = max(pc.emissiveColor.r, max(pc.emissiveColor.g, pc.emissiveColor.b)) > 0.05;
#endif

    // Sub-zero frost / rime on procedural maple trees (matches grass.frag cold-frost curve).
    // 6u/7u = standing/bending bark & leaves (with vertex wind sway in static_mesh.vert);
    // 8u/9u = uprooted/fractured/falling bark & leaves (no canopy wind sway, identical frost & snow).
    bool isTreeBark = false;
    bool isTreeLeaf = false;
    float barkRidgeCatch = 1.0;
#if ENABLE_PROPS
    isTreeBark = (pc.flags.z == 6u || pc.flags.z == 8u);
    isTreeLeaf = (pc.flags.z == 7u || pc.flags.z == 9u);
    float treeColdFrost = (isTreeBark || isTreeLeaf) ? clamp(scene.treeFrostParams.x, 0.0, 1.0) : 0.0;
    if (isTreeBark) {
        float barkLuma = dot(baseAlbedo, vec3(0.299, 0.587, 0.114));
        // Calibrated to linearized maple bark (#3F3730..#8F8476 sRGB -> ~0.04..0.24 linear luma)
        // so raised bark ridges catch frost/snow strongly while recessed crevices stay dark.
        barkRidgeCatch = smoothstep(0.04, 0.21, barkLuma);
        if (treeColdFrost > 0.001) {
            // Apply hoarfrost all around vertical trunks (no normal.y suppression for dry frost)
            vec3 barkFrostCol = mix(vec3(barkLuma), vec3(0.68, 0.73, 0.78), 0.72) + vec3(0.07, 0.09, 0.12);
            float barkFrostAmt = treeColdFrost * mix(0.18, 0.68, barkRidgeCatch);
            baseAlbedo = mix(baseAlbedo, barkFrostCol, barkFrostAmt);
            pbrRoughness = mix(pbrRoughness, 0.90, barkFrostAmt * 0.65);
        }
    } else if (isTreeLeaf && treeColdFrost > 0.001) {
        float leafLuma = dot(baseAlbedo, vec3(0.299, 0.587, 0.114));
        vec3 leafFrostCol = mix(vec3(leafLuma), vec3(0.42, 0.48, 0.52), 0.55) + vec3(0.06, 0.08, 0.11);
        baseAlbedo = mix(baseAlbedo, leafFrostCol, 0.72 * treeColdFrost);
        pbrRoughness = mix(pbrRoughness, 0.88, treeColdFrost * 0.65);
    }
#endif

    // Upward-facing ambient snow (vehicle, props, intact terrain clods, trees) + front plow wash
    float modelSnowMask = 0.0;
#if ENABLE_PROPS || ENABLE_VEHICLE
    bool isIntactDirtClod = (pc.flags.z == 5u && (pc.flags.w & 0x1u) == 0u);
    bool snowEligibleObj = (pc.flags.z != 5u && pc.flags.z != 10u) || isIntactDirtClod;
    float grillePack = (pc.emissiveColor.w > 0.5) ? scene.vehicleBoundsMin.w : 0.0;
    float hoodWave = (pc.emissiveColor.w > 0.5) ? scene.wheelCenterLocal[0].w : 0.0;
    float windshieldDust = (pc.emissiveColor.w > 0.5) ? scene.wheelCenterLocal[1].w : 0.0;
    bool isWalkerChassisSnow = (pc.emissiveColor.w > 0.5)
        && ((pc.flags.w & 0xC0000000u) != 0xC0000000u)
        && (scene.walkerHullSnow.x > 0.005 || scene.walkerHullSnow.y > 0.5 || scene.walkerHullSnow.z > 0.005);
    if (pc.flags.y == 0u && snowEligibleObj && !isEmissiveLit &&
        (scene.snowParams.x > 0.004 || grillePack > 0.004 || hoodWave > 0.004 || windshieldDust > 0.004 || isWalkerChassisSnow)) {
        uint packedWheelSnow = ((pc.flags.w & 0x40u) == 0u) ? ((pc.flags.w >> 24u) & 0xFu) : 0u;
        bool isWheelSnowMesh = (pc.emissiveColor.w > 0.5) && (packedWheelSnow >= 1u && packedWheelSnow <= 4u);
        bool isTrackedVehicleSnow = (pc.emissiveColor.w > 0.5) && (scene.trackUvScroll.z > 0.10);
        bool isTrackedBeltSnowFlag = isTrackedVehicleSnow && (!isWheelSnowMesh) && ((pc.flags.w & 0x30000000u) != 0u);
        bool isTrackedWheelSnowFlag = isTrackedVehicleSnow && isWheelSnowMesh;
        float coverBoost = (pc.emissiveColor.w > 0.5 && !isTrackedBeltSnowFlag && !isTrackedWheelSnowFlag)
            ? smoothstep(0.25, 0.85, max(scene.snowParams.z, max(grillePack, hoodWave)))
            : 0.0;
        float snowThicknessWeight = smoothstep(0.004, 0.08, scene.snowParams.x);
        float upExpose;
        if (isIntactDirtClod) {
            float deepClodBlanket = smoothstep(0.06, 0.20, scene.snowParams.x);
            float clodSlopeStart = mix(0.24, -0.40, deepClodBlanket);
            float clodSlopeEnd = mix(0.68, 0.12, deepClodBlanket);
            upExpose = smoothstep(clodSlopeStart, clodSlopeEnd, geomNormal.y);
            // Subtle patchiness on thin snow undersides while blending seamlessly into deeper white snowpack
            float edgePeekNoise = fbm3D(inLocalPos * 6.5 + inBaseColor.rgb * 11.0);
            upExpose = clamp(upExpose * mix(0.75 + 0.40 * edgePeekNoise, 1.0, deepClodBlanket), 0.0, 1.0);
        } else if (isTreeLeaf) {
            // Uniform snow whitening across top, middle, and lower canopy leaves with subtle layered variation
            float leafLayerVar = 0.84 + 0.16 * clamp(geomNormal.y * 0.5 + 0.5, 0.0, 1.0);
            float leafSnowNoise = 0.90 + 0.10 * noise3D(inLocalPos * 5.2);
            upExpose = mix(0.84, 1.0, leafLayerVar) * leafSnowNoise;
        } else if (isTreeBark) {
            // Partial bark snow: stronger on upward-facing limbs & raised ridges while crevices stay readable
            float limbUp = mix(0.40, 1.0, smoothstep(-0.15, 0.65, geomNormal.y));
            float ridgeWeight = mix(0.22, 1.0, barkRidgeCatch);
            float barkSnowCap = mix(0.56, 0.78, smoothstep(0.15, 0.70, geomNormal.y));
            upExpose = limbUp * ridgeWeight * barkSnowCap;
        } else {
            upExpose = smoothstep(mix(0.46, 0.26, coverBoost), mix(0.78, 0.56, coverBoost), geomNormal.y);
        }
        modelSnowMask = upExpose * snowThicknessWeight;
        float snowWet = scene.snowParams.y;
        float frontPlowMask = 0.0;
        if (pc.emissiveColor.w > 0.5) {
            bool isRearArticulatedSnow = ((pc.flags.w & 0x80u) != 0u);
            if (isTrackedBeltSnowFlag || isTrackedWheelSnowFlag) {
                bool isLeftTrackedSide = isTrackedBeltSnowFlag
                    ? ((pc.flags.w & 0x10000000u) != 0u)
                    : ((packedWheelSnow == 1u) || (packedWheelSnow == 3u));
                float sideFrostKeep = isLeftTrackedSide ? scene.wheelCenterLocal[2].w : scene.wheelCenterLocal[3].w;
                modelSnowMask *= sideFrostKeep;
            } else {
                modelSnowMask *= mix(scene.snowParams.z, min(1.25, scene.snowParams.z * 1.22), coverBoost);
            }
            vec3 vehLocalSnow = isRearArticulatedSnow
                ? inLocalPos
                : (scene.vehicleInvWorld * vec4(inWorldPos, 1.0)).xyz;
            vec3 localNormSnow = isRearArticulatedSnow
                ? geomNormal
                : normalize(mat3(scene.vehicleInvWorld) * geomNormal);

            // A. Bottom-up front bumper top & face, lower nose, radiator grille slats & headlight surrounds
            if (!isRearArticulatedSnow && !isWheelSnowMesh && !isTrackedBeltSnowFlag && grillePack > 0.004 && vehLocalSnow.z < -1.66) {
                float nGrille = fbm3D(vec3(vehLocalSnow.x * 7.5, vehLocalSnow.y * 9.0, vehLocalSnow.z * 7.5));
                float packTopY = mix(0.40, 1.18, grillePack) + (nGrille - 0.48) * 0.16;
                float inBumperOrGrilleZ = smoothstep(-1.66, -1.78, vehLocalSnow.z);
                float heightPack = 1.0 - smoothstep(packTopY - 0.08, packTopY + 0.04, vehLocalSnow.y);
                float faceExpose = max(smoothstep(0.10, 0.55, localNormSnow.y), smoothstep(-0.08, -0.58, localNormSnow.z));
                float grilleDensity = mix(0.92, 1.05, snowWet) * smoothstep(0.02, 0.24, grillePack);
                float rawGrille = inBumperOrGrilleZ * heightPack * faceExpose * grilleDensity * (0.86 + 0.28 * nGrille);
                frontPlowMask = max(frontPlowMask, clamp(rawGrille, 0.0, 0.99));
            }

            // B. Front-to-back hood & wing-top bow wave spilling rearward from the packed grille/lip
            if (!isRearArticulatedSnow && !isWheelSnowMesh && !isTrackedBeltSnowFlag && hoodWave > 0.004 && vehLocalSnow.z < -0.40 && vehLocalSnow.y > 0.90 && vehLocalSnow.y < 1.32) {
                float waveEdgeNoise = (fbm3D(vec3(vehLocalSnow.x * 4.8, 0.0, vehLocalSnow.z * 4.8)) - 0.48) * 0.30
                                    + (noise3D(vec3(vehLocalSnow.x * 16.0, 0.0, vehLocalSnow.z * 16.0)) - 0.5) * 0.10;
                float maxRearZ = mix(-0.72, -0.44, 1.0 - snowWet * 0.65);
                float rearCutZ = mix(-1.86, maxRearZ, clamp(hoodWave * 1.12, 0.0, 1.0)) + waveEdgeNoise;
                float zAdvance = 1.0 - smoothstep(rearCutZ - 0.16, rearCutZ + 0.06, vehLocalSnow.z);
                float yBand = smoothstep(0.90, 1.04, vehLocalSnow.y) * (1.0 - smoothstep(1.24, 1.34, vehLocalSnow.y));
                float hoodNormal = max(
                    smoothstep(0.16, 0.58, localNormSnow.y),
                    smoothstep(-1.74, -1.84, vehLocalSnow.z) * smoothstep(-0.25, 0.35, localNormSnow.y) * smoothstep(-0.15, -0.80, localNormSnow.z)
                );
                float waveStrength = smoothstep(0.02, 0.22, hoodWave) * mix(0.90, 1.04, snowWet);
                float rawHood = zAdvance * yBand * hoodNormal * waveStrength * (0.88 + 0.24 * waveEdgeNoise);
                frontPlowMask = max(frontPlowMask, clamp(rawHood, 0.0, 0.99));
            }

            // C. Lower windshield cowl/wipers & leading roof brow dusting (stronger in dry snow)
            if (!isTrackedBeltSnowFlag && !isTrackedWheelSnowFlag && windshieldDust > 0.004) {
                float wsNoise = fbm3D(vec3(vehLocalSnow.x * 6.5, vehLocalSnow.y * 8.0, vehLocalSnow.z * 6.5));
                float cowlDust = smoothstep(-0.66, -0.42, vehLocalSnow.z) * (1.0 - smoothstep(-0.34, -0.18, vehLocalSnow.z))
                               * smoothstep(1.12, 1.22, vehLocalSnow.y) * (1.0 - smoothstep(1.28, 1.56, vehLocalSnow.y))
                               * (0.70 + 0.60 * wsNoise);
                float roofBrowDust = smoothstep(-0.52, -0.24, vehLocalSnow.z) * (1.0 - smoothstep(0.28, 0.95, vehLocalSnow.z))
                                   * smoothstep(1.86, 1.98, vehLocalSnow.y) * smoothstep(0.32, 0.72, localNormSnow.y);
                float dustStrength = windshieldDust * (1.0 - snowWet * 0.45);
                if (pc.flags.z == 2u) {
                    frontPlowMask = max(frontPlowMask, clamp(cowlDust * dustStrength * 0.52, 0.0, 0.58));
                } else {
                    frontPlowMask = max(frontPlowMask, clamp(max(cowlDust * 0.85, roofBrowDust * 0.92) * dustStrength, 0.0, 0.96));
                }
            }

            if (pc.flags.z == 2u) {
                modelSnowMask = max(modelSnowMask * 0.14, frontPlowMask);
            } else if (!isTrackedWheelSnowFlag && (pc.flags.z == 3u || pc.flags.z == 4u) && (wheelAxisMode != 2u)) {
                modelSnowMask *= 0.32;
            } else if (!isTrackedBeltSnowFlag && !isTrackedWheelSnowFlag) {
                modelSnowMask = max(modelSnowMask, frontPlowMask);
            }
        }
        float modelSnowScale = 1.0;
        vec3 snowPatPos = inLocalPos;
        if (isTrackedBeltSnowFlag) {
            const float kTwoPi = 6.28318530718;
            const float kLoopRepeats = 28.0;
            float loopAngle = inTexCoord0.y * (kTwoPi / kLoopRepeats);
            float trackUvRep = max(scene.treadParams[2].x, 0.05);
            float trackWidthM = max(scene.treadParams[2].y, 0.18);
            float loopRadius = kLoopRepeats / (kTwoPi * trackUvRep);
            snowPatPos = vec3(
                (inTexCoord0.x - 0.5) * trackWidthM,
                sin(loopAngle) * loopRadius,
                cos(loopAngle) * loopRadius
            );
            // Full 0..1 breakup driven strictly by scrolled belt UV (no static cap floor hovering above links).
            modelSnowScale = smoothstep(0.32, 0.72, fbm3D(snowPatPos * 2.2) / 0.875);
        } else if (isTrackedWheelSnowFlag) {
            // Wheel-local rotating frost breakup (covers both rubber tires and steel wheel disks/sprockets/idlers).
            modelSnowScale = smoothstep(0.30, 0.74, fbm3D(inLocalPos * 7.5) / 0.875) * 0.55;
        }
        float snowPat = 0.86 + 0.14 * noise3D(snowPatPos * 7.5) + 0.06 * (noise3D(snowPatPos * 19.0) - 0.5);
        if (isIntactDirtClod) {
            snowPat = mix(snowPat, 1.0, smoothstep(0.06, 0.20, scene.snowParams.x));
        }
        modelSnowMask = clamp(max(modelSnowMask * modelSnowScale * snowPat, frontPlowMask * (0.94 + 0.06 * snowPat)), 0.0, 0.99);
        // quad_walker chassis only: lower-hull plow splashes + broken falling-snow dusting & bevel frost.
        if (isWalkerChassisSnow) {
            vec3 chLocal = (scene.vehicleInvWorld * vec4(inWorldPos, 1.0)).xyz;
            vec3 chNorm = normalize(mat3(scene.vehicleInvWorld) * geomNormal);
            float chSplash = scene.walkerHullSnow.x;
            float chSnowH = scene.walkerHullSnow.y;
            float chFallCoat = max(scene.walkerHullSnow.z, scene.snowParams.z * smoothstep(0.004, 0.08, scene.snowParams.x));
            float chTravelSign = clamp(scene.walkerHullSnow.w, -1.0, 1.0);

            // Layer B: Soft broken top cap (no razor-flat edge) + wind-blown bevel/rail/vent dusting.
            float topBreak = smoothstep(0.18, 0.80, fbm3D(chLocal * 4.5) / 0.875);
            float fineBreak = noise3D(chLocal * 18.0);
            float topMask = smoothstep(0.32, 0.78, chNorm.y) * mix(0.42, 1.0, topBreak * 0.75 + fineBreak * 0.25);
            float bevelBand = smoothstep(0.06, 0.52, chNorm.y);
            float edgeFrost = bevelBand * smoothstep(0.30, 0.76, fbm3D(chLocal * 9.0) / 0.875) * 0.65;
            float upperSideBand = smoothstep(1.50, 2.38, chLocal.y);
            float sideFleckNoise = fbm3D(chLocal * 13.0) / 0.875 * 0.60 + noise3D(chLocal * 32.0) * 0.40;
            float sideDust = upperSideBand * smoothstep(0.48, 0.84, sideFleckNoise) * 0.34;
            float walkerFallMask = max(topMask, max(edgeFrost, sideDust)) * chFallCoat;

            // Layer A: Lower-hull plowing snow/skirts/bumpers + subtle scattered upward flecks.
            float sBandNoise = (fbm3D(chLocal * 5.2) - 0.5) * 0.16;
            float lowerBand = (chSnowH > 1.20)
                ? (1.0 - smoothstep(chSnowH - 0.24, chSnowH + 0.08, chLocal.y + sBandNoise))
                : 0.0;
            float skirtBoost = 1.0 - smoothstep(1.22, 1.56, chLocal.y);
            float endBoost = smoothstep(0.95, 1.65, abs(chLocal.z));
            float leadBiasCh = smoothstep(-0.35, 0.85, -chNorm.z * chTravelSign);
            float plowWrap = mix(0.55, 1.0, max(leadBiasCh, max(skirtBoost * 0.72, endBoost * 0.65)));
            float clumpyLower = smoothstep(0.24, 0.74, fbm3D(chLocal * 9.5) / 0.875 * 0.65 + noise3D(chLocal * 24.0) * 0.35);
            float hullLowerSnow = lowerBand * plowWrap * (0.34 + 0.66 * clumpyLower) * mix(0.85, 1.0, skirtBoost);

            float fleckZone = smoothstep(1.24, 1.48, chLocal.y) * (1.0 - smoothstep(1.75, 2.22, chLocal.y));
            float fleckN = fbm3D(chLocal * 12.0) / 0.875 * 0.45 + noise3D(chLocal * 36.0) * 0.55;
            float fleckMask = fleckZone * smoothstep(0.58, 0.86, fleckN) * mix(0.45, 0.90, max(endBoost, leadBiasCh * 0.8)) * 0.72;
            float walkerSplashMask = chSplash * clamp(max(hullLowerSnow, fleckMask), 0.0, 0.90);

            float wetChSuppress = 1.0 - smoothstep(0.22, 0.78, effectiveWetness);
            modelSnowMask = clamp(max(walkerFallMask, walkerSplashMask) * wetChSuppress, 0.0, 0.94);
        }
        if (modelSnowMask > 0.01) {
            vec3 modelSnowCol = mix(vec3(0.92, 0.95, 0.98), vec3(0.72, 0.76, 0.82), scene.snowParams.y);
            baseAlbedo = mix(baseAlbedo, modelSnowCol, modelSnowMask);
            float snowRough = mix(0.88, 0.48, scene.snowParams.y);
            pbrRoughness = mix(pbrRoughness, snowRough, modelSnowMask);
            tireRoughness = mix(tireRoughness, snowRough, modelSnowMask);
            pbrMetallic = mix(pbrMetallic, 0.0, modelSnowMask);
        }
    }
#endif

#if ENABLE_VEHICLE
    // Phase 1 impact paint scuff, bare-metal exposure, and crevice darkening on ALL dented body panels (trim=0u & paint=1u)
    if (inDamageScuff > 0.02 && pc.emissiveColor.w > 0.5 && (pc.flags.z == 0u || pc.flags.z == 1u)) {
        float scratchN = valueNoise2D(inLocalPos.xz * 24.0 + inLocalPos.y * 17.0);
        float scratchLines = smoothstep(0.32, 0.80, valueNoise2D(vec2(inLocalPos.z * 54.0, inLocalPos.y * 15.0 + inLocalPos.x * 13.0)));
        float scuffMask = clamp(inDamageScuff * (0.58 + 0.52 * scratchN + 0.42 * scratchLines), 0.0, 0.94);
        vec3 bareMetalCol = mix(vec3(0.11, 0.12, 0.13), vec3(0.34, 0.36, 0.39), scratchLines);
        float creviceAO = 1.0 - smoothstep(0.12, 0.85, inDamageScuff) * 0.58;
        baseAlbedo = mix(baseAlbedo * creviceAO, bareMetalCol, scuffMask * 0.82);
        pbrRoughness = mix(pbrRoughness, 0.52, scuffMask * 0.72);
        pbrMetallic = mix(pbrMetallic, 0.58, scuffMask * 0.75);
    }
#endif

    float ndotl = max(dot(shadingNormal, lightDir), 0.0);

    // Linear-space hemisphere ambient (bright cool snow bounce lifts both terrain snow & roof/bonnet snow equally)
    float hemi = clamp(shadingNormal.y * 0.5 + 0.5, 0.0, 1.0);
    bool isTrackedBeltShade = (pc.emissiveColor.w > 0.5) && (scene.trackUvScroll.z > 0.10) && ((pc.flags.w & 0x30000000u) != 0u);
    float snowSurfaceMask = max(terrainSnowMask, modelSnowMask);
    float snowAmbientFill = max(
        snowSurfaceMask,
        smoothstep(0.01, 0.08, scene.snowParams.x) * (isTrackedBeltShade ? mix(0.18, 0.38, mudMask) : 0.60)
    );
    vec3 groundAmbient = mix(vec3(0.09, 0.08, 0.06), vec3(0.21, 0.24, 0.29), snowAmbientFill);
    vec3 skyAmbient = mix(vec3(0.11, 0.13, 0.16), vec3(0.25, 0.29, 0.35), snowSurfaceMask);
    vec3 ambient = mix(groundAmbient, skyAmbient, hemi);
    float snowWrap = snowSurfaceMask * (1.0 - terrainSnowWet * 0.45) * 0.14 * max(0.0, (dot(shadingNormal, lightDir) + 0.45) / 1.45);
    float effSlopeFactor = mix(slopeFactor, 1.0, snowSurfaceMask * 0.82);

    vec3 sunColor = vec3(0.95, 0.92, 0.86);
    float lightOcclusion = clamp(mudMask * 1.15, 0.0, 0.94);
    vec3 tintedEmissive = mix(pc.emissiveColor.rgb, pc.emissiveColor.rgb * vec3(0.75, 0.55, 0.35), lightOcclusion * 0.6);
    vec3 emissiveContrib = isEmissiveLit ? (tintedEmissive * (1.0 - lightOcclusion)) : pc.emissiveColor.rgb;
    float diffuseMetalAtten = (pc.emissiveColor.w > 0.5 && pc.flags.z != 3u) ? (1.0 - pbrMetallic * 0.82) : 1.0;
    vec3 lit = baseAlbedo * diffuseMetalAtten * (ambient + sunColor * (0.90 * ndotl * shadow + snowWrap * mix(0.35, 1.0, shadow))) * effSlopeFactor + emissiveContrib;
#if ENABLE_TERRAIN
    if (terrainSnowMask > 0.01) {
        vec3 Vs = normalize(scene.cameraPos.xyz - inWorldPos);
        vec3 Hs = normalize(lightDir + Vs);
        float NdotHs = max(dot(shadingNormal, Hs), 0.0);
        float snowGloss = clamp(terrainSnowWet * 0.65 + terrainSnowCompacted * 0.35, 0.0, 1.0);
        float snowSpecPow = mix(10.0, 42.0, snowGloss);
        float snowSpecStr = mix(0.035, 0.16, snowGloss) * terrainSnowMask;
        lit += sunColor * (pow(NdotHs, snowSpecPow) * snowSpecStr * ndotl * shadow);
    } else if (terrainMudSlipGloss > 0.01) {
        vec3 Vm = normalize(scene.cameraPos.xyz - inWorldPos);
        vec3 Hm = normalize(lightDir + Vm);
        float NdotHm = max(dot(shadingNormal, Hm), 0.0);
        lit += sunColor * (pow(NdotHm, 28.0) * 0.14 * terrainMudSlipGloss * ndotl * shadow);
    }
#endif

#if ENABLE_PROPS
    if (pc.flags.z == 10u) {
        // Wet fractured ice Fresnel sky reflection + crisp sun specular glint + subtle subsurface edge lift
        vec3 Vi = normalize(scene.cameraPos.xyz - inWorldPos);
        vec3 Hi = normalize(lightDir + Vi);
        float NdotVi = max(dot(shadingNormal, Vi), 0.0);
        float NdotHi = max(dot(shadingNormal, Hi), 0.0);
        float iceFresnel = 0.04 + 0.96 * pow(1.0 - NdotVi, 4.0);
        vec3 iceSkyRefl = mix(vec3(0.32, 0.46, 0.58), vec3(0.70, 0.82, 0.92), clamp(shadingNormal.y * 0.5 + 0.5, 0.0, 1.0));
        float sunGlint = pow(NdotHi, 96.0) * shadow * 0.85;
        float rimScatter = (1.0 - abs(geomNormal.y)) * (0.14 + 0.16 * max(dot(Vi, -lightDir), 0.0));
        lit = mix(lit, iceSkyRefl, iceFresnel * 0.52)
            + vec3(0.45, 0.72, 0.88) * rimScatter * (0.45 + 0.55 * shadow)
            + sunColor * sunGlint;
    }
#endif

#if ENABLE_VEHICLE
    if (pc.flags.z == 4u || (pc.emissiveColor.w > 0.5 && pc.flags.z == 0u && (effectiveWetness > 0.01 || pbrMetallic > 0.15 || hasMrTex || hasNormTex))) {
        // Tire lugs, wet plastics, and PBR metallic/trim/checker-plate/light-lens specular & env reflections
        vec3 V = normalize(scene.cameraPos.xyz - inWorldPos);
        vec3 H = normalize(lightDir + V);
        float NdotV = max(dot(shadingNormal, V), 0.0);
        float NdotH = max(dot(shadingNormal, H), 0.0);
        float specSuppress = clamp(max(mudMask, modelSnowMask * 0.97), 0.0, 0.98);
        if (pc.flags.z == 4u) {
            float baseSpecPow = mix(12.0, 28.0, clamp((0.92 - tireRoughness) / 0.14, 0.0, 1.0));
            float specPow = mix(baseSpecPow, 72.0, effectiveWetness);
            float specStrength = mix(0.045, 0.22, effectiveWetness) * (1.0 - modelSnowMask * 0.85);
            lit += sunColor * (pow(NdotH, specPow) * specStrength * ndotl * shadow);
        } else {
            vec3 F0 = mix(vec3(0.04), baseAlbedo, pbrMetallic);
            vec3 F = F0 + (1.0 - F0) * pow(1.0 - NdotV, 5.0);
            float maxMip = float(max(textureQueryLevels(envCubemapSampler) - 1, 0));
            float envRough = isTrackedBeltShade ? max(pbrRoughness, 0.72) : pbrRoughness;
            float mipLevel = clamp(envRough * maxMip * 1.15, 0.0, maxMip);
            vec3 R = reflect(-V, shadingNormal);
            vec3 envCol = textureLod(envCubemapSampler, normalize(R), mipLevel).rgb;
            float specPow = mix(16.0, 180.0, clamp(1.0 - envRough, 0.0, 1.0));
            float specStrength = mix(0.10, 0.75, clamp(1.0 - envRough, 0.0, 1.0)) * (1.0 - specSuppress * 0.85);
            vec3 metalEnvWeight = F * mix(0.35, 1.0, pbrMetallic) * mix(0.45, 1.0, shadow) * (1.0 - specSuppress * 0.88);
            if (isTrackedBeltShade) {
                // Prevent downward/rear-facing forged track steel from mirroring bright white snowfield (and shadow=1 backfaces)
                // as a static pinned white coating while links scroll underneath.
                metalEnvWeight *= 0.16 * mix(0.40, 1.0, hemi);
            }
            lit = lit * (1.0 - metalEnvWeight * 0.35) + envCol * metalEnvWeight * mix(1.0, 0.35, effectiveWetness)
                + sunColor * F * (pow(NdotH, specPow) * specStrength * ndotl * shadow);
        }
    }
#endif

#if ENABLE_SSR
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
        roughness = mix(roughness, mix(0.88, 0.48, scene.snowParams.y), modelSnowMask);

        vec3 N = normalize(shadingNormal);
        vec3 toCam = scene.cameraPos.xyz - inWorldPos;
        float camDist = length(toCam);
        vec3 V = toCam / max(camDist, 1.0e-5);
        float NdotV = max(dot(N, V), 0.0);
        vec3 R = reflect(-V, N);
        float snowAndMudSuppress = clamp(max(mudMask, modelSnowMask * 0.97), 0.0, 0.98);

        // 360° dynamic reflection cubemap (mip level driven by material roughness)
        float maxMip = float(max(textureQueryLevels(envCubemapSampler) - 1, 0));
        float mipLevel = clamp(roughness * maxMip * 1.15, 0.0, maxMip);
        vec3 envCol = textureLod(envCubemapSampler, normalize(R), mipLevel).rgb;
        envCol += sunColor * (pow(max(dot(R, lightDir), 0.0), 16.0) * 0.18 * mix(0.35, 1.0, shadow));

        // Screen-Space Reflection ray marching in view space.
        // Skip raymarching on matte/muddy/snow-covered/rusty/distant pixels where cubemap mip already dominates.
        vec3 ssrCol = envCol;
        float ssrWeight = 0.0;
        bool ssrEligible = (roughness <= 0.62) &&
                           (snowAndMudSuppress <= 0.72) &&
                           (camDist <= 22.0) &&
                           !(isWhiteWheel && rimRustMask > 0.55);
        if (ssrEligible) {
            vec3 rayOriginVS = (scene.view * vec4(inWorldPos, 1.0)).xyz;
            vec3 rayDirVS = normalize((scene.view * vec4(R, 0.0)).xyz);
            float dirFade = smoothstep(0.10, -0.25, rayDirVS.z);

            if (dirFade > 0.01) {
                // Analytical scalar projection/unprojection (scene.proj is diagonal Vulkan perspective)
                float p00 = scene.proj[0][0];
                float p11 = scene.proj[1][1];
                float p22 = scene.proj[2][2];
                float p23 = scene.proj[2][3];
                float p32 = scene.proj[3][2];

                // Interleaved gradient noise jitter to eliminate ray-march banding
                float ign = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
                const int kSteps = 20;
                const float maxDist = 16.0;
                const float stepSize = maxDist / float(kSteps);
                float thickness = max(0.42, stepSize * 1.65);

                float prevT = 0.05;
                float t = stepSize * (0.35 + 0.65 * ign);
                bool hit = false;
                vec2 hitUV = vec2(0.0);
                float hitT = maxDist;

                for (int i = 0; i < kSteps; ++i) {
                    vec3 sampleVS = rayOriginVS + rayDirVS * t;
                    float clipW = sampleVS.z * p23;
                    if (clipW <= 1.0e-4) {
                        break;
                    }
                    float invW = 1.0 / clipW;
                    vec2 uv = vec2(sampleVS.x * p00, sampleVS.y * p11) * (0.5 * invW) + 0.5;
                    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
                        break;
                    }
                    float rawDepth = texture(sceneDepthSampler, uv).r;
                    if (rawDepth < 0.9999) {
                        float sceneZ = p32 / (p23 * rawDepth - p22);
                        float depthDiff = sceneZ - sampleVS.z;
                        if (depthDiff > 0.0 && depthDiff < thickness) {
                            // 4-step binary search refinement (1/16 step precision)
                            float lo = prevT;
                            float hi = t;
                            for (int b = 0; b < 4; ++b) {
                                float mid = 0.5 * (lo + hi);
                                vec3 midVS = rayOriginVS + rayDirVS * mid;
                                float midInvW = 1.0 / max(midVS.z * p23, 1.0e-4);
                                vec2 midUV = vec2(midVS.x * p00, midVS.y * p11) * (0.5 * midInvW) + 0.5;
                                float midDepth = texture(sceneDepthSampler, clamp(midUV, 0.0, 1.0)).r;
                                float midSceneZ = p32 / (p23 * midDepth - p22);
                                if (midSceneZ - midVS.z > 0.0) {
                                    hi = mid;
                                } else {
                                    lo = mid;
                                }
                            }
                            float finalT = 0.5 * (lo + hi);
                            vec3 finalVS = rayOriginVS + rayDirVS * finalT;
                            float finalInvW = 1.0 / max(finalVS.z * p23, 1.0e-4);
                            hitUV = vec2(finalVS.x * p00, finalVS.y * p11) * (0.5 * finalInvW) + 0.5;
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

                    vec3 c0 = texture(sceneColorSampler, hitUV).rgb;
                    if (roughness < 0.08) {
                        ssrCol = c0;
                    } else {
                        // Compact 5-tap roughness blur
                        float blurRad = roughness * 0.0085 * (0.4 + 0.6 * (hitT / maxDist));
                        vec3 c1 = texture(sceneColorSampler, clamp(hitUV + vec2( blurRad, 0.0), 0.001, 0.999)).rgb;
                        vec3 c2 = texture(sceneColorSampler, clamp(hitUV + vec2(-blurRad, 0.0), 0.001, 0.999)).rgb;
                        vec3 c3 = texture(sceneColorSampler, clamp(hitUV + vec2(0.0,  blurRad), 0.001, 0.999)).rgb;
                        vec3 c4 = texture(sceneColorSampler, clamp(hitUV + vec2(0.0, -blurRad), 0.001, 0.999)).rgb;
                        ssrCol = (c0 * 2.0 + c1 + c2 + c3 + c4) / 6.0;
                    }
                }
            }
        }

        vec3 finalEnv = mix(envCol, ssrCol, ssrWeight);
        vec3 H = normalize(lightDir + V);
        float NdotH = max(dot(N, H), 0.0);
        if (isWhiteWheel) {
            // Dielectric semi-gloss Limestone white steel paint + matte rust suppression
            float paintMask = (1.0 - rimRustMask) * (1.0 - rimBoltMask * 0.55) * (1.0 - snowAndMudSuppress * 0.90);
            float fresnel = 0.04 + 0.96 * pow(1.0 - NdotV, 5.0);
            float envWeight = min(0.16, fresnel * 0.45) * paintMask * mix(0.45, 1.0, shadow);
            float specPaint = pow(NdotH, 32.0) * 0.18 * paintMask;
            float specBolt = pow(NdotH, 48.0) * 0.22 * rimBoltMask * (1.0 - rimRustMask) * (1.0 - snowAndMudSuppress * 0.90);
            vec3 sunSpec = sunColor * ((specPaint + specBolt) * ndotl * shadow);
            lit = lit * (1.0 - envWeight * 0.35) + finalEnv * envWeight * mix(1.0, 0.28, effectiveWetness) + sunSpec;
        } else if (isGlass) {
            // Tinted reflective automotive glass: crisp SSR + high grazing Fresnel + sharp GGX sun glint
            float fresnel = 0.06 + 0.94 * pow(1.0 - NdotV, 5.0);
            float envWeight = clamp(0.18 + fresnel * 0.72, 0.18, 0.82) * mix(0.55, 1.0, shadow) * (1.0 - snowAndMudSuppress * 0.92);
            float specGlass = pow(NdotH, 420.0) * 1.65 * (1.0 - snowAndMudSuppress * 0.92);
            vec3 sunSpec = sunColor * (specGlass * ndotl * shadow);
            lit = lit * (1.0 - envWeight * 0.85) + finalEnv * envWeight + sunSpec;
        } else {
            // Body paint + bare metallic hardware (hinges, rivets, badges) + matte panel seams + snow cover matte damping
            vec3 F0 = mix(vec3(0.04), baseAlbedo, pbrMetallic);
            vec3 fresnel = F0 + (1.0 - F0) * pow(1.0 - NdotV, 5.0);
            float seamMatte = smoothstep(0.58, 0.88, roughness) * (1.0 - effectiveWetness);
            vec3 envWeight = mix(min(vec3(0.32), fresnel * (0.95 - 0.35 * roughness)), fresnel, pbrMetallic);
            envWeight *= (1.0 - seamMatte * 0.85) * mix(0.45, 1.0, shadow);
            envWeight *= mix(1.0, 0.28, effectiveWetness) * (1.0 - snowAndMudSuppress * 0.92);

            // Dual-lobe directional sun specular (matte-damped in panel seams & snow cover)
            float specBase = pow(NdotH, mix(48.0, 96.0, pbrMetallic)) * mix(0.22, 0.58, pbrMetallic);
            float specCoat = pow(NdotH, mix(180.0, 320.0, effectiveWetness)) * mix(0.48, 0.72, effectiveWetness);
            vec3 specTint = mix(vec3(1.0), baseAlbedo, pbrMetallic);
            vec3 sunSpec = sunColor * specTint * ((specBase + specCoat) * ndotl * shadow) * (1.0 - seamMatte * 0.85) * (1.0 - snowAndMudSuppress * 0.88);

            lit = lit * (1.0 - envWeight * 0.50) + finalEnv * envWeight + sunSpec;
        }
    }
#endif

    outColor = vec4(lit, inBaseColor.a);
}
