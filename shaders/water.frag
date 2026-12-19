#version 450

layout(location = 0) in vec3 inWorldPos;
layout(location = 1) in float inTerrainY;
layout(location = 2) in vec2 inWaveUV;
layout(location = 3) in float inWaveH;
layout(location = 4) in vec4 inShadowCoord;

layout(set = 0, binding = 0) uniform sampler2DShadow shadowMap;
layout(set = 0, binding = 2) uniform sampler2D waterWaveMap;
layout(set = 0, binding = 3) uniform WaterBubbleRings {
    vec4 rings[24]; // x = posX, y = posZ, z = spawnTimeSec, w = bubbleRadiusM
} bubbleRings;
layout(set = 0, binding = 4) uniform sampler2D iceStateMap;
layout(set = 0, binding = 5) uniform sampler2D snowMaskMap;
layout(set = 0, binding = 6) uniform sampler2D trackMask;
layout(set = 0, binding = 7) uniform sampler2D trackProfileMask;
layout(set = 0, binding = 8) uniform sampler2DArray treadHeightMaps;

layout(push_constant) uniform WaterPushConstants {
    vec4 waterParams;   // x = water_level_y, y = world_min_x, z = world_min_z, w = inv_world_size_x
    vec4 domainAndTime; // x = inv_world_size_z, y = time_sec, z = foam_scale, w = bubble_clock_sec
    vec4 cameraPos;     // xyz = camera world pos
    vec4 sunDir;           // xyz = normalized sun dir
    vec4 windParams;       // x = wind_dir_x, y = wind_dir_z, z = wind_speed_mps, w = unused
    vec4 windRippleOffset; // xy = integrated 2D ripple phase offset, zw = unused
} pc;

layout(location = 0) out vec4 outColor;

float hash21(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

vec2 hash22(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
}

float valueNoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float fbmNoise(vec2 p) {
    float v = 0.0;
    float amp = 0.5;
    mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
    for (int i = 0; i < 3; ++i) {
        v += amp * valueNoise(p);
        p = rot * p * 2.03 + vec2(17.1, 31.7);
        amp *= 0.5;
    }
    return v;
}

// Cellular bubble distance: returns (minDist, cellEdge)
float voronoiBubble(vec2 p) {
    vec2 n = floor(p);
    vec2 f = fract(p);
    float d1 = 8.0;
    float d2 = 8.0;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            vec2 g = vec2(float(i), float(j));
            vec2 o = hash22(n + g);
            vec2 r = g + o - f;
            float d = dot(r, r);
            if (d < d1) {
                d2 = d1;
                d1 = d;
            } else if (d < d2) {
                d2 = d;
            }
        }
    }
    float dist1 = sqrt(d1);
    float dist2 = sqrt(d2);
    // Lacy cell walls + perforated bubble interiors
    float cellWall = 1.0 - smoothstep(0.02, 0.22, dist2 - dist1);
    float bubbleSpot = 1.0 - smoothstep(0.18, 0.44, dist1);
    return clamp(max(cellWall * 0.85, bubbleSpot * 0.65), 0.0, 1.0);
}

float foamPattern(vec2 worldXZ, float t) {
    // Non-aligned 2D rotation matrices (~37 deg and ~73 deg) to break any grid periodicity
    const mat2 rot37 = mat2(0.7986, -0.6018, 0.6018, 0.7986);
    const mat2 rot73 = mat2(0.2924, -0.9563, 0.9563, 0.2924);

    // Large irregular wisps (low-frequency FBM) + two-scale domain warp
    vec2 pMacro = worldXZ * 1.0 + vec2(t * 0.03, -t * 0.025);
    float fbmMacro = fbmNoise(pMacro);
    vec2 warp1 = vec2(
        fbmNoise(rot37 * (worldXZ * 1.37) + vec2(4.2, 1.7) + t * 0.02),
        fbmNoise(rot73 * (worldXZ * 1.37) + vec2(8.9, 5.3) - t * 0.02)
    ) - 0.5;
    vec2 warp2 = vec2(
        valueNoise(rot73 * (worldXZ * 3.13) + vec2(12.4, 3.1)),
        valueNoise(rot37 * (worldXZ * 3.13) + vec2(2.7, 19.8))
    ) - 0.5;

    vec2 warpedCoarse = rot37 * (worldXZ * 2.17) + warp1 * 1.35 + warp2 * 0.35;
    vec2 warpedFine   = rot73 * (worldXZ * 4.63) + warp1 * 1.85 + warp2 * 0.60 - vec2(t * 0.04);

    float bubblesCoarse = voronoiBubble(warpedCoarse * 2.4);
    float bubblesFine   = voronoiBubble(warpedFine * 2.7);
    float microGrain    = valueNoise(rot37 * (worldXZ * 23.7) + warp2 * 2.5);

    float bubbleMix = mix(bubblesCoarse, bubblesFine, 0.45);
    return clamp(fbmMacro * 0.48 + bubbleMix * 0.38 + microGrain * 0.14, 0.0, 1.0);
}

float windRippleHeight(vec2 worldXZ, vec2 wDir, vec2 rippleOffset) {
    // Three directional octaves rotated +/-11 to +/-21 deg relative to wind direction
    vec2 d1 = vec2(wDir.x * 0.9511 - wDir.y * (-0.3090), wDir.x * (-0.3090) + wDir.y * 0.9511); // -18 deg
    vec2 p1 = worldXZ - rippleOffset * 0.95;
    vec2 c1 = vec2(dot(p1, d1) * 5.2, dot(p1, vec2(-d1.y, d1.x)) * 2.1);

    vec2 d2 = vec2(wDir.x * 0.9336 - wDir.y * 0.3584, wDir.x * 0.3584 + wDir.y * 0.9336); // +21 deg
    vec2 p2 = worldXZ - rippleOffset * 1.15;
    vec2 c2 = vec2(dot(p2, d2) * 11.5, dot(p2, vec2(-d2.y, d2.x)) * 4.8);

    vec2 d3 = vec2(wDir.x * 0.9816 - wDir.y * (-0.1908), wDir.x * (-0.1908) + wDir.y * 0.9816); // -11 deg
    vec2 p3 = worldXZ - rippleOffset * 1.35;
    vec2 c3 = vec2(dot(p3, d3) * 24.0, dot(p3, vec2(-d3.y, d3.x)) * 11.0);

    return valueNoise(c1) * 0.55 + valueNoise(c2) * 0.30 + valueNoise(c3) * 0.15;
}

void computeTrackTangentTensorWater(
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

float evaluateBakedTreadImprintWater(
    vec2 worldXZ,
    vec2 trackUV,
    vec2 T,
    vec2 N,
    out vec2 outGradXZ
) {
    vec4 prof = texture(trackProfileMask, trackUV);
    int layer = clamp(int(floor(prof.r * 255.0 + 0.5)), 0, 2);
    float invCirc = (layer == 2)
        ? max(pc.windParams.w, 0.05)
        : ((layer == 1) ? (1.0 / 5.02655) : (1.0 / 2.44416));
    float widthM = max(prof.g > 0.05 ? prof.g : ((layer == 2) ? 0.350 : ((layer == 1) ? 0.580 : 0.260)), 0.18);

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

float evaluateLongitudinalScrapeWater(vec2 worldXZ, vec2 T, vec2 N, out vec2 outGradXZ) {
    float along = dot(worldXZ, T);
    float across = dot(worldXZ, N);
    float wander = (valueNoise(vec2(across * 6.5, along * 1.4)) - 0.5) * 0.22;
    float p1 = (across + wander) * 38.0;
    float p2 = (across - wander * 0.7) * 76.0 + 1.9;
    float streak = valueNoise(vec2(across * 24.0, along * 2.2));
    float g1 = sin(p1);
    float g2 = sin(p2);
    float groove = clamp(0.48 + 0.28 * g1 + 0.14 * g2 + 0.18 * (streak - 0.5), 0.0, 1.0);
    float derivN = cos(p1) * 0.28 * 38.0 * 0.011 + cos(p2) * 0.14 * 76.0 * 0.006;
    outGradXZ = N * clamp(derivN, -0.35, 0.35);
    return groove;
}

void applySnowAndTrackOnIce(
    vec2 worldXZ,
    float iceIntact,
    float snowDepthIce,
    float snowWetIce,
    inout vec3 iceAlbedo,
    out vec3 outSnowGradFlat
) {
    outSnowGradFlat = vec3(0.0);
    if (snowDepthIce <= 0.002) {
        return;
    }

    vec2 snowUV = clamp((worldXZ - vec2(-100.0)) / 200.0, 0.0, 1.0);
    vec3 snowCell = texture(snowMaskMap, snowUV).rgb;
    float cleared = snowCell.r;
    float compacted = snowCell.g;
    float bermNorm = snowCell.b;
    float effSnow = snowDepthIce * (1.0 - cleared) + bermNorm * 0.90;
    float snowCov = smoothstep(0.003, 0.028, effSnow) * smoothstep(0.45, 0.78, iceIntact);
    if (snowCov <= 0.001) {
        return;
    }

    vec3 snowCol = mix(vec3(0.91, 0.94, 0.98), vec3(0.67, 0.72, 0.78), snowWetIce);

    // Macro 3D swath & berm slopes from snowMaskMap
    if (snowCov > 0.05 && (cleared > 0.01 || bermNorm > 0.005)) {
        vec2 snowTexel = 1.0 / vec2(textureSize(snowMaskMap, 0));
        vec2 uvStep = snowTexel * 1.4;
        vec2 uvStepB = snowTexel * 2.4;
        float cL = texture(snowMaskMap, snowUV - vec2(uvStep.x, 0.0)).r;
        float cR = texture(snowMaskMap, snowUV + vec2(uvStep.x, 0.0)).r;
        float cT = texture(snowMaskMap, snowUV - vec2(0.0, uvStep.y)).r;
        float cB = texture(snowMaskMap, snowUV + vec2(0.0, uvStep.y)).r;
        float bL = texture(snowMaskMap, snowUV - vec2(uvStepB.x, 0.0)).b;
        float bR = texture(snowMaskMap, snowUV + vec2(uvStepB.x, 0.0)).b;
        float bT = texture(snowMaskMap, snowUV - vec2(0.0, uvStepB.y)).b;
        float bB = texture(snowMaskMap, snowUV + vec2(0.0, uvStepB.y)).b;
        float reliefD = min(snowDepthIce, 0.65) * 1.65;
        float wStep = max(uvStep.x * 200.0, 1.0e-3);
        float wStepB = max(uvStepB.x * 200.0, 1.0e-3);
        vec3 rGrad = vec3((-(cR - cL) * reliefD) / (2.0 * wStep), 0.0, (-(cB - cT) * reliefD) / (2.0 * wStep));
        vec3 bGrad = vec3(((bR - bL) * 0.90) / (2.0 * wStepB), 0.0, ((bB - bT) * 0.90) / (2.0 * wStepB));
        outSnowGradFlat = (rGrad + bGrad * 0.72) * snowCov;
    }

    // Crisp tire tracks & staggered mud-terrain tread imprints from high-res trackMask,
    // gated by snowMaskMap compaction so fresh snowfall (~3-6 cm) buries sharp tread stamps
    // while cleared leaves a soft macro furrow depression until filled in.
    float snowTrackPresence = smoothstep(0.06, 0.34, compacted)
                            * (1.0 - smoothstep(0.35, 0.85, max(0.0, snowDepthIce * (1.0 - cleared))));
    vec2 trackUV = (worldXZ - vec2(-100.0)) / 200.0;
    bool trackInBounds = all(greaterThanEqual(trackUV, vec2(0.0))) && all(lessThanEqual(trackUV, vec2(1.0)));
    if (snowTrackPresence > 0.01 && trackInBounds) {
        vec2 trackSample = texture(trackMask, trackUV).rg;
        float trackDepth = max(smoothstep(0.02, 0.78, trackSample.r), smoothstep(0.03, 0.80, trackSample.g) * 0.90);
        float crispTrack = smoothstep(0.08, 0.62, trackDepth) * snowTrackPresence * snowCov;
        if (crispTrack > 0.005) {
            float footprint = max(length(fwidth(worldXZ)), 1.0e-4);
            float trackReliefFade = 1.0 - smoothstep(0.25, 0.85, footprint);
            float treadFade = 1.0 - smoothstep(0.045, 0.22, footprint);
            vec2 trackTexel = 1.0 / vec2(textureSize(trackMask, 0));
            vec2 uvStep = max(trackTexel * 1.5, vec2(footprint * 0.25 / 200.0));

            vec2 sL = texture(trackMask, trackUV - vec2(uvStep.x, 0.0)).rg;
            vec2 sR = texture(trackMask, trackUV + vec2(uvStep.x, 0.0)).rg;
            vec2 sT = texture(trackMask, trackUV - vec2(0.0, uvStep.y)).rg;
            vec2 sB = texture(trackMask, trackUV + vec2(0.0, uvStep.y)).rg;
            float dL = max(smoothstep(0.02, 0.78, sL.r), smoothstep(0.03, 0.80, sL.g) * 0.90);
            float dR = max(smoothstep(0.02, 0.78, sR.r), smoothstep(0.03, 0.80, sR.g) * 0.90);
            float dT = max(smoothstep(0.02, 0.78, sT.r), smoothstep(0.03, 0.80, sT.g) * 0.90);
            float dB = max(smoothstep(0.02, 0.78, sB.r), smoothstep(0.03, 0.80, sB.g) * 0.90);

            float hL = -smoothstep(0.22, 0.92, dL) * 0.08 + smoothstep(0.02, 0.24, dL) * (1.0 - smoothstep(0.28, 0.62, dL)) * 0.025;
            float hR = -smoothstep(0.22, 0.92, dR) * 0.08 + smoothstep(0.02, 0.24, dR) * (1.0 - smoothstep(0.28, 0.62, dR)) * 0.025;
            float hT = -smoothstep(0.22, 0.92, dT) * 0.08 + smoothstep(0.02, 0.24, dT) * (1.0 - smoothstep(0.28, 0.62, dT)) * 0.025;
            float hB = -smoothstep(0.22, 0.92, dB) * 0.08 + smoothstep(0.02, 0.24, dB) * (1.0 - smoothstep(0.28, 0.62, dB)) * 0.025;
            float worldStep = max(uvStep.x * 200.0, 1.0e-3);
            vec2 furrowGrad = (vec2(hR - hL, hB - hT) / (2.0 * worldStep)) * (trackReliefFade * snowTrackPresence * snowCov);

            float trackSlip = smoothstep(0.03, 0.75, trackSample.g);
            float trackPrintBand = smoothstep(0.14, 0.58, max(smoothstep(0.02, 0.72, trackSample.r), trackSlip));
            float lugKeep = 1.0 - smoothstep(0.15, 0.55, trackSlip);
            float smearBand = smoothstep(0.22, 0.72, trackSlip);
            float treadBand = trackPrintBand * lugKeep;
            float smearBandActive = trackPrintBand * smearBand;
            float lugRecess = 0.0;
            float scrapeGroove = 0.5;
            if (trackPrintBand > 0.01 && treadFade > 0.01 && trackDepth > 0.05) {
                vec2 sLT = texture(trackMask, trackUV + vec2(-uvStep.x, -uvStep.y)).rg;
                vec2 sRT = texture(trackMask, trackUV + vec2( uvStep.x, -uvStep.y)).rg;
                vec2 sLB = texture(trackMask, trackUV + vec2(-uvStep.x,  uvStep.y)).rg;
                vec2 sRB = texture(trackMask, trackUV + vec2( uvStep.x,  uvStep.y)).rg;
                float dLT = max(smoothstep(0.02, 0.78, sLT.r), smoothstep(0.03, 0.80, sLT.g) * 0.90);
                float dRT = max(smoothstep(0.02, 0.78, sRT.r), smoothstep(0.03, 0.80, sRT.g) * 0.90);
                float dLB = max(smoothstep(0.02, 0.78, sLB.r), smoothstep(0.03, 0.80, sLB.g) * 0.90);
                float dRB = max(smoothstep(0.02, 0.78, sRB.r), smoothstep(0.03, 0.80, sRB.g) * 0.90);
                vec2 trackT, trackN;
                computeTrackTangentTensorWater(trackDepth, dL, dR, dT, dB, dLT, dRT, dLB, dRB, trackT, trackN);
                if (lugKeep > 0.01) {
                    vec2 tGrad = vec2(0.0);
                    lugRecess = evaluateBakedTreadImprintWater(worldXZ, trackUV, trackT, trackN, tGrad);
                    furrowGrad += tGrad * (0.28 * treadBand * treadFade * snowTrackPresence * snowCov);
                }
                if (smearBand > 0.01) {
                    vec2 sGrad = vec2(0.0);
                    scrapeGroove = evaluateLongitudinalScrapeWater(worldXZ, trackT, trackN, sGrad);
                    furrowGrad += sGrad * (0.22 * smearBandActive * treadFade * snowTrackPresence * snowCov);
                }
            }
            outSnowGradFlat += vec3(furrowGrad.x, 0.0, furrowGrad.y);

            float treadActive = crispTrack * treadBand * treadFade;
            float smearActive = crispTrack * smearBandActive * treadFade;
            vec3 snowPressedCol = mix(vec3(0.75, 0.81, 0.89), vec3(0.51, 0.57, 0.65), snowWetIce);
            vec3 snowRidgeCol   = mix(vec3(0.85, 0.90, 0.96), vec3(0.60, 0.66, 0.73), snowWetIce);
            vec3 snowPocketCol  = mix(vec3(0.56, 0.64, 0.75), vec3(0.37, 0.43, 0.51), snowWetIce);
            snowCol = mix(snowCol, snowPressedCol, crispTrack * 0.52);
            snowCol = mix(snowCol, mix(snowRidgeCol, snowPocketCol, lugRecess), treadActive * 0.76);
            vec3 snowSmearedCol = mix(snowPressedCol * 0.92, snowRidgeCol * 0.97, scrapeGroove);
            snowCol = mix(snowCol, snowSmearedCol, smearActive * 0.72);
        }
    }

    iceAlbedo = mix(iceAlbedo, snowCol, snowCov);
}

vec2 windRippleGradient(vec2 worldXZ, float depth) {
    float windSpeed = max(0.0, pc.windParams.z);
    if (windSpeed <= 0.001) {
        return vec2(0.0);
    }
    float dirLen = length(pc.windParams.xy);
    vec2 wDir = (dirLen > 1.0e-4) ? (pc.windParams.xy / dirLen) : vec2(1.0, 0.0);
    float shoreDamp = smoothstep(0.0, 0.12, depth);
    // Soft response curve and restrained amplitude so wind ripples stay subtle
    float windAmp = smoothstep(0.0, 3.8, windSpeed) * shoreDamp;
    if (windAmp <= 1.0e-4) {
        return vec2(0.0);
    }

    vec2 rippleOffset = pc.windRippleOffset.xy;
    const float eps = 0.015;
    float hC = windRippleHeight(worldXZ, wDir, rippleOffset);
    float hX = windRippleHeight(worldXZ + vec2(eps, 0.0), wDir, rippleOffset);
    float hZ = windRippleHeight(worldXZ + vec2(0.0, eps), wDir, rippleOffset);
    vec2 grad = vec2(hC - hX, hC - hZ) / eps;
    return grad * (0.020 * windAmp);
}

vec2 bubbleRippleGradient(vec2 worldXZ, float bubbleTime, float depth) {
    float shoreDamp = smoothstep(0.0, 0.08, depth);
    if (shoreDamp <= 1.0e-4) {
        return vec2(0.0);
    }
    vec2 totalGrad = vec2(0.0);
    for (int i = 0; i < 24; ++i) {
        vec4 ev = bubbleRings.rings[i];
        float rBubble = ev.w;
        if (rBubble <= 0.001) {
            continue;
        }
        float age = bubbleTime - ev.z;
        float sizeT = clamp((rBubble - 0.015) / (0.095 - 0.015), 0.0, 1.0);
        float maxLife = mix(0.50, 1.15, sizeT);
        if (age <= 0.0 || age >= maxLife) {
            continue;
        }
        float expSpeed = mix(0.32, 0.44, sizeT);
        float maxRadius = maxLife * expSpeed + 0.05;
        vec2 diff = worldXZ - ev.xy;
        float distSq = dot(diff, diff);
        if (distSq > maxRadius * maxRadius || distSq < 1.0e-7) {
            continue;
        }
        float dist = sqrt(distSq);
        float R = expSpeed * age;
        float dr = dist - R;
        float packetWidth = mix(0.020, 0.038, sizeT);
        float env = exp(-(dr * dr) / (2.0 * packetWidth * packetWidth));
        if (env < 0.01) {
            continue;
        }
        float k = mix(115.0, 75.0, sizeT); // 2-3 narrow capillary wavelets inside packet
        float phase = dr * k;
        float lifeEnv = sin(3.14159265 * clamp(age / maxLife, 0.0, 1.0));
        float amp = mix(0.022, 0.052, sizeT) * lifeEnv * shoreDamp;
        float dHdr = -env * cos(phase) * amp;
        totalGrad += (diff / dist) * dHdr;
    }
    return totalGrad;
}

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

void main() {
    float depth = max(0.0, pc.waterParams.x + inWaveH - inTerrainY);
    if (depth <= 0.001) {
        discard;
    }

    vec2 iceSample = texture(iceStateMap, inWaveUV).rg;
    float iceThickCm = iceSample.r * 25.0;
    float iceIntact = iceSample.g;
    float iceCover = smoothstep(0.004, 0.025, iceSample.r * 0.25) * iceIntact;
    float waveDamp = 1.0 - iceCover;
    float shoreAlpha = smoothstep(0.0, 0.06, depth);

    // Lagoon Ice mask & thickness factor evaluated up front so opaque ice skips open-water shading
    float iceMask = smoothstep(0.004, 0.025, iceSample.r * 0.25) * smoothstep(0.18, 0.48, iceIntact);
    float thickT = clamp((iceThickCm - 1.5) / 14.5, 0.0, 1.0);
    float iceAlpha = mix(0.68, 0.98, thickT) * shoreAlpha;

    vec3 lightDir = normalize(pc.sunDir.xyz);
    vec3 viewDir = normalize(pc.cameraPos.xyz - inWorldPos);
    vec3 halfVec = normalize(lightDir + viewDir);

    if (iceMask >= 0.999 && iceAlpha >= 0.97) {
        float frostNoise = fbmNoise(inWorldPos.xz * 1.65);
        float crackNoise = 1.0 - abs(valueNoise(inWorldPos.xz * 4.2 + vec2(frostNoise * 1.4)) * 2.0 - 1.0);
        float crackLine = smoothstep(0.86, 0.98, crackNoise);

        vec3 thinGlazeCol = vec3(0.45, 0.57, 0.66);
        vec3 thickIceCol = mix(vec3(0.72, 0.81, 0.88), vec3(0.89, 0.93, 0.96), frostNoise * 0.65 + 0.25);
        vec3 iceAlbedo = mix(thinGlazeCol, thickIceCol, thickT);
        iceAlbedo = mix(iceAlbedo, vec3(0.95, 0.97, 0.99), crackLine * (0.20 + 0.30 * thickT));

        vec3 snowGradFlat = vec3(0.0);
        applySnowAndTrackOnIce(inWorldPos.xz, iceIntact, pc.windRippleOffset.z, pc.windRippleOffset.w, iceAlbedo, snowGradFlat);

        vec3 flatUp = normalize(vec3((frostNoise - 0.5) * 0.06, 1.0, (crackNoise - 0.5) * 0.06) - snowGradFlat);
        float iceNdotL = max(dot(flatUp, lightDir), 0.0);
        float iceShadow = (iceNdotL > 0.0) ? computeShadowFactor(inShadowCoord, flatUp, lightDir) : 1.0;
        float iceSpec = pow(max(dot(flatUp, halfVec), 0.0), mix(96.0, 28.0, thickT)) * iceShadow * mix(0.55, 0.18, thickT);
        vec3 litIce = iceAlbedo * (vec3(0.28, 0.33, 0.38) + vec3(0.92, 0.90, 0.86) * (0.78 * iceNdotL * iceShadow))
                    + vec3(1.0, 0.98, 0.95) * iceSpec;

        outColor = vec4(litIce, iceAlpha);
        return;
    }

    vec2 texel = 1.0 / vec2(textureSize(waterWaveMap, 0));
    float worldStepX = 1.0 / max(pc.waterParams.w * float(textureSize(waterWaveMap, 0).x), 0.01);
    float worldStepZ = 1.0 / max(pc.domainAndTime.x * float(textureSize(waterWaveMap, 0).y), 0.01);

    float hL = texture(waterWaveMap, inWaveUV - vec2(texel.x, 0.0)).r;
    float hR = texture(waterWaveMap, inWaveUV + vec2(texel.x, 0.0)).r;
    float hB = texture(waterWaveMap, inWaveUV - vec2(0.0, texel.y)).r;
    float hT = texture(waterWaveMap, inWaveUV + vec2(0.0, texel.y)).r;

    float t = pc.domainAndTime.y;
    vec2 windGrad = vec2(0.0);
    vec2 bubbleGrad = vec2(0.0);
    if (waveDamp > 0.001) {
        windGrad = windRippleGradient(inWorldPos.xz, depth) * waveDamp;
        bubbleGrad = bubbleRippleGradient(inWorldPos.xz, pc.domainAndTime.w, depth) * waveDamp;
    }

    vec3 n = normalize(vec3(
        ((hL - hR) / (2.0 * worldStepX)) * waveDamp + windGrad.x + bubbleGrad.x,
        1.0,
        ((hB - hT) / (2.0 * worldStepZ)) * waveDamp + windGrad.y + bubbleGrad.y
    ));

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
    float spec = pow(max(dot(n, halfVec), 0.0), 72.0) * shadow * 0.65;

    vec3 litBody = waterBody * (vec3(0.14, 0.17, 0.18) + vec3(0.95, 0.92, 0.86) * (0.85 * ndotl * shadow));
    vec3 color = mix(litBody, skyReflect, fresnel * 0.72) + vec3(1.0, 0.96, 0.88) * spec;

    // Dynamic persistent foam only (zero static shoreline foam at rest)
    float simFoam = texture(waterWaveMap, inWaveUV).b;
    float baseFoam = clamp(simFoam * pc.domainAndTime.z, 0.0, 1.0);

    float foam = 0.0;
    vec3 foamColor = vec3(0.0);
    if (baseFoam > 0.015) {
        float patC = foamPattern(inWorldPos.xz, t);
        // Eroded smoothstep threshold: sparse bubble clusters at low baseFoam (0.15-0.35), denser in deep wading
        float threshLow = 0.52 - baseFoam * 0.42;
        float threshHigh = 0.72 - baseFoam * 0.32;
        float foamDensity = mix(0.55, 0.78, smoothstep(0.15, 0.60, baseFoam));
        foam = smoothstep(threshLow, threshHigh, patC) * smoothstep(0.015, 0.12, baseFoam) * foamDensity;

        // Gate 3x Voronoi/FBM normal perturbation to stronger wake foam (baseFoam > 0.10)
        vec3 nFoam = n;
        if (baseFoam > 0.10) {
            const float eps = 0.035;
            float patX = foamPattern(inWorldPos.xz + vec2(eps, 0.0), t);
            float patZ = foamPattern(inWorldPos.xz + vec2(0.0, eps), t);
            nFoam = normalize(n + vec3((patC - patX) * 2.2, 0.0, (patC - patZ) * 2.2));
        }
        float foamNdotL = max(dot(nFoam, lightDir), 0.0);
        vec3 foamAmbient = vec3(0.30, 0.36, 0.40);
        vec3 foamSun = vec3(0.95, 0.92, 0.85) * (foamNdotL * shadow * 0.72);
        foamColor = vec3(0.84, 0.87, 0.88) * (foamAmbient + foamSun);
    }

    color = mix(color, foamColor, foam);

    float alpha = clamp(mix(0.42, 0.90, max(absorb, fresnel * 0.6)) + foam * 0.28, 0.0, 0.96) * shoreAlpha;

    if (iceMask > 0.001) {
        float frostNoise = fbmNoise(inWorldPos.xz * 1.65);
        float crackNoise = 1.0 - abs(valueNoise(inWorldPos.xz * 4.2 + vec2(frostNoise * 1.4)) * 2.0 - 1.0);
        float crackLine = smoothstep(0.86, 0.98, crackNoise);

        vec3 thinGlazeCol = mix(waterBody * 1.35 + vec3(0.12, 0.18, 0.22), vec3(0.54, 0.68, 0.78), 0.55);
        vec3 thickIceCol = mix(vec3(0.72, 0.81, 0.88), vec3(0.89, 0.93, 0.96), frostNoise * 0.65 + 0.25);
        vec3 iceAlbedo = mix(thinGlazeCol, thickIceCol, thickT);
        iceAlbedo = mix(iceAlbedo, vec3(0.95, 0.97, 0.99), crackLine * (0.20 + 0.30 * thickT));

        // Crisp fractured edge rim around broken vehicle wakes (intact_mask 0.18..0.72)
        float edgeRim = smoothstep(0.18, 0.36, iceIntact) * (1.0 - smoothstep(0.45, 0.72, iceIntact));
        iceAlbedo = mix(iceAlbedo, vec3(0.92, 0.96, 0.99), edgeRim * 0.80);

        vec3 snowGradFlat = vec3(0.0);
        applySnowAndTrackOnIce(inWorldPos.xz, iceIntact, pc.windRippleOffset.z, pc.windRippleOffset.w, iceAlbedo, snowGradFlat);

        vec3 flatUp = normalize(vec3((frostNoise - 0.5) * 0.06, 1.0, (crackNoise - 0.5) * 0.06) - snowGradFlat);
        float iceNdotL = max(dot(flatUp, lightDir), 0.0);
        float iceShadow = (iceNdotL > 0.0)
            ? ((ndotl > 0.0) ? shadow : computeShadowFactor(inShadowCoord, flatUp, lightDir))
            : 1.0;
        float iceSpec = pow(max(dot(flatUp, halfVec), 0.0), mix(96.0, 28.0, thickT)) * iceShadow * mix(0.55, 0.18, thickT);
        vec3 litIce = iceAlbedo * (vec3(0.28, 0.33, 0.38) + vec3(0.92, 0.90, 0.86) * (0.78 * iceNdotL * iceShadow))
                    + vec3(1.0, 0.98, 0.95) * iceSpec;

        color = mix(color, litIce, iceMask);
        alpha = mix(alpha, iceAlpha, iceMask);
    }

    outColor = vec4(color, alpha);
}
