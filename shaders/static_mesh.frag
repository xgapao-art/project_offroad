#version 450

layout(location = 0) in vec3 inNormal;
layout(location = 1) in vec4 inBaseColor;
layout(location = 2) in vec4 inShadowCoord;
layout(location = 3) in vec3 inWorldPos;

layout(set = 0, binding = 0) uniform sampler2DShadow shadowMap;
layout(set = 0, binding = 2) uniform sampler2D trackMask;

layout(push_constant) uniform PushConstants {
    mat4 model;
    vec4 baseColor;
    uvec4 flags;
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
    float bias = max(0.0012 * (1.0 - ndotl), 0.00025);
    vec2 texelSize = 1.0 / vec2(textureSize(shadowMap, 0));

    float sum = 0.0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            sum += texture(shadowMap, vec3(uv + vec2(dx, dy) * texelSize, proj.z - bias));
        }
    }
    return sum / 9.0;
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
                   * (1.0 - trackVegSuppress * 0.96);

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
                    * (1.0 - trackVegSuppress * 0.98);

    vec3 grassGreen = vec3(0.135, 0.188, 0.068);
    vec3 grassDry   = vec3(0.215, 0.200, 0.092);
    vec3 grassCol = mix(grassGreen, grassDry, smoothstep(0.35, 0.78, medium));
    ground = mix(ground, grassCol, grassMask * 0.80);

    // Shallow groove directional relief & compaction/slip shading
    vec2 trackGradXZ = vec2(0.0);
    float trackReliefFade = 1.0 - smoothstep(0.22, 0.75, footprint);
    if (trackDepth > 0.001) {
        // Estimate track mask gradient in world XZ to tilt normals into a shallow concave groove
        vec2 trackTexel = 1.0 / vec2(textureSize(trackMask, 0));
        vec2 uvStep = max(trackTexel * 1.5, vec2(footprint * 0.25 / 200.0));
        vec2 sL = texture(trackMask, trackUV - vec2(uvStep.x, 0.0)).rg;
        vec2 sR = texture(trackMask, trackUV + vec2(uvStep.x, 0.0)).rg;
        vec2 sT = texture(trackMask, trackUV - vec2(uvStep.y, 0.0).yx).rg;
        vec2 sB = texture(trackMask, trackUV + vec2(uvStep.y, 0.0).yx).rg;
        float dL = max(smoothstep(0.02, 0.72, sL.r), smoothstep(0.03, 0.75, sL.g) * 0.85);
        float dR = max(smoothstep(0.02, 0.72, sR.r), smoothstep(0.03, 0.75, sR.g) * 0.85);
        float dT = max(smoothstep(0.02, 0.72, sT.r), smoothstep(0.03, 0.75, sT.g) * 0.85);
        float dB = max(smoothstep(0.02, 0.72, sB.r), smoothstep(0.03, 0.75, sB.g) * 0.85);
        float worldStep = max(uvStep.x * 200.0, 1e-3);
        vec2 depthGrad = vec2(dR - dL, dB - dT) / (2.0 * worldStep);
        // Negative because deeper groove corresponds to lower surface height
        trackGradXZ = -depthGrad * (kTrackGrooveDepth * 0.08 * trackReliefFade * (1.0 - stoneCoverage * 0.70));

        // Preserve recognizable stones while darkening/desaturating compacted soil
        float trackSoilMask = 1.0 - stoneCoverage * 0.55;
        float lum = dot(ground, vec3(0.299, 0.587, 0.114));
        vec3 compactedSoil = mix(ground, vec3(lum), trackCompaction * kTrackCompactionDesat)
                           * vec3(0.64, 0.61, 0.58);
        ground = mix(ground, compactedSoil, trackCompaction * kTrackCompactionDarken * trackSoilMask);

        // Subtle brighter disturbed shoulders + darker inner trough
        float edgeShoulder = smoothstep(0.04, 0.32, trackDepth) * (1.0 - smoothstep(0.40, 0.82, trackDepth));
        float centerTrough = smoothstep(0.30, 0.86, trackDepth);
        ground *= (1.0 + edgeShoulder * kTrackShoulderLift * trackReliefFade * trackSoilMask);
        ground *= (1.0 - centerTrough * kTrackTroughAO * trackSoilMask);

        // Darker scuffed appearance for G-channel slip/skid marks
        vec3 skidSoil = mix(ground, vec3(lum * 0.82), 0.35) * vec3(0.46, 0.43, 0.40);
        ground = mix(ground, skidSoil, trackSlip * kTrackSlipDarken * trackSoilMask);
    }

    // --- Stage 3: Material-specific tangent-plane normal perturbation ---
    // Preserve soil micro-relief inside tire tracks so compacted soil retains granular texture
    float soilReliefAtten = (1.0 - mossMask * 0.65)
                          * (1.0 - grassMask * 0.80)
                          * (1.0 - stoneCoverage * 0.75);
    vec2 soilGradXZ = (medGradXZ * (0.14 * medFade)
                    + fineGradXZ * (0.045 * fineWeight)
                    + microGradXZ * (0.015 * microWeight)) * soilReliefAtten;

    vec2 mossGradXZ = (rot2T * (rot1T * vegMicroN.yz)) * (0.035 * mossMask * fineWeight);
    vec2 totalGradXZ = soilGradXZ + gravelGradXZ + mossGradXZ + trackGradXZ;

    vec3 gradWorld = vec3(totalGradXZ.x, 0.0, totalGradXZ.y);
    vec3 tangentGrad = gradWorld - geomNormal * dot(geomNormal, gradWorld);
    outShadingNormal = normalize(geomNormal - tangentGrad);
    outAlbedo = ground;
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

    vec3 baseAlbedo = inBaseColor.rgb;
    vec3 shadingNormal = geomNormal;
    if (pc.flags.y != 0u) {
        evaluateProceduralTerrainMaterial(inWorldPos.xz, geomNormal, baseAlbedo, shadingNormal);
    }

    float ndotl = max(dot(shadingNormal, lightDir), 0.0);

    // Linear-space hemisphere ambient (warm ground bounce + cool sky fill)
    float hemi = clamp(shadingNormal.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 groundAmbient = vec3(0.09, 0.08, 0.06);
    vec3 skyAmbient = vec3(0.11, 0.13, 0.16);
    vec3 ambient = mix(groundAmbient, skyAmbient, hemi);

    vec3 sunColor = vec3(0.95, 0.92, 0.86);
    vec3 lit = baseAlbedo * (ambient + sunColor * (0.90 * ndotl * shadow)) * slopeFactor;
    outColor = vec4(lit, inBaseColor.a);
}
