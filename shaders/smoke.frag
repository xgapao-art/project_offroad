#version 450

layout(location = 0) in vec2 fragCornerUV;
layout(location = 1) in vec4 fragColorAlpha;
layout(location = 2) in float fragSeed;

layout(location = 0) out vec4 outColor;

float hash21(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

float valueNoise2D(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float fbm3(vec2 p) {
    float sum = 0.0;
    float amp = 0.55;
    mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
    for (int i = 0; i < 3; ++i) {
        sum += amp * valueNoise2D(p);
        p = rot * p * 2.05 + vec2(17.3, 9.1);
        amp *= 0.50;
    }
    return sum;
}

void main() {
    float r = length(fragCornerUV);
    if (r >= 1.0) {
        discard;
    }

    if (fragSeed < 0.0) {
        // Underwater exhaust bubble: organic oblate ellipsoid with wobble, soft edge & gentle refraction glint
        float seedVal = abs(fragSeed) - 1.0;
        vec2 ellipUV = vec2(fragCornerUV.x * 0.86, fragCornerUV.y * 1.24);
        float wobble = (fbm3(fragCornerUV * 2.8 + vec2(seedVal * 19.3, seedVal * 41.7)) - 0.5) * 0.24;
        float d = length(ellipUV) + wobble;
        if (d >= 1.0) {
            discard;
        }
        float softEdge = 1.0 - smoothstep(0.42, 0.98, d);
        float fresnel = pow(smoothstep(0.15, 0.92, d), 1.8) * 0.48;
        float spec = (1.0 - smoothstep(0.05, 0.45, length(ellipUV - vec2(0.24, 0.28)))) * 0.42;
        float shallowBright = smoothstep(0.24, 0.85, dot(fragColorAlpha.rgb, vec3(0.30, 0.59, 0.11)));
        float bubbleAlpha = clamp(
            fragColorAlpha.a * softEdge * (0.28 + (fresnel + spec) * (0.22 + 0.78 * shallowBright)),
            0.0,
            1.0
        );
        if (bubbleAlpha <= 0.002) {
            discard;
        }
        vec3 highlightCol = mix(fragColorAlpha.rgb * 1.25, vec3(0.92, 0.97, 1.0), shallowBright);
        vec3 bubbleCol = mix(fragColorAlpha.rgb, highlightCol, clamp(fresnel * 0.40 + spec * 0.75, 0.0, 1.0));
        outColor = vec4(bubbleCol, bubbleAlpha);
        return;
    }

    bool isSnowPowder = (fragSeed >= 5.0);
    float seedBase = isSnowPowder ? (fragSeed - 10.0) : fragSeed;
    vec2 seedOffset = vec2(seedBase * 37.1, seedBase * 73.7);
    float coarse = fbm3(fragCornerUV * (isSnowPowder ? 2.65 : 2.25) + seedOffset);
    float detail = fbm3(fragCornerUV * (isSnowPowder ? 5.80 : 5.10) - seedOffset * 0.65);

    // Stronger irregular boundary breakup to avoid circular sprite silhouettes
    float coarseWarp = isSnowPowder ? 0.56 : 0.44;
    float detailWarp = isSnowPowder ? 0.28 : 0.20;
    float distortedR = r + (coarse - 0.5) * coarseWarp + (detail - 0.5) * detailWarp;
    float coreMask = 1.0 - smoothstep(0.06, 0.66, distortedR);
    float edgeMask = 1.0 - smoothstep(0.28, 0.96, distortedR);
    float squareFade = 1.0 - smoothstep(0.68, 0.98, max(abs(fragCornerUV.x), abs(fragCornerUV.y)));

    float innerBody = mix(edgeMask, 1.0, coreMask * (isSnowPowder ? 0.42 : 0.55));
    float density = clamp(innerBody * squareFade * (isSnowPowder ? (0.68 + 0.44 * detail - 0.14 * (1.0 - coarse)) : (0.78 + 0.36 * detail - 0.16 * (1.0 - coarse))), 0.0, 1.0);
    float alpha = clamp(fragColorAlpha.a * density, 0.0, 1.0);
    if (alpha <= 0.002) {
        discard;
    }

    // Dark dense diesel soot core transitioning to softer outer wisps; keep warm sand dust & snow powder luminous
    float topShade = clamp(fragCornerUV.y * 0.5 + 0.5, 0.0, 1.0);
    if (isSnowPowder) {
        vec3 powderShadowCore = fragColorAlpha.rgb * vec3(0.86, 0.90, 0.97);
        vec3 powderSunlitOuter = fragColorAlpha.rgb * (0.97 + 0.09 * topShade);
        float coreShadowMask = coreMask * (1.0 - topShade * 0.55);
        vec3 snowCol = mix(powderSunlitOuter, powderShadowCore, coreShadowMask);
        outColor = vec4(snowCol, alpha);
        return;
    }
    float isSandDust = smoothstep(0.55, 0.72, fragColorAlpha.r) *
                       smoothstep(0.10, 0.22, fragColorAlpha.r - fragColorAlpha.b);
    vec3 sootCore = fragColorAlpha.rgb * 0.58;
    vec3 sootOuter = fragColorAlpha.rgb * (1.12 + 0.18 * topShade) + vec3(0.025);
    vec3 sandCore = fragColorAlpha.rgb * 0.94;
    vec3 sandOuter = fragColorAlpha.rgb * (1.03 + 0.08 * topShade);
    vec3 coreColor = mix(sootCore, sandCore, isSandDust);
    vec3 outerColor = mix(sootOuter, sandOuter, isSandDust);
    vec3 col = mix(outerColor, coreColor, coreMask);
    outColor = vec4(col, alpha);
}
