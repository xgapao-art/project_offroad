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

    vec2 seedOffset = vec2(fragSeed * 37.1, fragSeed * 73.7);
    float coarse = fbm3(fragCornerUV * 2.25 + seedOffset);
    float detail = fbm3(fragCornerUV * 5.10 - seedOffset * 0.65);

    // Stronger irregular boundary breakup to avoid circular sprite silhouettes
    float distortedR = r + (coarse - 0.5) * 0.44 + (detail - 0.5) * 0.20;
    float coreMask = 1.0 - smoothstep(0.08, 0.68, distortedR);
    float edgeMask = 1.0 - smoothstep(0.30, 0.96, distortedR);
    float squareFade = 1.0 - smoothstep(0.68, 0.98, max(abs(fragCornerUV.x), abs(fragCornerUV.y)));

    float innerBody = mix(edgeMask, 1.0, coreMask * 0.55);
    float density = clamp(innerBody * squareFade * (0.78 + 0.36 * detail - 0.16 * (1.0 - coarse)), 0.0, 1.0);
    float alpha = clamp(fragColorAlpha.a * density, 0.0, 1.0);
    if (alpha <= 0.002) {
        discard;
    }

    // Dark dense diesel soot core transitioning to softer, slightly lighter gray outer wisps
    float topShade = clamp(fragCornerUV.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 coreColor = fragColorAlpha.rgb * 0.58;
    vec3 outerColor = fragColorAlpha.rgb * (1.12 + 0.18 * topShade) + vec3(0.025);
    vec3 col = mix(outerColor, coreColor, coreMask);
    outColor = vec4(col, alpha);
}
