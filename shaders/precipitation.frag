#version 450

layout(location = 0) in vec2 fragCornerUV;
layout(location = 1) in vec4 fragColorAlpha;
layout(location = 2) in vec2 fragKindSeed; // x = kind, y = seed

layout(location = 0) out vec4 outColor;

void main() {
    float kind = fragKindSeed.x;
    float seed = fragKindSeed.y;

    if (kind < 0.5) {
        // Raindrop streak: narrow core with soft tapered ends and cool specular sheen
        float uFalloff = clamp(1.0 - fragCornerUV.x * fragCornerUV.x, 0.0, 1.0);
        float vTaper = clamp(1.0 - fragCornerUV.y * fragCornerUV.y, 0.0, 1.0);
        float core = pow(uFalloff, 1.8) * pow(vTaper, 0.75);
        float alpha = clamp(fragColorAlpha.a * core, 0.0, 1.0);
        if (alpha <= 0.002) {
            discard;
        }
        vec3 streakCol = mix(fragColorAlpha.rgb, vec3(0.92, 0.96, 1.0), core * 0.45);
        outColor = vec4(streakCol, alpha);
        return;
    }

    float r = length(fragCornerUV);
    if (r >= 1.0) {
        discard;
    }

    if (kind < 1.5) {
        // Snowflake: soft fluffy radial disc with gentle crystalline lobe modulation
        float theta = atan(fragCornerUV.y, fragCornerUV.x) + seed * 6.2831853;
        float crystal = 0.88 + 0.12 * cos(theta * 6.0);
        float soft = 1.0 - smoothstep(0.18, 0.96, r / crystal);
        float alpha = clamp(fragColorAlpha.a * soft * soft, 0.0, 1.0);
        if (alpha <= 0.002) {
            discard;
        }
        vec3 snowCol = mix(fragColorAlpha.rgb, vec3(1.0), (1.0 - r) * 0.30);
        outColor = vec4(snowCol, alpha);
        return;
    }

    // Hailstone: crisp icy sphere with bright top-left specular highlight
    float rim = 1.0 - smoothstep(0.68, 0.96, r);
    float alpha = clamp(fragColorAlpha.a * rim, 0.0, 1.0);
    if (alpha <= 0.002) {
        discard;
    }
    float domeShade = clamp(0.76 + 0.24 * (1.0 - r * r), 0.0, 1.0);
    float glint = 1.0 - smoothstep(0.05, 0.42, length(fragCornerUV - vec2(-0.28, 0.30)));
    vec3 hailCol = mix(fragColorAlpha.rgb * domeShade, vec3(1.0), clamp(glint * 0.72, 0.0, 1.0));
    outColor = vec4(hailCol, alpha);
}
