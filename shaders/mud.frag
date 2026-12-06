#version 450

layout(location = 0) in vec2 fragCornerUV;
layout(location = 1) in vec4 fragColorAlpha;
layout(location = 2) in float fragSeed;
layout(location = 3) in vec3 fragRight;
layout(location = 4) in vec3 fragUp;
layout(location = 5) in vec3 fragForward;

layout(push_constant) uniform MudPushConstants {
    mat4 viewProj;
    vec4 cameraRight;
    vec4 cameraUp;
    vec4 sunDir;
} pc;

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
    return mix(
        mix(hash21(i), hash21(i + vec2(1.0, 0.0)), u.x),
        mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), u.x),
        u.y
    );
}

void main() {
    vec2 seedOff = vec2(fragSeed * 53.7, fragSeed * 91.3);
    // Asymmetric, craggy 3D clod silhouette
    float angle = atan(fragCornerUV.y, fragCornerUV.x);
    float angularWarp = 0.22 * sin(angle * 3.0 + fragSeed * 12.56) +
                        0.12 * cos(angle * 5.0 - fragSeed * 25.13);
    float fineNoise = valueNoise2D(fragCornerUV * 4.5 + seedOff);
    float r = length(vec2(fragCornerUV.x * 0.92, fragCornerUV.y * 1.12));
    float craggyR = r + angularWarp * 0.45 + (fineNoise - 0.5) * 0.28;
    if (craggyR > 0.88) {
        discard;
    }

    // Reconstruct bumpy 3D clod normal in world space
    float zSphere = sqrt(max(0.05, 1.0 - min(0.95, r * r)));
    float nBumpX = (valueNoise2D(fragCornerUV * 5.2 + seedOff + vec2(0.08, 0.0)) - fineNoise) * 1.8;
    float nBumpY = (valueNoise2D(fragCornerUV * 5.2 + seedOff + vec2(0.0, 0.08)) - fineNoise) * 1.8;
    vec3 localN = normalize(vec3(fragCornerUV.x + nBumpX, fragCornerUV.y + nBumpY, zSphere));
    vec3 worldN = normalize(fragRight * localN.x + fragUp * localN.y + fragForward * localN.z);

    vec3 lightDir = normalize(pc.sunDir.xyz);
    float ndotl = max(dot(worldN, lightDir), 0.0);

    // Subtle earthy roughness variation & bright ambient on light sand grains
    vec3 baseCol = fragColorAlpha.rgb * (0.78 + 0.42 * fineNoise);
    float sandBright = smoothstep(0.30, 0.65, baseCol.r);
    vec3 ambient = baseCol * mix(vec3(0.24, 0.26, 0.25), vec3(0.54, 0.52, 0.48), sandBright);
    vec3 diffuse = baseCol * vec3(0.98, 0.94, 0.86) * (0.88 * ndotl);
    outColor = vec4(ambient + diffuse, 1.0);
}
