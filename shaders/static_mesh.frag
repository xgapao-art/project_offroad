#version 450

layout(location = 0) in vec3 inNormal;
layout(location = 1) in vec4 inBaseColor;

layout(location = 0) out vec4 outColor;

void main() {
    vec3 n = normalize(inNormal);
    vec3 lightDir = normalize(vec3(-0.75, 0.40, 0.52));
    float ndotl = max(dot(n, lightDir), 0.0);

    // Linear-space hemisphere ambient (warm ground bounce + cool sky fill)
    float hemi = clamp(n.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 groundAmbient = vec3(0.09, 0.08, 0.06);
    vec3 skyAmbient = vec3(0.11, 0.13, 0.16);
    vec3 ambient = mix(groundAmbient, skyAmbient, hemi);

    // Subtle slope contrast to accentuate steeper terrain walls without crushing detail
    float slope = 1.0 - clamp(n.y, 0.0, 1.0);
    float slopeFactor = 1.0 - 0.18 * slope;

    vec3 sunColor = vec3(0.95, 0.92, 0.86);
    vec3 lit = inBaseColor.rgb * (ambient + sunColor * (0.90 * ndotl)) * slopeFactor;
    outColor = vec4(lit, inBaseColor.a);
}
