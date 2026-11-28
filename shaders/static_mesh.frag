#version 450

layout(location = 0) in vec3 inNormal;
layout(location = 1) in vec4 inBaseColor;

layout(location = 0) out vec4 outColor;

void main() {
    vec3 n = normalize(inNormal);
    vec3 lightDir = normalize(vec3(0.4, 0.8, 0.5));
    float ndotl = max(dot(n, lightDir), 0.0);
    float shade = 0.35 + 0.65 * ndotl;
    outColor = vec4(inBaseColor.rgb * shade, inBaseColor.a);
}
