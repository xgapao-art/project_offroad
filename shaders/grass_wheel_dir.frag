#version 450

layout(location = 0) in vec2 fragDirXZ;
layout(location = 1) in float fragEdge;

layout(location = 0) out vec4 outDirMask;

void main() {
    float edgeAlpha = 1.0 - smoothstep(0.65, 1.0, abs(fragEdge));
    vec2 n = (length(fragDirXZ) > 1.0e-4) ? normalize(fragDirXZ) : vec2(0.0, -1.0);
    outDirMask = vec4(n * 0.5 + 0.5, 0.0, edgeAlpha);
}
