#version 450

layout(location = 0) in vec2 fragIntensity;
layout(location = 1) in vec2 fragLocalUV;

layout(location = 0) out vec4 outMask;

void main() {
    float lateralDist = abs(fragLocalUV.x);
    float edgeMask = 1.0 - smoothstep(0.75, 1.0, lateralDist);
    float compaction = clamp(fragIntensity.x, 0.0, 1.0) * edgeMask;
    float slip = clamp(fragIntensity.y, 0.0, 1.0) * edgeMask;
    outMask = vec4(compaction, slip, 0.0, 1.0);
}
