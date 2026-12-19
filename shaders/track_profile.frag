#version 450

layout(location = 0) in vec2 fragIntensity;
layout(location = 1) in vec2 fragLocalUV;
layout(location = 2) in vec2 fragDirXZ;

layout(location = 0) out vec4 outMask;

void main() {
    // Pure overwrite mask:
    // R = tread profile ID / 255.0, G = wheel width (m), BA = encoded travel direction (dirXZ * 0.5 + 0.5)
    outMask = vec4(
        clamp(fragIntensity.x, 0.0, 1.0),
        clamp(fragIntensity.y, 0.0, 1.0),
        clamp(fragDirXZ.x, 0.0, 1.0),
        clamp(fragDirXZ.y, 0.0, 1.0)
    );
}
