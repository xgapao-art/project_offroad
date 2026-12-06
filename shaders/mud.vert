#version 450

layout(location = 0) in vec3 inWorldPos;
layout(location = 1) in vec2 inCornerUV;
layout(location = 2) in vec4 inColorAlpha;
layout(location = 3) in vec3 inParams; // x = size_m, y = rotation_rad, z = seed

layout(push_constant) uniform MudPushConstants {
    mat4 viewProj;
    vec4 cameraRight;
    vec4 cameraUp;
    vec4 sunDir;
} pc;

layout(location = 0) out vec2 fragCornerUV;
layout(location = 1) out vec4 fragColorAlpha;
layout(location = 2) out float fragSeed;
layout(location = 3) out vec3 fragRight;
layout(location = 4) out vec3 fragUp;
layout(location = 5) out vec3 fragForward;

void main() {
    float c = cos(inParams.y);
    float s = sin(inParams.y);
    vec2 rotated = vec2(
        inCornerUV.x * c - inCornerUV.y * s,
        inCornerUV.x * s + inCornerUV.y * c
    );

    float halfSize = inParams.x * 0.5;
    vec3 worldPos = inWorldPos +
                    pc.cameraRight.xyz * (rotated.x * halfSize) +
                    pc.cameraUp.xyz * (rotated.y * halfSize);

    gl_Position = pc.viewProj * vec4(worldPos, 1.0);
    fragCornerUV = inCornerUV;
    fragColorAlpha = inColorAlpha;
    fragSeed = inParams.z;
    fragRight = normalize(pc.cameraRight.xyz * c + pc.cameraUp.xyz * s);
    fragUp = normalize(-pc.cameraRight.xyz * s + pc.cameraUp.xyz * c);
    fragForward = normalize(cross(pc.cameraUp.xyz, pc.cameraRight.xyz));
}
