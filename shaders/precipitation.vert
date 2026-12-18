#version 450

layout(location = 0) in vec3 inWorldPos;
layout(location = 1) in vec2 inCornerUV;
layout(location = 2) in vec3 inDir;
layout(location = 3) in vec4 inColorAlpha;
layout(location = 4) in vec4 inParams; // x = half_width_m, y = half_length_m, z = kind (0=rain,1=snow,2=hail), w = seed

layout(push_constant) uniform PrecipitationPushConstants {
    mat4 viewProj;
    vec4 cameraPos;
    vec4 cameraRight;
    vec4 cameraUp;
} pc;

layout(location = 0) out vec2 fragCornerUV;
layout(location = 1) out vec4 fragColorAlpha;
layout(location = 2) out vec2 fragKindSeed;

void main() {
    float halfWidth = inParams.x;
    float halfLength = inParams.y;
    float kind = inParams.z;
    float seed = inParams.w;

    vec3 worldPos;
    if (kind < 0.5) {
        // Rain: velocity-aligned streak billboard oriented along 3D velocity vector (gravity + wind)
        vec3 velDir = inDir;
        float dirLen = length(velDir);
        vec3 axisUp = (dirLen > 1.0e-4) ? (-velDir / dirLen) : vec3(0.0, 1.0, 0.0);
        vec3 toCam = pc.cameraPos.xyz - inWorldPos;
        float toCamLen = length(toCam);
        vec3 viewDir = (toCamLen > 1.0e-4) ? (toCam / toCamLen) : vec3(0.0, 0.0, 1.0);
        vec3 side = cross(axisUp, viewDir);
        float sideLen = length(side);
        if (sideLen > 1.0e-4) {
            side /= sideLen;
        } else {
            side = normalize(pc.cameraRight.xyz);
        }
        worldPos = inWorldPos + side * (inCornerUV.x * halfWidth) + axisUp * (inCornerUV.y * halfLength);
    } else {
        // Snow / Hail: camera-facing sprite with subtle rotation
        float ang = seed * 6.2831853;
        float c = cos(ang);
        float s = sin(ang);
        vec2 rotUV = vec2(
            inCornerUV.x * c - inCornerUV.y * s,
            inCornerUV.x * s + inCornerUV.y * c
        );
        worldPos = inWorldPos +
                   pc.cameraRight.xyz * (rotUV.x * halfWidth) +
                   pc.cameraUp.xyz * (rotUV.y * halfLength);
    }

    gl_Position = pc.viewProj * vec4(worldPos, 1.0);
    fragCornerUV = inCornerUV;
    fragColorAlpha = inColorAlpha;
    fragKindSeed = vec2(kind, seed);
}
