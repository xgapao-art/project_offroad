#version 450

layout(location = 0) in vec2 inWorldXZ;
layout(location = 1) in vec2 inDirXZ;
layout(location = 2) in float inEdge;

layout(push_constant) uniform WheelDirPushConstants {
    float world_min_x;
    float world_min_z;
    float inv_world_size_x;
    float inv_world_size_z;
} pc;

layout(location = 0) out vec2 fragDirXZ;
layout(location = 1) out float fragEdge;

void main() {
    float u = (inWorldXZ.x - pc.world_min_x) * pc.inv_world_size_x;
    float v = (inWorldXZ.y - pc.world_min_z) * pc.inv_world_size_z;
    vec2 ndc = vec2(u * 2.0 - 1.0, v * 2.0 - 1.0);
    gl_Position = vec4(ndc, 0.0, 1.0);
    fragDirXZ = inDirXZ;
    fragEdge = inEdge;
}
