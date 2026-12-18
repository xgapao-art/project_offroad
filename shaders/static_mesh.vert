#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec4 inTangent;
layout(location = 3) in vec2 inTexCoord0;

layout(set = 0, binding = 1) uniform SceneUniforms {
    mat4 viewProj;
    mat4 lightViewProj;
} scene;
layout(set = 0, binding = 2) uniform sampler2D trackMask;

layout(push_constant) uniform PushConstants {
    mat4 model;
    vec4 baseColor;
    uvec4 flags;
    vec4 emissiveColor;
} pc;

layout(location = 0) out vec3 outNormal;
layout(location = 1) out vec4 outBaseColor;
layout(location = 2) out vec4 outShadowCoord;
layout(location = 3) out vec3 outWorldPos;
layout(location = 4) out vec3 outLocalPos;
layout(location = 5) out vec4 outTangent;
layout(location = 6) out vec2 outTexCoord0;

float evaluateSandFactorVert(vec2 worldXZ) {
    float mx = smoothstep(-23.0, -18.0, worldXZ.x) * (1.0 - smoothstep(18.0, 23.0, worldXZ.x));
    float mz = smoothstep(-78.0, -73.0, worldXZ.y) * (1.0 - smoothstep(-37.0, -32.0, worldXZ.y));
    return clamp(mx * mz, 0.0, 1.0);
}

float sampleTrackDepthVert(vec2 uv) {
    vec2 s = textureLod(trackMask, uv, 0.0).rg;
    return max(smoothstep(0.02, 0.78, s.r), smoothstep(0.03, 0.80, s.g) * 0.90);
}

float evaluateRutDisplacement(vec2 worldXZ, float sandF) {
    vec2 uv = (worldXZ - vec2(-100.0)) / 200.0;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
        return 0.0;
    }
    // 5-tap inner filter (~0.16 m) for smooth trough displacement on 0.5 m terrain grid
    float du = 0.16 / 200.0;
    float dC = sampleTrackDepthVert(uv);
    float dL = sampleTrackDepthVert(uv + vec2(-du, 0.0));
    float dR = sampleTrackDepthVert(uv + vec2( du, 0.0));
    float dT = sampleTrackDepthVert(uv + vec2(0.0, -du));
    float dB = sampleTrackDepthVert(uv + vec2(0.0,  du));
    float centerDepth = dC * 0.40 + (dL + dR + dT + dB) * 0.15;

    // Wider ring (~0.42 m) detects adjacent rut to raise a 3D displaced sand berm along edges
    float duW = 0.42 / 200.0;
    float wMax = max(
        max(sampleTrackDepthVert(uv + vec2(-duW, 0.0)), sampleTrackDepthVert(uv + vec2(duW, 0.0))),
        max(sampleTrackDepthVert(uv + vec2(0.0, -duW)), sampleTrackDepthVert(uv + vec2(0.0, duW)))
    );

    float trough = smoothstep(0.06, 0.82, centerDepth);
    float berm = smoothstep(0.18, 0.65, wMax) * (1.0 - smoothstep(0.05, 0.35, centerDepth));

    float maxTroughDepth = mix(0.08, 0.17, sandF);
    float maxBermHeight = mix(0.012, 0.038, sandF);
    return -trough * maxTroughDepth + berm * maxBermHeight;
}

void main() {
    vec4 worldPos = pc.model * vec4(inPosition, 1.0);
    vec3 worldNormal = normalize(mat3(pc.model) * inNormal);

    // Real 3D terrain vertex displacement for carved tire ruts and displaced side berms
    if (pc.flags.y != 0u) {
        float sandF = evaluateSandFactorVert(worldPos.xz);
        float disp = evaluateRutDisplacement(worldPos.xz, sandF);
        if (abs(disp) > 1.0e-4) {
            worldPos.y += disp;
            float eps = 0.25;
            float dX0 = evaluateRutDisplacement(worldPos.xz + vec2(-eps, 0.0), sandF);
            float dX1 = evaluateRutDisplacement(worldPos.xz + vec2( eps, 0.0), sandF);
            float dZ0 = evaluateRutDisplacement(worldPos.xz + vec2(0.0, -eps), sandF);
            float dZ1 = evaluateRutDisplacement(worldPos.xz + vec2(0.0,  eps), sandF);
            vec3 gradWorld = vec3((dX1 - dX0) / (2.0 * eps), 0.0, (dZ1 - dZ0) / (2.0 * eps));
            vec3 tangentGrad = gradWorld - worldNormal * dot(worldNormal, gradWorld);
            worldNormal = normalize(worldNormal - tangentGrad);
        }
    }

    gl_Position = scene.viewProj * worldPos;
    outNormal = worldNormal;
    outBaseColor = pc.baseColor;
    outShadowCoord = scene.lightViewProj * worldPos;
    outWorldPos = worldPos.xyz;
    outLocalPos = inPosition;
    float tanLenSq = dot(inTangent.xyz, inTangent.xyz);
    vec3 worldTangent = (tanLenSq > 1.0e-6) ? normalize(mat3(pc.model) * inTangent.xyz) : vec3(0.0);
    outTangent = vec4(worldTangent, inTangent.w);
    outTexCoord0 = inTexCoord0;
}
