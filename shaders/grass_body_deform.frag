#version 450

layout(location = 0) in vec2 inUV;

layout(set = 0, binding = 0) uniform sampler2D prevBodyMask;

layout(push_constant) uniform BodyDeformPushConstants {
    vec4 worldBounds;      // xy = min_xz, zw = size_xz
    vec4 chassisCenterFwd; // xy = center_xz, zw = forward_xz (unit)
    vec4 chassisRightHalf; // xy = right_xz (unit), zw = half_extents (x, z)
    vec4 timingParams;     // x = dt_sec, y = attack_tau_sec, z = recovery_tau_sec, w = vehicle_speed_mps
} pc;

layout(location = 0) out vec4 outBodyMask;

void main() {
    vec4 prev = texture(prevBodyMask, inUV);
    float prevIntensity = clamp(prev.r, 0.0, 1.0);
    vec2 prevDir = prev.gb;

    vec2 worldXZ = pc.worldBounds.xy + inUV * pc.worldBounds.zw;
    vec2 rel = worldXZ - pc.chassisCenterFwd.xy;

    vec2 fwd = pc.chassisCenterFwd.zw;
    vec2 right = pc.chassisRightHalf.xy;
    // Local coords: +x = right, +z = forward (for intuitive bumper calculation)
    float lx = dot(rel, right);
    float lzFwd = dot(rel, fwd);

    float halfW = pc.chassisRightHalf.z;
    float halfL = pc.chassisRightHalf.w;

    // 1. Body core + side push: rounded box around chassis (tightly capped ahead of front bumper)
    vec2 qBody = abs(vec2(lx, lzFwd)) - vec2(halfW, halfL);
    float distBody = length(max(qBody, 0.0)) + min(max(qBody.x, qBody.y), 0.0);
    float frontDist = lzFwd - halfL;
    float frontBodyCap = 1.0 - smoothstep(0.0, 0.42, max(0.0, frontDist));
    float bodyInfluence = (1.0 - smoothstep(0.0, 1.15, distBody)) * 0.72 * frontBodyCap;

    // 2. Short-range front bumper influence (begins ~0.45 m ahead of bumper, moderate at contact)
    float frontLongMask = smoothstep(-0.20, 0.05, frontDist) * (1.0 - smoothstep(0.05, 0.45, frontDist));
    float frontLatMask = 1.0 - smoothstep(halfW * 0.80, halfW + 0.35, abs(lx));
    float speedScale = clamp(0.65 + 0.35 * (abs(pc.timingParams.w) / 6.0), 0.65, 1.0);
    float frontInfluence = frontLongMask * frontLatMask * 0.42 * speedScale;

    float curIntensity = clamp(max(bodyInfluence, frontInfluence), 0.0, 0.78);

    // Direction away from vehicle body (outward on sides, forward+outward in front)
    vec2 localOutDir = vec2(0.0);
    if (lzFwd > halfL * 0.65) {
        // In front of bumper: push forward and slightly outward from centerline
        localOutDir = normalize(vec2(lx * 0.45, max(0.35, lzFwd - halfL * 0.3)));
    } else if (lzFwd < -halfL * 0.75) {
        // Behind rear bumper
        localOutDir = normalize(vec2(lx * 0.45, min(-0.35, lzFwd + halfL * 0.3)));
    } else {
        // Alongside vehicle sides: push laterally away from chassis
        float sideSign = (lx >= 0.0) ? 1.0 : -1.0;
        localOutDir = vec2(sideSign, 0.15 * sign(pc.timingParams.w + 1e-4));
    }
    vec2 curDir = normalize(right * localOutDir.x + fwd * localOutDir.y);

    float dt = max(pc.timingParams.x, 0.0);
    float attackTau = max(pc.timingParams.y, 0.02);
    float recoveryTau = max(pc.timingParams.z, 0.10);

    float outIntensity = prevIntensity;
    vec2 outDir = prevDir;

    if (curIntensity > prevIntensity) {
        float alpha = 1.0 - exp(-dt / attackTau);
        outIntensity = mix(prevIntensity, curIntensity, alpha);
        vec2 blended = (length(prevDir) > 0.1 && prevIntensity > 0.05)
            ? mix(prevDir, curDir, clamp(alpha * 1.4, 0.0, 1.0))
            : curDir;
        outDir = (length(blended) > 1.0e-4) ? normalize(blended) : curDir;
    } else {
        float decay = exp(-dt / recoveryTau);
        outIntensity = prevIntensity * decay;
        if (outIntensity < 0.002) {
            outIntensity = 0.0;
        }
    }

    outBodyMask = vec4(outIntensity, outDir.x, outDir.y, 1.0);
}
