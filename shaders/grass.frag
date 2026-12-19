#version 450

layout(location = 0) in vec3 inWorldNormal;
layout(location = 1) in float inHeightNorm;
layout(location = 2) in float inTint;
layout(location = 3) in float inBladeSeed;
layout(location = 4) in vec4 inShadowCoord;
layout(location = 5) in float inColdFrost;
layout(location = 6) in vec3 inWorldPos;
layout(location = 7) in vec2 inIceFade; // x = clip_y, y = hide_factor [0..1]

layout(set = 0, binding = 0) uniform sampler2DShadow shadowMap;
layout(set = 0, binding = 1) uniform SceneUniforms {
    mat4 viewProj;
    mat4 lightViewProj;
    vec4 cameraPos;
    mat4 view;
    mat4 proj;
    mat4 invProj;
    mat4 vehicleInvWorld;
    vec4 vehicleBoundsMin;
    vec4 vehicleBoundsMax;
    vec4 wheelInnerMud;
    vec4 wheelOuterMud;
    vec4 wheelWetness;
    vec4 wheelCleanInnerR;
    vec4 wheelCenterLocal[4];
    vec4 sandDust;
    vec4 snowParams; // x=depth_m, y=wetness, z=vehicle_snow_scale, w=water_level_y
    vec4 snowCoat;
    vec4 lagoonBounds;
} scene;

layout(location = 0) out vec4 outColor;

float computeShadowFactor(vec4 shadowCoord, vec3 n, vec3 lightDir) {
    vec3 proj = shadowCoord.xyz / shadowCoord.w;
    vec2 uv = proj.xy * 0.5 + 0.5;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 ||
        proj.z < 0.0 || proj.z > 1.0) {
        return 1.0;
    }

    float ndotl = max(dot(n, lightDir), 0.0);
    float bias = max(0.0015 * (1.0 - ndotl), 0.0003);
    vec2 texelSize = 1.0 / vec2(textureSize(shadowMap, 0));

    float sum = 0.0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            sum += texture(shadowMap, vec3(uv + vec2(dx, dy) * texelSize, proj.z - bias));
        }
    }
    return sum / 9.0;
}

void main() {
    if (inWorldPos.y <= inIceFade.x && inIceFade.y > 0.001) {
        float keepAlpha = 1.0 - inIceFade.y;
        if (keepAlpha <= 0.001) {
            discard;
        }
        const mat4 bayer4 = mat4(
            vec4( 0.0 / 16.0,  8.0 / 16.0,  2.0 / 16.0, 10.0 / 16.0),
            vec4(12.0 / 16.0,  4.0 / 16.0, 14.0 / 16.0,  6.0 / 16.0),
            vec4( 3.0 / 16.0, 11.0 / 16.0,  1.0 / 16.0,  9.0 / 16.0),
            vec4(15.0 / 16.0,  7.0 / 16.0, 13.0 / 16.0,  5.0 / 16.0)
        );
        ivec2 pix = ivec2(mod(gl_FragCoord.xy, 4.0));
        float threshold = bayer4[pix.x][pix.y] + (0.5 / 16.0);
        if (keepAlpha <= threshold) {
            discard;
        }
    }

    vec3 n = normalize(inWorldNormal);
    if (!gl_FrontFacing) {
        n = -n;
    }

    vec3 lightDir = normalize(vec3(-0.75, 0.40, 0.52));
    float ndotl = max(dot(n, lightDir), 0.0);
    float shadow = (ndotl > 0.0) ? computeShadowFactor(inShadowCoord, n, lightDir) : 1.0;

    // Palette harmonized with static_mesh.frag grass/moss tones
    vec3 rootGreen = vec3(0.068, 0.102, 0.042);
    vec3 lushGreen = vec3(0.135, 0.188, 0.068);
    vec3 dryOlive  = vec3(0.215, 0.198, 0.090);

    vec3 tipCol = mix(lushGreen, dryOlive, clamp(inTint * 0.75 + inBladeSeed * 0.25, 0.0, 1.0));
    vec3 albedo = mix(rootGreen, tipCol, smoothstep(0.0, 0.9, inHeightNorm));

    // Frost & snow dusting from global snowpack (scene.snowParams.xy) and freezing air (inColdFrost)
    float snowDepth = scene.snowParams.x;
    float snowWet = clamp(scene.snowParams.y, 0.0, 1.0);
    float snowCover = smoothstep(0.005, 0.14, snowDepth);
    float effectiveSnow = clamp(snowCover * mix(1.12, 0.86, snowWet), 0.0, 1.0);
    float frostStrength = max(effectiveSnow, inColdFrost * 0.55);
    float snowDust = 0.0;

    if (frostStrength > 0.001) {
        // 1. Overall frosty desaturation: pull dark olive toward cooler, paler sage/ice-grey
        float luma = dot(albedo, vec3(0.299, 0.587, 0.114));
        vec3 frostedTint = mix(vec3(luma), vec3(0.42, 0.48, 0.52), 0.55) + vec3(0.06, 0.08, 0.11);
        albedo = mix(albedo, frostedTint, 0.78 * frostStrength);

        // 2. Tip & base snow dusting with per-tuft and per-blade variation
        float tuftVar = clamp(inTint * 0.65 + inBladeSeed * 0.35, 0.0, 1.0);
        float bladeVar = fract(inBladeSeed * 7.13 + inTint * 3.71);
        float upCatch = 0.55 + 0.45 * clamp(n.y * 0.5 + 0.5, 0.0, 1.0);
        float tipMask = smoothstep(0.32 + 0.24 * bladeVar, 0.92, inHeightNorm) * upCatch;
        float baseMask = 1.0 - smoothstep(0.0, 0.34 + 0.14 * tuftVar, inHeightNorm);

        snowDust = effectiveSnow * (0.28 + 0.62 * tipMask * (0.65 + 0.35 * tuftVar) + 0.58 * baseMask);
        snowDust = max(snowDust, inColdFrost * 0.28 * tipMask * (1.0 - snowWet));
        snowDust = clamp(snowDust, 0.0, 0.92);

        vec3 snowDustCol = mix(vec3(0.86, 0.90, 0.95), vec3(0.68, 0.73, 0.79), snowWet);
        albedo = mix(albedo, snowDustCol, snowDust);
    }

    // Subtle root-to-tip ambient occlusion (lifted near base when snowpack scatters light)
    float ao = mix(0.45, 1.0, smoothstep(0.0, 0.85, inHeightNorm));
    ao = mix(ao, mix(0.75, 1.0, smoothstep(0.0, 0.85, inHeightNorm)), effectiveSnow);

    // Match hemisphere ambient + sun from static_mesh.frag (brighter cool ground bounce on snow)
    float hemi = clamp(n.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 groundAmbient = mix(vec3(0.09, 0.08, 0.06), vec3(0.24, 0.26, 0.30), effectiveSnow * 0.75);
    vec3 skyAmbient = vec3(0.11, 0.13, 0.16);
    vec3 ambient = mix(groundAmbient, skyAmbient, hemi);
    vec3 sunColor = vec3(0.95, 0.92, 0.86);

    // Soft matte lighting on dry powder/frost; faint wet sheen only when snow/slush is wet
    float baseWrap = max(dot(n, lightDir) * 0.65 + 0.35, 0.0);
    float softPowderWrap = max(dot(n, lightDir) * 0.50 + 0.50, 0.0);
    float wrapDiffuse = mix(baseWrap, softPowderWrap, snowDust * (1.0 - snowWet));
    vec3 lit = albedo * ao * (ambient + sunColor * (0.90 * wrapDiffuse * shadow));

    if (snowWet > 0.05 && snowDust > 0.05) {
        vec3 V = normalize(scene.cameraPos.xyz - inWorldPos);
        vec3 H = normalize(lightDir + V);
        float NdotH = max(dot(n, H), 0.0);
        lit += sunColor * (pow(NdotH, 24.0) * 0.07 * snowWet * snowDust * ndotl * shadow);
    }

    outColor = vec4(lit, 1.0);
}
