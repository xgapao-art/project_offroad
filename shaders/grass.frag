#version 450

layout(location = 0) in vec3 inWorldNormal;
layout(location = 1) in float inHeightNorm;
layout(location = 2) in float inTint;
layout(location = 3) in float inBladeSeed;
layout(location = 4) in vec4 inShadowCoord;

layout(set = 0, binding = 0) uniform sampler2DShadow shadowMap;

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

    // Subtle root-to-tip ambient occlusion
    float ao = mix(0.45, 1.0, smoothstep(0.0, 0.85, inHeightNorm));

    // Match hemisphere ambient + sun from static_mesh.frag
    float hemi = clamp(n.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 groundAmbient = vec3(0.09, 0.08, 0.06);
    vec3 skyAmbient = vec3(0.11, 0.13, 0.16);
    vec3 ambient = mix(groundAmbient, skyAmbient, hemi);
    vec3 sunColor = vec3(0.95, 0.92, 0.86);

    // Slight subsurface translucency when backlit
    float wrapDiffuse = max(dot(n, lightDir) * 0.65 + 0.35, 0.0);
    vec3 lit = albedo * ao * (ambient + sunColor * (0.90 * wrapDiffuse * shadow));
    outColor = vec4(lit, 1.0);
}
