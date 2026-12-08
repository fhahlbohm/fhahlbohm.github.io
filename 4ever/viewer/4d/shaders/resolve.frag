precision highp float;

// Resolve of alpha-corrected stochastic transparency: the accumulated
// visibility-weighted color, normalized by its weight sum and scaled by the
// exact per-pixel coverage 1 - exp(-sum of optical depths). The result is one
// sample of the progressive accumulation (rgb = radiance over black, a =
// coverage).
// TEMPORAL: also writes the motion target for temporal reuse: the median view
// depth of the eight stochastic depth samples that hit a surface (0 = none; the
// median follows the dominant surface where a pixel mixes several depths)
// and the visibility-weighted world displacement of the fragments.

uniform highp sampler2D tSumColor;
uniform highp sampler2D tSumOptical;
#ifdef HYBRID_CORE
uniform highp sampler2D tSumTail;
#endif
#ifdef TEMPORAL
uniform highp sampler2D tSumMotion;
uniform highp sampler2D tDepth0;
uniform highp sampler2D tDepth1;
uniform float far;
#endif

#ifdef TEMPORAL
layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outMotion;
#else
out vec4 outColor;
#endif

void main() {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    vec4 sum = texelFetch(tSumColor, pixel, 0);
#ifdef HYBRID_CORE
    // the hybrid transparency modes: the core in front, the order-independent tail behind it
    vec4 optical = texelFetch(tSumOptical, pixel, 0); // r = core optical depth, g, b = tail optical depth and alpha sum
    float coreTransmittance = exp(-optical.r);
    vec3 core = sum.a > 0.0 ? sum.rgb / sum.a * (1.0 - coreTransmittance) : vec3(0.0);
    vec3 tail = optical.b > 0.0 ? texelFetch(tSumTail, pixel, 0).rgb / optical.b * (1.0 - exp(-optical.g)) : vec3(0.0);
    float coverage = 1.0 - coreTransmittance * exp(-optical.g);
    outColor = vec4(core + coreTransmittance * tail, coverage);
#else
    float coverage = 1.0 - exp(-texelFetch(tSumOptical, pixel, 0).r);
    outColor = sum.a > 0.0 ? vec4(sum.rgb / sum.a * coverage, coverage) : vec4(0.0);
#endif
#ifdef TEMPORAL
    vec4 samples0 = texelFetch(tDepth0, pixel, 0);
    vec4 samples1 = texelFetch(tDepth1, pixel, 0);
    // filled element-wise: Mali drivers reject array constructors ("no default precision")
    float mapped[8];
    mapped[0] = samples0.x; mapped[1] = samples0.y; mapped[2] = samples0.z; mapped[3] = samples0.w;
    mapped[4] = samples1.x; mapped[5] = samples1.y; mapped[6] = samples1.z; mapped[7] = samples1.w;
    // insertion sort: the misses (1 = far) end up last
    for (int i = 1; i < 8; i++) {
        float x = mapped[i];
        int j = i - 1;
        for (; j >= 0 && mapped[j] > x; j--)
            mapped[j + 1] = mapped[j];
        mapped[j + 1] = x;
    }
    int hits = 0;
    for (int k = 0; k < 8; k++)
        hits += mapped[k] < 1.0 ? 1 : 0;
    float depth = hits > 0 ? far * mapped[hits / 2] : 0.0;
#ifdef HYBRID_CORE
    if (hits == 0 && optical.b > 0.0) // only tail fragments: their alpha-weighted mean depth
        depth = far * texelFetch(tSumTail, pixel, 0).a / optical.b;
#endif
    outMotion = vec4(depth, sum.a > 0.0 ? texelFetch(tSumMotion, pixel, 0).rgb / sum.a : vec3(0.0));
#endif
}
