precision highp float;

// Render pass, fragment stage (see render.vert). The interpolated vT is this
// pixel's camera ray in the primitive's parameter space, where the eye sits at
// ET.xyz and the primitive is the unit sphere. With c = ET x vT, the ray's
// squared distance to the center is |c|^2 / |vT|^2 (Lagrange identity), and
// the ray parameter of the closest point is -dot(ET, vT) / |vT|^2.
//
// Gaussian: evaluated at its maximum along the ray, alpha = opacity *
// exp(-rho^2 |c|^2 / (2 |vT|^2)), which reaches the alpha floor exactly on the
// unit sphere; the depth of that point decides near/far visibility and, with
// stochastic transparency, the per-pixel ordering.
//
// SORTED: (rgb, alpha) composited back-to-front by the CPU sort order.
// STOCHASTIC: per-pixel order by stochastic transparency, in one of three passes:
//   (default) the fragment survives with probability alpha and writes its depth
//     (a log mapping of the view depth into [0, 1]); the depth test keeps the
//     nearest survivor, and the mean over many samples converges to exact
//     per-pixel sorted compositing.
//   DEPTH_SAMPLES: alpha-corrected stochastic transparency
//     (Enderton et al., IEEE TVCG 2011), pass 1: eight stratified survival
//     draws per fragment, each writing depth / far (or 1 = far) into one
//     channel of two targets that keep the per-pixel minimum (MIN blending):
//     eight stochastic depth samples.
//   ACCUMULATE: pass 2: every fragment adds alpha * color * vis and alpha * vis,
//     with vis the fraction of the eight depth samples not in front of it, plus
//     its optical depth -ln(1 - alpha); the resolve pass normalizes the color
//     sum and scales it by the exact coverage 1 - exp(-sum).
// TEMPORAL (temporal reuse, see temporal.frag): the default pass also writes the
// survivor's view depth and its primitive's world displacement since the
// previous frame into a motion target, and the ACCUMULATE pass adds the
// visibility-weighted displacement into a third (half-float) target.
// The model's render mode (header field) adds one define:
//   CENTER_ORDER (mode 0, global sort): the depth sample is the center depth of
//     the primitive, so the order converges to the global sort; the default
//     pass keeps the quad's vertex depth (render.vert) and writes no fragment
//     depth, which keeps the depth test early.
//   HYBRID_CORE (modes 1 and 2, hybrid transparency): the alpha-corrected
//     passes keep the core (alpha >= 0.05) and the tail apart; only the core
//     writes depth samples, the tail is accumulated order-independently and
//     the resolve composites it behind the core.

uniform float near, far;
#ifdef STOCHASTIC
uniform float uDepthScale; // 1 / log2(far / near)
uniform bool uHalfDepths;  // 16-bit float depth samples
uniform uint uSample;      // sample index of the progressive accumulation
#endif
#ifdef ACCUMULATE
uniform highp sampler2D tDepth0; // the eight depth samples of pass 1
uniform highp sampler2D tDepth1;
#endif

in vec3 vT;
in float dZ;
flat in vec4 rgba;
flat in vec4 ET;
#ifdef STOCHASTIC
flat in uint primitiveId;
#ifdef CENTER_ORDER
flat in float cZ;
#endif
#endif
#ifdef TEMPORAL
flat in vec3 vMotion; // world displacement of the primitive since the previous frame
#endif

#if defined(DEPTH_SAMPLES)
layout(location = 0) out vec4 depth0;
layout(location = 1) out vec4 depth1;
#elif defined(ACCUMULATE)
layout(location = 0) out vec4 sumColor;   // rgb = sum alpha * color * vis, a = sum alpha * vis
layout(location = 1) out vec4 sumOptical; // r = sum of -ln(1 - alpha) (single-channel target)
#ifdef HYBRID_CORE
// the tail: g, b of sumOptical = its optical depth and alpha sum
layout(location = 2) out vec4 sumTail;   // rgb = sum alpha * color, a = sum alpha * depth / far of the tail
#define MOTION_LOCATION 3
#else
#define MOTION_LOCATION 2
#endif
#ifdef TEMPORAL
layout(location = MOTION_LOCATION) out vec4 sumMotion;  // rgb = sum alpha * vis * displacement
#endif
#elif defined(TEMPORAL)
layout(location = 0) out vec4 fragColor;
layout(location = 1) out vec4 fragMotion; // x = view depth, yzw = world displacement
#else
out vec4 fragColor;
#endif

#ifdef STOCHASTIC
uint pcgHash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// hash state per (pixel, sample, primitive)
uint randomSeed() {
    uvec2 pixel = uvec2(gl_FragCoord.xy);
    uint h = pcgHash((pixel.x | (pixel.y << 16u)) ^ (uSample * 0x9E3779B9u));
    return pcgHash(h ^ (primitiveId * 0x85EBCA6Bu));
}

// uniform [0, 1) from a hash state
float toUnit(uint h) {
    return uintBitsToFloat(0x3f800000u | (h >> 9u)) - 1.0;
}

// view depth -> [0, 1], logarithmic
float mapDepth(float depth) {
    return log2(depth / near) * uDepthScale;
}

// view depth -> depth sample (float targets are already logarithmic), rounded
// to half precision for 16-bit targets so that the conversion is exact
float depthSample(float depth) {
    float s = depth / far;
    return uHalfDepths ? unpackHalf2x16(packHalf2x16(vec2(s, 0.0))).x : s;
}

// fraction of the eight depth samples at or behind `depth` (a fragment's own
// sample included; the tolerance absorbs recomputation differences between
// passes, one half-float step for 16-bit float targets)
float fractionBehind(vec4 samples0, vec4 samples1, float depth) {
    float s = depthSample(depth);
    vec4 own = vec4(s - (uHalfDepths ? exp2(floor(log2(max(s, 6.1035e-5))) - 10.0) : 1e-6 * s));
    return dot(vec4(greaterThanEqual(samples0, own)) + vec4(greaterThanEqual(samples1, own)), vec4(0.125));
}
#endif

void main () {
    vec3 c = cross(ET.xyz, vT);
    float vv = dot(vT, vT);
    float cc = dot(c, c);
    float lambda = -dot(ET.xyz, vT) / vv; // closest point (= segment midpoint)
    if (cc > vv) // the ray misses the alpha-cutoff ellipsoid
        discard;
    float depth = lambda * dZ;
    if (depth < near || depth > far)
        discard;
    float alpha = rgba.a * exp(-0.5 * ET.w * cc / vv);
#ifdef HYBRID_CORE
    bool core = alpha >= 0.05; // the rest is the tail (the 16-fragment core limit is ignored)
#endif
#ifdef CENTER_ORDER
    float orderDepth = cZ; // the global sort orders primitives by their center depth
#else
    float orderDepth = depth;
#endif

#ifdef SORTED
    fragColor = vec4(rgba.rgb, alpha);
#elif defined(DEPTH_SAMPLES)
    // eight survival draws, stratified: u_k = fract(u_0 + k / 8) leaves every
    // draw uniform and independent across fragments (each depth sample stays an
    // unbiased stochastic-transparency sample) but spreads a fragment's survivals
    // evenly over the eight samples (lower variance of the visibility estimate)
#ifdef HYBRID_CORE
    if (!core) // the tail never occludes the core
        discard;
#endif
    float mapped = depthSample(orderDepth);
    float d[8];
    bool survived = false;
    float u0 = toUnit(randomSeed());
    for (int k = 0; k < 8; k++) {
        float u = fract(u0 + float(k) * 0.125);
        bool hit = u < alpha;
        d[k] = hit ? mapped : 1.0;
        survived = survived || hit;
    }
    if (!survived) // no depth sample: skip the blend traffic
        discard;
    depth0 = vec4(d[0], d[1], d[2], d[3]);
    depth1 = vec4(d[4], d[5], d[6], d[7]);
#elif defined(ACCUMULATE)
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    vec4 samples0 = texelFetch(tDepth0, pixel, 0);
    vec4 samples1 = texelFetch(tDepth1, pixel, 0);
    float vis = fractionBehind(samples0, samples1, orderDepth);
    float opticalDepth = -log(1.0 - min(alpha, 0.999999));
#ifdef HYBRID_CORE
    if (!core) { // tail: fully visible behind the core
        sumColor = vec4(0.0);
        sumOptical = vec4(0.0, opticalDepth, alpha, 0.0);
        sumTail = vec4(rgba.rgb, depth / far) * alpha;
#ifdef TEMPORAL
        sumMotion = vec4(0.0);
#endif
        return;
    }
    sumTail = vec4(0.0);
#endif
    sumColor = vec4(rgba.rgb * (alpha * vis), alpha * vis);
    sumOptical = vec4(opticalDepth, 0.0, 0.0, 0.0);
#ifdef TEMPORAL
    sumMotion = vec4(alpha * vis * vMotion, 0.0);
#endif
#else
    float u = toUnit(randomSeed());
    if (u >= alpha)
        discard;
#ifndef CENTER_ORDER // the quad's vertex depth is the center depth already
    gl_FragDepth = mapDepth(depth);
#endif
    fragColor = vec4(rgba.rgb, 1.0);
#ifdef TEMPORAL
    fragMotion = vec4(depth, vMotion);
#endif
#endif
}
