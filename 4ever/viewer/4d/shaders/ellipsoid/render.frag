precision highp float;

// Render pass, fragment stage (see render.vert). The interpolated vT is this
// pixel's camera ray in the primitive's parameter space, where the eye sits at
// ET.xyz and the primitive is the unit sphere. With c = ET x vT, the ray's
// squared distance to the center is |c|^2 / |vT|^2 (Lagrange identity), and
// the ray parameter of the closest point is -dot(ET, vT) / |vT|^2.
//
// The ray enters and leaves the ellipsoid at the roots of |ET + l vT|^2 = 1;
// with constant density, the segment's world length delta gives
// alpha = 1 - exp(-density * delta). Both segment ends must lie within
// [near, far], and rays grazing the boundary (squared distance >= 0.99) are
// skipped, like the reference renderer.
// EPANECHNIKOV: the density 1 - r^2 is (1 - q) (1 - w^2) along the chord (q the
// ray's squared distance to the center, w in [-1, 1] the normalized chord
// position), so the clipped segment [w0, w1] has the optical depth
// density (1 - q) (w1 - w0 - (w1^3 - w0^3) / 3) * halfLength.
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
// OVERLAP: a surviving fragment's depth is sampled within its segment from
// the distribution of the first scattering event, so overlapping ellipsoids
// converge to exact volume rendering of the summed densities (otherwise the
// segment midpoint orders whole fragments); in the ACCUMULATE pass its
// visibility per depth sample is the probability that its own first event
// precedes that sample (biased inside the ratio estimator, see README).
// The model's render mode (header field) adds one define:
//   CENTER_ORDER (mode 0, global sort): the depth sample is the center depth of
//     the primitive, so the order converges to the global sort; the default
//     pass keeps the quad's vertex depth (render.vert) and writes no fragment
//     depth, which keeps the depth test early.

uniform float near, far;
uniform vec3 uForward;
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
in vec3 vD;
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
#ifdef TEMPORAL
layout(location = 2) out vec4 sumMotion;  // rgb = sum alpha * vis * displacement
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

// view depth of a surviving fragment: with OVERLAP its first scattering event,
// at the optical depth -ln(1 - u) behind the segment entry (u is uniform in
// [0, alpha) given survival), else the chord center zMid; `rate` is the optical
// depth per unit of the coordinate that `scale` converts to view depth (constant:
// world length, epanechnikov: the chord position w around zMid)
float survivorDepth(float u, float zMin, float zMid, float zMax, float rate, float scale) {
#ifdef OVERLAP
#ifdef EPANECHNIKOV
    // the optical depth from the entry grows with w - w^3 / 3: the middle root
    // of w^3 - 3 w + 3 s = 0 (2.0943951 = 2 pi / 3)
    float w0 = (zMin - zMid) / scale;
    float s = clamp(w0 - w0 * w0 * w0 / 3.0 - log(1.0 - u) / rate, -2.0 / 3.0, 2.0 / 3.0);
    return min(zMid + 2.0 * cos(acos(-1.5 * s) / 3.0 - 2.0943951) * scale, zMax);
#else
    return min(zMin - log(1.0 - u) / rate * scale, zMax);
#endif
#else
    return zMid;
#endif
}
#endif

#ifdef EPANECHNIKOV
// optical depth between the chord positions w0 <= w1 per unit of peak density
// (1 - q) and half length
float profileIntegral(float w0, float w1) {
    return w1 - w0 - (w1 * w1 * w1 - w0 * w0 * w0) / 3.0;
}
#endif

void main () {
    vec3 c = cross(ET.xyz, vT);
    float vv = dot(vT, vT);
    float cc = dot(c, c);
    float lambda = -dot(ET.xyz, vT) / vv; // closest point (= segment midpoint)
    if (cc >= 0.99 * vv)
        discard;
    float halfWidth = sqrt(vv - cc) / vv;
    float dz = dot(uForward, vD);
    float zMin = (lambda - halfWidth) * dz;
    float zMax = (lambda + halfWidth) * dz;
    if (zMax <= near || zMin >= far)
        discard;
    zMin = max(zMin, near);
    zMax = min(zMax, far);
    float rayLength = length(vD);
    float density = ET.w;
    float zMid = lambda * dz;
#ifdef EPANECHNIKOV
    float scale = halfWidth * dz; // view depth per unit of the chord position w
    float rate = density * (1.0 - cc / vv) * halfWidth * rayLength; // optical depth per unit of w
    float w0 = (zMin - zMid) / scale;
    float w1 = (zMax - zMid) / scale;
    float opticalDepth = rate * profileIntegral(w0, w1);
#else
    float scale = dz / rayLength; // view depth per unit of world length
    float rate = density;
    float opticalDepth = density * (zMax - zMin) / dz * rayLength;
#endif
    float alpha = 1.0 - exp(-opticalDepth);

#ifdef SORTED
    fragColor = vec4(rgba.rgb, alpha);
#elif defined(DEPTH_SAMPLES)
    // eight survival draws, stratified: u_k = fract(u_0 + k / 8) leaves every
    // draw uniform and independent across fragments (each depth sample stays an
    // unbiased stochastic-transparency sample) but spreads a fragment's survivals
    // evenly over the eight samples (lower variance of the visibility estimate)
    float d[8];
    bool survived = false;
    float u0 = toUnit(randomSeed());
    for (int k = 0; k < 8; k++) {
        float u = fract(u0 + float(k) * 0.125);
        bool hit = u < alpha;
#ifdef CENTER_ORDER
        d[k] = hit ? depthSample(cZ) : 1.0;
#else
        d[k] = hit ? depthSample(survivorDepth(u, zMin, zMid, zMax, rate, scale)) : 1.0;
#endif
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
#ifdef OVERLAP
    // per depth sample, the probability that this segment's own first event
    // (distributed within the segment by its density profile) precedes it
    float vis = 0.0;
    for (int k = 0; k < 8; k++) {
        float sampleDepth = far * (k < 4 ? samples0[k] : samples1[k - 4]);
#ifdef EPANECHNIKOV
        float opticalDepthToSample = rate * profileIntegral(w0, clamp((sampleDepth - zMid) / scale, w0, w1));
#else
        float opticalDepthToSample = density * rayLength / dz * max(sampleDepth - zMin, 0.0);
#endif
        vis += sampleDepth >= zMax * (1.0 - 1e-6)
            ? 1.0 : clamp((1.0 - exp(-opticalDepthToSample)) / alpha, 0.0, 1.0);
    }
    vis *= 0.125;
#elif defined(CENTER_ORDER)
    float vis = fractionBehind(samples0, samples1, cZ);
#else
    float vis = fractionBehind(samples0, samples1, lambda * dz);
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
    float depth = survivorDepth(u, zMin, zMid, zMax, rate, scale);
#ifndef CENTER_ORDER // the quad's vertex depth is the center depth already
    gl_FragDepth = mapDepth(depth);
#endif
    fragColor = vec4(rgba.rgb, 1.0);
#ifdef TEMPORAL
    fragMotion = vec4(depth, vMotion);
#endif
#endif
}
