precision highp float;

// Temporal reuse of the stochastic accumulation after a camera move or a time
// step (Windisch et al., "SteadySplats", arXiv 2610.05576): instead of
// restarting, the running mean is reprojected and continued as a self-
// normalized estimator whose history decays by a per-frame factor delta. With
// D the per-pixel weight sum (the mean's alpha channel), one new sample gives
//   D' = delta * D + 1,   C' = mix(C, sample, 1 / D').
// Static views keep delta = 1 (accumulate.frag), which is the plain running
// mean; while moving, the history is capped at the steady state of the nominal
// history weight (D <= 1 / (1 - deltaBar)), where the recursion is an
// exponential moving average with new-sample weight 1 - deltaBar.
//
// Reprojection: the pixel's view depth and the world displacement of its
// primitives since the previous frame come from the sample's motion target;
// pixels without a surface reproject at the far plane.
// The history is read with a 4x4 Catmull-Rom filter. Soft rejection instead of
// color clamping: with m the L-inf distance of the history from the mean of the
// current 3x3 samples in YCoCg, normalized by max(gamma * std, eMin) with gamma
// shrinking from 4 (still) to 1 (>= 4 output pixels of motion), the history
// weight becomes deltaBar * min(1, 1 / m). History from outside the viewport
// (or within two pixels of its border) is dropped.

uniform highp sampler2D tMean;   // previous running mean, a = weight sum D
uniform highp sampler2D tSample; // current sample
uniform highp sampler2D tMotion; // current view depth (0 = no surface), xyz = world displacement
uniform mat4 uReproject;         // current view space -> previous clip space
uniform mat4 uPrevViewProj;      // world -> previous clip space (displacements)
uniform vec4 uUnproject;         // 1 / P00, 1 / P11, P02, P12 of the current projection
uniform vec2 uSize;              // render size in pixels
uniform float uFactor;           // render pixels per output pixel
uniform float far;
uniform float uHistoryWeight;    // nominal history weight deltaBar

out vec4 outColor;

vec3 toYCoCg(vec3 c) {
    return vec3(0.25 * c.r + 0.5 * c.g + 0.25 * c.b, 0.5 * (c.r - c.b), 0.5 * c.g - 0.25 * (c.r + c.b));
}

// 4x4 Catmull-Rom filter of the history at `pos` (pixel units, centers at +0.5)
vec3 sampleHistory(vec2 pos) {
    vec2 p = pos - 0.5;
    vec2 f = fract(p);
    ivec2 base = ivec2(floor(p)) - 1;
    // filled element-wise: Mali drivers reject array constructors ("no default precision")
    vec2 w[4];
    w[0] = f * (-0.5 + f * (1.0 - 0.5 * f));
    w[1] = 1.0 + f * f * (-2.5 + 1.5 * f);
    w[2] = f * (0.5 + f * (2.0 - 1.5 * f));
    w[3] = f * f * (-0.5 + 0.5 * f);
    ivec2 last = ivec2(uSize) - 1;
    vec3 sum = vec3(0.0);
    for (int j = 0; j < 4; j++)
        for (int i = 0; i < 4; i++)
            sum += w[i].x * w[j].y * texelFetch(tMean, clamp(base + ivec2(i, j), ivec2(0), last), 0).rgb;
    return max(sum, 0.0);
}

void main() {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    vec3 current = texelFetch(tSample, pixel, 0).rgb;
    vec4 motion = texelFetch(tMotion, pixel, 0);

    // previous pixel position of this pixel's surface
    float z = motion.x > 0.0 ? motion.x : far;
    vec2 ndc = gl_FragCoord.xy / uSize * 2.0 - 1.0;
    vec3 view = vec3((ndc + uUnproject.zw) * uUnproject.xy, -1.0) * z;
    vec4 prevClip = uReproject * vec4(view, 1.0);
    prevClip -= uPrevViewProj * vec4(motion.yzw, 0.0);
    vec2 prevPixel = (prevClip.xy / prevClip.w * 0.5 + 0.5) * uSize;
    if (!(prevClip.w > 0.0 && all(greaterThanEqual(prevPixel, vec2(2.0))) && all(lessThanEqual(prevPixel, uSize - 2.0)))) {
        outColor = vec4(current, 1.0);
        return;
    }
    vec3 history = sampleHistory(prevPixel);
    float weightSum = min(texelFetch(tMean, ivec2(prevPixel), 0).a, 1.0 / (1.0 - uHistoryWeight));

    // moments of the current samples in the 3x3 neighborhood
    ivec2 last = ivec2(uSize) - 1;
    vec3 m1 = vec3(0.0), m2 = vec3(0.0);
    for (int dy = -1; dy <= 1; dy++)
        for (int dx = -1; dx <= 1; dx++) {
            vec3 c = toYCoCg(texelFetch(tSample, clamp(pixel + ivec2(dx, dy), ivec2(0), last), 0).rgb);
            m1 += c;
            m2 += c * c;
        }
    m1 /= 9.0;
    vec3 sigma = sqrt(max(m2 / 9.0 - m1 * m1, 0.0));

    // soft rejection with velocity-adaptive confidence bounds
    float velocity = length(prevPixel - gl_FragCoord.xy) / uFactor;
    float gamma = mix(4.0, 1.0, min(velocity / 4.0, 1.0));
    vec3 extent = max(gamma * sigma, vec3(0.01, 0.005, 0.005));
    vec3 d = abs(toYCoCg(history) - m1) / extent;
    float m = max(d.x, max(d.y, d.z));
    float delta = m > 1.0 ? uHistoryWeight / m : uHistoryWeight;

    float D = delta * weightSum + 1.0;
    outColor = vec4(mix(history, current, 1.0 / D), D);
}
