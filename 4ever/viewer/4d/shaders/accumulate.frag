precision highp float;

// Progressive accumulation of the stochastic samples: a running mean of the
// sample images, ping-ponged between two float targets (no float blending
// needed). The alpha channel holds the per-pixel weight sum D of the mean (the
// effective sample count; see temporal.frag). uWeight = 1 / (sample index + 1)
// while every pixel holds the same number of samples (no reprojection since the
// last restart), else 0: per-pixel weights 1 / (D + 1).

uniform highp sampler2D tMean;
uniform highp sampler2D tSample;
uniform float uWeight;

out vec4 outColor;

void main() {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    vec3 current = texelFetch(tSample, pixel, 0).rgb;
    // the first sample replaces the mean outright (no history survives a restart)
    if (uWeight == 1.0) {
        outColor = vec4(current, 1.0);
        return;
    }
    vec4 mean = texelFetch(tMean, pixel, 0);
    float weight = uWeight > 0.0 ? uWeight : 1.0 / (mean.a + 1.0);
    outColor = vec4(mix(mean.rgb, current, weight), mean.a + 1.0);
}
