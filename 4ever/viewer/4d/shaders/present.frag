precision highp float;

// Presents the scene (the accumulated mean of stochastic transparency, or the
// supersampled blend of sorted files) when no PPISP pass runs: radiance clamped
// to [0, 1] over the black background.

// @inject downsample

out vec4 outColor;

void main() {
    outColor = vec4(clamp(sceneRadiance(ivec2(gl_FragCoord.xy)), 0.0, 1.0), 1.0);
}
