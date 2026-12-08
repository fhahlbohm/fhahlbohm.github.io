// Scene input of the present and PPISP passes: the scene is rendered at
// uFactor x uFactor the output resolution (2 with supersampling, else 1) and
// box-filtered down here.

uniform highp sampler2D tScene; // linear radiance at the render resolution
uniform int uFactor;

vec3 sceneRadiance(ivec2 pixel) {
    vec3 sum = vec3(0.0);
    for (int y = 0; y < uFactor; y++)
        for (int x = 0; x < uFactor; x++)
            sum += texelFetch(tScene, pixel * uFactor + ivec2(x, y), 0).rgb;
    return sum / float(uFactor * uFactor);
}
