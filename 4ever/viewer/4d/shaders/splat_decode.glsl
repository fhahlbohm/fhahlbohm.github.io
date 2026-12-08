// Decode helpers for the packed primitive layout (pure functions, spliced into
// the render and slice shaders).

const float LN_SCALE_MIN = -12.0;
const float LN_SCALE_MAX = 9.0;

// one 8-bit log-scale code (0 = sentinel zero) -> linear scale
float decodeScale(uint code) {
    float lnStep = (LN_SCALE_MAX - LN_SCALE_MIN) / 254.0;
    return code == 0u ? 0.0 : exp(LN_SCALE_MIN + float(code - 1u) * lnStep);
}

// word3 low 3 bytes: per-axis log-scale codes -> linear scales
vec3 decodeScales(uint word3) {
    return vec3(decodeScale(word3 & 0xFFu), decodeScale((word3 >> 8u) & 0xFFu), decodeScale((word3 >> 16u) & 0xFFu));
}

// The 24-bit quaternion code is split across word2 (bytes 0,1) and word3 (byte 2).
uint quatCode(uint word2, uint word3) {
    return ((word2 >> 16u) & 0xFFu) | (((word2 >> 24u) & 0xFFu) << 8u) | (((word3 >> 24u) & 0xFFu) << 16u);
}

// Folded-octahedral axis (xy, 8+8 bit) + 8-bit angle  ->  unit quaternion (x, y, z, w = real part)
vec4 decodeQuatOctXy88R8(uint packed) {
    float pu = float(packed & 0xFFu) / 255.0 * 2.0 - 1.0;
    float pv = float((packed >> 8u) & 0xFFu) / 255.0 * 2.0 - 1.0;
    float theta = float((packed >> 16u) & 0xFFu) / 255.0 * 3.14159265358979;

    vec3 axis = vec3(pu, pv, 1.0 - abs(pu) - abs(pv));
    if (axis.z < 0.0)
        axis.xy = (1.0 - abs(axis.yx)) * sign(axis.xy);
    axis = normalize(axis);

    float halfTheta = theta * 0.5;
    return vec4(axis * sin(halfTheta), cos(halfTheta));
}

// motionData (RG32UI): word0 = right isoclinic quaternion (24-bit code) |
// temporal log-scale code << 24, word1 = range-coded 16-bit temporal mean
vec4 decodeRightQuat(uvec2 m) { return decodeQuatOctXy88R8(m.x & 0xFFFFFFu); }
float decodeTemporalScale(uvec2 m) { return decodeScale(m.x >> 24u); }
float decodeTemporalMean(uvec2 m, vec2 range) { return float(m.y & 0xFFFFu) * range.x + range.y; }
