precision highp float;

// Slice pass: one texel per primitive (splatData layout), rerun whenever the
// time changes. Conditions each 4D primitive on the current time, exactly like
// the reference renderer: the 4D rotation from the isoclinic quaternion pair,
// the cancellation-free Schur complement C C^T (rows of R S projected onto the
// complement of the temporal row), and the conditional mean. The render pass
// reads the results (float targets) and only adds the view-dependent
// anti-aliasing filter.
//
// Outputs:
//   slice0 = conditional mean xyz, density (0 = culled)
//   slice1 = k-scaled conditional covariance S11, S12, S13, S22
//   slice2 = S23, S33, sqrt(det(S)) (in closed form), unused

// @inject splat_decode

uniform highp usampler2D splatData;
uniform highp usampler2D motionData;
uniform vec2 uTemporalRange; // temporal mean = code16 * x + y
uniform float uTime;         // normalized time in [0, 1]
uniform float uScaleModifier;

layout(location = 0) out vec4 slice0;
layout(location = 1) out vec4 slice1;
layout(location = 2) out vec4 slice2;

void main() {
    ivec2 texel = ivec2(gl_FragCoord.xy);
    uvec4 p = texelFetch(splatData, texel, 0);
    uvec2 m = texelFetch(motionData, texel, 0).xy;

    // 4D rotation from the left / right isoclinic quaternions (real part first
    // in the reference: a, b, c, d and p, q, r, s)
    vec4 lq = decodeQuatOctXy88R8(quatCode(p.z, p.w));
    vec4 rq = decodeRightQuat(m);
    float a = lq.w, b = lq.x, c = lq.y, d = lq.z;
    float pr = rq.w, q = rq.x, r = rq.y, s = rq.z;
    vec4 R1 = vec4(a*pr - b*q - c*r - d*s, -a*q - b*pr + c*s - d*r, -a*r - b*s - c*pr + d*q, -a*s + b*r - c*q - d*pr);
    vec4 R2 = vec4(a*q + b*pr + c*s - d*r, a*pr - b*q + c*r + d*s, a*s - b*r - c*q - d*pr, -a*r - b*s + c*pr - d*q);
    vec4 R3 = vec4(a*r - b*s + c*pr + d*q, -a*s - b*r - c*q + d*pr, a*pr + b*q - c*r + d*s, a*q - b*pr - c*s - d*r);
    vec4 R4 = vec4(a*s + b*r - c*q + d*pr, a*r - b*s - c*pr - d*q, -a*q + b*pr - c*s - d*r, a*pr + b*q + c*r - d*s);

    vec4 scale = vec4(decodeScales(p.w), decodeTemporalScale(m)) * uScaleModifier;
    vec4 RS1 = R1 * scale, RS2 = R2 * scale, RS3 = R3 * scale, RS4 = R4 * scale;
    float m14 = dot(RS1, RS4), m24 = dot(RS2, RS4), m34 = dot(RS3, RS4), m44 = dot(RS4, RS4);
    float m44Rcp = 1.0 / m44;
    float dt = uTime - decodeTemporalMean(m, uTemporalRange);

    // cancellation-free Schur complement: C C^T with the rows of R S projected
    // onto the complement of the temporal row
    vec4 C1 = RS1 - m14 * m44Rcp * RS4;
    vec4 C2 = RS2 - m24 * m44Rcp * RS4;
    vec4 C3 = RS3 - m34 * m44Rcp * RS4;
    vec3 spatialMean = vec3(unpackHalf2x16(p.y), unpackHalf2x16(p.z).x);
    vec3 mean = spatialMean + vec3(m14, m24, m34) * (dt * m44Rcp);
    float opacity = float((p.x >> 24u) & 0xFFu) / 255.0;

    // the slice's support shrinks by k, cut off like the ray-ellipsoid
    // intersection once the normalized squared temporal distance reaches 0.99;
    // the reference intersection through the center integrates the density
    // profile to 2 (constant) or 4/3 (epanechnikov) times max(scale), and the
    // slice of the epanechnikov profile 1 - r^2 has its peak density scaled by k
    float k = 1.0 - dt * dt * m44Rcp;
    vec3 spatialScale = scale.xyz;
#ifdef EPANECHNIKOV
    float density = k * -log(1.0 - 0.99 * opacity) / (4.0 / 3.0 * max(spatialScale.x, max(spatialScale.y, spatialScale.z)));
#else
    float density = -log(1.0 - 0.99 * opacity) / (2.0 * max(spatialScale.x, max(spatialScale.y, spatialScale.z)));
#endif
    slice0 = vec4(mean, k > 1.0 - 0.99 ? density : 0.0);
    slice1 = k * vec4(dot(C1, C1), dot(C1, C2), dot(C1, C3), dot(C2, C2));
    // sqrt(det(S)) = k^1.5 s_x s_y s_z s_t / sqrt(m44)
    float sqrtDet = k * sqrt(max(k, 0.0)) * scale.x * scale.y * scale.z * scale.w * sqrt(m44Rcp);
    slice2 = vec4(k * dot(C2, C3), k * dot(C3, C3), sqrtDet, 0.0);
}
