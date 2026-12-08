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
//   slice0 = conditional mean xyz, opacity * temporal marginal (0 = culled)
//   slice1 = conditional covariance S11, S12, S13, S22
//   slice2 = S23, S33, A11, A12
//   slice3 = A13, A22, A23, A33, with A = det(S) S^-1 accumulated as a sum of
//            positive terms (the numerator of the view-dependent opacity
//            dilation, cancellation-free like the reference)

// @inject splat_decode

uniform highp usampler2D splatData;
uniform highp usampler2D motionData;
uniform vec2 uTemporalRange; // temporal mean = code16 * x + y
uniform float uTime;         // normalized time in [0, 1]
uniform float uScaleModifier;

layout(location = 0) out vec4 slice0;
layout(location = 1) out vec4 slice1;
layout(location = 2) out vec4 slice2;
layout(location = 3) out vec4 slice3;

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

    // temporal marginal of the Gaussian
    float marginal = exp(-0.5 * dt * dt * m44Rcp);
    slice0 = vec4(mean, opacity * marginal);
    slice1 = vec4(dot(C1, C1), dot(C1, C2), dot(C1, C3), dot(C2, C2));

    // A = sum_j r_j r_j^T prod_{k != j} var_k / m44 (r_j: spatial part of column j of R)
    vec4 v = scale * scale;
    vec4 w = vec4(v.y * v.z * v.w, v.x * v.z * v.w, v.x * v.y * v.w, v.x * v.y * v.z) * m44Rcp;
    vec3 r1 = vec3(R1.x, R2.x, R3.x), r2 = vec3(R1.y, R2.y, R3.y);
    vec3 r3 = vec3(R1.z, R2.z, R3.z), r4 = vec3(R1.w, R2.w, R3.w);
    mat3 A = w.x * outerProduct(r1, r1) + w.y * outerProduct(r2, r2)
           + w.z * outerProduct(r3, r3) + w.w * outerProduct(r4, r4);
    slice2 = vec4(dot(C2, C3), dot(C3, C3), A[0][0], A[0][1]);
    slice3 = vec4(A[0][2], A[1][1], A[1][2], A[2][2]);
}
