precision highp float;

// Render pass, vertex stage: one silhouette quad per primitive (Gumhold,
// "Splatting Illuminated Ellipsoids with Depth Correction", VMV 2003). In the
// primitive's parameter space x~ = T^-1 (x - mean), where the
// alpha-cutoff ellipsoid (the Mahalanobis radius rho at which the Gaussian
// falls to the alpha floor) is the unit sphere,
// the quad is the square circumscribing the silhouette circle seen from the
// camera. Emitted as a world-space quad, perspective-correct interpolation hands
// the fragment stage the parameter-space ray of its pixel, so the per-pixel
// ray evaluation is a cross product and a few dot products.
//
// The anti-aliasing filter of the reference renderer (an isotropic 3D filter
// whose variance follows the primitive's pixel footprint at its depth) is
// applied here per primitive and frame:
// the covariance is dilated and the opacity scaled by the view-dependent
// density loss sqrt(det(S) v^T S^-1 v / det(S') v^T S'^-1 v).
//
// Defines: SORTED (CPU-sorted back-to-front alpha blending) or STOCHASTIC
// (stochastic transparency with per-pixel depth), AA_FILTER,
// HYBRID_CORE with DEPTH_SAMPLES (the quad only covers the core),
// TEMPORAL (temporal reuse; no vertex-stage work in 3D).

uniform highp sampler2D colorCache;   // rgb = view-dependent color, a = opacity
uniform highp usampler2D splatData;
uniform float uScaleModifier;         // global scale multiplier (GUI slider)
uniform mat4 viewMatrix;
uniform mat4 projectionMatrix;
uniform vec3 cameraPos;
uniform vec3 uForward;  // unit camera forward: view depth z(x) = dot(uForward, x - cameraPos)
uniform float near, far;
uniform float uMaxFocal; // max(fx, fy) in output pixels (also with supersampling)
uniform float uMinAlpha; // alpha floor

in vec2 position;
#ifdef SORTED
in float splatIndex; // per-instance draw order -> primitive id (float is exact below 2^24)
#endif

out vec3 vT;        // parameter-space ray direction to this corner
out float dZ;       // view depth of (corner - camera): the depth at ray parameter l is l * dZ
flat out vec4 rgba; // rgb = color, a = opacity
flat out vec4 ET;   // xyz = parameter-space eye position, w = rho^2
#ifdef STOCHASTIC
flat out uint primitiveId;
#endif

// @inject splat_decode

mat3 quatToMat3(vec4 q) {
    float x = q.x, y = q.y, z = q.z, w = q.w;
    float x2 = 2.0 * x, y2 = 2.0 * y, z2 = 2.0 * z;
    float xx = x * x2, yy = y * y2, zz = z * z2;
    float xy = x * y2, xz = x * z2, yz = y * z2;
    float wx = w * x2, wy = w * y2, wz = w * z2;
    return mat3(
        vec3(1.0 - (yy + zz), xy + wz, xz - wy),
        vec3(xy - wz, 1.0 - (xx + zz), yz + wx),
        vec3(xz + wy, yz - wx, 1.0 - (xx + yy))
    );
}

// variance of the anti-aliasing filter relative to the squared pixel footprint
const float AA_FILTER_SIZE = 1.0 / 11.0825270903; // 1 / (2 ln 255)

void main () {
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);

#ifdef SORTED
    int id = int(splatIndex);
#else
    int id = gl_InstanceID;
#endif
    ivec2 texel = ivec2(id % 2048, id / 2048);
    vec4 cached = texelFetch(colorCache, texel, 0);

    uvec4 p = texelFetch(splatData, texel, 0);
    vec3 mean = vec3(unpackHalf2x16(p.y), unpackHalf2x16(p.z).x);
    vec3 scales = decodeScales(p.w) * uScaleModifier;
    mat3 R = quatToMat3(decodeQuatOctXy88R8(quatCode(p.z, p.w)));
    float z = dot(uForward, mean - cameraPos);
#ifdef AA_FILTER
    float filterScale = z / uMaxFocal;
    float filterVariance = filterScale * filterScale * AA_FILTER_SIZE;
#else
    float filterVariance = 0.0;
#endif
    vec3 variance = scales * scales;
    vec3 dilated = variance + filterVariance;

    // view-dependent opacity dilation with the view direction in the local frame
    vec3 viewLocal = transpose(R) * normalize(mean - cameraPos);
    vec3 r2 = viewLocal * viewLocal;
    float detMulRayVar = dot(r2, vec3(variance.y * variance.z, variance.z * variance.x, variance.x * variance.y));
    float detMulRayVarDil = dot(r2, vec3(dilated.y * dilated.z, dilated.z * dilated.x, dilated.x * dilated.y));
    float opacity = cached.a * sqrt(clamp(detMulRayVar / detMulRayVarDil, 0.0, 1.0));
    if (!(opacity >= uMinAlpha))
        return;
    // the Mahalanobis radius at which this Gaussian falls to the alpha floor
    float rho2 = 2.0 * log(opacity / uMinAlpha);
    vec3 radii = sqrt(dilated * rho2);
    // T maps parameter space to world space (about the mean)
    mat3 T = R * mat3(radii.x, 0.0, 0.0, 0.0, radii.y, 0.0, 0.0, 0.0, radii.z);
    mat3 Tinv = mat3(1.0 / radii.x, 0.0, 0.0, 0.0, 1.0 / radii.y, 0.0, 0.0, 0.0, 1.0 / radii.z) * transpose(R);

    // eye in parameter space; the camera inside the primitive culls it like the reference
    vec3 eT = Tinv * (cameraPos - mean);
    float e2 = dot(eT, eT);
    if (e2 <= 1.0)
        return;

    // conservative depth cull: the support of the primitive along the view axis
    float zExtent = length(transpose(T) * uForward);
    if (z + zExtent < near || z - zExtent > far)
        return;

    // silhouette circle (center eT / e2, radius sqrt(1 - 1 / e2), in the plane
    // perpendicular to eT) and its circumscribing square, mapped to world space
    vec3 ez = eT * inversesqrt(e2);
    vec3 ref = abs(ez.z) < 0.9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
    vec3 xh = normalize(cross(ref, ez));
    vec3 yh = cross(ez, xh);
#if defined(HYBRID_CORE) && defined(DEPTH_SAMPLES)
    // the depth samples only take the core (alpha >= 0.05): the quad
    // circumscribes its sphere of squared radius core2
    float core2 = min(log(opacity / 0.05) / log(opacity / uMinAlpha), 1.0);
    if (!(core2 > 0.0))
        return;
    vec3 cornerT = eT * (core2 / e2) + sqrt(core2 * (1.0 - core2 / e2)) * (position.x * xh + position.y * yh);
#else
    vec3 cornerT = eT / e2 + sqrt(1.0 - 1.0 / e2) * (position.x * xh + position.y * yh);
#endif
    vec3 corner = T * cornerT + mean;

    gl_Position = projectionMatrix * (viewMatrix * vec4(corner, 1.0));
    // flatten the quad's depth: near/far visibility is decided per pixel, so
    // only the camera plane may clip the quad
    gl_Position.z = clamp(2.0 * (z - near) / (far - near) - 1.0, -1.0, 1.0) * gl_Position.w;

    vT = cornerT - eT;
    dZ = dot(uForward, corner - cameraPos);
    rgba = vec4(cached.rgb, opacity);
    ET = vec4(eT, rho2);
#ifdef STOCHASTIC
    primitiveId = uint(id);
#endif
}
