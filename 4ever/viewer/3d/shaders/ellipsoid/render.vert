precision highp float;

// Render pass, vertex stage: one silhouette quad per primitive (Gumhold,
// "Splatting Illuminated Ellipsoids with Depth Correction", VMV 2003). In the
// primitive's parameter space x~ = T^-1 (x - mean), where the
// ellipsoid is the unit sphere,
// the quad is the square circumscribing the silhouette circle seen from the
// camera. Emitted as a world-space quad, perspective-correct interpolation hands
// the fragment stage the parameter-space ray of its pixel, so the per-pixel
// ray evaluation is a cross product and a few dot products.
//
// The anti-aliasing filter of the reference renderer (an isotropic 3D filter
// whose variance follows the primitive's pixel footprint at its depth) is
// applied here per primitive and frame:
// the covariance is dilated and the density scaled by sqrt(det(S) / det(S')).
//
// Defines: SORTED (CPU-sorted back-to-front alpha blending) or STOCHASTIC
// (stochastic transparency with per-pixel depth), AA_FILTER,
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

in vec2 position;
#ifdef SORTED
in float splatIndex; // per-instance draw order -> primitive id (float is exact below 2^24)
#endif

out vec3 vT;        // parameter-space ray direction to this corner
out vec3 vD;        // world-space ray direction to this corner (same ray parameter as vT)
flat out vec4 rgba; // rgb = color, a = opacity
flat out vec4 ET;   // xyz = parameter-space eye position, w = density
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
    float filterVariance = filterScale * filterScale;
#else
    float filterVariance = 0.0;
#endif
    vec3 variance = scales * scales;
    vec3 dilated = variance + filterVariance;

    // opacity -> (peak) density with the undilated extent, then the determinant
    // dilation; the reference intersection through the center integrates the
    // density profile to 2 (constant) or 4/3 (epanechnikov) times max(scale)
#ifdef EPANECHNIKOV
    float density = -log(1.0 - 0.99 * cached.a) / (4.0 / 3.0 * max(scales.x, max(scales.y, scales.z)));
#else
    float density = -log(1.0 - 0.99 * cached.a) / (2.0 * max(scales.x, max(scales.y, scales.z)));
#endif
    vec3 radii = sqrt(dilated);
    density *= scales.x * scales.y * scales.z / (radii.x * radii.y * radii.z);
    if (!(density > 0.0))
        return;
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
    vec3 cornerT = eT / e2 + sqrt(1.0 - 1.0 / e2) * (position.x * xh + position.y * yh);
    vec3 corner = T * cornerT + mean;

    gl_Position = projectionMatrix * (viewMatrix * vec4(corner, 1.0));
    // flatten the quad's depth: near/far visibility is decided per pixel, so
    // only the camera plane may clip the quad
    gl_Position.z = clamp(2.0 * (z - near) / (far - near) - 1.0, -1.0, 1.0) * gl_Position.w;

    vT = cornerT - eT;
    vD = corner - cameraPos;
    rgba = vec4(cached.rgb, 1.0);
    ET = vec4(eT, density);
#ifdef STOCHASTIC
    primitiveId = uint(id);
#endif
}
