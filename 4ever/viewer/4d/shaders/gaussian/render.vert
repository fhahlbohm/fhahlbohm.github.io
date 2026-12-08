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
// TEMPORAL (temporal reuse: the world displacement of the conditional mean since
// the previous frame's slice).

uniform highp sampler2D colorCache;   // rgb = view-dependent color, a = opacity
uniform highp sampler2D slice0;       // the time-conditioned primitives (slice pass)
uniform highp sampler2D slice1;
uniform highp sampler2D slice2;
uniform highp sampler2D slice3;
#ifdef TEMPORAL
uniform highp sampler2D prevSlice0;   // slice0 of the previous frame's time
uniform bool uSliceMoved;             // the time changed since the previous frame
#endif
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
#ifdef CENTER_ORDER
flat out float cZ;  // view depth of the center: the global sort's key
#endif
#endif
#ifdef TEMPORAL
flat out vec3 vMotion;
#endif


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

    vec4 s0 = texelFetch(slice0, texel, 0);
    if (!(s0.w > 0.0))
        return;
    vec4 s1 = texelFetch(slice1, texel, 0);
    vec4 s2 = texelFetch(slice2, texel, 0);
    vec3 mean = s0.xyz;
    float z = dot(uForward, mean - cameraPos);
#ifdef CENTER_ORDER
    cZ = z;
#endif
#ifdef AA_FILTER
    float filterScale = z / uMaxFocal;
    float filterVariance = filterScale * filterScale * AA_FILTER_SIZE;
#else
    float filterVariance = 0.0;
#endif

    // view-dependent opacity dilation: v^T adj(S + f I) v = v^T A v + f (tr(S) - v^T S v) + f^2
    vec4 s3 = texelFetch(slice3, texel, 0);
    mat3 S = mat3(s1.x, s1.y, s1.z, s1.y, s1.w, s2.x, s1.z, s2.x, s2.y);
    mat3 A = mat3(s2.z, s2.w, s3.x, s2.w, s3.y, s3.z, s3.x, s3.z, s3.w);
    vec3 v = normalize(mean - cameraPos);
    float detMulRayVar = dot(v, A * v);
    float rejection = s1.x + s1.w + s2.y - dot(v, S * v);
    float detMulRayVarDil = detMulRayVar + filterVariance * (rejection + filterVariance);
    float opacity = s0.w * sqrt(clamp(detMulRayVar / detMulRayVarDil, 0.0, 1.0));
    if (!(opacity >= uMinAlpha))
        return;
    float rho2 = 2.0 * log(opacity / uMinAlpha);
    float rho = sqrt(rho2);

    // Cholesky factor L of the dilated conditional covariance: T = L
    float L11 = sqrt(s1.x + filterVariance);
    float L21 = s1.y / L11;
    float L31 = s1.z / L11;
    float L22 = sqrt(s1.w + filterVariance - L21 * L21);
    float L32 = (s2.x - L21 * L31) / L22;
    float L33 = sqrt(s2.y + filterVariance - L31 * L31 - L32 * L32);
    if (!(L33 > 0.0)) // a near-singular slice that fp32 pushed indefinite
        return;
    mat3 T = rho * mat3(L11, L21, L31, 0.0, L22, L32, 0.0, 0.0, L33);
    // inverse of the lower-triangular factor
    float i11 = 1.0 / L11, i22 = 1.0 / L22, i33 = 1.0 / L33;
    float i21 = -L21 * i11 * i22;
    float i32 = -L32 * i22 * i33;
    float i31 = -(L31 * i11 + L32 * i21) * i33;
    mat3 Tinv = mat3(i11, i21, i31, 0.0, i22, i32, 0.0, 0.0, i33) / rho;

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
#ifdef TEMPORAL
    vMotion = uSliceMoved ? mean - texelFetch(prevSlice0, texel, 0).xyz : vec3(0.0);
#endif
}
