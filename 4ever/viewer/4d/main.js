import {
    fetchFile, loadModel, chooseModel, readUrlWithProgress,
    captureDefines, APPEARANCE_NAMES,
    COLOR_ACTIVATION_NAMES, RESIDUAL_ACTIVATION_NAMES,
    buildMlpLayers, referenceCaptureColor, halfToFloat,
    ppispHomography, unboundedRadiance,
} from "./utils.js";

// Three.js viewer for .4ever exports of dynamic scenes made of 4D Gaussians or
// 4D ellipsoids; the file's primitive picks the render and slice shaders
// (shaders/gaussian/, shaders/ellipsoid/) once at load time. A slice pass
// conditions every primitive on the current time (rerun only when the time
// changes). The resulting 3D Gaussians are evaluated at their maximum along
// each pixel ray, inside a silhouette quad that bounds their alpha-cutoff
// ellipsoid; the resulting 3D ellipsoids (constant density or the
// epanechnikov falloff) are intersected exactly with every pixel ray, inside
// a silhouette quad that bounds each of them.
// Every frame uses stochastic transparency with progressive accumulation, which
// converges to exact per-pixel sorting (up to a small bias of the alpha-corrected
// samples, see README).
// Camera moves and time steps reproject the accumulation instead of restarting
// it (temporal reuse, shaders/temporal.frag).
// The per-primitive view-dependent color color_activation(base + residual(dir))
// comes from one of six appearance models (SH, SV, NASG, NASGabor, Neural, SB),
// evaluated in a capture pass that reruns only when the camera moves. The
// Benchmark GUI folder times the file's baked test-set viewpoints at a fixed
// viewport. See README.md.

// Three.js and lil-gui are loaded on demand once a model is picked
let THREE, OrbitControls, GUI;
async function loadRenderingLibraries() {
    [THREE, { OrbitControls }, { default: GUI }] = await Promise.all([
        import("three"), import("three/addons/controls/OrbitControls.js"), import("lil-gui"),
    ]);
}

// benchmark settings (GUI folder "Benchmark"), snapshotted when a run starts
const BENCH_RESOLUTIONS = {
    "360p": [640, 360], "480p": [854, 480], "720p": [1280, 720],
    "1080p": [1920, 1080], "1440p": [2560, 1440], "2160p": [3840, 2160],
};
const benchSettings = {
    resolution: "720p",
    repeats: 10,         // timed renders per view
};

// render mode names of the reference renderers (header field), per primitive
const RENDER_MODE_NAMES = {
    gaussian: [
        "global sort",
        "hybrid transparency",
        "hybrid transparency w/ global sort for the tail",
        "hybrid transparency w/ the tail sorted per tile",
    ],
    ellipsoid: [
        "global sort w/o overlap",
        "hybrid transparency w/o overlap",
        "hybrid transparency w/ overlap",
        "hybrid transparency w/ overlap and global sort for the tail",
        "hybrid transparency w/ overlap and the tail sorted per tile",
    ],
};
const MAX_SAMPLE_OPTIONS = [1, 16, 64, 256, 1024, 4096];
// temporal reuse: nominal per-frame history weight while moving (deltaBar in
// shaders/temporal.frag); the low-noise alpha-corrected samples gain most from a
// shorter history, which limits the blur of the reprojected history
const HISTORY_WEIGHT = { plain: 0.7, alphaCorrected: 0.4 };

const state = {
    // "full" | "base" | "residual"; drives renderBase / renderResidual, the
    // reference renderer's debug switches
    shading: "full",
    sigma: 3.329,          // Gaussians: cutoff in std-devs; minAlpha = exp(-sigma^2/2). 3.329 -> 1/255
    renderBase: true,      // off = |full - base-only| visualization
    renderResidual: true,  // off = base color only (residual eval skipped)
    scaleModifier: 1.0,    // global scale multiplier
    ppisp: true,           // screen-space PPISP pass (files of PPISP-trained models)
    // target precision for files with radiance above 1: "fp16" is exact, "rgba8"
    // halves the bandwidth but clips (the blend target of sorted files, the
    // per-sample target of stochastic ones)
    blendTarget: "fp16",
    samplesPerFrame: 1,    // stochastic transparency: samples accumulated per displayed frame
    alphaCorrection: true, // stochastic transparency: alpha-corrected (needs float targets)
    maxSamples: 256,       // stochastic transparency: progressive accumulation stops here
    temporalReuse: true,   // stochastic transparency: reproject the accumulation on motion (needs float targets)
    time: 0.0,             // seconds since the first frame
    playing: true,         // the sequence plays from the start
    speed: 1.0,            // playback rate
    loop: true,            // wrap around at the end (else stop)
    // false: half native DPR on high-DPI, 16-bit alpha correction targets; true:
    // native DPR capped at 2, 32-bit targets where float blending allows
    highQuality: false,
    supersampling: false,  // render at 2x2 the output resolution, box-filtered down
    testView: -1,          // baked test-set viewpoint index (-1 = free camera)
    // capture stage, decided by the startup probe: fragment (default) or vertex
    // (fallback for drivers with broken fragment-stage integer fetches)
    mlpMode: "capture-fragment",
    // MLP weight backing: "uniform" (vec4 array, default when it fits the device
    // limit) or "texture" (always available)
    weightSource: "uniform",
    // MLP precision: "fp16" matches the reference implementation and is ~2x faster
    // on mobile; desktop drivers run mediump as fp32 anyway
    precision: "fp16",
};

// bottom-centered overlay stack for the benchmark panel and the error field
function overlayContainer() {
    let c = document.getElementById("overlays");
    if (!c) {
        c = document.createElement("div");
        c.id = "overlays";
        // full-width click-transparent strip: children center and shrink to fit
        // above the player bar
        c.style.cssText = "position:absolute;bottom:64px;left:0;right:0;" +
            "display:flex;flex-direction:column;align-items:center;gap:8px;" +
            "z-index:98;pointer-events:none;";
        document.body.append(c);
    }
    return c;
}
const OVERLAY_BASE_CSS = "border-radius:8px;padding:12px 14px;box-sizing:border-box;" +
    "font:12px ui-monospace,monospace;white-space:pre-wrap;overflow-wrap:break-word;" +
    "max-width:calc(100vw - 16px);overflow:auto;pointer-events:auto;";

// visible error reporting (mobile browsers have no reachable console)
function showFatal(msg) {
    let el = document.getElementById("fatal");
    if (!el) {
        el = document.createElement("div");
        el.id = "fatal";
        el.style.cssText = OVERLAY_BASE_CSS +
            "background:#3a0d0d;color:#ffb4b4;border:1px solid #a33;order:2;max-height:45vh;";
        overlayContainer().append(el);
    }
    el.textContent += (el.textContent ? "\n" : "") + msg;
    console.error(msg);
}

async function main() {
    // --- gallery: pick a model (a manifest card, or ?model=URL) ---
    const gallery = document.getElementById("gallery");
    const sections = document.getElementById("gallery-sections");
    const loading = document.getElementById("loading");
    const progressFill = document.getElementById("progress-fill");
    const progressLabel = document.getElementById("progress-label");

    const manifest = await fetchFile("./models.json", "json").catch(() => ({ models: [] }));
    const params = new URLSearchParams(location.search);
    const urlModel = params.get("model");
    let model;
    let sceneName;
    let speed; // start playback rate of a gallery entry
    let librariesReady = null;
    while (true) {
        const source = urlModel ? { url: urlModel } : await chooseModel(sections, manifest);
        speed = source.speed;
        document.getElementById("fatal")?.remove(); // the error of a previous pick
        librariesReady ??= loadRenderingLibraries(); // in parallel with the model download
        const label = source.name ?? source.url;
        // gallery name (with the variant label), or the file's basename for direct ?model= links
        sceneName = source.name ?? source.url.split(/[?#]/)[0].split("/").pop().replace(/\.4ever$/, "");
        loading.hidden = false;
        progressFill.style.width = "0%";
        const onProgress = (frac) => {
            const pct = Math.round(frac * 100);
            progressFill.style.width = pct + "%";
            progressLabel.innerText = `${label} — ${pct}%`;
        };
        try {
            const buffer = await readUrlWithProgress(source.url, onProgress);
            model = loadModel(buffer);
            break;
        } catch (err) {
            loading.hidden = true;
            if (urlModel) throw err; // no gallery to fall back to
            showFatal(err.message); // e.g. a static scene, which belongs to the 3D viewer
        }
    }
    loading.hidden = true;
    gallery.classList.add("hidden");
    await librariesReady;

    const canvas = document.getElementById("canvas");
    canvas.addEventListener("webglcontextlost", (e) => {
        e.preventDefault();
        // no restore path: the host payloads are gone
        renderer.setAnimationLoop(null);
        showFatal("WebGL context lost — the GPU workload is likely too heavy for this device.");
    });
    const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, depth: false });
    renderer.autoClear = false;
    renderer.debug.onShaderError = (gl, program, vs, fs) => {
        const log = (s) => (gl.getShaderInfoLog(s) || "").trim();
        showFatal(`Shader compile/link failed:\nprogram: ${(gl.getProgramInfoLog(program) || "").trim()}` +
            `\nvertex: ${log(vs)}\nfragment: ${log(fs)}`);
    };

    const { numSplats, textureWidth, textureHeight } = model;
    const gaussian = model.primitive === "gaussian";
    // the time-conditioned primitives change every frame of playback, so every
    // order (the global sort's by center depth included) is resolved by
    // stochastic transparency
    const stochastic = true;
    // the Gaussians' hybrid transparency modes: the alpha-corrected passes keep
    // the core and the tail apart (render.frag, resolve.frag)
    const hybridCore = gaussian && stochastic && model.renderMode !== 0;
    const hybridDefine = hybridCore ? "#define HYBRID_CORE\n" : "";
    const duration = Math.max(model.timeRange[1] - model.timeRange[0], 0);
    const normalizedTime = () => (duration > 0 ? Math.min(Math.max(state.time / duration, 0), 1) : 0);
    // ?residual=0 / ?base=0 preset the capture toggles
    if (params.get("residual") === "0") state.renderResidual = false;
    if (params.get("base") === "0") state.renderBase = false;
    state.shading = !state.renderResidual ? "base" : (!state.renderBase ? "residual" : "full");
    const isNeural = model.appearance === "neural";
    const bytesPerSplat = 24 + 4 * model.paramTexData.reduce((s, t) => s + t.components, 0);
    const sceneInfo = {
        primitive: gaussian ? "Gaussian" : `ellipsoid (${model.epanechnikov ? "epanechnikov" : "constant"})`,
        splats: numSplats.toLocaleString(),
        fileSize: `${(model.fileBytes / 1024 / 1024).toFixed(1)} MB (${bytesPerSplat} B/primitive)`,
        renderMode: `${model.renderMode} (${RENDER_MODE_NAMES[model.primitive][model.renderMode]})`,
        transparency: !stochastic ? "sorted alpha blending" : model.renderMode === 0 ? "stochastic (primitive order)"
            : hybridCore ? "stochastic (per-pixel core, order-independent tail)" : "stochastic (per-pixel order)",
        antialiasing: model.aaFilter ? "on" : "off",
        ppisp: model.ppisp ? `baked (${model.testCameras.length} views)` : "no",
        duration: `${duration.toFixed(2)} s`,
        fps: `${model.fps.toFixed(1)} Hz`,
        appearance: APPEARANCE_NAMES[model.appearance],
        baseRange: `[${model.baseOffset.toFixed(2)}, `
            + `${(model.baseOffset + 255 * model.baseScale).toFixed(2)}]`,
        baseActivation: model.baseExp ? "exp" : "none",
        colorActivation: COLOR_ACTIVATION_NAMES[model.colorActivation],
        // for SV/NASG/NASGabor/SB the residual activation is pre-applied at export
        residualActivation: RESIDUAL_ACTIVATION_NAMES[model.residualActivation]
            + (["sv", "nasg", "nasgabor", "sb"].includes(model.appearance) ? " (baked)" : ""),
        testViews: String(model.testCameras.length),
    };
    const perf = { frameTime: "—", sortTime: "—", samples: "—" };
    let fpsCtrl = null;
    let sortCtrl = null;
    let samplesCtrl = null;
    let benchCtrl = null;
    const BENCH_BUTTON_LABEL = "Benchmark";

    // --- camera + controls (world up from the header; initial pose = baked test view 0) ---
    const worldUp = new THREE.Vector3(...model.camUp).normalize();
    const camera = new THREE.PerspectiveCamera(60, 1, model.near, model.far);
    camera.up.copy(worldUp);
    const controls = new OrbitControls(camera, canvas);
    let cameraChanged = true;
    let timeChanged = true;

    // Pose the camera on a baked test view: position and forward from the c2w
    // (columns right/down/forward), vertical fov from the intrinsics, orbit target
    // on the view ray near the scene center. World up is kept, which levels any
    // roll exactly as the first controls.update() would.
    const _basisX = new THREE.Vector3(), _basisY = new THREE.Vector3(), _basisZ = new THREE.Vector3();
    const _rot = new THREE.Matrix4();
    function applyTestViewPose(cam) {
        const m = cam.c2w;
        camera.position.set(m[3], m[7], m[11]);
        camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(cam.height / (2 * cam.fy)));
        camera.updateProjectionMatrix();
        const forward = new THREE.Vector3(m[2], m[6], m[10]).normalize();
        const center = new THREE.Vector3(...model.camCenter);
        const along = Math.max(center.sub(camera.position).dot(forward), 0.25 * model.camDistance);
        controls.target.copy(camera.position).addScaledVector(forward, along);
        camera.up.copy(worldUp);
        camera.lookAt(controls.target);
        state.time = cam.timestamp * duration;
        timeChanged = true;
    }

    if (model.testCameras.length) {
        const startView = Math.min(Math.max(Number(params.get("view")) || 0, 0), model.testCameras.length - 1);
        state.testView = startView;
        applyTestViewPose(model.testCameras[startView]);
    } else {
        // header hint fallback: orbit start on the +x axis of the scene center
        const center = new THREE.Vector3(...model.camCenter);
        camera.position.copy(center).add(new THREE.Vector3(model.camDistance, 0, 0));
        camera.lookAt(center);
        controls.target.copy(center);
    }
    // ?time= (seconds) overrides the start time
    if (params.has("time")) state.time = Math.min(Math.max(Number(params.get("time")) || 0, 0), duration);
    // ?speed= or the gallery entry sets the start playback rate (e.g., 0.25 for fast motion)
    state.speed = Number(params.get("speed")) || speed || state.speed;

    // --- capture-stage probe reference (CPU ground truth), computed before the textures drop the host payloads ---
    const PROBE_SPLATS = 64;
    const nProbe = Math.min(PROBE_SPLATS, numSplats);
    const probeExpected = new Uint8Array(nProbe * 4);
    {
        const layers = isNeural ? buildMlpLayers(model) : null;
        const camPos = camera.position.toArray();
        const opts = { renderBase: state.renderBase, renderResidual: state.renderResidual };
        for (let i = 0; i < nProbe; i++)
            probeExpected.set(referenceCaptureColor(model, layers, i, camPos, opts), i * 4);
    }

    // --- GPU textures (payloads uploaded exactly as stored in the file) ---
    // each host copy is dropped right after its upload (three would otherwise keep it for the
    // texture's lifetime; SV's 112 B/primitive can exceed a mobile tab's memory budget)
    const makeIntTex = (data, components = 4) => {
        const tex = new THREE.DataTexture(
            data, textureWidth, textureHeight,
            components === 2 ? THREE.RGIntegerFormat : THREE.RGBAIntegerFormat,
            THREE.UnsignedIntType
        );
        tex.minFilter = THREE.NearestFilter;
        tex.magFilter = THREE.NearestFilter;
        tex.needsUpdate = true;
        renderer.initTexture(tex); // upload now
        tex.image.data = null;
        return tex;
    };
    const splatTexture = makeIntTex(model.splatData);
    model.splatData = null;
    const motionTexture = makeIntTex(model.motionData, 2);
    model.motionData = null;
    // per-primitive residual parameter textures (fp16 streams, or the packed SH
    // coefficient levels — the loader reports each texture's u32 components)
    const paramTextures = model.paramTexData.map((t) => {
        const tex = makeIntTex(t.data, t.components);
        t.data = null; // the entry stays: captureDefines reads paramTexData.length
        return tex;
    });
    // MLP weights (Neural only): raw fp16 bits in a 64-wide RGBA16F texture, texel
    // t at (t % 64, t / 64), mirrored by W() in eval_neural.glsl
    let weightsTexture = null;
    let weightsFloat = null;
    let uniformWeightsFit = false;
    let maxUniformVec = 0;
    if (isNeural) {
        const WEIGHTS_W = 64;
        const weightsH = Math.ceil(model.nWeightTexels / WEIGHTS_W);
        const weightsData = new Uint16Array(WEIGHTS_W * weightsH * 4);
        weightsData.set(model.weightData);
        weightsTexture = new THREE.DataTexture(
            weightsData, WEIGHTS_W, weightsH, THREE.RGBAFormat, THREE.HalfFloatType
        );
        weightsTexture.minFilter = THREE.NearestFilter;
        weightsTexture.magFilter = THREE.NearestFilter;
        weightsTexture.needsUpdate = true;
        // fp16 → fp32 weights for the uniform-array backing (flat vec4 stream)
        weightsFloat = new Float32Array(model.nWeightTexels * 4);
        for (let i = 0; i < weightsFloat.length; i++) weightsFloat[i] = halfToFloat(model.weightData[i]);
        // the uniform-array backing is offered only if it fits the smaller stage limit
        const gl = renderer.getContext();
        maxUniformVec = Math.min(
            gl.getParameter(gl.MAX_VERTEX_UNIFORM_VECTORS),
            gl.getParameter(gl.MAX_FRAGMENT_UNIFORM_VECTORS)
        );
        uniformWeightsFit = model.nWeightTexels + 8 <= maxUniformVec;
    }
    if (!uniformWeightsFit) state.weightSource = "texture"; // the uniform default needs the budget

    // --- render-target capabilities ---
    const gl = renderer.getContext();
    const floatTargets = Boolean(gl.getExtension("EXT_color_buffer_float"));
    const halfFloatTargets = floatTargets || Boolean(gl.getExtension("EXT_color_buffer_half_float"));
    if (!floatTargets)
        throw new Error("This viewer needs float render targets (EXT_color_buffer_float) for the time slice.");
    const needsFloat = unboundedRadiance(model);
    if (needsFloat && !halfFloatTargets)
        console.warn("4ever: no half-float render targets — the PPISP pass runs on RGBA8, bright colors clip");
    const useFloat = needsFloat && halfFloatTargets;
    if (!useFloat) state.blendTarget = "rgba8";
    // stochastic transparency accumulates a running mean of the samples
    const accumType = floatTargets ? THREE.FloatType : halfFloatTargets ? THREE.HalfFloatType : THREE.UnsignedByteType;
    // alpha-corrected stochastic transparency blends into float targets (32-bit ones need EXT_float_blend)
    const floatBlend = floatTargets && Boolean(gl.getExtension("EXT_float_blend"));
    const alphaCorrectable = stochastic && halfFloatTargets;
    if (!alphaCorrectable) state.alphaCorrection = false;
    if (stochastic && !halfFloatTargets)
        console.warn("4ever: no float render targets — the stochastic accumulation runs on RGBA8 and bands");
    // temporal reuse keeps the per-pixel weight sums and motion data in 32-bit float targets
    const temporalCapable = stochastic && floatTargets;
    if (!temporalCapable) state.temporalReuse = false;

    // --- capture pass: per-primitive color eval -> color cache, one texel per
    //     primitive (RGBA8, or half float for PPISP files whose radiance exceeds 1) ---
    const cacheOptions = { depthBuffer: false, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter };
    const colorRT = new THREE.WebGLRenderTarget(textureWidth, textureHeight,
        { ...cacheOptions, type: useFloat ? THREE.HalfFloatType : THREE.UnsignedByteType });
    const orthoCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    const fsGeo = new THREE.PlaneGeometry(2, 2);
    const fsVert = `precision highp float;
in vec3 position;
void main() { gl_Position = vec4(position.xy, 0.0, 1.0); }`;
    const fullscreenScene = (material) => {
        const s = new THREE.Scene();
        s.add(new THREE.Mesh(fsGeo, material));
        return s;
    };

    // the shared scaffolding plus the file's residual chunk are spliced into both
    // capture variants: fragment-stage fullscreen quad (default) and vertex-stage
    // points (fallback for broken fragment-stage integer texelFetch, Samsung Android)
    const captureFragWrap = await fetchFile("./shaders/capture.frag");
    const captureVertWrap = await fetchFile("./shaders/capture.vert");
    const capturePointFragSrc = await fetchFile("./shaders/capture_point.frag");
    const captureCommonGlsl = await fetchFile("./shaders/capture_common.glsl");
    const modelEvalGlsl = await fetchFile(`./shaders/eval_${model.appearance}.glsl`);
    const colorEvalGlsl = captureCommonGlsl.replace("// @inject residual_eval", modelEvalGlsl);
    const inject = (wrap, chunk) => wrap.replace("// @inject color_eval", chunk);
    const captureFragSrc = inject(captureFragWrap, colorEvalGlsl);
    const captureVertSrc = inject(captureVertWrap, colorEvalGlsl);

    const captureUniforms = {
        splatData: { value: splatTexture },
        cameraPos: { value: new THREE.Vector3() },
        uBase: { value: new THREE.Vector2(model.baseScale, model.baseOffset) },
        uCacheSize: { value: new THREE.Vector2(textureWidth, textureHeight) },
    };
    for (let k = 0; k < paramTextures.length; k++)
        captureUniforms[`paramTex${k}`] = { value: paramTextures[k] };
    if (isNeural) {
        captureUniforms.mlpWeights = { value: weightsTexture }; // active only in texture mode
        captureUniforms.uWeights = { value: weightsFloat };     // active only in uniform mode
    } else if (model.appearance === "sh") {
        // per-level dequantization factor: level scale / signed quantization max
        captureUniforms.shScales = { value: new THREE.Vector3(
            model.shScales[0] / 63, model.shScales[1] / 127, model.shScales[2] / 31
        ) };
    }

    // fragment variant: fullscreen quad
    const captureScene = new THREE.Scene();
    const captureMesh = new THREE.Mesh(fsGeo, null);
    captureScene.add(captureMesh);
    // vertex variant, built lazily: one 1-pixel point per primitive (ids come from gl_VertexID)
    let capturePoints = null;
    let capturePointScene = null;
    const ensureCapturePoints = () => {
        if (capturePoints) return;
        const pointsGeo = new THREE.BufferGeometry();
        pointsGeo.setAttribute("position", new THREE.BufferAttribute(new Uint8Array(numSplats), 1));
        capturePoints = new THREE.Points(pointsGeo, null);
        capturePoints.frustumCulled = false;
        capturePointScene = new THREE.Scene();
        capturePointScene.add(capturePoints);
    };

    let captureMat = null;
    function buildCaptureMaterial(clampedCache = false) {
        const wantFragment = state.mlpMode !== "capture-vertex";
        const defines = captureDefines(model, state, clampedCache);
        const m = new THREE.RawShaderMaterial({
            glslVersion: THREE.GLSL3,
            uniforms: captureUniforms,
            vertexShader: wantFragment ? fsVert : defines + captureVertSrc,
            fragmentShader: wantFragment ? defines + captureFragSrc : capturePointFragSrc,
            depthTest: false, depthWrite: false, blending: THREE.NoBlending,
        });
        if (wantFragment) captureMesh.material = m;
        else { ensureCapturePoints(); capturePoints.material = m; }
        if (captureMat) captureMat.dispose();
        captureMat = m;
    }

    // Pick the capture stage by comparing each variant's output with the CPU
    // reference: some drivers silently corrupt fragment-stage integer fetches
    // (Samsung Android), which only a readback check catches. Fragment wins
    // whenever it is correct (cheaper); the reference tells which variant is wrong.
    function chooseCaptureStage() {
        const TOL = 3; // RGBA8 steps: GPU fp32 vs CPU fp64 + output rounding
        // probe in fp32 with texture weights: the check targets broken fetch paths,
        // and fp16 drift (~1-3 steps on Apple GPUs) would exceed TOL
        const savedPrecision = state.precision;
        state.precision = "fp32";
        const savedWeights = state.weightSource;
        state.weightSource = "texture";
        captureUniforms.cameraPos.value.copy(camera.position);

        // the probe reads bytes, so a half-float cache gets a temporary RGBA8 target
        const probeRT = useFloat
            ? new THREE.WebGLRenderTarget(textureWidth, textureHeight, { ...cacheOptions, type: THREE.UnsignedByteType })
            : colorRT;
        const errorFor = (mode) => {
            state.mlpMode = mode;
            buildCaptureMaterial();
            renderer.setRenderTarget(probeRT);
            renderer.setClearColor(0x000000, 0);
            renderer.clear(true, false, false);
            renderer.render(mode === "capture-vertex" ? capturePointScene : captureScene, orthoCamera);
            const out = new Uint8Array(textureWidth * 4);
            renderer.readRenderTargetPixels(probeRT, 0, 0, textureWidth, 1, out);
            let maxErr = 0;
            for (let i = 0; i < nProbe * 4; i++)
                maxErr = Math.max(maxErr, Math.abs(out[i] - probeExpected[i]));
            return maxErr;
        };
        const errFrag = errorFor("capture-fragment");
        let stage;
        if (errFrag <= TOL) {
            stage = "capture-fragment";
        } else {
            const errVert = errorFor("capture-vertex");
            console.warn(`4ever: fragment-stage capture mismatches the CPU reference (max err ${errFrag}, vertex ${errVert}) — ` +
                `using ${errVert <= errFrag ? "vertex" : "fragment"}-stage capture`);
            stage = errVert <= errFrag ? "capture-vertex" : "capture-fragment";
        }
        state.precision = savedPrecision;
        state.weightSource = savedWeights;
        if (probeRT !== colorRT) probeRT.dispose();
        return stage;
    }
    state.mlpMode = chooseCaptureStage();
    buildCaptureMaterial();
    // free the point scene if the fragment stage won
    if (state.mlpMode !== "capture-vertex" && capturePoints) {
        capturePoints.geometry.dispose();
        capturePoints = null;
        capturePointScene = null;
    }

    const splatDecodeGlsl = await fetchFile("./shaders/splat_decode.glsl");

    // --- slice pass: the time-conditioned 3D primitives, one texel each (float MRT;
    //     the Gaussians' view-dependent opacity dilation needs a fourth target) ---
    const sliceRT = new THREE.WebGLRenderTarget(textureWidth, textureHeight, {
        ...cacheOptions, type: THREE.FloatType, count: gaussian ? 4 : 3,
    });
    const sliceUniforms = {
        splatData: { value: splatTexture },
        motionData: { value: motionTexture },
        uTemporalRange: { value: new THREE.Vector2(...model.temporalRange) },
        uTime: { value: 0.0 },
        uScaleModifier: { value: state.scaleModifier },
    };
    const sliceScene = fullscreenScene(new THREE.RawShaderMaterial({
        glslVersion: THREE.GLSL3, uniforms: sliceUniforms, vertexShader: fsVert,
        fragmentShader: (model.epanechnikov ? "#define EPANECHNIKOV\n" : "")
            + (await fetchFile(`./shaders/${model.primitive}/slice.frag`)).replace("// @inject splat_decode", splatDecodeGlsl),
        depthTest: false, depthWrite: false, blending: THREE.NoBlending,
    }));
    // temporal reuse: slice0 of the previous time, for the displacements of a time step
    const prevSlice0RT = new THREE.WebGLRenderTarget(textureWidth, textureHeight, { ...cacheOptions, type: THREE.FloatType });
    const copyScene = fullscreenScene(new THREE.RawShaderMaterial({
        glslVersion: THREE.GLSL3, uniforms: { tSource: { value: sliceRT.textures[0] } }, vertexShader: fsVert,
        fragmentShader: `precision highp float;
uniform highp sampler2D tSource;
out vec4 outColor;
void main() { outColor = texelFetch(tSource, ivec2(gl_FragCoord.xy), 0); }`,
        depthTest: false, depthWrite: false, blending: THREE.NoBlending,
    }));
    const runSlice = (time = normalizedTime(), keepPrevious = false) => {
        if (keepPrevious) {
            renderer.setRenderTarget(prevSlice0RT);
            renderer.render(copyScene, orthoCamera);
        }
        sliceUniforms.uTime.value = time;
        renderer.setRenderTarget(sliceRT);
        renderer.render(sliceScene, orthoCamera);
    };

    // --- render pass: silhouette quads, sorted alpha blending or stochastic transparency ---
    const renderDefines = [
        stochastic ? "#define STOCHASTIC" : "#define SORTED",
        // render mode: the global sort's primitive order, the Gaussians'
        // core/tail split, or the ellipsoids' overlap
        stochastic && model.renderMode === 0 ? "#define CENTER_ORDER" : "",
        hybridCore ? "#define HYBRID_CORE" : "",
        !gaussian && model.renderMode >= 2 ? "#define OVERLAP" : "",
        model.aaFilter ? "#define AA_FILTER" : "",
        model.epanechnikov ? "#define EPANECHNIKOV" : "",
        "",
    ].join("\n");
    const renderVert = renderDefines + await fetchFile(`./shaders/${model.primitive}/render.vert`);
    const renderFragSrc = await fetchFile(`./shaders/${model.primitive}/render.frag`);
    const renderFrag = renderDefines + renderFragSrc;

    const uniforms = {
        colorCache: { value: colorRT.texture },
        slice0: { value: sliceRT.textures[0] },
        slice1: { value: sliceRT.textures[1] },
        slice2: { value: sliceRT.textures[2] },
        prevSlice0: { value: prevSlice0RT.texture },
        uSliceMoved: { value: false },
        viewMatrix: { value: new THREE.Matrix4() },
        projectionMatrix: { value: new THREE.Matrix4() },
        cameraPos: { value: new THREE.Vector3() },
        uForward: { value: new THREE.Vector3() },
        near: { value: model.near },
        far: { value: model.far },
        uMaxFocal: { value: 1.0 },
        uDepthScale: { value: 1.0 / Math.log2(model.far / model.near) },
        uHalfDepths: { value: true },
        uSample: { value: 0 },
        tDepth0: { value: null },
        tDepth1: { value: null },
        // Gaussians: the opacity dilation's fourth slice target and the alpha floor
        ...(gaussian && {
            slice3: { value: sliceRT.textures[3] },
            uMinAlpha: { value: Math.exp(-state.sigma * state.sigma / 2) },
        }),
    };

    const geometry = new THREE.PlaneGeometry(2, 2);
    model.centers = null;

    const material = new THREE.RawShaderMaterial({
        glslVersion: THREE.GLSL3,
        vertexShader: renderVert,
        fragmentShader: renderFrag,
        uniforms,
        ...(stochastic
            ? { depthTest: true, depthWrite: true, blending: THREE.NoBlending }
            : { depthTest: false, depthWrite: false, blending: THREE.NormalBlending, transparent: true }),
    });
    // temporal reuse: the default pass also writes the motion target
    const temporalDefine = "#define TEMPORAL\n";
    const temporalMaterial = temporalCapable ? new THREE.RawShaderMaterial({
        glslVersion: THREE.GLSL3,
        vertexShader: temporalDefine + renderVert,
        fragmentShader: temporalDefine + renderFrag,
        uniforms,
        depthTest: true, depthWrite: true, blending: THREE.NoBlending,
    }) : null;
    // alpha-corrected stochastic transparency: pass 1 keeps the per-pixel minimum
    // of eight stochastic depths (MIN blending), pass 2 adds the visibility-
    // weighted colors and the optical depths
    let depthSamplesMaterial = null;
    let accumulateMaterial = null;
    let accumulateTemporalMaterial = null;
    if (alphaCorrectable) {
        const variant = (define, blending, extra = "") => new THREE.RawShaderMaterial({
            glslVersion: THREE.GLSL3,
            vertexShader: `${extra}#define ${define}\n${renderVert}`,
            fragmentShader: `${extra}${renderDefines}#define ${define}\n${renderFragSrc}`,
            uniforms,
            depthTest: false, depthWrite: false,
            blending: THREE.CustomBlending, ...blending,
        });
        depthSamplesMaterial = variant("DEPTH_SAMPLES", { blendEquation: THREE.MinEquation });
        const additive = { blendEquation: THREE.AddEquation, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor };
        accumulateMaterial = variant("ACCUMULATE", additive);
        // temporal reuse: also adds the visibility-weighted displacements
        accumulateTemporalMaterial = temporalCapable ? variant("ACCUMULATE", additive, temporalDefine) : null;
    }
    const scene = new THREE.Scene();
    const mesh = new THREE.InstancedMesh(geometry, material, numSplats);
    mesh.frustumCulled = false;
    scene.add(mesh);

    // --- stochastic transparency: per-sample target (color + depth) and a
    //     ping-ponged running mean; the sample target holds radiance above 1 for
    //     PPISP files with an unbounded color activation (RGBA16F). With temporal
    //     reuse the sample target has a second, 32-bit float motion attachment ---
    const sampleType = () => (useFloat && state.blendTarget === "fp16" ? THREE.HalfFloatType : THREE.UnsignedByteType);
    function makeStochasticTargets(w, h, colorType, temporal = false) {
        const opts = { minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter };
        const makeSample = (type, sw, sh) => {
            if (!temporal)
                return new THREE.WebGLRenderTarget(sw, sh, { ...opts, type, depthBuffer: true });
            const rt = new THREE.WebGLRenderTarget(sw, sh, { ...opts, type, depthBuffer: true, count: 2 });
            rt.textures[1].type = THREE.FloatType;
            rt.textures[1].format = THREE.RGBAFormat; // view depth + world displacement
            return rt;
        };
        // float multiple render targets with the given per-target formats
        // (and types, default acType)
        const acType = state.highQuality && floatBlend ? THREE.FloatType : THREE.HalfFloatType;
        uniforms.uHalfDepths.value = acType === THREE.HalfFloatType; // depth samples match the targets
        const floatMrt = (formats, types = []) => {
            const rt = new THREE.WebGLRenderTarget(w, h, {
                ...opts, type: acType, depthBuffer: false, count: formats.length,
            });
            formats.forEach((format, i) => { rt.textures[i].format = format; });
            types.forEach((type, i) => { rt.textures[i].type = type; });
            return rt;
        };
        // the core/tail split adds the tail's optical depth and alpha sum to the
        // optical target and its color sums as a third target
        const sumFormats = hybridCore ? [THREE.RGBAFormat, THREE.RGBAFormat, THREE.RGBAFormat] : [THREE.RGBAFormat, THREE.RedFormat];
        const t = {
            sample: makeSample(colorType, w, h),
            means: [0, 1].map(() => new THREE.WebGLRenderTarget(w, h, { ...opts, type: accumType, depthBuffer: false })),
            // alpha correction: the eight depth samples, the color sums + the optical depth
            depthSamples: alphaCorrectable ? floatMrt([THREE.RGBAFormat, THREE.RGBAFormat]) : null,
            // (+ the visibility-weighted displacements with temporal reuse, half float)
            sums: !alphaCorrectable ? null : temporal
                ? floatMrt([...sumFormats, THREE.RGBAFormat], [...sumFormats.map(() => acType), THREE.HalfFloatType])
                : floatMrt(sumFormats),
            temporal,
            current: 0,
            count: 0,       // samples since the last restart or move (Max samples)
            sampleIndex: 0, // samples since the last restart (random seed)
            // per-pixel sample counts of the mean: "none" (restarted), "uniform"
            // (equal everywhere) or "pixel" (weight sums in alpha after a reprojection)
            history: "none",
            reproject: false, // the next sample reprojects the mean (temporal reuse)
            viewProj: new THREE.Matrix4(), // camera of the mean's latest sample
            size: [w, h],
            restart() {
                t.count = 0;
                t.sampleIndex = 0;
                t.history = "none";
                t.reproject = false;
            },
            setSize(nw, nh) {
                t.size = [nw, nh];
                t.sample.setSize(nw, nh);
                for (const m of t.means) m.setSize(nw, nh);
                if (t.depthSamples) { t.depthSamples.setSize(nw, nh); t.sums.setSize(nw, nh); }
                t.restart();
            },
            setColorType(type) {
                t.sample.dispose();
                t.sample = makeSample(type, ...t.size);
                t.restart();
            },
            dispose() {
                t.sample.dispose();
                for (const m of t.means) m.dispose();
                if (t.depthSamples) { t.depthSamples.dispose(); t.sums.dispose(); }
            },
            meanTexture: () => t.means[t.current].texture,
        };
        return t;
    }
    let targets = null;
    let accumScene = null;
    let resolveScene = null;
    let resolveTemporalScene = null;
    let temporalScene = null;
    const resolveUniforms = {
        tSumColor: { value: null }, tSumOptical: { value: null }, tSumMotion: { value: null }, tSumTail: { value: null },
        tDepth0: uniforms.tDepth0, tDepth1: uniforms.tDepth1, far: uniforms.far,
    };
    const accumUniforms = { tMean: { value: null }, tSample: { value: null }, uWeight: { value: 1.0 } };
    const temporalUniforms = {
        tMean: { value: null },
        tSample: { value: null },
        tMotion: { value: null },
        uReproject: { value: new THREE.Matrix4() },
        uPrevViewProj: { value: new THREE.Matrix4() },
        uUnproject: { value: new THREE.Vector4() },
        uSize: { value: new THREE.Vector2() },
        uFactor: { value: 1.0 },
        far: { value: model.far },
        uHistoryWeight: { value: HISTORY_WEIGHT.alphaCorrected },
    };
    const presentUniforms = { tScene: { value: null }, uFactor: { value: 1 } };
    const downsampleGlsl = await fetchFile("./shaders/downsample.glsl");
    const withDownsample = (src) => src.replace("// @inject downsample", downsampleGlsl);
    const presentScene = fullscreenScene(new THREE.RawShaderMaterial({
        glslVersion: THREE.GLSL3, uniforms: presentUniforms, vertexShader: fsVert,
        fragmentShader: withDownsample(await fetchFile("./shaders/present.frag")),
        depthTest: false, depthWrite: false, blending: THREE.NoBlending,
    }));
    if (stochastic) {
        targets = makeStochasticTargets(1, 1, sampleType(), state.temporalReuse);
        const pass = (passUniforms, fragmentShader) => fullscreenScene(new THREE.RawShaderMaterial({
            glslVersion: THREE.GLSL3, uniforms: passUniforms, vertexShader: fsVert, fragmentShader,
            depthTest: false, depthWrite: false, blending: THREE.NoBlending,
        }));
        accumScene = pass(accumUniforms, await fetchFile("./shaders/accumulate.frag"));
        if (temporalCapable) temporalScene = pass(temporalUniforms, await fetchFile("./shaders/temporal.frag"));
        if (alphaCorrectable) {
            const resolveFrag = await fetchFile("./shaders/resolve.frag");
            resolveScene = pass(resolveUniforms, hybridDefine + resolveFrag);
            if (temporalCapable) resolveTemporalScene = pass(resolveUniforms, temporalDefine + hybridDefine + resolveFrag);
        }
    }

    // one alpha-corrected sample of `t`: depth samples, accumulation, resolve into t.sample
    function renderAlphaCorrectedSample(t) {
        renderer.setRenderTarget(t.depthSamples);
        renderer.setClearColor(0xffffff, 1); // depth 1 = far in every channel
        renderer.clear(true, false, false);
        mesh.material = depthSamplesMaterial;
        renderer.render(scene, camera);
        uniforms.tDepth0.value = t.depthSamples.textures[0];
        uniforms.tDepth1.value = t.depthSamples.textures[1];
        renderer.setRenderTarget(t.sums);
        renderer.setClearColor(0x000000, 0);
        renderer.clear(true, false, false);
        mesh.material = t.temporal ? accumulateTemporalMaterial : accumulateMaterial;
        renderer.render(scene, camera);
        mesh.material = material;
        resolveUniforms.tSumColor.value = t.sums.textures[0];
        resolveUniforms.tSumOptical.value = t.sums.textures[1];
        if (hybridCore) resolveUniforms.tSumTail.value = t.sums.textures[2];
        resolveUniforms.tSumMotion.value = t.sums.textures[hybridCore ? 3 : 2] ?? null;
        renderer.setRenderTarget(t.sample);
        renderer.render(t.temporal ? resolveTemporalScene : resolveScene, orthoCamera);
    }

    // renders `n` stochastic samples into the running mean of `t`; with temporal
    // reuse, the first sample after a move reprojects the mean
    function renderSamples(t, n) {
        for (let i = 0; i < n; i++) {
            uniforms.uSample.value = t.sampleIndex;
            if (state.alphaCorrection) {
                renderAlphaCorrectedSample(t);
            } else {
                renderer.setRenderTarget(t.sample);
                renderer.setClearColor(0x000000, 0);
                renderer.clear(true, true, false);
                mesh.material = t.temporal ? temporalMaterial : material;
                renderer.render(scene, camera);
                mesh.material = material;
            }
            t.current = 1 - t.current;
            renderer.setRenderTarget(t.means[t.current]);
            if (t.reproject) {
                const u = temporalUniforms;
                const p = camera.projectionMatrix.elements;
                u.tMean.value = t.means[1 - t.current].texture;
                u.tSample.value = t.sample.textures[0];
                u.tMotion.value = t.sample.textures[1];
                u.uReproject.value.multiplyMatrices(t.viewProj, camera.matrixWorld);
                u.uPrevViewProj.value.copy(t.viewProj);
                u.uUnproject.value.set(1 / p[0], 1 / p[5], p[8], p[9]);
                u.uSize.value.set(...t.size);
                u.uFactor.value = renderFactor;
                u.uHistoryWeight.value = state.alphaCorrection ? HISTORY_WEIGHT.alphaCorrected : HISTORY_WEIGHT.plain;
                renderer.render(temporalScene, orthoCamera);
                t.reproject = false;
                t.history = "pixel";
            } else {
                accumUniforms.tMean.value = t.means[1 - t.current].texture;
                accumUniforms.tSample.value = t.sample.texture;
                accumUniforms.uWeight.value = t.history === "pixel" ? 0 : 1 / (t.count + 1);
                renderer.render(accumScene, orthoCamera);
                if (t.history === "none") t.history = "uniform";
            }
            t.count++;
            t.sampleIndex++;
        }
        if (t.temporal) t.viewProj.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    }

    // --- PPISP pass (files of PPISP-trained models): a fullscreen pass applies
    //     the baked PPISP with a pinned test view's exposure and color
    //     correction and the test camera's response curve, else the defaults
    //     and the median camera's response curve ---
    let ppispPass = null;
    if (model.ppisp) {
        const vec3s = (arr, off) => Array.from({ length: 3 }, (_, i) => new THREE.Vector3(...arr.subarray(6 * i + off, 6 * i + off + 3)));
        const ppispUniforms = {
            tScene: { value: null },
            uFactor: { value: 1 },
            uExposure: { value: 1.0 },
            uColorH: { value: new THREE.Matrix3() },
            uCrfShape: { value: vec3s(model.ppisp.crf, 0) },
            uCrfCurve: { value: vec3s(model.ppisp.crf, 3) },
        };
        ppispPass = {
            active: () => state.ppisp && state.renderBase, // no PPISP for the residual-only view, as in the reference
            update: () => {
                const { views, defaults, crf, testCrf } = model.ppisp;
                const testView = state.testView >= 0;
                const params = testView ? views.subarray(9 * state.testView, 9 * state.testView + 9) : defaults;
                ppispUniforms.uExposure.value = 2 ** params[0];
                ppispUniforms.uColorH.value.set(...ppispHomography(params.subarray(1)));
                ppispUniforms.uCrfShape.value = vec3s(testView ? testCrf : crf, 0);
                ppispUniforms.uCrfCurve.value = vec3s(testView ? testCrf : crf, 3);
            },
            uniforms: ppispUniforms,
            scene: fullscreenScene(new THREE.RawShaderMaterial({
                glslVersion: THREE.GLSL3, uniforms: ppispUniforms, vertexShader: fsVert,
                fragmentShader: withDownsample(await fetchFile("./shaders/ppisp.frag")),
                depthTest: false, depthWrite: false, blending: THREE.NoBlending,
            })),
        };
    }

    // output size (canvas or benchmark viewport) and render size (2x2 with
    // supersampling, within the device's target size limit); the anti-aliasing
    // filter follows the output pixels
    const targetSize = new THREE.Vector2(1, 1);
    const renderSize = new THREE.Vector2(1, 1);
    let renderFactor = 1;
    const maxTargetSize = Math.min(renderer.capabilities.maxTextureSize, gl.getParameter(gl.MAX_RENDERBUFFER_SIZE));
    const setOutputSize = (w, h) => {
        renderFactor = state.supersampling && 2 * Math.max(w, h) <= maxTargetSize ? 2 : 1;
        targetSize.set(w, h);
        renderSize.set(w * renderFactor, h * renderFactor);
    };

    // presents `texture` (at the render size) to `target` (null = canvas),
    // box-filtered to the output size and through PPISP if active
    function presentTexture(texture, target = null, allowPpisp = true) {
        const ppisp = allowPpisp && ppispPass?.active();
        const u = ppisp ? ppispPass.uniforms : presentUniforms;
        u.tScene.value = texture;
        u.uFactor.value = renderFactor;
        renderer.setRenderTarget(target);
        renderer.render(ppisp ? ppispPass.scene : presentScene, orthoCamera);
    }

    // sorted files blend into this target first when supersampling or PPISP is on
    const makeSortedRT = () => new THREE.WebGLRenderTarget(renderSize.x, renderSize.y, {
        ...cacheOptions, type: sampleType(),
    });
    let sortedRT = stochastic ? null : makeSortedRT();

    // auto: half native DPR on high-DPI (>= 2); High quality forces native, capped at 2
    const effectiveDpr = () => {
        const dpr = window.devicePixelRatio || 1;
        return state.highQuality ? Math.min(dpr, 2) : (dpr >= 2 ? dpr * 0.5 : dpr);
    };
    const _drawingBuffer = new THREE.Vector2();
    const resize = () => {
        const w = window.innerWidth, h = window.innerHeight;
        renderer.setPixelRatio(effectiveDpr());
        renderer.setSize(w, h);
        renderer.getDrawingBufferSize(_drawingBuffer);
        setOutputSize(_drawingBuffer.x, _drawingBuffer.y);
        if (sortedRT) sortedRT.setSize(renderSize.x, renderSize.y);
        if (targets) targets.setSize(renderSize.x, renderSize.y);
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        cameraChanged = true;
    };
    window.addEventListener("resize", resize);
    controls.addEventListener("change", () => { cameraChanged = true; });
    let testViewCtrl = null;
    controls.addEventListener("start", () => {
        // manual navigation leaves the pinned test view
        if (state.testView !== -1) {
            state.testView = -1;
            if (testViewCtrl) testViewCtrl.updateDisplay();
        }
    });

    // a pinned test view follows the time to the test view of the same camera
    // with the nearest timestamp (keeps its PPISP parameters in sync)
    const samePose = (a, b) => a.c2w.every((v, i) => v === b.c2w[i]);
    function followTestView() {
        if (state.testView < 0) return;
        const current = model.testCameras[state.testView];
        const t = normalizedTime();
        let best = state.testView;
        let bestDt = Math.abs(current.timestamp - t);
        model.testCameras.forEach((cam, i) => {
            const dt = Math.abs(cam.timestamp - t);
            if (dt < bestDt && samePose(cam, current)) { best = i; bestDt = dt; }
        });
        if (best !== state.testView) {
            state.testView = best;
            if (testViewCtrl) testViewCtrl.updateDisplay();
            if (ppispPass) ppispPass.update();
        }
    }

    function setTime(t) {
        state.time = Math.min(Math.max(t, 0), duration);
        timeChanged = true;
        followTestView();
    }

    // --- player bar: play/pause, frame steps, scrubber, time + frame readout,
    //     playback rate, loop; keys: space, left/right (frame), home/end ---
    function createPlayer() {
        const fps = model.fps > 0 ? model.fps : 30;
        const nFrames = Math.round(duration * fps) + 1;
        const ICONS = {
            play: "M8 5v14l11-7z",
            pause: "M6 5h4v14H6zM14 5h4v14h-4z",
            prev: "M6 6h2v12H6zm3.5 6L18 18V6z",
            next: "M16 6h2v12h-2zM6 18l8.5-6L6 6z",
            loop: "M7 7h10v3l4-4-4-4v3H5v6h2zm10 10H7v-3l-4 4 4 4v-3h12v-6h-2z",
        };
        const icon = (name) => `<svg viewBox="0 0 24 24"><path d="${ICONS[name]}"/></svg>`;
        const button = (cls, title, html, onClick) => {
            const b = document.createElement("button");
            b.type = "button";
            b.className = `player-button ${cls}`;
            b.title = title;
            b.innerHTML = html;
            b.addEventListener("click", () => { onClick(); b.blur(); sync(true); });
            return b;
        };
        const bar = document.createElement("div");
        bar.id = "player";
        const togglePlay = () => {
            if (!state.playing && state.time >= duration) setTime(0); // replay from the start
            state.playing = !state.playing;
            clock.getDelta(); // no jump from the paused interval
        };
        const stepFrame = (d) => {
            state.playing = false;
            setTime(Math.min(Math.max(Math.round(state.time * fps) + d, 0), nFrames - 1) / fps);
        };
        const play = button("", "Play / pause (space)", icon("play"), togglePlay);
        const prev = button("player-step", "Previous frame (←)", icon("prev"), () => stepFrame(-1));
        const next = button("player-step", "Next frame (→)", icon("next"), () => stepFrame(1));
        const scrub = document.createElement("input");
        scrub.id = "player-scrub";
        scrub.type = "range";
        scrub.min = "0";
        scrub.max = String(duration);
        scrub.step = "any";
        scrub.addEventListener("input", () => setTime(Number(scrub.value)));
        const time = document.createElement("span");
        time.className = "player-time";
        const frame = document.createElement("span");
        frame.className = "player-frame";
        const SPEEDS = [0.25, 0.5, 1, 2];
        const speed = button("player-speed", "Playback rate", "", () => {
            state.speed = SPEEDS[(SPEEDS.indexOf(state.speed) + 1) % SPEEDS.length];
        });
        const loop = button("", "Loop", icon("loop"), () => { state.loop = !state.loop; });
        bar.append(play, prev, next, scrub, time, frame, speed, loop);
        document.body.append(bar);

        window.addEventListener("keydown", (e) => {
            if (e.target instanceof HTMLInputElement && e.target !== scrub) return;
            if (e.target instanceof HTMLSelectElement || e.target instanceof HTMLTextAreaElement) return;
            if (e.code === "Space") togglePlay();
            else if (e.code === "ArrowLeft") stepFrame(-1);
            else if (e.code === "ArrowRight") stepFrame(1);
            else if (e.code === "Home") { state.playing = false; setTime(0); }
            else if (e.code === "End") { state.playing = false; setTime(duration); }
            else return;
            e.preventDefault();
            sync(true);
        });

        // DOM updates only when something changed; the play icon only on a
        // play-state change (replacing it every frame would swallow clicks)
        let shown = null;
        let shownPlaying = null;
        function sync(force = false) {
            const key = `${state.time}|${state.playing}|${state.speed}|${state.loop}`;
            if (!force && key === shown) return;
            shown = key;
            if (state.playing !== shownPlaying) {
                shownPlaying = state.playing;
                play.innerHTML = icon(state.playing ? "pause" : "play");
            }
            if (document.activeElement !== scrub || state.playing) scrub.value = String(state.time);
            scrub.style.setProperty("--progress", `${duration > 0 ? (100 * state.time) / duration : 0}%`);
            time.textContent = `${state.time.toFixed(2)} / ${duration.toFixed(2)} s`;
            frame.textContent = `frame ${Math.round(state.time * fps) + 1} / ${nFrames}`;
            speed.textContent = `${state.speed}×`;
            loop.classList.toggle("active", state.loop);
        }
        sync(true);
        return { sync };
    }

    setupGui();
    const player = createPlayer();
    resize();

    // per-camera uniforms; the benchmark substitutes its own projection matrix
    const updateCameraUniforms = () => {
        camera.updateMatrixWorld(true);
        uniforms.viewMatrix.value.copy(camera.matrixWorldInverse);
        uniforms.projectionMatrix.value.copy(camera.projectionMatrix);
        uniforms.cameraPos.value.copy(camera.position);
        camera.getWorldDirection(uniforms.uForward.value);
        const p = camera.projectionMatrix.elements;
        uniforms.uMaxFocal.value = Math.max(p[0] * targetSize.x, p[5] * targetSize.y) / 2;
        captureUniforms.cameraPos.value.copy(camera.position);
    };

    const runCapture = (target = colorRT) => {
        renderer.setRenderTarget(target);
        if (state.mlpMode === "capture-vertex") {
            renderer.setClearColor(0x000000, 0); // padded tail texels stay defined
            renderer.clear(true, false, false);
            renderer.render(capturePointScene, orthoCamera);
        } else {
            renderer.render(captureScene, orthoCamera); // quad covers every texel
        }
    };

    // sorted files: blend straight into `target` (null = canvas), or into
    // `offscreen` when supersampling or PPISP needs a present pass
    const renderSorted = (target = null, offscreen = sortedRT, allowPpisp = true) => {
        const direct = renderFactor === 1 && !(allowPpisp && ppispPass?.active());
        renderer.setRenderTarget(direct ? target : offscreen);
        renderer.setClearColor(0x000000, 1);
        renderer.clear(true, false, false);
        renderer.render(scene, camera);
        if (!direct) presentTexture(offscreen.texture, target, allowPpisp);
    };

    // stochastic: restart the progressive accumulation; `dirty` forces a present
    let dirty = true;
    const restartSamples = () => {
        if (targets) targets.restart();
        dirty = true;
    };
    // a camera move or time step: with temporal reuse the next sample reprojects the
    // accumulation (Max samples counts anew), else it restarts
    const moveSamples = () => {
        if (targets?.temporal && targets.history !== "none") {
            targets.count = 0;
            targets.reproject = true;
            dirty = true;
        } else {
            restartSamples();
        }
    };

    const clock = new THREE.Clock();
    let avgMs = 0;

    const animationLoop = () => {
        const delta = clock.getDelta();
        controls.update();
        if (state.playing && duration > 0) {
            let t = state.time + delta * state.speed;
            if (t >= duration) {
                if (state.loop) {
                    t %= duration;
                } else {
                    t = duration;
                    state.playing = false;
                }
            }
            setTime(t);
        }
        player.sync();

        let moved = false;
        if (cameraChanged) {
            updateCameraUniforms();
            runCapture(); // captured colors depend only on the camera position
            if (ppispPass) ppispPass.update();
            moved = true;
            cameraChanged = false;
        }
        // the displacements of a time step need the previous slice (temporal reuse)
        uniforms.uSliceMoved.value = timeChanged;
        if (timeChanged) {
            runSlice(normalizedTime(), targets.temporal);
            moved = true;
            timeChanged = false;
        }
        if (moved) moveSamples();

        if (stochastic) {
            if (targets.count < state.maxSamples) {
                renderSamples(targets, Math.min(state.samplesPerFrame, state.maxSamples - targets.count));
                dirty = true;
            }
            if (dirty) {
                presentTexture(targets.meanTexture());
                perf.samples = `${targets.count} / ${state.maxSamples}`;
                if (samplesCtrl) samplesCtrl.updateDisplay();
                dirty = false;
            }
        } else {
            renderSorted();
        }

        const ms = delta * 1000;
        avgMs = avgMs * 0.9 + ms * 0.1;
        perf.frameTime = avgMs.toFixed(2) + " ms";
        if (fpsCtrl) fpsCtrl.updateDisplay();
    };
    renderer.setAnimationLoop(animationLoop);

    // ---- benchmark: fixed-viewport renders of the baked test-set viewpoints ----
    // Per view: exact pose and native intrinsics at the configured viewport.
    // An untimed warmup pass over all views, then per view one warmup render and
    // `repeats` timed renders, each ending in a 1x1 readback (GPU completion, not
    // vsync). A timed render is a full frame:
    // the capture pass, the slice pass at the view's timestamp, the configured
    // samples per frame plus their accumulation, and the final present.
    // Without baked cameras a seeded random orbit is used.
    let benchmarkRunning = false;

    // the button doubles as progress bar; updated only between timed sections
    function updateBenchButton(label, frac) {
        if (!benchCtrl) return;
        benchCtrl.name(label);
        const btn = benchCtrl.domElement.querySelector("button");
        if (btn) {
            const pct = frac == null ? null : Math.round(frac * 100);
            btn.style.background = pct == null ? "" :
                `linear-gradient(to right, rgba(78, 161, 255, 0.45) ${pct}%, transparent ${pct}%)`;
        }
    }

    // off-axis projection from the native intrinsics (u = cx + fx * X/Z, v from the top)
    function benchProjection(cam, W, H) {
        const n = model.near, f = model.far;
        return new THREE.Matrix4().set(
            2 * cam.fx / W, 0, 1 - 2 * cam.cx / W, 0,
            0, 2 * cam.fy / H, 2 * cam.cy / H - 1, 0,
            0, 0, -(f + n) / (f - n), -2 * f * n / (f - n),
            0, 0, -1, 0
        );
    }

    function randomOrbitPoses(count) {
        const mulberry32 = (a) => () => {
            a |= 0; a = (a + 0x6D2B79F5) | 0;
            let t = Math.imul(a ^ (a >>> 15), 1 | a);
            t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
            return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
        };
        const rand = mulberry32(0x5EED);
        const target = controls.target.clone();
        const up = camera.up.clone().normalize();
        const baseDist = camera.position.distanceTo(target);
        const e1 = new THREE.Vector3(1, 0, 0);
        if (Math.abs(up.dot(e1)) > 0.9) e1.set(0, 0, 1);
        e1.cross(up).normalize();
        const e2 = new THREE.Vector3().crossVectors(up, e1).normalize();
        return Array.from({ length: count }, (_, i) => {
            const azim = rand() * Math.PI * 2;
            const elev = (rand() * 0.9 - 0.2) * (Math.PI / 4); // -9deg .. +31deg
            const r = baseDist * (0.6 + 0.9 * rand());
            return {
                position: new THREE.Vector3()
                    .addScaledVector(e1, Math.cos(azim) * Math.cos(elev) * r)
                    .addScaledVector(e2, Math.sin(azim) * Math.cos(elev) * r)
                    .addScaledVector(up, Math.sin(elev) * r)
                    .add(target),
                target,
                timestamp: count > 1 ? i / (count - 1) : 0,
            };
        });
    }

    async function runBenchmark() {
        if (benchmarkRunning) return;
        benchmarkRunning = true;
        renderer.setAnimationLoop(null); // pause the app loop
        benchCtrl?.disable();
        updateBenchButton("preparing…", 0);

        // settings snapshot: GUI changes during the run have no effect
        const [benchW, benchH] = BENCH_RESOLUTIONS[benchSettings.resolution];
        const repeats = Math.max(1, Math.round(benchSettings.repeats));
        const samples = Math.max(1, Math.round(state.samplesPerFrame));

        const useTestCams = model.testCameras.length > 0;
        const views = useTestCams ? model.testCameras : randomOrbitPoses(16);
        const fallbackProjection = new THREE.Matrix4().copy(camera.projectionMatrix);
        if (!useTestCams) {
            // no baked cameras: benchmark viewport aspect with the current fov
            const saved = camera.aspect;
            camera.aspect = benchW / benchH;
            camera.updateProjectionMatrix();
            fallbackProjection.copy(camera.projectionMatrix);
            camera.aspect = saved;
        }
        const applyPose = (i) => {
            if (useTestCams) {
                const cam = views[i];
                const m = cam.c2w;
                _basisX.set(m[0], m[4], m[8]);
                _basisY.set(-m[1], -m[5], -m[9]);
                _basisZ.set(-m[2], -m[6], -m[10]);
                camera.position.set(m[3], m[7], m[11]);
                camera.quaternion.setFromRotationMatrix(_rot.makeBasis(_basisX, _basisY, _basisZ));
                camera.projectionMatrix.copy(benchProjection(cam, benchW, benchH));
            } else {
                camera.position.copy(views[i].position);
                camera.lookAt(views[i].target);
                camera.projectionMatrix.copy(fallbackProjection);
            }
            camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
        };

        // settings snapshot shown with the results
        const kv = (k, v) => `${k.padEnd(9)} ${v}`;
        const captureStage = state.mlpMode === "capture-vertex" ? "vertex shader" : "fragment shader";
        const shadingName = { full: "full", base: "base only", residual: "residual only" }[state.shading];
        const settings = [
            kv("prims", numSplats.toLocaleString()),
            kv("views", useTestCams
                ? `${views.length} test-set viewpoints`
                : `${views.length} random orbits (no baked test cameras)`),
            kv("res", `${benchW}×${benchH} fixed (native intrinsics)`
                + (state.supersampling ? ", 2×2 supersampling" : "")),
            kv("renders", `${repeats} timed + 1 warmup / view`),
            kv("blending", stochastic
                ? `${state.alphaCorrection ? `alpha-corrected (${uniforms.uHalfDepths.value ? "fp16" : "fp32"}) ` : ""}stochastic transparency, `
                    + `${samples} sample${samples > 1 ? "s" : ""} / frame`
                : "sorted alpha blending"),
            kv("slice", "timed (every render, at the view's timestamp)"),
            kv("stage", captureStage),
            ...(isNeural ? [
                kv("weights", state.weightSource === "uniform" ? "uniform array" : "texture"),
                kv("precision", state.precision),
            ] : []),
            kv("shading", shadingName),
            ...(model.ppisp ? [kv("ppisp", "excluded (no pass, RGBA8 cache and target)")] : []),
            ...(gaussian ? [kv("σ cutoff", `${Math.round(state.sigma * 1000) / 1000}σ`)] : []),
            kv("scale", state.scaleModifier.toFixed(2)),
        ].join("\n");

        const savedPos = camera.position.clone();
        const savedQuat = camera.quaternion.clone();
        const savedOutputSize = targetSize.clone();
        setOutputSize(benchW, benchH);
        // PPISP is excluded: no pass, RGBA8 cache and targets like files without it
        const rt = new THREE.WebGLRenderTarget(benchW, benchH, {
            depthBuffer: false, type: THREE.UnsignedByteType,
        });
        const benchTargets = stochastic
            ? makeStochasticTargets(renderSize.x, renderSize.y, THREE.UnsignedByteType) : null;
        const benchSortedRT = stochastic ? null : new THREE.WebGLRenderTarget(renderSize.x, renderSize.y, {
            ...cacheOptions, type: THREE.UnsignedByteType,
        });
        const px = new Uint8Array(4);
        const benchCache = useFloat
            ? new THREE.WebGLRenderTarget(textureWidth, textureHeight, { ...cacheOptions, type: THREE.UnsignedByteType })
            : colorRT;
        uniforms.colorCache.value = benchCache.texture;
        if (useFloat) buildCaptureMaterial(true); // the plain files' capture shader

        // progress units: warmup pass + measured pass
        const V = views.length;
        const totalUnits = 2 * V;

        const setView = async (v) => {
            applyPose(v);
            updateCameraUniforms();
        };

        const frame = (v) => {
            runCapture(benchCache);
            runSlice(views[v].timestamp);
            if (stochastic) {
                benchTargets.restart();
                renderSamples(benchTargets, samples);
                presentTexture(benchTargets.meanTexture(), rt, false);
            } else {
                renderSorted(rt, benchSortedRT, false);
            }
            renderer.readRenderTargetPixels(rt, 0, 0, 1, 1, px); // GPU sync
        };
        // setTimeout, not rAF: rAF is throttled to zero in hidden/headless tabs
        const yieldLoop = () => new Promise((resolve) => setTimeout(resolve, 0));

        // untimed warmup pass (shader compilation, allocator and driver warm-up),
        // then per view: one untimed render, `repeats` timed renders
        const viewMeans = [];
        try {
            for (let v = 0; v < V; v++) {
                updateBenchButton(`warmup ${v + 1}/${V}`, v / totalUnits);
                await setView(v);
                frame(v);
                await yieldLoop();
            }
            for (let v = 0; v < V; v++) {
                updateBenchButton(`view ${v + 1}/${V}`, (V + v) / totalUnits);
                await setView(v);
                frame(v); // warmup render (absorbs e.g. a fresh sort-attribute upload)
                const t0 = performance.now();
                for (let r = 0; r < repeats; r++) frame(v);
                viewMeans.push((performance.now() - t0) / repeats);
                await yieldLoop();
            }
        } finally {
            rt.dispose();
            if (benchTargets) benchTargets.dispose();
            if (benchSortedRT) benchSortedRT.dispose();
            uniforms.colorCache.value = colorRT.texture;
            if (benchCache !== colorRT) { benchCache.dispose(); buildCaptureMaterial(); }
            updateBenchButton(BENCH_BUTTON_LABEL, null);
            benchCtrl?.enable();
            setOutputSize(savedOutputSize.x, savedOutputSize.y);
            camera.position.copy(savedPos);
            camera.quaternion.copy(savedQuat);
            camera.updateProjectionMatrix(); // drop the benchmark projection
            cameraChanged = true;
            restartSamples(); // no history across the benchmark's slices and poses
            timeChanged = true;
            renderer.setAnimationLoop(animationLoop);
            benchmarkRunning = false;
        }

        // stats table: label row + the scene's row
        const sorted = [...viewMeans].sort((a, b) => a - b);
        const avg = sorted.reduce((s, v) => s + v, 0) / sorted.length;
        const cells = [
            ["avg", `${avg.toFixed(2)} ms`],
            ["med", `${sorted[sorted.length >> 1].toFixed(2)} ms`],
            ["min", `${sorted[0].toFixed(2)} ms`],
            ["max", `${sorted[sorted.length - 1].toFixed(2)} ms`],
            ["fps", (1000 / avg).toFixed(1)],
        ];
        const colW = cells.map(([k, v]) => Math.max(k.length, v.length));
        const header = "".padEnd(sceneName.length) + "   " +
            cells.map(([k], i) => k.padEnd(colW[i])).join("   ").trimEnd();
        const row = sceneName + "   " +
            cells.map(([, v], i) => v.padEnd(colW[i])).join("   ").trimEnd();
        const statsText = [header, row].join("\n");

        // results panel (tap to dismiss), above any error field in the overlay stack
        document.getElementById("bench-results")?.remove();
        const el = document.createElement("div");
        el.id = "bench-results";
        el.style.cssText = OVERLAY_BASE_CSS +
            "background:#101318;color:#cfd2da;border:1px solid rgba(255,255,255,0.2);" +
            "cursor:pointer;order:1;";
        el.textContent =
            `Benchmark — ${views.length} views × ${repeats} renders, warmup pass\n\n` +
            `${settings}\n\n${statsText}\n\n(tap to dismiss)`;
        el.addEventListener("click", () => el.remove());
        overlayContainer().append(el);
    }

    function setupGui() {
        const gui = new GUI({ title: sceneName });
        gui.domElement.style.position = "absolute";
        gui.domElement.style.top = "8px";
        gui.domElement.style.right = "8px";
        gui.domElement.style.left = "auto";

        // lil-gui has no separator widget: a styled div in the children container
        const addSeparator = () => {
            const sep = document.createElement("div");
            sep.style.cssText = "border-top:1px solid rgba(255,255,255,0.18);margin:6px 8px;";
            gui.$children.appendChild(sep);
        };

        gui.add({ gallery: () => location.assign(location.pathname) }, "gallery").name("← Gallery");

        addSeparator();
        fpsCtrl = gui.add(perf, "frameTime").name("Frame time").disable();
        if (stochastic) samplesCtrl = gui.add(perf, "samples").name("Samples").disable();
        else sortCtrl = gui.add(perf, "sortTime").name("Sort time").disable();
        addSeparator();

        // base-color / residual debug switches of the reference renderer
        gui.add(state, "shading", {
            "Full": "full",
            "Base color only": "base",
            "Residual only": "residual",
        }).name("Shading")
            .onChange(() => {
                state.renderResidual = state.shading !== "base";
                state.renderBase = state.shading !== "residual";
                buildCaptureMaterial();
                cameraChanged = true;
                restartSamples();
            });
        if (model.ppisp) {
            gui.add(state, "ppisp").name("PPISP").onChange(() => { dirty = true; });
            if (useFloat)
                gui.add(state, "blendTarget", { "RGBA16F (exact)": "fp16", "RGBA8 (fast)": "rgba8" })
                    .name(stochastic ? "Sample target" : "Blend target")
                    .onChange(() => {
                        if (targets) {
                            targets.setColorType(sampleType());
                        } else {
                            sortedRT.dispose();
                            sortedRT = makeSortedRT();
                        }
                        cameraChanged = true;
                    });
        }

        if (model.testCameras.length) {
            testViewCtrl = gui.add(state, "testView", -1, model.testCameras.length - 1, 1)
                .name("Test view")
                .onChange(() => {
                    if (state.testView >= 0) applyTestViewPose(model.testCameras[state.testView]);
                    cameraChanged = true; // -1 also switches PPISP back to the defaults
                });
        }

        if (gaussian) {
            // each option shows the N-sigma radius and the alpha floor it implies
            const cutoffModes = [
                { sigma: 1 }, { sigma: 2 }, { sigma: 3 },
                { sigma: 3.329, label: "3.329σ  (α ≥ 1/255)" },
            ];
            const sigmaOptions = {};
            for (const m of cutoffModes) {
                const alpha = Math.exp(-m.sigma * m.sigma / 2);
                const label = m.label ?? `${Math.round(m.sigma * 100) / 100}σ  (α ≥ ${alpha.toFixed(2)})`;
                sigmaOptions[label] = m.sigma;
            }
            gui.add(state, "sigma", sigmaOptions).name("Sigma cutoff")
                .onChange(() => {
                    uniforms.uMinAlpha.value = Math.exp(-state.sigma * state.sigma / 2);
                    restartSamples();
                });
        }

        gui.add(state, "scaleModifier", 0.05, 2.0, 0.05).name("Scale modifier")
            .onChange(() => {
                sliceUniforms.uScaleModifier.value = state.scaleModifier;
                timeChanged = true;
                restartSamples();
            });

        if (stochastic) {
            // alpha-corrected: each sample = 8 stochastic depths + visibility-weighted blending
            const acCtrl = gui.add(state, "alphaCorrection").name("Alpha correction")
                .onChange(() => restartSamples());
            if (!alphaCorrectable) acCtrl.disable().name("Alpha correction (no float targets)");
            gui.add(state, "samplesPerFrame", 1, 32, 1).name("Samples / frame");
            gui.add(state, "maxSamples", MAX_SAMPLE_OPTIONS).name("Max samples")
                .onChange(() => { dirty = true; });
            // reprojects the accumulation on camera moves and time steps instead of restarting it
            const trCtrl = gui.add(state, "temporalReuse").name("Temporal reuse")
                .onChange(() => {
                    targets.dispose();
                    targets = makeStochasticTargets(renderSize.x, renderSize.y, sampleType(), state.temporalReuse);
                    dirty = true;
                });
            if (!temporalCapable) trCtrl.disable().name("Temporal reuse (no float targets)");
        }

        // only meaningful on high-DPI displays or with 32-bit alpha correction targets
        if ((window.devicePixelRatio || 1) >= 2 || (stochastic && floatBlend))
            gui.add(state, "highQuality").name("High quality").onChange(() => {
                resize();
                if (stochastic && floatBlend) {
                    targets.dispose();
                    targets = makeStochasticTargets(renderSize.x, renderSize.y, sampleType(), state.temporalReuse);
                    dirty = true;
                }
            });
        gui.add(state, "supersampling").name("Supersampling (2×2)").onChange(resize);

        if (isNeural) {
            // uniform array (default) vs texture; pinned to texture when the
            // uniform budget is exceeded
            const weightCtrl = gui.add(state, "weightSource", {
                "Uniform array": "uniform",
                "Texture": "texture",
            }).name("MLP weights")
                .onChange(() => { buildCaptureMaterial(); cameraChanged = true; });
            if (!uniformWeightsFit) {
                state.weightSource = "texture";
                weightCtrl.setValue("texture").disable()
                    .name(`MLP weights (uniform > ${maxUniformVec} vec4 limit)`);
            }

            gui.add(state, "precision", { "fp16": "fp16", "fp32": "fp32" }).name("MLP precision")
                .onChange(() => { buildCaptureMaterial(); cameraChanged = true; });
        }

        const modelFolder = gui.addFolder("Model info");
        modelFolder.add(sceneInfo, "primitive").name("Primitive").disable();
        modelFolder.add(sceneInfo, "renderMode").name("Render mode").disable();
        modelFolder.add(sceneInfo, "transparency").name("Transparency").disable();
        modelFolder.add(sceneInfo, "splats").name("Primitives").disable();
        modelFolder.add(sceneInfo, "fileSize").name("File size").disable();
        modelFolder.add(sceneInfo, "antialiasing").name("AA filter").disable();
        if (needsFloat && !halfFloatTargets) sceneInfo.ppisp += ", RGBA8 fallback";
        modelFolder.add(sceneInfo, "ppisp").name("PPISP").disable();
        modelFolder.add(sceneInfo, "duration").name("Duration").disable();
        modelFolder.add(sceneInfo, "fps").name("Frame rate").disable();
        modelFolder.add(sceneInfo, "appearance").name("Appearance").disable();
        modelFolder.add(sceneInfo, "baseRange").name("Base range").disable();
        modelFolder.add(sceneInfo, "testViews").name("Test views").disable();
        modelFolder.add(sceneInfo, "baseActivation").name("Base activation").disable();
        modelFolder.add(sceneInfo, "colorActivation").name("Color activation").disable();
        modelFolder.add(sceneInfo, "residualActivation").name("Residual activation").disable();
        modelFolder.close();

        const benchFolder = gui.addFolder("Benchmark");
        benchFolder.add(benchSettings, "resolution", Object.keys(BENCH_RESOLUTIONS))
            .name("Resolution");
        benchFolder.add(benchSettings, "repeats", 1, 100, 1).name("Timed renders / view");
        benchCtrl = benchFolder.add({ benchmark: () => runBenchmark() }, "benchmark")
            .name(BENCH_BUTTON_LABEL);
        benchFolder.close();
    }
}

main().catch((err) => showFatal(String(err?.stack ?? err)));
