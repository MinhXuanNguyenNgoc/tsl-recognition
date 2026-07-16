import { extractFeatures180 } from "./feature_180.js";

const VISION_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/vision_bundle.mjs";
const WASM_ROOT =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm";
const MODEL_PATH = "../../mediapipe/models/holistic_landmarker.task";
const RECOGNIZE_URL = "/recognize";
const FEATURE_DIM = 180;
const MIN_FRAMES = 8;
const MAX_FRAMES = 300;

const els = {
  video: document.getElementById("video"),
  canvas: document.getElementById("canvas"),
  btn: document.getElementById("signBtn"),
  statusDot: document.getElementById("statusDot"),
  statusText: document.getElementById("statusText"),
  resultWord: document.getElementById("resultWord"),
  resultConf: document.getElementById("resultConf"),
  modelStatus: document.getElementById("modelStatus"),
};

const ctx = els.canvas.getContext("2d");
let landmarker = null;
let animId = null;
let state = "idle"; // idle | recording | sending
let frameBuffer = [];
let lastVideoTime = -1;
let drawConnectors, drawLandmarks, PoseLandmarker, HAND_CONNECTIONS;

// ── MediaPipe drawing helpers ──────────────────────────────────────────────────
async function loadVision() {
  const mod = await import(VISION_URL);
  drawConnectors = mod.drawConnectors;
  drawLandmarks = mod.drawLandmarks;
  PoseLandmarker = mod.PoseLandmarker;
  HAND_CONNECTIONS = mod.HAND_CONNECTIONS;
  const { FilesetResolver, HolisticLandmarker } = mod;
  const vision = await FilesetResolver.forVisionTasks(WASM_ROOT);
  landmarker = await HolisticLandmarker.createFromOptions(vision, {
    baseOptions: { modelAssetPath: MODEL_PATH, delegate: "GPU" },
    runningMode: "VIDEO",
    outputFaceBlendshapes: false,
  });
  setModelStatus("ready");
}

function setModelStatus(s) {
  if (s === "loading") {
    els.modelStatus.textContent = "Loading model…";
    els.modelStatus.className = "model-status loading";
  } else {
    els.modelStatus.textContent = "Model loaded";
    els.modelStatus.className = "model-status ready";
  }
}

// ── Camera ────────────────────────────────────────────────────────────────────
async function startCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: 640, height: 480, facingMode: "user" },
    audio: false,
  });
  els.video.srcObject = stream;
  await new Promise((r) => (els.video.onloadedmetadata = r));
  els.video.play();
  els.canvas.width = els.video.videoWidth;
  els.canvas.height = els.video.videoHeight;
}

// ── Render loop ───────────────────────────────────────────────────────────────
function renderLoop() {
  animId = requestAnimationFrame(renderLoop);
  if (!landmarker || els.video.readyState < 2) return;

  const now = performance.now();
  if (els.video.currentTime === lastVideoTime) return;
  lastVideoTime = els.video.currentTime;

  const result = landmarker.detectForVideo(els.video, now);

  // Draw mirrored video
  ctx.save();
  ctx.scale(-1, 1);
  ctx.drawImage(els.video, -els.canvas.width, 0, els.canvas.width, els.canvas.height);
  ctx.restore();

  drawSkeleton(result);

  if (state === "recording") {
    const feat = extractFeatures180(result);
    if (feat !== null) {
      frameBuffer.push(Array.from(feat));
      if (frameBuffer.length >= MAX_FRAMES) stopRecording();
    }
  }
}

function drawSkeleton(result) {
  const pose = result.poseLandmarks?.[0];
  const lh = result.leftHandLandmarks?.[0];
  const rh = result.rightHandLandmarks?.[0];

  if (drawConnectors && pose) {
    drawConnectors(ctx, mirrorLandmarks(pose, els.canvas.width),
      PoseLandmarker.POSE_CONNECTIONS, { color: "#00FF00", lineWidth: 2 });
    drawLandmarks(ctx, mirrorLandmarks(pose, els.canvas.width),
      { color: "#FF0000", lineWidth: 1, radius: 3 });
  }
  if (drawConnectors && lh) {
    drawConnectors(ctx, mirrorLandmarks(lh, els.canvas.width),
      HAND_CONNECTIONS, { color: "#CC0000", lineWidth: 2 });
  }
  if (drawConnectors && rh) {
    drawConnectors(ctx, mirrorLandmarks(rh, els.canvas.width),
      HAND_CONNECTIONS, { color: "#0000CC", lineWidth: 2 });
  }
}

function mirrorLandmarks(landmarks, width) {
  return landmarks.map((p) => ({ ...p, x: 1 - p.x }));
}

// ── Recording state machine ───────────────────────────────────────────────────
function startRecording() {
  if (state !== "idle") return;
  state = "recording";
  frameBuffer = [];
  setUiState("recording");
}

function stopRecording() {
  if (state !== "recording") return;
  state = "sending";
  setUiState("sending");
  const frames = frameBuffer.splice(0);
  if (frames.length < MIN_FRAMES) {
    setUiState("idle");
    state = "idle";
    return;
  }
  sendFrames(frames);
}

async function sendFrames(frames) {
  const payload = {
    sessionId: "demo",
    segmentId: `seg-${Date.now()}`,
    startTimestampMs: 0,
    endTimestampMs: frames.length * 33,
    fps: 30,
    partial: false,
    features: {
      frames: frames.length,
      dimension: FEATURE_DIM,
      data: frames.flat(),
    },
    quality: {
      faceVisibleRatio: 1,
      leftHandVisibleRatio: 1,
      rightHandVisibleRatio: 1,
    },
  };

  try {
    const res = await fetch(RECOGNIZE_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    const word = data.gloss_text || data.text || "—";
    const conf = data.confidence != null ? Math.round(data.confidence * 100) : null;
    showResult(word, conf);
  } catch (e) {
    showResult("Error: " + e.message, null);
  } finally {
    state = "idle";
    setUiState("idle");
  }
}

function showResult(word, confPct) {
  els.resultWord.textContent = word;
  els.resultConf.textContent =
    confPct != null ? `Confidence: ${confPct}%` : "";
}

// ── UI state ──────────────────────────────────────────────────────────────────
function setUiState(s) {
  els.statusDot.className = "dot dot-" + s;
  if (s === "idle") {
    els.statusText.textContent = "Hold button or SPACE to sign";
    els.btn.disabled = false;
    els.btn.classList.remove("active");
  } else if (s === "recording") {
    els.statusText.textContent = "Recording… release when done";
    els.btn.disabled = false;
    els.btn.classList.add("active");
  } else if (s === "sending") {
    els.statusText.textContent = "Recognizing…";
    els.btn.disabled = true;
    els.btn.classList.remove("active");
  }
}

// ── Button + keyboard bindings ────────────────────────────────────────────────
els.btn.addEventListener("mousedown", (e) => { e.preventDefault(); startRecording(); });
els.btn.addEventListener("mouseup", () => stopRecording());
els.btn.addEventListener("touchstart", (e) => { e.preventDefault(); startRecording(); }, { passive: false });
els.btn.addEventListener("touchend", (e) => { e.preventDefault(); stopRecording(); }, { passive: false });

document.addEventListener("keydown", (e) => {
  if (e.code === "Space" && !e.repeat) { e.preventDefault(); startRecording(); }
});
document.addEventListener("keyup", (e) => {
  if (e.code === "Space") { e.preventDefault(); stopRecording(); }
});

// ── Init ──────────────────────────────────────────────────────────────────────
(async () => {
  setUiState("idle");
  setModelStatus("loading");
  try {
    await Promise.all([startCamera(), loadVision()]);
    renderLoop();
  } catch (err) {
    els.statusText.textContent = "Error: " + err.message;
    console.error(err);
  }
})();
