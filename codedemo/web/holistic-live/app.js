import { startCamera, stopCamera } from "./camera.js";
import { createActivityDetector } from "./activity_detector.js";
import { APP_CONFIG } from "./config.js";
import { createHolisticLandmarker } from "./inference.js";
// ─── ASL/FP module (POC additions) — remove these 2 lines + initAslExtModule
// call below + state.aslExt.onFrame() in renderLoop + ensureFpDetector() in
// handleStart to fully disable ASL/FP features. See INTEGRATION.md. ────────
import { initAslExtModule } from "./asl_ext_module.js";
import { extractFrameFeatures, extractWindowFeatures } from "./feature_pipeline.js";
import { buildLandmarkFrame } from "./landmarks.js";
import { normalizeFrame } from "./normalization.js";
import { createRecognitionClient } from "./recognition_client.js";
import { renderOverlay } from "./renderer.js";
import { createRingBuffer } from "./ring_buffer.js";
import { createLandmarkSmoother } from "./smoothing.js";
import { createTranscriptStore } from "./transcript_store.js";
import { createUiState } from "./ui_state.js";

const els = {
  stage: document.getElementById("stage"),
  video: document.getElementById("inputVideo"),
  canvas: document.getElementById("overlayCanvas"),
  startButton: document.getElementById("startButton"),
  stopButton: document.getElementById("stopButton"),
  mirrorToggle: document.getElementById("mirrorToggle"),
  blendshapeToggle: document.getElementById("blendshapeToggle"),
  runtimeStatus: document.getElementById("runtimeStatus"),
  cameraStatus: document.getElementById("cameraStatus"),
  modelStatus: document.getElementById("modelStatus"),
  recognitionStatus: document.getElementById("recognitionStatus"),
  activityStatus: document.getElementById("activityStatus"),
  confidenceValue: document.getElementById("confidenceValue"),
  segmentDurationValue: document.getElementById("segmentDurationValue"),
  recognitionRequestValue: document.getElementById("recognitionRequestValue"),
  recognitionWindowValue: document.getElementById("recognitionWindowValue"),
  recognitionInFlightValue: document.getElementById("recognitionInFlightValue"),
  recognitionDecoderValue: document.getElementById("recognitionDecoderValue"),
  recognitionGlossValue: document.getElementById("recognitionGlossValue"),
  recognitionErrorValue: document.getElementById("recognitionErrorValue"),
  errorMessage: document.getElementById("errorMessage"),
  fpsValue: document.getElementById("fpsValue"),
  latencyValue: document.getElementById("latencyValue"),
  frameSizeValue: document.getElementById("frameSizeValue"),
  qualityValue: document.getElementById("qualityValue"),
  bufferDepthValue: document.getElementById("bufferDepthValue"),
  featureDimensionValue: document.getElementById("featureDimensionValue"),
  faceCountValue: document.getElementById("faceCountValue"),
  poseCountValue: document.getElementById("poseCountValue"),
  handCountValue: document.getElementById("handCountValue"),
  guidanceBanner: document.getElementById("guidanceBanner"),
  trackingFeedback: document.getElementById("trackingFeedback"),
  blendshapeList: document.getElementById("blendshapeList"),
  recognitionOverlayText: document.getElementById("recognitionOverlayText"),
  partialTranscript: document.getElementById("partialTranscript"),
  partialAlternativesPanel: document.getElementById("partialAlternativesPanel"),
  partialAlternatives: document.getElementById("partialAlternatives"),
  reviewAlert: document.getElementById("reviewAlert"),
  reviewQueueSummary: document.getElementById("reviewQueueSummary"),
  finalTranscript: document.getElementById("finalTranscript"),
  exportWindowButton: document.getElementById("exportWindowButton"),
  exportSessionButton: document.getElementById("exportSessionButton"),
  exportStatusMessage: document.getElementById("exportStatusMessage"),
  clearTranscriptButton: document.getElementById("clearTranscriptButton"),
  refreshBackendDebugButton: document.getElementById("refreshBackendDebugButton"),
  backendModeValue: document.getElementById("backendModeValue"),
  backendModelPathValue: document.getElementById("backendModelPathValue"),
  backendModelExistsValue: document.getElementById("backendModelExistsValue"),
  backendLabelsPathValue: document.getElementById("backendLabelsPathValue"),
  backendLabelsExistsValue: document.getElementById("backendLabelsExistsValue"),
  backendLabelCountValue: document.getElementById("backendLabelCountValue"),
  backendTopKValue: document.getElementById("backendTopKValue"),
};

const INITIAL_UI_STATE = {
  activityScore: 0,
  activityStatus: "Idle",
  confidence: "0.00",
  partialTranscript: "Waiting for activity.",
  recognitionStatus: "Idle",
  segmentDurationLabel: "0 frames",
};

const TRACKING_LABELS = ["neutral", "ok", "warn", "danger"];

const state = {
  camera: {
    reconnectAttempts: 0,
    reconnectTimerId: 0,
    stopRequested: false,
  },
  stream: null,
  landmarker: null,
  animationFrameId: 0,
  isProcessing: false,
  lastVideoTime: -1,
  nextFrameId: 0,
  smoother: createLandmarkSmoother(APP_CONFIG.smoothing),
  activityDetector: createActivityDetector(APP_CONFIG.activity),
  transcriptStore: createTranscriptStore(),
  uiState: createUiState(INITIAL_UI_STATE),
  recognitionClient: createRecognitionClient(APP_CONFIG.recognition),
  // ASL/FP module instances (set after state object construction below)
  aslDetector: null,
  fpDetector: null,
  aslExt: null,
  recognition: {
    consecutiveFailures: 0,
    currentSegmentId: null,
    fallbackActive: false,
    inFlight: 0,
    lastSubmittedFrameIdBySegment: {},
    latestRequestId: 0,
    partialRequestIdBySegment: {},
    pendingFinalSegmentId: null,
    requestCounter: 0,
    segmentSummaryById: {},
    sessionId: createSessionId(),
    debug: {
      decoderMode: "",
      error: "",
      glossText: "",
      lastRequestKind: "",
      lastRequestId: 0,
      lastSegmentId: "",
      lastWindowDimension: 0,
      lastWindowFrames: 0,
    },
  },
  overlay: {
    handsMerged: false,
    visibleHandCount: 0,
  },
  buffers: {
    rawFrames: createRingBuffer(APP_CONFIG.buffers.rawFrames),
    normalizedFrames: createRingBuffer(APP_CONFIG.buffers.normalizedFrames),
    featureFrames: createRingBuffer(APP_CONFIG.buffers.featureFrames),
  },
  latestFeatureFrame: null,
  stats: {
    frames: 0,
    startedAt: 0,
  },
};

// ─── ASL/FP MODULE INIT (touches state.aslDetector + state.fpDetector + state.aslExt) ───
// Remove this line to disable. asl_ext_module.js handles all DOM updates,
// scene triggers, hint cycling, mode switching, etc.
state.aslExt = initAslExtModule({ stateRef: state });

function createSessionId() {
  return `session-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
}

function setStatus(node, text) {
  node.textContent = text;
}

function setError(message) {
  els.errorMessage.textContent = message || "None";
}


// ─── ASL/FP MODULE INTEGRATION ─────────────────────────────────────────
// All ASL POC + Fingerspelling UI/state logic lives in asl_ext_module.js.
// Init happens AFTER the state object is fully constructed; see below for
// state.aslExt = initAslExtModule({stateRef: state}) call.
// To disable ASL/FP entirely: comment out the init below + the import at top
// + state.aslExt?.onFrame() call in renderLoop + ensureFpDetector() in handleStart.
// ───────────────────────────────────────────────────────────────────────


function setExportStatus(message) {
  els.exportStatusMessage.textContent =
    message ||
    "Export the latest feature window or the full captured session for training.";
}

function formatDebugText(value, fallback = "-") {
  const text = String(value ?? "").trim();
  return text || fallback;
}

function renderRecognizerDebug() {
  const debug = state.recognition.debug;
  const requestLabel = debug.lastRequestId
    ? `#${debug.lastRequestId} ${debug.lastRequestKind || "request"}`
    : "None";
  els.recognitionRequestValue.textContent = requestLabel;
  els.recognitionWindowValue.textContent =
    `${debug.lastWindowFrames || 0} x ${debug.lastWindowDimension || 0}`;
  els.recognitionInFlightValue.textContent = String(state.recognition.inFlight);
  els.recognitionDecoderValue.textContent = formatDebugText(debug.decoderMode);
  els.recognitionGlossValue.textContent = formatDebugText(debug.glossText);
  els.recognitionErrorValue.textContent = formatDebugText(debug.error, "None");
}

function formatConfiguredPath(info, envValue) {
  return info?.path || envValue || "Not set";
}

function formatFileStatus(info) {
  if (!info?.configured) {
    return "Not set";
  }
  if (!info.exists) {
    return "Missing";
  }
  return info.is_file ? "Found" : "Not a file";
}

function setBackendDebugUnavailable(message) {
  els.backendModeValue.textContent = message;
  els.backendModelPathValue.textContent = "-";
  els.backendModelExistsValue.textContent = "-";
  els.backendLabelsPathValue.textContent = "-";
  els.backendLabelsExistsValue.textContent = "-";
  els.backendLabelCountValue.textContent = "-";
  els.backendTopKValue.textContent = "-";
}

function renderBackendDebugConfig(payload) {
  const env = payload?.environment ?? {};
  const resolved = payload?.resolved ?? {};
  const model = resolved.model ?? {};
  const labels = resolved.labels ?? {};
  const labelCount = resolved.label_count;
  const labelsError = resolved.labels_error;

  els.backendModeValue.textContent =
    `${resolved.mode || env.HOLISTIC_RECOGNIZER_MODE || "auto"}`
    + ` (${env.HOLISTIC_RECOGNIZER_MODE ? "env" : "default"})`;
  els.backendModelPathValue.textContent = formatConfiguredPath(
    model,
    env.HOLISTIC_MODEL_PATH
  );
  els.backendModelExistsValue.textContent = formatFileStatus(model);
  els.backendLabelsPathValue.textContent = formatConfiguredPath(
    labels,
    env.HOLISTIC_LABELS_PATH
  );
  els.backendLabelsExistsValue.textContent = labelsError
    ? `Error: ${labelsError}`
    : formatFileStatus(labels);
  els.backendLabelCountValue.textContent =
    labelCount == null ? "-" : String(labelCount);
  els.backendTopKValue.textContent =
    String(resolved.top_k ?? env.HOLISTIC_TOP_K ?? "3");
}

async function refreshBackendDebugConfig() {
  setBackendDebugUnavailable("Loading");
  try {
    const response = await fetch("/api/debug/config", { cache: "no-store" });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    renderBackendDebugConfig(await response.json());
  } catch (error) {
    console.warn("Backend debug config unavailable.", error);
    setBackendDebugUnavailable("Unavailable");
  }
}

function formatRecognitionFailure(error) {
  if (error === "cancelled") {
    return "Recognition request was cancelled.";
  }
  if (error === "timeout" || error?.code === "timeout") {
    return "Recognition request timed out. The app will retry on the next segment window.";
  }
  if (error?.code === "network_error") {
    return "Recognition backend is unreachable. Check the dev server or network path.";
  }
  if (error?.code === "http_error") {
    const status = error?.status ?? "unknown";
    return `Recognition backend returned HTTP ${status}.`;
  }
  return error?.message ?? String(error);
}

function getMonitoringStatus() {
  if (APP_CONFIG.recognition.mode === "disabled") {
    return "Disabled";
  }
  if (APP_CONFIG.recognition.mode === "mock") {
    return "Mock recognizer";
  }
  if (state.recognition.fallbackActive) {
    return "Fallback to mock";
  }
  if (state.recognition.consecutiveFailures > 0) {
    return "Monitoring after retry";
  }
  return "Monitoring";
}

function getReviewState(confidence) {
  if (confidence == null) {
    return "info";
  }
  if (confidence < APP_CONFIG.review.lowConfidenceThreshold) {
    return "danger";
  }
  if (confidence < APP_CONFIG.review.warningConfidenceThreshold) {
    return "warn";
  }
  return "ok";
}

function getReviewMessage(reviewState, confidence) {
  if (reviewState === "danger") {
    return `Low-confidence recognition (${confidence?.toFixed(2) ?? "n/a"}). Review before treating this as a real transcript.`;
  }
  if (reviewState === "warn") {
    return `Moderate-confidence recognition (${confidence?.toFixed(2) ?? "n/a"}). Check alternatives before trusting the text.`;
  }
  return "";
}

function formatAlternatives(alternatives) {
  return (alternatives ?? [])
    .slice(0, APP_CONFIG.review.maxAlternatives)
    .map((item) => `${item.text} (${(item.confidence ?? 0).toFixed(2)})`);
}

function getDisplayTranscriptText(result) {
  return result?.draft_text || result?.gloss_text || result?.text || "";
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function buildReviewQueueSummary(committedEntries) {
  if (!committedEntries.length) {
    return "No committed transcript yet.";
  }
  const needsReviewCount = committedEntries.filter((entry) => entry.reviewState === "danger").length;
  const checkAltCount = committedEntries.filter((entry) => entry.reviewState === "warn").length;
  if (!needsReviewCount && !checkAltCount) {
    return `All ${committedEntries.length} committed entries are currently accepted.`;
  }

  const parts = [];
  if (needsReviewCount) {
    parts.push(`${needsReviewCount} need review`);
  }
  if (checkAltCount) {
    parts.push(`${checkAltCount} should check alternatives`);
  }
  return `${parts.join(" and ")} out of ${committedEntries.length} committed entries.`;
}

let _overlayCurrentText = "WAITING";
let _overlayHeldUntil = 0;
let _overlayLastSeenId = null;
const OVERLAY_HOLD_MS = 10000;

function getOverlayRecognitionText() {
  const committed = state.transcriptStore.getSnapshot().committed;
  const now = performance.now();

  if (committed.length > 0) {
    const last = committed[committed.length - 1];
    if (last.id !== _overlayLastSeenId) {
      _overlayLastSeenId = last.id;
      const conf = last.confidence ?? 0;
      const text = last.text || last.glossText || "";
      _overlayCurrentText = (conf >= 0.70 && text && text !== "WAITING") ? text : "Not recognized";
      _overlayHeldUntil = now + OVERLAY_HOLD_MS;
    }
  }

  if (now < _overlayHeldUntil) {
    return _overlayCurrentText;
  }
  return "WAITING";
}

function computeHandCenter(handLandmarks) {
  if (!handLandmarks?.length) {
    return null;
  }
  let sumX = 0;
  let sumY = 0;
  let count = 0;
  for (const landmark of handLandmarks) {
    if (!Number.isFinite(landmark?.x) || !Number.isFinite(landmark?.y)) {
      continue;
    }
    sumX += landmark.x;
    sumY += landmark.y;
    count += 1;
  }
  if (!count) {
    return null;
  }
  return {
    x: sumX / count,
    y: sumY / count,
  };
}

function areHandsMerged(frame) {
  const leftCenter = computeHandCenter(frame.leftHand);
  const rightCenter = computeHandCenter(frame.rightHand);
  if (!leftCenter || !rightCenter) {
    return false;
  }
  const dx = leftCenter.x - rightCenter.x;
  const dy = leftCenter.y - rightCenter.y;
  const distance = Math.hypot(dx, dy);
  return distance <= 0.12;
}

function renderTranscript() {
  const transcript = state.transcriptStore.getSnapshot();
  const partialText = transcript.partial?.text || "Waiting for activity.";
  const partialReviewState = transcript.partial?.reviewState ?? "empty";
  const partialAlternatives = formatAlternatives(transcript.partial?.alternatives);

  if (els.recognitionOverlayText) {
    const nextText = getOverlayRecognitionText();
    if (els.recognitionOverlayText.textContent !== nextText) {
      els.recognitionOverlayText.textContent = nextText;
    }
  }

  els.partialTranscript.textContent = partialText;
  els.partialTranscript.classList.toggle("partial-transcript--warn", partialReviewState === "warn");
  els.partialTranscript.classList.toggle("partial-transcript--danger", partialReviewState === "danger");

  if (partialAlternatives.length) {
    els.partialAlternativesPanel.classList.remove("alternatives-panel--hidden");
    els.partialAlternatives.innerHTML = partialAlternatives
      .map((item) => `<li>${item}</li>`)
      .join("");
  } else {
    els.partialAlternativesPanel.classList.add("alternatives-panel--hidden");
    els.partialAlternatives.innerHTML = "";
  }

  const reviewMessage = getReviewMessage(
    partialReviewState,
    transcript.partial?.confidence ?? null
  );
  if (reviewMessage) {
    els.reviewAlert.className = `review-alert review-alert--${partialReviewState}`;
    els.reviewAlert.textContent = reviewMessage;
  } else {
    els.reviewAlert.className = "review-alert review-alert--hidden";
    els.reviewAlert.textContent = "";
  }

  els.reviewQueueSummary.textContent = buildReviewQueueSummary(transcript.committed);

  els.finalTranscript.innerHTML = transcript.committed.length
    ? transcript.committed
        .map((entry) => {
          const confidence = entry.confidence != null
            ? ` <strong>(${entry.confidence.toFixed(2)})</strong>`
            : "";
          const alternatives = formatAlternatives(entry.alternatives);
          const reviewLabel =
            entry.reviewState === "danger"
              ? "Needs review"
              : entry.reviewState === "warn"
                ? "Check alternatives"
                : "Accepted";
          const meta = `<div class="transcript-entry__meta">${reviewLabel}${confidence}</div>`;
          const decoderHtml = entry.decoderMode
            ? `<div class="transcript-entry__decoder">Decoder: <strong>${escapeHtml(entry.decoderMode)}</strong></div>`
            : "";
          const glossHtml = entry.glossText
            ? `<div class="transcript-entry__gloss">Gloss: <strong>${escapeHtml(entry.glossText)}</strong></div>`
            : "";
          const draftHtml = entry.draftText
            ? `<div class="transcript-entry__draft">Draft text: <strong>${escapeHtml(entry.draftText)}</strong></div>`
            : "";
          const alternativesHtml = alternatives.length
            ? `<div class="transcript-entry__alternatives">Alternatives: ${alternatives.map((item) => escapeHtml(item)).join(" | ")}</div>`
            : "";
          const useAlternativeActions = (entry.alternatives ?? [])
            .slice(0, APP_CONFIG.review.maxAlternatives)
            .map(
              (item, index) =>
                `<button class="secondary transcript-action" type="button" data-transcript-action="use-alternative" data-entry-id="${escapeHtml(entry.id)}" data-alternative-index="${index}">Use alt ${index + 1}</button>`
            )
            .join("");
          const actionsHtml = `
            <div class="transcript-entry__actions">
              <button class="secondary transcript-action" type="button" data-transcript-action="accept" data-entry-id="${escapeHtml(entry.id)}">Accept</button>
              <button class="secondary transcript-action" type="button" data-transcript-action="needs-review" data-entry-id="${escapeHtml(entry.id)}">Needs review</button>
              ${useAlternativeActions}
              <button class="secondary transcript-action transcript-action--danger" type="button" data-transcript-action="remove" data-entry-id="${escapeHtml(entry.id)}">Remove</button>
            </div>`;
          return `<li class="transcript-entry transcript-entry--${entry.reviewState}">${escapeHtml(entry.text)}${meta}${decoderHtml}${glossHtml}${draftHtml}${alternativesHtml}${actionsHtml}</li>`;
        })
        .join("")
    : "<li>No committed transcript yet.</li>";
}

function renderUiState() {
  const ui = state.uiState.snapshot();
  els.recognitionStatus.textContent = ui.recognitionStatus;
  els.activityStatus.textContent = ui.activityStatus;
  els.confidenceValue.textContent = ui.confidence;
  els.segmentDurationValue.textContent = ui.segmentDurationLabel;
  renderRecognizerDebug();
  renderTranscript();
}

function getTrackingSeverityRank(level) {
  return Math.max(0, TRACKING_LABELS.indexOf(level));
}

function renderCaptureGuidance(stateDescriptor) {
  if (!stateDescriptor) {
    els.guidanceBanner.className = "guidance-banner guidance-banner--neutral";
    els.guidanceBanner.textContent =
      "Start the camera to check signer framing and tracking quality.";
    els.trackingFeedback.innerHTML = `
      <li class="tracking-item tracking-item--neutral"><span>Face</span><strong>Waiting</strong></li>
      <li class="tracking-item tracking-item--neutral"><span>Pose</span><strong>Waiting</strong></li>
      <li class="tracking-item tracking-item--neutral"><span>Left hand</span><strong>Waiting</strong></li>
      <li class="tracking-item tracking-item--neutral"><span>Right hand</span><strong>Waiting</strong></li>
    `;
    return;
  }

  els.guidanceBanner.className = `guidance-banner guidance-banner--${stateDescriptor.bannerLevel}`;
  els.guidanceBanner.textContent = stateDescriptor.bannerMessage;
  els.trackingFeedback.innerHTML = stateDescriptor.items
    .map(
      (item) =>
        `<li class="tracking-item tracking-item--${item.level}"><span>${item.label}</span><strong>${item.message}</strong></li>`
    )
    .join("");
}

function buildCaptureGuidance(frame) {
  const trackingItems = [
    frame.quality.faceOk
      ? { label: "Face", level: "ok", message: "Tracked" }
      : frame.counts.faceCount > 0
        ? { label: "Face", level: "warn", message: "Move closer or add light" }
        : { label: "Face", level: "danger", message: "Face missing" },
    frame.quality.poseOk
      ? { label: "Pose", level: "ok", message: "Upper body stable" }
      : frame.counts.poseVisibleCount >= Math.max(4, APP_CONFIG.quality.minPoseVisibleLandmarks / 2)
        ? { label: "Pose", level: "warn", message: "Show shoulders and wrists" }
        : { label: "Pose", level: "danger", message: "Upper body missing" },
    frame.quality.leftHandOk
      ? { label: "Left hand", level: "ok", message: "Tracked" }
      : frame.counts.leftHandCount > 0
        ? { label: "Left hand", level: "warn", message: "Open hand to camera" }
        : { label: "Left hand", level: "danger", message: "Hand missing" },
    frame.quality.rightHandOk
      ? { label: "Right hand", level: "ok", message: "Tracked" }
      : frame.counts.rightHandCount > 0
        ? { label: "Right hand", level: "warn", message: "Open hand to camera" }
        : { label: "Right hand", level: "danger", message: "Hand missing" },
  ];

  const hasDanger = trackingItems.some((item) => item.level === "danger");
  const hasWarn = trackingItems.some((item) => item.level === "warn");
  const lowQuality = frame.quality.score < 0.55;
  const bannerLevel = hasDanger || lowQuality ? "danger" : hasWarn ? "warn" : "ok";
  let bannerMessage = "Capture is stable. Face, shoulders, and both hands are ready for export.";
  if (hasDanger) {
    bannerMessage = "Tracking is incomplete. Re-center your face and both hands before collecting a sample.";
  } else if (lowQuality || hasWarn) {
    bannerMessage = "Tracking is usable but weak. Improve framing or lighting before recording training data.";
  }

  return {
    bannerLevel,
    bannerMessage,
    items: trackingItems.sort(
      (left, right) => getTrackingSeverityRank(right.level) - getTrackingSeverityRank(left.level)
    ),
  };
}

function applyTranscriptReviewAction(action, entryId, alternativeIndex) {
  const transcript = state.transcriptStore.getSnapshot();
  const entry = transcript.committed.find((item) => item.id === entryId);
  if (!entry) {
    return;
  }

  if (action === "accept") {
    state.transcriptStore.updateEntry(entryId, {
      reviewState: "ok",
    });
  } else if (action === "needs-review") {
    state.transcriptStore.updateEntry(entryId, {
      reviewState: "danger",
    });
  } else if (action === "use-alternative") {
    const replacement = entry.alternatives?.[alternativeIndex];
    if (!replacement?.text) {
      return;
    }
    state.transcriptStore.updateEntry(entryId, {
      confidence: replacement.confidence ?? entry.confidence ?? null,
      draftText: "",
      glossText: replacement.text ?? "",
      reviewState: getReviewState(replacement.confidence ?? null),
      text: replacement.text,
    });
  } else if (action === "remove") {
    state.transcriptStore.removeEntry(entryId);
  } else {
    return;
  }

  renderUiState();
}

function applyMirrorMode() {
  els.stage.classList.toggle("stage--mirror", els.mirrorToggle.checked);
}

function formatError(error) {
  if (!error) {
    return "Unknown error";
  }
  if (error.name === "NotReadableError") {
    return (
      "Camera is unavailable because another app or tab is already using it. " +
      "Close Camera, Zoom, Teams, OBS, or other browser tabs using the webcam, then try again."
    );
  }
  if (error.name === "NotAllowedError") {
    return "Camera access was denied by the browser or OS privacy settings.";
  }
  if (error.name === "NotFoundError") {
    return "No camera device was found.";
  }
  if (error.name === "OverconstrainedError") {
    return "The requested camera resolution or facing mode is not supported.";
  }
  return error.message ?? String(error);
}

function clearReconnectTimer() {
  if (state.camera.reconnectTimerId) {
    window.clearTimeout(state.camera.reconnectTimerId);
    state.camera.reconnectTimerId = 0;
  }
}

function resetCameraRecoveryState() {
  clearReconnectTimer();
  state.camera.reconnectAttempts = 0;
  state.camera.stopRequested = false;
}

function resetMetrics() {
  els.fpsValue.textContent = "0.0";
  els.latencyValue.textContent = "0.0 ms";
  els.qualityValue.textContent = "0%";
  els.bufferDepthValue.textContent = "0 / 0";
  els.featureDimensionValue.textContent = "0";
  els.faceCountValue.textContent = "0";
  els.poseCountValue.textContent = "0 / 0";
  els.handCountValue.textContent = "0 / 0";
  els.frameSizeValue.textContent = "0 x 0";
  els.blendshapeList.innerHTML = "";
  setExportStatus("");
  state.uiState.reset();
  state.transcriptStore.reset();
  renderCaptureGuidance(null);
  renderUiState();
}

function updateBlendshapes(frame) {
  const classifications = frame.faceBlendshapes ?? [];
  if (!classifications.length) {
    els.blendshapeList.innerHTML = "<li><span>No blendshapes</span><strong>Off or unavailable</strong></li>";
    return;
  }

  const topItems = [...classifications]
    .sort((a, b) => b.score - a.score)
    .slice(0, APP_CONFIG.blendshapeLimit);

  els.blendshapeList.innerHTML = topItems
    .map(
      (item) =>
        `<li><span>${item.categoryName}</span><strong>${item.score.toFixed(3)}</strong></li>`
    )
    .join("");
}

function updateMetrics(frame, latencyMs) {
  state.stats.frames += 1;
  const elapsedSeconds = (performance.now() - state.stats.startedAt) / 1000;
  const fps = elapsedSeconds > 0 ? state.stats.frames / elapsedSeconds : 0;
  const rawDepth = state.buffers.rawFrames.size();
  const rawCapacity = state.buffers.rawFrames.getCapacity();
  const featureDimension = state.latestFeatureFrame?.dimension ?? 0;

  els.fpsValue.textContent = fps.toFixed(1);
  els.latencyValue.textContent = `${latencyMs.toFixed(1)} ms`;
  els.qualityValue.textContent = `${Math.round(frame.quality.score * 100)}%`;
  els.bufferDepthValue.textContent = `${rawDepth} / ${rawCapacity}`;
  els.featureDimensionValue.textContent = String(featureDimension);
  els.faceCountValue.textContent = String(frame.counts.faceCount);
  els.poseCountValue.textContent = `${frame.counts.poseVisibleCount} / ${frame.pose.length}`;
  els.handCountValue.textContent = `${frame.counts.leftHandCount} / ${frame.counts.rightHandCount}`;
  els.frameSizeValue.textContent = `${els.video.videoWidth} x ${els.video.videoHeight}`;
  renderCaptureGuidance(buildCaptureGuidance(frame));
}

function stopLoop() {
  if (state.animationFrameId) {
    cancelAnimationFrame(state.animationFrameId);
    state.animationFrameId = 0;
  }
}

function detachVideoStream() {
  if (typeof els.video.pause === "function") {
    els.video.pause();
  }
  if (els.video.srcObject) {
    els.video.srcObject = null;
  }
}

function clearBuffers() {
  state.buffers.rawFrames.clear();
  state.buffers.normalizedFrames.clear();
  state.buffers.featureFrames.clear();
  state.latestFeatureFrame = null;
}

function resetSessionForRestart() {
  state.lastVideoTime = -1;
  state.isProcessing = false;
  state.nextFrameId = 0;
  state.smoother.reset();
  state.activityDetector.reset();
  clearBuffers();
  resetRecognitionState();
  resetMetrics();
  updateDebugExports();
  state.uiState.update({
    recognitionStatus: getMonitoringStatus(),
  });
  renderUiState();
}

function resetRecognitionState() {
  state.recognition.consecutiveFailures = 0;
  state.recognition.currentSegmentId = null;
  state.recognition.fallbackActive = false;
  state.recognition.inFlight = 0;
  state.recognition.lastSubmittedFrameIdBySegment = {};
  state.recognition.latestRequestId = 0;
  state.recognition.partialRequestIdBySegment = {};
  state.recognition.pendingFinalSegmentId = null;
  state.recognition.requestCounter = 0;
  state.recognition.segmentSummaryById = {};
  state.recognition.sessionId = createSessionId();
  state.recognition.debug = {
    decoderMode: "",
    error: "",
    glossText: "",
    lastRequestKind: "",
    lastRequestId: 0,
    lastSegmentId: "",
    lastWindowDimension: 0,
    lastWindowFrames: 0,
  };
  state.recognitionClient.cancelPendingRequests();
}

function bindStreamLifecycle(stream) {
  if (!stream) {
    return;
  }
  for (const track of stream.getVideoTracks()) {
    track.addEventListener("ended", handleCameraTrackEnded, { once: true });
  }
}

async function attemptCameraReconnect(reason) {
  if (state.camera.stopRequested) {
    return;
  }
  if (state.camera.reconnectAttempts >= APP_CONFIG.camera.maxReconnectAttempts) {
    setStatus(els.cameraStatus, "Camera lost");
    state.uiState.update({
      recognitionStatus: "Restart required",
    });
    setError(
      `${reason} Automatic reconnect failed. Reconnect the camera and click Start Camera again.`
    );
    renderUiState();
    return;
  }

  state.camera.reconnectAttempts += 1;
  setStatus(
    els.cameraStatus,
    `Reconnecting (${state.camera.reconnectAttempts}/${APP_CONFIG.camera.maxReconnectAttempts})`
  );
  state.uiState.update({
    recognitionStatus: "Reconnecting camera",
  });
  setError(`${reason} Attempting to reconnect the camera...`);
  renderUiState();

  try {
    stopCamera(state.stream);
    detachVideoStream();
    state.stream = await startCamera(els.video, APP_CONFIG.camera);
    bindStreamLifecycle(state.stream);
    state.stats.startedAt = performance.now();
    state.stats.frames = 0;
    resetSessionForRestart();
    state.camera.reconnectAttempts = 0;
    setStatus(els.cameraStatus, "Streaming");
    setError("");
    renderUiState();
  } catch (error) {
    const formatted = formatError(error);
    if (state.camera.reconnectAttempts >= APP_CONFIG.camera.maxReconnectAttempts) {
      setStatus(els.cameraStatus, "Camera lost");
      state.uiState.update({
        recognitionStatus: "Restart required",
      });
      setError(`${reason} ${formatted}`);
      renderUiState();
      return;
    }

    clearReconnectTimer();
    state.camera.reconnectTimerId = window.setTimeout(() => {
      state.camera.reconnectTimerId = 0;
      void attemptCameraReconnect(reason);
    }, APP_CONFIG.camera.reconnectDelayMs);
  }
}

function handleCameraTrackEnded() {
  if (state.camera.stopRequested) {
    return;
  }
  stopLoop();
  stopCamera(state.stream);
  detachVideoStream();
  state.stream = null;
  void attemptCameraReconnect("Camera stream ended.");
}

async function handleDeviceChange() {
  if (!state.stream || state.camera.stopRequested) {
    return;
  }
  const liveVideoTrack = state.stream.getVideoTracks().find((track) => track.readyState === "live");
  if (liveVideoTrack) {
    return;
  }
  stopLoop();
  stopCamera(state.stream);
  detachVideoStream();
  state.stream = null;
  await attemptCameraReconnect("Camera device changed.");
}

function exportFeatureWindow(frameCount = APP_CONFIG.buffers.exportWindowFrames) {
  return extractWindowFeatures(state.buffers.featureFrames.sliceLast(frameCount));
}

function buildExportMetadata() {
  return {
    exportedAt: new Date().toISOString(),
    featureDimension: state.latestFeatureFrame?.dimension ?? 0,
    frameSize: {
      height: els.video.videoHeight || 0,
      width: els.video.videoWidth || 0,
    },
    sessionId: state.recognition.sessionId,
  };
}

function sanitizeFeatureFrame(frame) {
  return {
    counts: frame.counts,
    dimension: frame.dimension,
    frameId: frame.frameId,
    motion: frame.motion,
    quality: frame.quality,
    segmentId: frame.segmentId ?? null,
    timestampMs: frame.timestampMs,
    vector: frame.vector,
  };
}

function buildFeatureWindowArtifact(frameCount = APP_CONFIG.buffers.exportWindowFrames) {
  const featureFrames = state.buffers.featureFrames.sliceLast(frameCount);
  const windowFeatures = extractWindowFeatures(featureFrames);
  return {
    metadata: {
      ...buildExportMetadata(),
      exportKind: "feature_window",
      frameCountRequested: frameCount,
    },
    startTimestampMs: windowFeatures.startTimestampMs,
    endTimestampMs: windowFeatures.endTimestampMs,
    frames: windowFeatures.frames,
    dimension: windowFeatures.dimension,
    data: windowFeatures.data,
    feature_frames: featureFrames.map(sanitizeFeatureFrame),
  };
}

function buildSessionArtifact() {
  return {
    metadata: {
      ...buildExportMetadata(),
      exportKind: "session_artifact",
    },
    transcript: state.transcriptStore.getSnapshot(),
    recognition: {
      currentSegmentId: state.recognition.currentSegmentId,
      pendingFinalSegmentId: state.recognition.pendingFinalSegmentId,
      segmentSummaryById: state.recognition.segmentSummaryById,
      sessionId: state.recognition.sessionId,
    },
    raw_frames: state.buffers.rawFrames.toArray(),
    normalized_frames: state.buffers.normalizedFrames.toArray(),
    feature_frames: state.buffers.featureFrames.toArray().map(sanitizeFeatureFrame),
  };
}

function downloadJsonArtifact(filename, payload) {
  const blob = new Blob([JSON.stringify(payload, null, 2)], {
    type: "application/json",
  });
  const objectUrl = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = objectUrl;
  anchor.download = filename;
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(objectUrl);
}

function exportWindowArtifact() {
  const artifact = buildFeatureWindowArtifact();
  if (!artifact.frames || !artifact.dimension) {
    setExportStatus("No feature window is available yet. Start the camera and capture motion first.");
    return;
  }
  const filename = `${state.recognition.sessionId}-window-${artifact.frames}f.json`;
  downloadJsonArtifact(filename, artifact);
  setExportStatus(`Exported latest feature window: ${filename}`);
}

function exportSessionArtifact() {
  const featureFrameCount = state.buffers.featureFrames.size();
  if (!featureFrameCount) {
    setExportStatus("No session frames are available yet. Start the camera and capture motion first.");
    return;
  }
  const artifact = buildSessionArtifact();
  const filename = `${state.recognition.sessionId}-session.json`;
  downloadJsonArtifact(filename, artifact);
  setExportStatus(`Exported session artifact: ${filename}`);
}

function updateDebugExports() {
  window.holisticLiveDebug = {
    exportFeatureWindow,
    exportFeatureWindowArtifact: buildFeatureWindowArtifact,
    exportSessionArtifact: buildSessionArtifact,
    getRecognitionState: () => ({ ...state.recognition }),
    getTranscript: () => state.transcriptStore.getSnapshot(),
    getFeatureFrames: () => state.buffers.featureFrames.toArray(),
    getNormalizedFrames: () => state.buffers.normalizedFrames.toArray(),
    getRawFrames: () => state.buffers.rawFrames.toArray(),
  };
}

function formatSegmentSummary(segment) {
  const durationMs = Math.max(
    0,
    Math.round((segment.endTimestampMs ?? 0) - (segment.startTimestampMs ?? 0))
  );
  return `Captured ${segment.id} - ${segment.frameCount} frames - ${durationMs} ms`;
}

function updateActivityUi(activity) {
  const activityScore = activity.activityScore ?? 0;
  if (activity.isSigning) {
    state.uiState.update({
      activityScore,
      activityStatus: "Signing",
      confidence: activityScore.toFixed(2),
      recognitionStatus: "Collecting segment",
      segmentDurationLabel: `${activity.segmentFrames} frames`,
    });
    if (!state.transcriptStore.getSnapshot().partial?.text) {
      state.transcriptStore.setPartial("Recognizing current segment...");
    }
  } else {
    state.uiState.update({
      activityScore,
      activityStatus: "Idle",
      confidence: activityScore.toFixed(2),
      recognitionStatus: getMonitoringStatus(),
      segmentDurationLabel: "0 frames",
    });
    if (!state.transcriptStore.getSnapshot().partial?.text) {
      state.transcriptStore.setPartial("");
    }
  }

  if (activity.segmentEnded && activity.segmentSummary) {
    state.uiState.update({
      activityStatus: "Idle",
      recognitionStatus: "Segment captured",
      segmentDurationLabel: "0 frames",
    });
  }

  renderUiState();
}

function getFeatureFramesForSegment(segmentId) {
  return state.buffers.featureFrames
    .toArray()
    .filter((frame) => frame.segmentId === segmentId);
}

function buildRecognitionPayload(segmentId, featureFrames, partial) {
  const windowFeatures = extractWindowFeatures(featureFrames);
  const frames = featureFrames.length || 1;
  const leftHandVisibleRatio =
    featureFrames.reduce(
      (sum, frame) => sum + (frame.counts.leftHandCount >= APP_CONFIG.activity.minHandLandmarks ? 1 : 0),
      0
    ) / frames;
  const rightHandVisibleRatio =
    featureFrames.reduce(
      (sum, frame) => sum + (frame.counts.rightHandCount >= APP_CONFIG.activity.minHandLandmarks ? 1 : 0),
      0
    ) / frames;
  const faceVisibleRatio =
    featureFrames.reduce((sum, frame) => sum + (frame.quality.faceOk ? 1 : 0), 0) /
    frames;

  return {
    endTimestampMs: windowFeatures.endTimestampMs,
    features: {
      data: windowFeatures.data,
      dimension: windowFeatures.dimension,
      frames: windowFeatures.frames,
    },
    fps:
      state.stats.frames && state.stats.startedAt
        ? state.stats.frames / ((performance.now() - state.stats.startedAt) / 1000 || 1)
        : 0,
    partial,
    quality: {
      faceVisibleRatio,
      leftHandVisibleRatio,
      rightHandVisibleRatio,
    },
    preprocessing: {
      featureContractVersion: APP_CONFIG.featureContract.version,
      featureDimension: APP_CONFIG.featureContract.featureDimension,
      normalization: APP_CONFIG.featureContract.normalization,
      sequenceResampling: APP_CONFIG.featureContract.sequenceResampling,
      source: APP_CONFIG.featureContract.source,
    },
    segmentId,
    sessionId: state.recognition.sessionId,
    startTimestampMs: windowFeatures.startTimestampMs,
  };
}

function applyRecognitionResult(result, meta) {
  if (!result) {
    return;
  }

  if (meta.partial) {
    const latestPartialRequestId =
      state.recognition.partialRequestIdBySegment[meta.segmentId] ?? 0;
    if (meta.requestId < latestPartialRequestId) {
      return;
    }
    if (state.recognition.currentSegmentId !== meta.segmentId) {
      return;
    }
    const reviewState = getReviewState(result.confidence ?? null);
    state.recognition.consecutiveFailures = 0;
    state.recognition.fallbackActive = Boolean(result._clientMeta?.fallbackUsed);
    state.transcriptStore.setPartial({
      alternatives: result.alternatives ?? [],
      confidence: result.confidence ?? null,
      decoderMode: result.decoder_mode ?? "",
      draftText: result.draft_text ?? "",
      glossText: result.gloss_text ?? "",
      reviewState,
      text: getDisplayTranscriptText(result) || "Recognizing current segment...",
    });
    state.uiState.update({
      confidence: (result.confidence ?? 0).toFixed(2),
      recognitionStatus: "Partial transcript",
    });
    renderUiState();
    return;
  }

  const reviewState = getReviewState(result.confidence ?? null);
  state.recognition.consecutiveFailures = 0;
  state.recognition.fallbackActive = Boolean(result._clientMeta?.fallbackUsed);
  state.transcriptStore.commit({
    alternatives: result.alternatives ?? [],
    confidence: result.confidence ?? null,
    decoderMode: result.decoder_mode ?? "",
    draftText: result.draft_text ?? "",
    glossText: result.gloss_text ?? "",
    id: meta.segmentId,
    reviewState,
    text: getDisplayTranscriptText(result) || formatSegmentSummary(meta.segmentSummary),
  });
  state.uiState.update({
    confidence: (result.confidence ?? 0).toFixed(2),
    recognitionStatus: "Final transcript",
  });
  renderUiState();
}

async function submitRecognitionRequest(meta) {
  if (state.recognition.inFlight >= APP_CONFIG.recognition.maxInFlight) {
    if (!meta.partial) {
      state.recognition.pendingFinalSegmentId = meta.segmentId;
    }
    return;
  }

  state.recognition.requestCounter += 1;
  const requestId = state.recognition.requestCounter;
  state.recognition.latestRequestId = requestId;
  if (meta.partial) {
    state.recognition.partialRequestIdBySegment[meta.segmentId] = requestId;
  }

  state.recognition.inFlight += 1;
  state.recognition.debug = {
    ...state.recognition.debug,
    error: "",
    lastRequestKind: meta.partial ? "partial" : "final",
    lastRequestId: requestId,
    lastSegmentId: meta.segmentId,
    lastWindowDimension: meta.payload?.features?.dimension ?? 0,
    lastWindowFrames: meta.payload?.features?.frames ?? 0,
  };
  state.uiState.update({
    recognitionStatus: meta.partial ? "Requesting partial" : "Requesting final",
  });
  renderUiState();

  try {
    const result = await state.recognitionClient.recognizeWindow(meta.payload);
    if (result?._clientMeta?.fallbackUsed) {
      state.uiState.update({
        recognitionStatus: "Fallback transcript",
      });
      state.recognition.debug.error = "Fallback to mock recognizer";
      setError(
        `Backend unavailable; using mock recognizer after ${result._clientMeta.attempts} attempt(s).`
      );
    } else {
      state.recognition.debug.error = "";
      setError("");
    }
    state.recognition.debug = {
      ...state.recognition.debug,
      decoderMode: result?.decoder_mode ?? "",
      glossText: result?.gloss_text ?? "",
    };
    applyRecognitionResult(result, {
      partial: meta.partial,
      requestId,
      segmentId: meta.segmentId,
      segmentSummary: meta.segmentSummary,
    });
  } catch (error) {
    if (error?.name !== "AbortError" && error !== "cancelled" && error !== "timeout") {
      console.error(error);
    }
    if (error !== "cancelled") {
      state.recognition.consecutiveFailures += 1;
    }
    state.recognition.fallbackActive = false;
    state.recognition.debug.error = formatRecognitionFailure(error);
    state.uiState.update({
      recognitionStatus:
        error === "cancelled"
          ? "Recognition cancelled"
          : error === "timeout" || error?.code === "timeout"
            ? "Recognition timeout"
            : "Recognition retry failed",
    });
    setError(formatRecognitionFailure(error));
    renderUiState();
  } finally {
    state.recognition.inFlight = Math.max(0, state.recognition.inFlight - 1);
    renderRecognizerDebug();
    if (
      state.recognition.pendingFinalSegmentId &&
      state.recognition.inFlight < APP_CONFIG.recognition.maxInFlight
    ) {
      const pendingSegmentId = state.recognition.pendingFinalSegmentId;
      state.recognition.pendingFinalSegmentId = null;
      const pendingFrames = getFeatureFramesForSegment(pendingSegmentId);
      const pendingSummary = state.recognition.segmentSummaryById[pendingSegmentId] ?? null;
      if (pendingFrames.length) {
        void submitRecognitionRequest({
          partial: false,
          payload: buildRecognitionPayload(
            pendingSegmentId,
            pendingFrames,
            false
          ),
          segmentId: pendingSegmentId,
          segmentSummary: pendingSummary,
        });
      }
    }
  }
}

function maybeRunRecognition(featureFrame, activity) {
  if (APP_CONFIG.recognition.mode === "disabled") {
    return;
  }

  if (activity.segmentStarted) {
    state.recognition.currentSegmentId = activity.segmentId;
    state.recognition.lastSubmittedFrameIdBySegment[activity.segmentId] = -1;
  }

  if (activity.isSigning) {
    if (activity.segmentFrames < APP_CONFIG.recognition.minSegmentFrames) {
      return;
    }
    const lastSubmittedFrameId =
      state.recognition.lastSubmittedFrameIdBySegment[activity.segmentId] ?? -1;
    if (
      featureFrame.frameId - lastSubmittedFrameId <
      APP_CONFIG.recognition.requestStrideFrames
    ) {
      return;
    }

    const segmentFrames = getFeatureFramesForSegment(activity.segmentId);
    const requestFrames = segmentFrames.slice(
      Math.max(0, segmentFrames.length - APP_CONFIG.recognition.requestWindowFrames)
    );
    if (requestFrames.length < APP_CONFIG.recognition.minSegmentFrames) {
      return;
    }

    state.recognition.lastSubmittedFrameIdBySegment[activity.segmentId] =
      featureFrame.frameId;
    void submitRecognitionRequest({
      partial: true,
      payload: buildRecognitionPayload(activity.segmentId, requestFrames, true),
      segmentId: activity.segmentId,
      segmentSummary: null,
    });
  }

  if (activity.segmentEnded && activity.segmentSummary) {
    state.recognition.segmentSummaryById[activity.segmentSummary.id] =
      activity.segmentSummary;
    const segmentFrames = getFeatureFramesForSegment(activity.segmentSummary.id);
    if (segmentFrames.length < APP_CONFIG.recognition.minSegmentFrames) {
      state.transcriptStore.commit({
        alternatives: [],
        confidence: null,
        id: activity.segmentSummary.id,
        reviewState: "info",
        text: formatSegmentSummary(activity.segmentSummary),
      });
      state.transcriptStore.setPartial("");
      state.uiState.update({
        recognitionStatus: getMonitoringStatus(),
      });
      renderUiState();
      return;
    }

    state.recognition.currentSegmentId = null;
    void submitRecognitionRequest({
      partial: false,
      payload: buildRecognitionPayload(
        activity.segmentSummary.id,
        segmentFrames,
        false
      ),
      segmentId: activity.segmentSummary.id,
      segmentSummary: activity.segmentSummary,
    });
  }
}

function updateSequenceState(frame) {
  const leftHandVisible =
    (frame.counts.leftHandCount ?? 0) >= APP_CONFIG.quality.minHandLandmarks;
  const rightHandVisible =
    (frame.counts.rightHandCount ?? 0) >= APP_CONFIG.quality.minHandLandmarks;
  state.overlay.visibleHandCount = Number(leftHandVisible) + Number(rightHandVisible);
  state.overlay.handsMerged =
    leftHandVisible && rightHandVisible ? areHandsMerged(frame) : false;
  const normalizedFrame = normalizeFrame(frame, APP_CONFIG.normalization);
  const previousNormalizedFrame =
    state.buffers.normalizedFrames.sliceLast(1)[0] ?? null;
  const featureFrame = extractFrameFeatures(
    normalizedFrame,
    previousNormalizedFrame
  );

  const activity = state.activityDetector.update(featureFrame);
  featureFrame.segmentId = activity.segmentId ?? activity.segmentSummary?.id ?? null;
  state.buffers.rawFrames.push(frame);
  state.buffers.normalizedFrames.push(normalizedFrame);
  state.buffers.featureFrames.push(featureFrame);
  state.latestFeatureFrame = featureFrame;
  updateActivityUi(activity);
  maybeRunRecognition(featureFrame, activity);

  return {
    featureFrame,
    normalizedFrame,
  };
}

async function ensureLandmarker() {
  if (state.landmarker) {
    return state.landmarker;
  }
  setError("");
  setStatus(els.runtimeStatus, "Loading runtime");
  setStatus(els.modelStatus, "Loading model");
  try {
    state.landmarker = await createHolisticLandmarker(
      APP_CONFIG,
      els.blendshapeToggle.checked
    );
    setStatus(els.runtimeStatus, "Ready");
    setStatus(els.modelStatus, "Loaded");
    return state.landmarker;
  } catch (error) {
    console.error(error);
    setStatus(els.runtimeStatus, "Runtime error");
    setStatus(els.modelStatus, "Load failed");
    setError(error?.message ?? String(error));
    throw error;
  }
}

async function recreateLandmarkerIfNeeded() {
  if (state.landmarker) {
    state.landmarker.close();
    state.landmarker = null;
  }
  await ensureLandmarker();
}

async function renderLoop() {
  state.animationFrameId = requestAnimationFrame(renderLoop);

  if (!state.landmarker || state.isProcessing) {
    return;
  }
  if (els.video.readyState < 2) {
    return;
  }
  if (els.video.currentTime === state.lastVideoTime) {
    return;
  }

  state.lastVideoTime = els.video.currentTime;
  state.isProcessing = true;

  try {
    const start = performance.now();
    const result = state.landmarker.detectForVideo(els.video, start);
    state.aslExt?.onFrame(result, els.video, start); // ASL/FP module tick
    const rawFrame = buildLandmarkFrame(
      result,
      els.video,
      start,
      state.nextFrameId,
      APP_CONFIG
    );
    state.nextFrameId += 1;
    const frame = state.smoother.smoothFrame(rawFrame);
    updateSequenceState(frame);
    const latencyMs = performance.now() - start;
    updateMetrics(frame, latencyMs);
    updateBlendshapes(frame);
    renderOverlay({
      canvas: els.canvas,
      video: els.video,
      frame,
    });
  } catch (error) {
    console.error(error);
    setStatus(els.runtimeStatus, "Inference error");
    setError(formatError(error));
  } finally {
    state.isProcessing = false;
  }
}

async function handleStart() {
  try {
    setStatus(els.cameraStatus, "Requesting access");
    const landmarker = await ensureLandmarker();
    void landmarker;

    // Lazy-init fingerspelling detector via module (only once)
    await state.aslExt?.ensureFpDetector();

    resetCameraRecoveryState();
    state.stream = await startCamera(els.video, APP_CONFIG.camera);
    bindStreamLifecycle(state.stream);
    state.stats.startedAt = performance.now();
    state.stats.frames = 0;
    resetSessionForRestart();

    setStatus(els.cameraStatus, "Streaming");
    els.startButton.disabled = true;
    els.stopButton.disabled = false;

    stopLoop();
    state.animationFrameId = requestAnimationFrame(renderLoop);
  } catch (error) {
    console.error(error);
    setStatus(els.cameraStatus, "Camera error");
    setStatus(els.runtimeStatus, "Startup failed");
    setError(formatError(error));
  }
}

function handleStop() {
  state.camera.stopRequested = true;
  clearReconnectTimer();
  stopLoop();
  stopCamera(state.stream);
  state.stream = null;
  detachVideoStream();
  state.lastVideoTime = -1;
  state.isProcessing = false;
  state.nextFrameId = 0;
  state.overlay.handsMerged = false;
  state.overlay.visibleHandCount = 0;
  state.smoother.reset();
  state.activityDetector.reset();
  clearBuffers();
  resetRecognitionState();
  els.startButton.disabled = false;
  els.stopButton.disabled = true;
  setStatus(els.cameraStatus, "Stopped");
  state.uiState.reset();
  state.transcriptStore.reset();
  setExportStatus("");
  renderUiState();

  const ctx = els.canvas.getContext("2d");
  ctx.clearRect(0, 0, els.canvas.width, els.canvas.height);
}

els.startButton.addEventListener("click", () => {
  void handleStart();
});

els.stopButton.addEventListener("click", () => {
  handleStop();
});

els.blendshapeToggle.addEventListener("change", () => {
  void recreateLandmarkerIfNeeded();
});

els.mirrorToggle.addEventListener("change", () => {
  applyMirrorMode();
});

els.clearTranscriptButton.addEventListener("click", () => {
  state.overlay.handsMerged = false;
  state.overlay.visibleHandCount = 0;
  state.transcriptStore.reset();
  state.activityDetector.reset();
  clearBuffers();
  els.bufferDepthValue.textContent = "0 / 0";
  els.featureDimensionValue.textContent = "0";
  resetRecognitionState();
  state.uiState.update({
    activityStatus: "Idle",
    confidence: "0.00",
    partialTranscript: "Waiting for activity.",
    recognitionStatus:
      state.stream
        ? getMonitoringStatus()
        : "Idle",
    segmentDurationLabel: "0 frames",
  });
  setExportStatus("");
  renderUiState();
});

els.finalTranscript.addEventListener("click", (event) => {
  const target = event.target;
  if (!(target instanceof HTMLElement)) {
    return;
  }
  const action = target.dataset.transcriptAction;
  const entryId = target.dataset.entryId;
  if (!action || !entryId) {
    return;
  }
  const alternativeIndex = Number.parseInt(target.dataset.alternativeIndex ?? "-1", 10);
  applyTranscriptReviewAction(action, entryId, alternativeIndex);
});

els.exportWindowButton.addEventListener("click", () => {
  exportWindowArtifact();
});

els.exportSessionButton.addEventListener("click", () => {
  exportSessionArtifact();
});

els.refreshBackendDebugButton.addEventListener("click", () => {
  void refreshBackendDebugConfig();
});

if (navigator.mediaDevices?.addEventListener) {
  navigator.mediaDevices.addEventListener("devicechange", () => {
    void handleDeviceChange();
  });
}

setStatus(els.runtimeStatus, "Idle");
setStatus(els.cameraStatus, "Idle");
setStatus(els.modelStatus, "Not loaded");
setError("");
setExportStatus("");
updateDebugExports();
renderUiState();
applyMirrorMode();
void refreshBackendDebugConfig();
// (body[data-demo-mode] + idle cycle handled inside initAslExtModule)
