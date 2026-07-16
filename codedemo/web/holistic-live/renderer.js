import { APP_CONFIG } from "./config.js";

const RECTANGLE_PADDING_PX = 8;
const RECTANGLE_LINE_WIDTH_PX = 2;
const LABEL_PADDING_X_PX = 6;
const LABEL_PADDING_Y_PX = 4;
const LABEL_GAP_PX = 6;
const LABEL_FONT = "12px sans-serif";

function projectLandmark(landmark, viewport) {
  if (
    !landmark ||
    !Number.isFinite(landmark.x) ||
    !Number.isFinite(landmark.y)
  ) {
    return null;
  }

  return {
    x: viewport.offsetX + landmark.x * viewport.drawWidth,
    y: viewport.offsetY + landmark.y * viewport.drawHeight,
  };
}

function getBoundingRect(landmarks, viewport) {
  if (!landmarks?.length) {
    return null;
  }

  let minX = Number.POSITIVE_INFINITY;
  let minY = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;
  let pointCount = 0;

  for (const landmark of landmarks) {
    const point = projectLandmark(landmark, viewport);
    if (!point) {
      continue;
    }
    minX = Math.min(minX, point.x);
    minY = Math.min(minY, point.y);
    maxX = Math.max(maxX, point.x);
    maxY = Math.max(maxY, point.y);
    pointCount += 1;
  }

  if (!pointCount) {
    return null;
  }

  const x = Math.max(0, minX - RECTANGLE_PADDING_PX);
  const y = Math.max(0, minY - RECTANGLE_PADDING_PX);
  const right = Math.min(viewport.canvasWidth, maxX + RECTANGLE_PADDING_PX);
  const bottom = Math.min(viewport.canvasHeight, maxY + RECTANGLE_PADDING_PX);
  const width = Math.max(0, right - x);
  const height = Math.max(0, bottom - y);

  if (!width || !height) {
    return null;
  }

  return { x, y, width, height };
}

function drawRectangle(ctx, rect, color) {
  if (!rect) {
    return;
  }
  ctx.strokeStyle = color;
  ctx.lineWidth = RECTANGLE_LINE_WIDTH_PX;
  ctx.strokeRect(rect.x, rect.y, rect.width, rect.height);
}

function drawRectangleLabel(ctx, rect, label, color, viewport) {
  if (!rect || !label) {
    return;
  }

  ctx.font = LABEL_FONT;
  ctx.textBaseline = "top";
  const metrics = ctx.measureText(label);
  const textWidth = Math.ceil(metrics.width);
  const textHeight = 12;
  const labelWidth = textWidth + LABEL_PADDING_X_PX * 2;
  const labelHeight = textHeight + LABEL_PADDING_Y_PX * 2;

  let labelX = rect.x;
  if (labelX + labelWidth > viewport.canvasWidth) {
    labelX = viewport.canvasWidth - labelWidth;
  }
  labelX = Math.max(0, labelX);

  const aboveY = rect.y - labelHeight - LABEL_GAP_PX;
  const belowY = rect.y + rect.height + LABEL_GAP_PX;
  const labelY = aboveY >= 0
    ? aboveY
    : Math.min(
        Math.max(0, belowY),
        Math.max(0, viewport.canvasHeight - labelHeight)
      );

  ctx.fillStyle = "rgba(10, 16, 24, 0.82)";
  ctx.fillRect(labelX, labelY, labelWidth, labelHeight);
  ctx.strokeStyle = color;
  ctx.lineWidth = 1;
  ctx.strokeRect(labelX, labelY, labelWidth, labelHeight);
  ctx.fillStyle = color;
  ctx.fillText(
    label,
    labelX + LABEL_PADDING_X_PX,
    labelY + LABEL_PADDING_Y_PX
  );
}

export function resizeCanvasToVideo(canvas, video) {
  const cssWidth = canvas.clientWidth;
  const cssHeight = canvas.clientHeight;
  if (!cssWidth || !cssHeight) {
    return;
  }
  const dpr = window.devicePixelRatio || 1;
  const width = Math.round(cssWidth * dpr);
  const height = Math.round(cssHeight * dpr);
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
}

function getCoverViewport(video, canvas) {
  const videoWidth = video.videoWidth;
  const videoHeight = video.videoHeight;
  const canvasWidth = canvas.clientWidth;
  const canvasHeight = canvas.clientHeight;

  const scale = Math.max(canvasWidth / videoWidth, canvasHeight / videoHeight);
  const drawWidth = videoWidth * scale;
  const drawHeight = videoHeight * scale;
  const offsetX = (canvasWidth - drawWidth) / 2;
  const offsetY = (canvasHeight - drawHeight) / 2;

  return {
    drawWidth,
    drawHeight,
    offsetX,
    offsetY,
    canvasWidth,
    canvasHeight,
  };
}

function getConfidentPoseLandmarks(frame) {
  return (frame.pose ?? []).filter(
    (landmark) =>
      (landmark.visibility ?? 0) >= APP_CONFIG.quality.poseVisibilityThreshold
  );
}

function clampScore(value) {
  return Math.max(0, Math.min(1, value));
}

function formatRegionScore(score) {
  return `${Math.round(clampScore(score) * 100)}%`;
}

function buildRegionLabel(name, score) {
  return `${name} ${formatRegionScore(score)}`;
}

export function renderOverlay({ canvas, video, frame }) {
  resizeCanvasToVideo(canvas, video);
  const viewport = getCoverViewport(video, canvas);
  const ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, viewport.canvasWidth, viewport.canvasHeight);

  const faceColor = "rgba(240,240,240,0.85)";
  const poseColor = "rgba(64,255,130,0.95)";
  const leftHandColor = "rgba(255,90,90,0.98)";
  const rightHandColor = "rgba(80,130,255,0.98)";
  const confidentPoseLandmarks = getConfidentPoseLandmarks(frame);

  const faceScore = clampScore(
    (frame.face?.length ?? 0) / APP_CONFIG.quality.minFaceLandmarks
  );
  const poseScore = clampScore(
    confidentPoseLandmarks.length / APP_CONFIG.quality.minPoseVisibleLandmarks
  );
  const leftHandScore = clampScore(
    (frame.leftHand?.length ?? 0) / APP_CONFIG.quality.minHandLandmarks
  );
  const rightHandScore = clampScore(
    (frame.rightHand?.length ?? 0) / APP_CONFIG.quality.minHandLandmarks
  );

  const faceRect = frame.quality?.faceOk
    ? getBoundingRect(frame.face, viewport)
    : null;
  const poseRect = frame.quality?.poseOk
    ? getBoundingRect(confidentPoseLandmarks, viewport)
    : null;
  const leftHandRect = frame.quality?.leftHandOk
    ? getBoundingRect(frame.leftHand, viewport)
    : null;
  const rightHandRect = frame.quality?.rightHandOk
    ? getBoundingRect(frame.rightHand, viewport)
    : null;

  drawRectangle(ctx, faceRect, faceColor);
  drawRectangleLabel(
    ctx,
    faceRect,
    buildRegionLabel("Face", faceScore),
    faceColor,
    viewport
  );
  drawRectangle(ctx, poseRect, poseColor);
  drawRectangleLabel(
    ctx,
    poseRect,
    buildRegionLabel("Body", poseScore),
    poseColor,
    viewport
  );
  drawRectangle(ctx, leftHandRect, leftHandColor);
  drawRectangleLabel(
    ctx,
    leftHandRect,
    buildRegionLabel("Left hand", leftHandScore),
    leftHandColor,
    viewport
  );
  drawRectangle(ctx, rightHandRect, rightHandColor);
  drawRectangleLabel(
    ctx,
    rightHandRect,
    buildRegionLabel("Right hand", rightHandScore),
    rightHandColor,
    viewport
  );
}
