const LEFT_SHOULDER_INDEX = 11;
const RIGHT_SHOULDER_INDEX = 12;
const LEFT_HIP_INDEX = 23;
const RIGHT_HIP_INDEX = 24;

function clonePoint(point) {
  if (!point) {
    return null;
  }
  return {
    x: point.x ?? 0,
    y: point.y ?? 0,
    z: point.z ?? 0,
    visibility: point.visibility,
  };
}

function midpoint(a, b) {
  if (!a || !b) {
    return null;
  }
  return {
    x: (a.x + b.x) / 2,
    y: (a.y + b.y) / 2,
    z: (a.z + b.z) / 2,
  };
}

function distance3(a, b) {
  if (!a || !b) {
    return 0;
  }
  const dx = (a.x ?? 0) - (b.x ?? 0);
  const dy = (a.y ?? 0) - (b.y ?? 0);
  const dz = (a.z ?? 0) - (b.z ?? 0);
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

function normalizePoint(point, origin, scale) {
  if (!point) {
    return null;
  }
  return {
    x: ((point.x ?? 0) - origin.x) / scale,
    y: ((point.y ?? 0) - origin.y) / scale,
    z: ((point.z ?? 0) - origin.z) / scale,
    visibility: point.visibility,
  };
}

function normalizeList(points, origin, scale) {
  if (!points?.length) {
    return [];
  }
  return points.map((point) => normalizePoint(point, origin, scale)).filter(Boolean);
}

export function computeBodyAnchors(frame, config) {
  const leftShoulder = frame.pose[LEFT_SHOULDER_INDEX] ?? null;
  const rightShoulder = frame.pose[RIGHT_SHOULDER_INDEX] ?? null;
  const leftHip = frame.pose[LEFT_HIP_INDEX] ?? null;
  const rightHip = frame.pose[RIGHT_HIP_INDEX] ?? null;

  const shoulderCenter = midpoint(leftShoulder, rightShoulder);
  const hipCenter = midpoint(leftHip, rightHip);
  const fallbackOrigin = hipCenter ?? clonePoint(frame.pose[0]) ?? { x: 0.5, y: 0.5, z: 0 };
  const origin = shoulderCenter ?? fallbackOrigin;

  const shoulderWidth = distance3(leftShoulder, rightShoulder);
  const torsoLength = distance3(shoulderCenter, hipCenter);
  const rawScale = shoulderWidth || torsoLength || config.defaultScale;
  const scale = Math.max(rawScale, config.minScale);

  return {
    origin,
    shoulderCenter: shoulderCenter ?? clonePoint(origin),
    hipCenter: hipCenter ?? null,
    shoulderWidth,
    torsoLength,
    scale,
  };
}

export function normalizeFrame(frame, config) {
  const anchors = computeBodyAnchors(frame, config);

  return {
    frameId: frame.frameId,
    timestampMs: frame.timestampMs,
    imageSize: frame.imageSize,
    anchors,
    normalized: {
      pose: normalizeList(frame.pose, anchors.origin, anchors.scale),
      poseWorld: normalizeList(frame.poseWorld, anchors.origin, anchors.scale),
      leftHand: normalizeList(frame.leftHand, anchors.origin, anchors.scale),
      rightHand: normalizeList(frame.rightHand, anchors.origin, anchors.scale),
      face: normalizeList(frame.face, anchors.origin, anchors.scale),
      faceSubset: normalizeList(frame.faceSubset, anchors.origin, anchors.scale),
    },
    counts: frame.counts,
    quality: frame.quality,
    faceBlendshapes: frame.faceBlendshapes,
    sourceFrame: frame,
  };
}
