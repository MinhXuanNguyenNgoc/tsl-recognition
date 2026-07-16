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

function cloneLandmarkList(list) {
  if (!Array.isArray(list) || !list.length) {
    return [];
  }
  return list.map(clonePoint).filter(Boolean);
}

function getPrimaryLandmarkGroup(groups) {
  if (!Array.isArray(groups) || !groups.length) {
    return [];
  }
  if (Array.isArray(groups[0])) {
    return cloneLandmarkList(groups[0]);
  }
  return cloneLandmarkList(groups);
}

function getPrimaryBlendshapeCategories(faceBlendshapes) {
  const group = Array.isArray(faceBlendshapes) ? faceBlendshapes[0] : null;
  const categories = group?.categories ?? [];
  return categories.map((item) => ({
    categoryName: item.categoryName ?? "unknown",
    displayName: item.displayName ?? "",
    score: item.score ?? 0,
  }));
}

function countConfidentPoseLandmarks(landmarks, visibilityThreshold) {
  return landmarks.reduce((count, landmark) => {
    const visibility = landmark.visibility ?? 0;
    return visibility >= visibilityThreshold ? count + 1 : count;
  }, 0);
}

export function selectFaceSubset(faceLandmarks, indices) {
  if (!faceLandmarks.length || !indices?.length) {
    return [];
  }
  return indices
    .map((index) => faceLandmarks[index])
    .filter(Boolean)
    .map(clonePoint);
}

export function countVisibleLandmarks(frame, visibilityThreshold) {
  const poseVisibleCount = countConfidentPoseLandmarks(
    frame.pose,
    visibilityThreshold
  );
  return {
    poseVisibleCount,
    leftHandCount: frame.leftHand.length,
    rightHandCount: frame.rightHand.length,
    faceCount: frame.face.length,
  };
}

export function buildLandmarkFrame(result, video, timestampMs, frameId, config) {
  const pose = getPrimaryLandmarkGroup(result.poseLandmarks);
  const poseWorld = getPrimaryLandmarkGroup(result.poseWorldLandmarks);
  const leftHand = getPrimaryLandmarkGroup(result.leftHandLandmarks);
  const rightHand = getPrimaryLandmarkGroup(result.rightHandLandmarks);
  const face = getPrimaryLandmarkGroup(result.faceLandmarks);
  const faceBlendshapes = getPrimaryBlendshapeCategories(result.faceBlendshapes);
  const counts = countVisibleLandmarks(
    { pose, leftHand, rightHand, face },
    config.quality.poseVisibilityThreshold
  );

  const poseOk =
    counts.poseVisibleCount >= config.quality.minPoseVisibleLandmarks;
  const leftHandOk =
    leftHand.length >= config.quality.minHandLandmarks &&
    poseOk;
  const rightHandOk =
    rightHand.length >= config.quality.minHandLandmarks &&
    poseOk;
  const faceOk = face.length >= config.quality.minFaceLandmarks;

  const qualitySignals = [poseOk, leftHandOk, rightHandOk, faceOk];
  const qualityScore =
    qualitySignals.reduce((sum, value) => sum + (value ? 1 : 0), 0) /
    qualitySignals.length;

  return {
    frameId,
    timestampMs,
    imageSize: {
      width: video.videoWidth,
      height: video.videoHeight,
    },
    pose,
    poseWorld,
    leftHand,
    rightHand,
    face,
    faceSubset: selectFaceSubset(face, config.faceSubsetIndices),
    faceBlendshapes,
    counts,
    quality: {
      poseOk,
      leftHandOk,
      rightHandOk,
      faceOk,
      score: qualityScore,
    },
    rawResult: result,
  };
}
