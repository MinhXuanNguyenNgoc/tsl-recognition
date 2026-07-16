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

function cloneLandmarks(landmarks) {
  return landmarks.map(clonePoint).filter(Boolean);
}

function smoothPoint(current, previous, alpha) {
  if (!previous) {
    return clonePoint(current);
  }
  return {
    x: previous.x + alpha * ((current.x ?? 0) - previous.x),
    y: previous.y + alpha * ((current.y ?? 0) - previous.y),
    z: previous.z + alpha * ((current.z ?? 0) - previous.z),
    visibility:
      current.visibility == null && previous.visibility == null
        ? undefined
        : (previous.visibility ?? current.visibility ?? 0) +
          alpha *
            ((current.visibility ?? previous.visibility ?? 0) -
              (previous.visibility ?? current.visibility ?? 0)),
  };
}

function smoothLandmarkList(current, previous, alpha) {
  if (!current.length) {
    return [];
  }
  return current.map((point, index) =>
    smoothPoint(point, previous?.[index], alpha)
  );
}

function carryForwardLandmarks(previous, decay) {
  if (!previous?.length) {
    return [];
  }
  return previous.map((point) => ({
    x: point.x,
    y: point.y,
    z: point.z,
    visibility:
      point.visibility == null ? undefined : Math.max(point.visibility * decay, 0),
  }));
}

function smoothOptionalLandmarks(current, previous, alpha, missingFrames, config) {
  if (current.length) {
    return smoothLandmarkList(current, previous, alpha);
  }
  if (!previous?.length) {
    return [];
  }
  if (missingFrames > config.maxMissingFrames) {
    return [];
  }
  return carryForwardLandmarks(previous, config.carryForwardDecay);
}

function cloneFrameWithLandmarks(frame, updates) {
  return {
    ...frame,
    pose: updates.pose,
    poseWorld: updates.poseWorld,
    leftHand: updates.leftHand,
    rightHand: updates.rightHand,
    face: updates.face,
    faceSubset: updates.faceSubset,
  };
}

export function createLandmarkSmoother(config) {
  const previous = {
    pose: [],
    poseWorld: [],
    leftHand: [],
    rightHand: [],
    face: [],
    faceSubset: [],
  };
  const missingFrames = {
    leftHand: 0,
    rightHand: 0,
    face: 0,
  };

  function smoothFrame(frame) {
    missingFrames.leftHand = frame.leftHand.length ? 0 : missingFrames.leftHand + 1;
    missingFrames.rightHand = frame.rightHand.length
      ? 0
      : missingFrames.rightHand + 1;
    missingFrames.face = frame.face.length ? 0 : missingFrames.face + 1;

    const smoothed = cloneFrameWithLandmarks(frame, {
      pose: smoothLandmarkList(frame.pose, previous.pose, config.poseAlpha),
      poseWorld: smoothLandmarkList(
        frame.poseWorld,
        previous.poseWorld,
        config.poseWorldAlpha
      ),
      leftHand: smoothOptionalLandmarks(
        frame.leftHand,
        previous.leftHand,
        config.handAlpha,
        missingFrames.leftHand,
        config
      ),
      rightHand: smoothOptionalLandmarks(
        frame.rightHand,
        previous.rightHand,
        config.handAlpha,
        missingFrames.rightHand,
        config
      ),
      face: smoothOptionalLandmarks(
        frame.face,
        previous.face,
        config.faceAlpha,
        missingFrames.face,
        config
      ),
      faceSubset: smoothOptionalLandmarks(
        frame.faceSubset,
        previous.faceSubset,
        config.faceAlpha,
        missingFrames.face,
        config
      ),
    });

    previous.pose = cloneLandmarks(smoothed.pose);
    previous.poseWorld = cloneLandmarks(smoothed.poseWorld);
    previous.leftHand = cloneLandmarks(smoothed.leftHand);
    previous.rightHand = cloneLandmarks(smoothed.rightHand);
    previous.face = cloneLandmarks(smoothed.face);
    previous.faceSubset = cloneLandmarks(smoothed.faceSubset);

    return smoothed;
  }

  function reset() {
    previous.pose = [];
    previous.poseWorld = [];
    previous.leftHand = [];
    previous.rightHand = [];
    previous.face = [];
    previous.faceSubset = [];
    missingFrames.leftHand = 0;
    missingFrames.rightHand = 0;
    missingFrames.face = 0;
  }

  return {
    smoothFrame,
    reset,
  };
}
