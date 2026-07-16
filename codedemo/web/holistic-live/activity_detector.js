function createSegmentId(counter) {
  return `segment-${counter}`;
}

export function createActivityDetector(config) {
  let state = "idle";
  let currentSegmentId = null;
  let currentSegmentStartMs = 0;
  let currentSegmentFrames = 0;
  let idleFrames = 0;
  let segmentCounter = 0;
  let cooldownFrames = 0;

  function reset() {
    state = "idle";
    currentSegmentId = null;
    currentSegmentStartMs = 0;
    currentSegmentFrames = 0;
    idleFrames = 0;
    segmentCounter = 0;
    cooldownFrames = 0;
  }

  function update(featureFrame) {
    const visibleHands =
      (featureFrame.counts.leftHandCount >= config.minHandLandmarks ? 1 : 0) +
      (featureFrame.counts.rightHandCount >= config.minHandLandmarks ? 1 : 0);
    const handBoost = visibleHands * config.handVisibilityWeight;
    const qualityBoost = (featureFrame.quality.score ?? 0) * config.qualityWeight;
    const activityScore = featureFrame.motion.total + handBoost + qualityBoost;
    const shouldStart = activityScore >= config.startThreshold;
    const shouldContinue = activityScore >= config.stopThreshold;

    let segmentStarted = false;
    let segmentEnded = false;
    let committedSegment = null;

    if (state === "idle") {
      if (cooldownFrames > 0) {
        cooldownFrames -= 1;
      }
    }

    if (state === "idle" && cooldownFrames === 0 && shouldStart) {
      state = "signing";
      segmentCounter += 1;
      currentSegmentId = createSegmentId(segmentCounter);
      currentSegmentStartMs = featureFrame.timestampMs;
      currentSegmentFrames = 0;
      idleFrames = 0;
      segmentStarted = true;
    }

    if (state === "signing") {
      currentSegmentFrames += 1;
      if (shouldContinue) {
        idleFrames = 0;
      } else {
        idleFrames += 1;
      }

      if (idleFrames >= config.endHoldFrames) {
        committedSegment = {
          activityScore,
          endTimestampMs: featureFrame.timestampMs,
          frameCount: currentSegmentFrames,
          id: currentSegmentId,
          startTimestampMs: currentSegmentStartMs,
        };
        state = "idle";
        currentSegmentId = null;
        currentSegmentStartMs = 0;
        currentSegmentFrames = 0;
        idleFrames = 0;
        cooldownFrames = config.postSegmentCooldownFrames ?? 0;
        segmentEnded = true;
      }
    }

    return {
      activityScore,
      idleFrames,
      isSigning: state === "signing",
      segmentEnded,
      segmentFrames: currentSegmentFrames,
      segmentId: currentSegmentId,
      segmentStarted,
      segmentSummary: committedSegment,
      state,
    };
  }

  return {
    reset,
    update,
  };
}
