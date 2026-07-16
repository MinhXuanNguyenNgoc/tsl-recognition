const UPPER_BODY_POSE_INDICES = [0, 11, 12, 13, 14, 15, 16, 23, 24];
const LEFT_WRIST_INDEX = 15;
const RIGHT_WRIST_INDEX = 16;
const NOSE_INDEX = 0;
const HAND_LANDMARK_COUNT = 21;
const FACE_SUBSET_COUNT = 10;
const ZERO_POINT = { x: 0, y: 0, z: 0 };

function flattenPoints(points) {
  const flattened = [];
  for (const point of points ?? []) {
    flattened.push(point?.x ?? 0, point?.y ?? 0, point?.z ?? 0);
  }
  return flattened;
}

function selectPoints(points, indices) {
  return indices.map((index) => points?.[index] ?? ZERO_POINT);
}

function selectFixedLengthPoints(points, count) {
  return Array.from({ length: count }, (_, index) => points?.[index] ?? ZERO_POINT);
}

function distance3(a, b) {
  const dx = (a?.x ?? 0) - (b?.x ?? 0);
  const dy = (a?.y ?? 0) - (b?.y ?? 0);
  const dz = (a?.z ?? 0) - (b?.z ?? 0);
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

function flattenVelocity(currentPoints, previousPoints) {
  const velocities = [];
  const length = Math.max(currentPoints.length, previousPoints.length);
  for (let i = 0; i < length; i += 1) {
    const current = currentPoints[i] ?? { x: 0, y: 0, z: 0 };
    const previous = previousPoints[i] ?? { x: 0, y: 0, z: 0 };
    velocities.push(
      (current.x ?? 0) - (previous.x ?? 0),
      (current.y ?? 0) - (previous.y ?? 0),
      (current.z ?? 0) - (previous.z ?? 0)
    );
  }
  return velocities;
}

function buildMotionSummary(currentFrame, previousFrame) {
  const currentPose = currentFrame.normalized.pose;
  const previousPose = previousFrame?.normalized.pose ?? [];
  const leftHandMotion = distance3(
    currentFrame.normalized.leftHand[0],
    previousFrame?.normalized.leftHand?.[0]
  );
  const rightHandMotion = distance3(
    currentFrame.normalized.rightHand[0],
    previousFrame?.normalized.rightHand?.[0]
  );
  const leftWristMotion = distance3(
    currentPose[LEFT_WRIST_INDEX],
    previousPose[LEFT_WRIST_INDEX]
  );
  const rightWristMotion = distance3(
    currentPose[RIGHT_WRIST_INDEX],
    previousPose[RIGHT_WRIST_INDEX]
  );
  const headMotion = distance3(
    currentPose[NOSE_INDEX],
    previousPose[NOSE_INDEX]
  );
  const total = leftHandMotion + rightHandMotion + leftWristMotion + rightWristMotion + headMotion;

  return {
    head: headMotion,
    leftHand: leftHandMotion + leftWristMotion,
    rightHand: rightHandMotion + rightWristMotion,
    total,
  };
}

function computeSpatialFeatures(frame) {
  const pose = frame.normalized.pose;
  const leftHand = selectFixedLengthPoints(frame.normalized.leftHand, HAND_LANDMARK_COUNT);
  const rightHand = selectFixedLengthPoints(frame.normalized.rightHand, HAND_LANDMARK_COUNT);
  const leftWrist = pose[LEFT_WRIST_INDEX] ?? ZERO_POINT;
  const rightWrist = pose[RIGHT_WRIST_INDEX] ?? ZERO_POINT;
  const nose = pose[NOSE_INDEX] ?? ZERO_POINT;

  return [
    distance3(leftWrist, rightWrist),
    distance3(leftWrist, nose),
    distance3(rightWrist, nose),
    leftHand.length ? distance3(leftHand[0], nose) : 0,
    rightHand.length ? distance3(rightHand[0], nose) : 0,
    frame.anchors.scale,
  ];
}

export function extractFrameFeatures(frame, previousFrame) {
  const poseSelection = selectPoints(frame.normalized.pose, UPPER_BODY_POSE_INDICES);
  const leftHandSelection = selectFixedLengthPoints(
    frame.normalized.leftHand,
    HAND_LANDMARK_COUNT
  );
  const rightHandSelection = selectFixedLengthPoints(
    frame.normalized.rightHand,
    HAND_LANDMARK_COUNT
  );
  const faceSubsetSelection = selectFixedLengthPoints(
    frame.normalized.faceSubset,
    FACE_SUBSET_COUNT
  );
  const poseVelocity = flattenVelocity(
    poseSelection,
    selectPoints(previousFrame?.normalized.pose ?? [], UPPER_BODY_POSE_INDICES)
  );
  const leftHandVelocity = flattenVelocity(
    leftHandSelection,
    selectFixedLengthPoints(
      previousFrame?.normalized.leftHand ?? [],
      HAND_LANDMARK_COUNT
    )
  );
  const rightHandVelocity = flattenVelocity(
    rightHandSelection,
    selectFixedLengthPoints(
      previousFrame?.normalized.rightHand ?? [],
      HAND_LANDMARK_COUNT
    )
  );
  const faceVelocity = flattenVelocity(
    faceSubsetSelection,
    selectFixedLengthPoints(
      previousFrame?.normalized.faceSubset ?? [],
      FACE_SUBSET_COUNT
    )
  );

  const vector = [
    ...flattenPoints(poseSelection),
    ...flattenPoints(leftHandSelection),
    ...flattenPoints(rightHandSelection),
    ...flattenPoints(faceSubsetSelection),
    ...computeSpatialFeatures(frame),
    ...poseVelocity,
    ...leftHandVelocity,
    ...rightHandVelocity,
    ...faceVelocity,
  ];

  return {
    frameId: frame.frameId,
    timestampMs: frame.timestampMs,
    vector,
    dimension: vector.length,
    motion: buildMotionSummary(frame, previousFrame),
    quality: frame.quality,
    counts: frame.counts,
    normalizedFrame: frame,
  };
}

export function extractWindowFeatures(featureFrames) {
  const frames = featureFrames ?? [];
  const dimension = frames[0]?.dimension ?? 0;
  const lastFrame = frames.length ? frames[frames.length - 1] : null;

  return {
    frames: frames.length,
    dimension,
    data: frames.flatMap((frame) => frame.vector),
    startTimestampMs: frames[0]?.timestampMs ?? 0,
    endTimestampMs: lastFrame?.timestampMs ?? 0,
  };
}
