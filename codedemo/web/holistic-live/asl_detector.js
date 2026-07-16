/**
 * ASL detector — POC step 4
 *
 * Collects raw MediaPipe Holistic landmarks (543 keypoints × 3 coords)
 * into a 30-frame rolling buffer, periodically POSTs to /api/recognize-asl,
 * and dispatches the top-K result via callback.
 *
 * Backend model: 209sontung 1DCNN+Transformer, 250 ASL classes (Google ASL
 * Signs 2023). Inference ~7ms warm, HTTP roundtrip ~80ms on localhost.
 */

const WINDOW_FRAMES = 90;        // 3 seconds @ 30fps — 還原穩定值,DRINK / LISTEN / HELLO 需要完整動作弧線
const POST_INTERVAL_MS = 1000;   // 每秒 1 次 inference,反應感更即時
const ENDPOINT = "/api/recognize-asl";
const TOP_K = 10;                // ask for top-10 from model; UI then filters to demo whitelist (was 3)
const FACE_LANDMARKS = 468;      // 209sontung dataset uses 468 face (no iris)
const POSE_LANDMARKS = 33;
const HAND_LANDMARKS = 21;
const TOTAL_LANDMARKS = POSE_LANDMARKS + FACE_LANDMARKS + 2 * HAND_LANDMARKS; // 543

// IMPORTANT: training data used NaN for missing landmarks (see
// landmarks_extraction.py: `np.zeros((N, 3)) * np.nan`). The model's
// Preprocess() layer is NaN-aware (tf_nan_mean / tf_nan_std). Using zeros
// instead of NaN gets normalized as real coords at image origin → biases
// the prediction toward "hands at top-left corner" signs.
const NAN = NaN;
function nanTriplet() {
  return [NAN, NAN, NAN];
}

function landmarkToTriplet(lm) {
  return lm ? [lm.x ?? NAN, lm.y ?? NAN, lm.z ?? NAN] : nanTriplet();
}

// Fill a whole group (face/hand/pose) with NaN when MediaPipe didn't return it
function fillGroupNan(arr, startIdx, count) {
  for (let i = 0; i < count; i++) arr[startIdx + i] = nanTriplet();
}

function getFirst(arr) {
  if (!Array.isArray(arr) || arr.length === 0) return null;
  return Array.isArray(arr[0]) ? arr[0] : arr;
}

/**
 * Convert MediaPipe Tasks HolisticLandmarker result → fixed [543, 3] array.
 *
 * Order MUST match Google ASL Signs Kaggle 2023 dataset (which 209sontung
 * was trained on):
 *
 *   [face 468] + [left_hand 21] + [pose 33] + [right_hand 21] = 543
 *
 * Evidence: config.py defines LHAND=arange(468,489), POSE=[500..513],
 * RHAND=arange(522,543). And Preprocess() uses landmark[17] as centering
 * reference, which is a face-mesh lip point — only valid if face is at idx 0.
 */
export function resultToLandmarkArray(result) {
  const pose = getFirst(result?.poseLandmarks);
  const face = getFirst(result?.faceLandmarks);
  const leftHand = getFirst(result?.leftHandLandmarks);
  const rightHand = getFirst(result?.rightHandLandmarks);

  const arr = new Array(TOTAL_LANDMARKS);
  // 1) Face: indices 0-467 (drop iris 468-477 if MediaPipe returns 478)
  if (face && face.length > 0) {
    for (let i = 0; i < FACE_LANDMARKS; i++) arr[i] = landmarkToTriplet(face[i]);
  } else {
    fillGroupNan(arr, 0, FACE_LANDMARKS);
  }
  // 2) Left hand: indices 468-488
  if (leftHand && leftHand.length > 0) {
    for (let i = 0; i < HAND_LANDMARKS; i++) arr[468 + i] = landmarkToTriplet(leftHand[i]);
  } else {
    fillGroupNan(arr, 468, HAND_LANDMARKS);
  }
  // 3) Pose: indices 489-521
  if (pose && pose.length > 0) {
    for (let i = 0; i < POSE_LANDMARKS; i++) arr[489 + i] = landmarkToTriplet(pose[i]);
  } else {
    fillGroupNan(arr, 489, POSE_LANDMARKS);
  }
  // 4) Right hand: indices 522-542
  if (rightHand && rightHand.length > 0) {
    for (let i = 0; i < HAND_LANDMARKS; i++) arr[522 + i] = landmarkToTriplet(rightHand[i]);
  } else {
    fillGroupNan(arr, 522, HAND_LANDMARKS);
  }
  return arr;
}

// ---------- Debug instrumentation (prints once on first prediction) ----------
let _debugLogged = false;

function summarizeCoord(arr543, coordIdx) {
  let min = Infinity;
  let max = -Infinity;
  let nonZero = 0;
  for (const t of arr543) {
    const v = t[coordIdx];
    if (v !== 0) nonZero++;
    if (v < min) min = v;
    if (v > max) max = v;
  }
  return { min: +min.toFixed(3), max: +max.toFixed(3), nonZero };
}

function debugLogFrame(result, arr543) {
  const face = getFirst(result?.faceLandmarks) || [];
  const pose = getFirst(result?.poseLandmarks) || [];
  const lh = getFirst(result?.leftHandLandmarks) || [];
  const rh = getFirst(result?.rightHandLandmarks) || [];

  // Count zero triplets (missing/invisible landmarks) in our arr543
  let zeroTriplets = 0;
  for (const t of arr543) {
    if (t[0] === 0 && t[1] === 0 && t[2] === 0) zeroTriplets++;
  }

  const summary = {
    "mediapipe landmark counts": {
      face: face.length,
      leftHand: lh.length,
      rightHand: rh.length,
      pose: pose.length,
    },
    "arr543 total length (should be 543)": arr543.length,
    "arr543 zero triplets (missing landmarks)": zeroTriplets,
    "arr543 x range": summarizeCoord(arr543, 0),
    "arr543 y range": summarizeCoord(arr543, 1),
    "arr543 z range": summarizeCoord(arr543, 2),
    "landmark[17] (face mesh lip — used by Preprocess for centering)": arr543[17],
    "landmark[0] (face mesh tip-of-head)": arr543[0],
    "landmark[468] (first left hand kp — wrist)": arr543[468],
    "landmark[522] (first right hand kp — wrist)": arr543[522],
  };
  console.log("[ASL DEBUG] First-prediction landmark sanity check:", summary);
  console.log(
    "[ASL DEBUG] Expected: x,y in [0,1]; z roughly [-0.5, 0.5]; landmark[17] non-zero if face detected"
  );
}

export function createAslDetector({
  endpoint = ENDPOINT,
  windowFrames = WINDOW_FRAMES,
  postIntervalMs = POST_INTERVAL_MS,
  topK = TOP_K,
  onResult = () => {},
  onError = () => {},
  onPosting = () => {},
} = {}) {
  const buffer = [];
  let lastPostMs = 0;
  let inFlight = false;
  let totalPredictions = 0;
  let totalErrors = 0;

  function pushFrame(result) {
    if (!result) return;
    // 註:之前曾加 hand-idle 清 buffer,但會在 sign 中間瞬間掉手時誤殺,改回不清。
    // 殘留閃爍由 module 端「同 label 不延長 lock」這條規則處理,不需要在這層干預。

    const landmarks = resultToLandmarkArray(result);
    buffer.push(landmarks);
    if (buffer.length > windowFrames) {
      buffer.shift(); // FIFO, keep last N frames
    }

    const now = performance.now();
    if (
      !inFlight &&
      buffer.length === windowFrames &&
      now - lastPostMs >= postIntervalMs
    ) {
      lastPostMs = now;
      if (!_debugLogged) {
        debugLogFrame(result, landmarks);
        _debugLogged = true;
      }
      void postWindow([...buffer]);
    }
  }

  async function postWindow(landmarksWindow) {
    inFlight = true;
    onPosting({ frames: landmarksWindow.length });
    const t0 = performance.now();
    try {
      const resp = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ landmarks: landmarksWindow, top_k: topK }),
      });
      if (!resp.ok) {
        const body = await resp.text();
        throw new Error(`HTTP ${resp.status}: ${body.slice(0, 200)}`);
      }
      const json = await resp.json();
      totalPredictions += 1;
      // Console-friendly raw top-10 dump every prediction
      console.log(
        `[ASL #${totalPredictions}] top:`,
        (json.predictions || [])
          .map((p) => `${p.label}=${(p.confidence * 100).toFixed(0)}%`)
          .join(" ")
      );
      onResult({
        predictions: json.predictions || [],
        inferenceMs: json.inference_ms,
        roundtripMs: performance.now() - t0,
        framesReceived: json.frames_received,
        totalPredictions,
      });
    } catch (err) {
      totalErrors += 1;
      onError({ message: err.message, totalErrors });
    } finally {
      inFlight = false;
    }
  }

  function reset() {
    buffer.length = 0;
    lastPostMs = 0;
  }

  return { pushFrame, reset, getBufferSize: () => buffer.length };
}
