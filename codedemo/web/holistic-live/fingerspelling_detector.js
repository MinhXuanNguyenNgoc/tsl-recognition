/**
 * ASL Fingerspelling detector — POC add-on.
 *
 * Uses MediaPipe Tasks GestureRecognizer with the asl_finger_spelling.task model
 * (vendored from github.com/yoshan0921/asl-practice-app, MIT-style attribution to
 * Kaggle ASL competition winners @hoyso48 / @ohkawa3). See assets/asl_fp/README
 * for license caveat — for COMPUTEX exhibition we should either clarify license
 * with the original author or retrain via MediaPipe Model Maker (Apache 2.0).
 *
 * Architecture:
 *   1. Load GestureRecognizer once on init (parallel to HolisticLandmarker).
 *   2. On each animation tick (or throttled to ~10fps), call recognizeForVideo.
 *   3. Letter de-bouncing: a letter is "committed" to the buffer only after it
 *      is stable for STABILITY_FRAMES consecutive samples + > MIN_GAP_MS since
 *      the previous committed letter (to allow holding A long enough vs spam).
 *
 * UI integration: see app.js — the detector emits {currentLetter, buffer, ts}
 * via onLetter callback; app.js renders to #fpBuffer and #fpCurrent DOM nodes.
 *
 * Limitation: J and Z are motion-based signs (loops/zigzags) and the static
 * classifier cannot detect them. We mark them as "No match" in the underlying
 * Quiz.tsx reference; we just drop them silently here.
 */

// ---------- MediaPipe hand landmark indices ----------
// 0=WRIST; 1-4 THUMB(CMC,MCP,IP,TIP); 5-8 INDEX; 9-12 MIDDLE; 13-16 RING; 17-20 PINKY
const LM = {
  WRIST: 0,
  THUMB_TIP: 4, THUMB_IP: 3,
  INDEX_TIP: 8, INDEX_PIP: 6, INDEX_MCP: 5,
  MIDDLE_TIP: 12, MIDDLE_MCP: 9,
  RING_TIP: 16, RING_MCP: 13,
  PINKY_TIP: 20, PINKY_MCP: 17,
};

function dist(a, b) {
  const dx = a.x - b.x, dy = a.y - b.y, dz = (a.z || 0) - (b.z || 0);
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

/**
 * Disambiguate letter ↔ digit based on hand-landmark geometry.
 * Returns {char, disambiguated:boolean, reason:string} or {char: original} if no rule applies.
 *
 * Distances normalized by handSize = dist(WRIST, MIDDLE_MCP). Thresholds are
 * relative (ratio) so camera distance / hand size doesn't matter.
 */
// Word-label → letter mapping.
// 空白 / 模式切換改由 ASL holistic detector 處理(全身 yes / shhh),fp 這層不做。
const WORD_TO_LETTER = {
  Pen: "P",
  Please: "P",
};

function disambiguateLetter(letter, lms) {
  if (!lms || lms.length < 21) return { char: letter, disambiguated: false };
  const handSize = dist(lms[LM.WRIST], lms[LM.MIDDLE_MCP]) || 1;
  const r = (a, b) => dist(lms[a], lms[b]) / handSize; // normalized ratio

  // Helper: is finger extended? tip far from MCP relative to hand size
  const fingerExtended = (tip, mcp) => r(tip, mcp) > 0.7;
  const indexExt = fingerExtended(LM.INDEX_TIP, LM.INDEX_MCP);
  const midExt   = fingerExtended(LM.MIDDLE_TIP, LM.MIDDLE_MCP);
  const ringExt  = fingerExtended(LM.RING_TIP, LM.RING_MCP);
  const pinkyExt = fingerExtended(LM.PINKY_TIP, LM.PINKY_MCP);

  // DEMO HACK(TAIPEI 101 demo):K / Y 直接 → P。
  // demo 用不到真 K / Y,把 P 做穩優先。
  if (letter === "K" || letter === "Y") {
    return { char: "P", disambiguated: true, reason: `demo: ${letter}→P` };
  }

  // Rule: D vs 1 — D has thumb-tip touching middle-tip (forms circle).
  //   thumb-middle ratio < 0.40 → D (touching);  > 0.40 → 1 (separated)
  if (letter === "D") {
    const tm = r(LM.THUMB_TIP, LM.MIDDLE_TIP);
    if (tm > 0.40) return { char: "1", disambiguated: true, reason: `thumb-mid ${tm.toFixed(2)} > 0.40` };
  }

  // Rule: Y vs 6 — Y has thumb+pinky apart (parallel); 6 has them touching.
  if (letter === "Y") {
    const tp = r(LM.THUMB_TIP, LM.PINKY_TIP);
    if (tp < 0.25) return { char: "6", disambiguated: true, reason: `thumb-pinky ${tp.toFixed(2)} < 0.25` };
  }

  // Rule: B vs 4 — B has thumb across palm (close to ring MCP); 4 has thumb tucked tight.
  if (letter === "B") {
    const tr = r(LM.THUMB_TIP, LM.RING_MCP);
    if (tr > 0.50) return { char: "4", disambiguated: true, reason: `thumb-ring ${tr.toFixed(2)} > 0.50` };
  }

  // Rule: W vs 3 — W has 3 fingers (index+middle+ring) up + thumb holds pinky;
  //   3 has thumb+index+middle up (pinky AND ring down).
  if (letter === "W") {
    if (!ringExt && indexExt && midExt && !pinkyExt) {
      // need to verify thumb is also up for 3
      const thumbExt = r(LM.THUMB_TIP, LM.THUMB_IP) > 0.18; // thumb stretched
      if (thumbExt) return { char: "3", disambiguated: true, reason: "ring-down + thumb-up" };
    }
  }

  // Rule: F vs 9 — both have thumb+index forming circle. Same gesture — leave as model output.
  // Rule: V vs 2 — identical gesture, no rule possible.

  return { char: letter, disambiguated: false };
}

const MODEL_URL = "/web/holistic-demo/assets/asl_fp/asl_finger_spelling.task";
const WASM_ROOT = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3/wasm";
const SAMPLE_INTERVAL_MS = 100;      // throttle: 10 samples/sec
const STABILITY_FRAMES = 6;          // letter must be detected 6 frames (~600ms) in a row
const MIN_GAP_MS = 700;              // wait 700ms between consecutive commits
const BUFFER_MAX_LETTERS = 24;       // soft cap on the spelled-word display
const AUTO_SPACE_PAUSE_MS = 3500;    // pause 3.5s for auto-space (was 2.2s, too aggressive)

export async function createFingerspellingDetector({
  onReady = () => {},
  onLetter = () => {},
  onError = (err) => console.error("[FP]", err),
} = {}) {
  let recognizer = null;
  let lastSampleMs = 0;
  let lastCommittedMs = 0;
  let lastCommittedLetter = null;
  let runHistory = [];            // recent samples for stability check
  const buffer = [];              // accumulated word: string[]
  let releasedSinceLast = true;   // user must "release" (different/no gesture) between same-letter commits

  try {
    const visionModule = await import("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3/+esm");
    const { FilesetResolver, GestureRecognizer } = visionModule;
    const vision = await FilesetResolver.forVisionTasks(WASM_ROOT);
    recognizer = await GestureRecognizer.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: MODEL_URL,
        delegate: "CPU",  // browser MediaPipe Tasks: CPU is safer cross-platform
      },
      runningMode: "VIDEO",
      numHands: 1,
    });
    console.log("[FP] GestureRecognizer loaded");
    onReady();
  } catch (e) {
    onError(`load failed: ${e?.message || e}`);
    return null;
  }

  function commitLetter(letter, ts) {
    if (letter === lastCommittedLetter && ts - lastCommittedMs < 1500) {
      // same letter within 1.5s → user is just holding still, ignore
      return false;
    }
    buffer.push(letter);
    if (buffer.length > BUFFER_MAX_LETTERS) buffer.shift();
    lastCommittedLetter = letter;
    lastCommittedMs = ts;
    return true;
  }

  function processFrame(video, ts) {
    if (!recognizer || !video || video.readyState < 2) return;
    if (ts - lastSampleMs < SAMPLE_INTERVAL_MS) return;
    lastSampleMs = ts;

    let result;
    try {
      result = recognizer.recognizeForVideo(video, Math.round(ts));
    } catch (e) {
      onError(`infer fail: ${e?.message || e}`);
      return;
    }

    // The model has BOTH letters (A-Z) AND word labels (Hello, Please, Yes, ...).
    // Strategy:
    //   1. If top-1 is a single letter → use it (normal case)
    //   2. If top-1 is a known word that maps to a letter (Please→P, Yes→Y) → use mapped letter
    //   3. Otherwise scan top-N for first single letter (some letters lose to words)
    const allGestures = result?.gestures?.[0] || [];
    let rawLetter = null;
    let score = 0;
    let wordMapped = false;
    // Step 1+2: check top-1 directly
    const top = allGestures[0];
    if (top?.categoryName) {
      if (/^[A-Z]$/.test(top.categoryName)) {
        rawLetter = top.categoryName;
        score = top.score;
      } else if (WORD_TO_LETTER[top.categoryName]) {
        rawLetter = WORD_TO_LETTER[top.categoryName];
        score = top.score;
        wordMapped = true;
      }
    }
    // Step 3: fallback — scan all for first single letter
    if (!rawLetter) {
      for (const g of allGestures) {
        if (!g?.categoryName) continue;
        if (/^[A-Z]$/.test(g.categoryName)) {
          rawLetter = g.categoryName;
          score = g.score;
          break;
        }
      }
    }
    const landmarks = result?.landmarks?.[0] || null;

    // (debug log moved below disambiguation so it can show final char)

    // Apply letter↔digit disambiguation rules using hand geometry
    let disambig = { char: rawLetter, disambiguated: false, reason: "" };
    if (rawLetter && /^[A-Z]$/.test(rawLetter) && landmarks) {
      disambig = disambiguateLetter(rawLetter, landmarks);
    }
    const finalChar = disambig.char;

    // DEBUG: log top-3 raw predictions + final char
    if (allGestures.length > 0 && ts - (processFrame._lastDebugLog || 0) > 1500) {
      processFrame._lastDebugLog = ts;
      const top3 = allGestures.slice(0, 3)
        .map((g) => `${g.categoryName}=${(g.score * 100).toFixed(0)}%`).join(" ");
      const wmTag = wordMapped ? " (word-mapped)" : "";
      const dmTag = disambig.disambiguated ? ` [${rawLetter}→${finalChar}: ${disambig.reason}]` : "";
      const picked = finalChar ? ` → ${finalChar}=${(score*100).toFixed(0)}%${wmTag}${dmTag}` : "";
      console.log(`[FP raw] ${top3}${picked}`);
    }

    // Threshold: 字母 / 數字 0.15
    const valid = finalChar && /^[A-Z0-9]$/.test(finalChar) && score >= 0.15;

    // (auto-space on pause REMOVED — felt intrusive. Use the ✋ Bye gesture
    // or the ␣ Space button instead.)

    // de-bounce: require STABILITY_FRAMES consecutive same-char detections
    runHistory.push(valid ? finalChar : null);
    if (runHistory.length > STABILITY_FRAMES) runHistory.shift();

    // Mark "released" if current frame is null or DIFFERENT from last committed
    // letter. This forces user to drop hand / change pose between same-letter commits.
    if (!valid || finalChar !== lastCommittedLetter) {
      releasedSinceLast = true;
    }

    let committed = false;
    if (
      runHistory.length === STABILITY_FRAMES &&
      runHistory.every((c) => c !== null && c === runHistory[0]) &&
      ts - lastCommittedMs >= MIN_GAP_MS &&
      (runHistory[0] !== lastCommittedLetter || releasedSinceLast)
    ) {
      committed = commitLetter(runHistory[0], ts);
      if (committed) {
        runHistory = [];
        releasedSinceLast = false;  // require release before another same-letter commit
      }
    }

    onLetter({
      currentLetter: valid ? finalChar : null,
      currentScore: score,
      buffer: buffer.join(""),
      bufferArray: [...buffer],
      committed,
      // Diagnostic info for UI to show "was D, now 1"
      rawLetter: rawLetter,
      disambiguated: disambig.disambiguated,
      disambigReason: disambig.reason,
    });
  }

  function clearBuffer() {
    buffer.length = 0;
    runHistory = [];
    lastCommittedMs = 0;
    lastCommittedLetter = null;
    releasedSinceLast = true;
  }

  function backspace() {
    if (buffer.length > 0) buffer.pop();
  }

  function insertChar(ch) {
    if (typeof ch !== "string" || ch.length === 0) return;
    buffer.push(ch);
    if (buffer.length > BUFFER_MAX_LETTERS) buffer.shift();
    // notify UI of new buffer state (synthetic letter event)
    onLetter({
      currentLetter: ch,
      currentScore: 1.0,
      buffer: buffer.join(""),
      bufferArray: [...buffer],
      committed: true,
    });
  }

  return { processFrame, clearBuffer, backspace, insertChar, getBuffer: () => buffer.join("") };
}
