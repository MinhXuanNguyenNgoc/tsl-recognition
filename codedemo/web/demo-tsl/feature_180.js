/**
 * 180-dim skeleton feature extractor for Phase 1 TSL model.
 *
 * Matches experiments/tsl_dataset/feature_extractor.py exactly:
 *   Left hand  : 21 pts × (x,y) = 42 dims
 *   Right hand : 21 pts × (x,y) = 42 dims
 *   Body       :  8 pts × (x,y) = 16 dims  (indices 11-16, 23-24)
 *   Face       : 40 pts × (x,y) = 80 dims  (eyebrows + mouth outline)
 *   Total = 180 dims
 *
 * Normalization:
 *   Origin = midpoint(left_shoulder, right_shoulder)
 *   Scale  = shoulder width (Euclidean distance)
 */

const BODY_IDX = [11, 12, 13, 14, 15, 16, 23, 24];

const FACE_IDX = [
  // left eyebrow
  70, 63, 105, 66, 107, 55, 65, 52, 53, 46,
  // right eyebrow
  300, 293, 334, 296, 336, 285, 295, 282, 283, 276,
  // mouth outer top
  61, 185, 40, 39, 37, 0, 267, 269, 270, 409,
  // mouth outer bottom
  291, 375, 321, 405, 314, 17, 84, 181, 91, 146,
];

const FACE_IDX_MAX = Math.max(...FACE_IDX); // 409

/**
 * Extract one 180-dim feature vector from a single HolisticLandmarker result.
 * Returns a Float32Array of length 180, or null if pose not detected.
 *
 * @param {object} result  - HolisticLandmarker result (VIDEO mode)
 */
export function extractFeatures180(result) {
  const pose = result.poseLandmarks?.[0];
  if (!pose || pose.length < 25) return null;

  const ls = pose[11];
  const rs = pose[12];
  const ox = (ls.x + rs.x) / 2;
  const oy = (ls.y + rs.y) / 2;
  const dx = ls.x - rs.x;
  const dy = ls.y - rs.y;
  const scale = Math.sqrt(dx * dx + dy * dy);
  if (scale < 1e-6) return null;

  const norm = (p) => [(p.x - ox) / scale, (p.y - oy) / scale];

  const features = new Float32Array(180);
  let idx = 0;

  // Hands: 84 dims
  for (const key of ["leftHandLandmarks", "rightHandLandmarks"]) {
    const hand = result[key]?.[0];
    if (hand && hand.length === 21) {
      for (const p of hand) {
        const [nx, ny] = norm(p);
        features[idx++] = nx;
        features[idx++] = ny;
      }
    } else {
      idx += 42;
    }
  }

  // Body: 16 dims
  for (const i of BODY_IDX) {
    const [nx, ny] = norm(pose[i]);
    features[idx++] = nx;
    features[idx++] = ny;
  }

  // Face: 80 dims
  const face = result.faceLandmarks?.[0];
  if (face && face.length > FACE_IDX_MAX) {
    for (const i of FACE_IDX) {
      const [nx, ny] = norm(face[i]);
      features[idx++] = nx;
      features[idx++] = ny;
    }
  } else {
    idx += 80;
  }

  return features;
}
