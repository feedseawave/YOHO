/**
 * YOHO v0.4 (You Only Hold Once) — 100% Client-Side 3-Stage Hybrid Browser Engine
 *   Stage 1: MediaPipe HandLandmarker (orig -> 30% BORDER_REPLICATE pad) for pixel-accurate 2D 21/42-joint landmarks
 *   Stage 2: MediaPipe EfficientDet-Lite0 for open-world device detection (physical CoM lever arm + ironclad refusal)
 *   Stage 3: YOHO v0.4 ONNX (9.12M ConvNeXt-Pico FPN + DSNT) for 0-10 comfort, joint strain, visual CoM & occlusion rescue
 *
 * All 3 assets load from the same Hugging Face repo (with Google Storage fallback) and cache locally via Cache API.
 * Mirrors Python src/app.py 1-to-1. Zero server uploads.
 */

const CACHE_NAME = "yoho-hybrid-bundle-v0.4";
const IS_LOCAL = location.hostname === "127.0.0.1" || location.hostname === "localhost";
const HF_BASE = "https://huggingface.co/feedseawave/YOHO/resolve/main";

const ASSET_URLS = {
  yoho: IS_LOCAL ? ["./yoho_v0_4.onnx"] : [`${HF_BASE}/yoho_v0_4.onnx`],
  hand: IS_LOCAL
    ? ["./hand_landmarker.task"]
    : [
        `${HF_BASE}/hand_landmarker.task`,
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
      ],
  device: IS_LOCAL
    ? ["./efficientdet_lite0.tflite"]
    : [
        `${HF_BASE}/efficientdet_lite0.tflite`,
        "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/int8/1/efficientdet_lite0.tflite",
      ],
};

const IMG_SIZE = 224;
const OCCLUDED_PRESENCE_THRESHOLD = 0.78;
const IMAGENET_MEAN = [0.485, 0.456, 0.406];
const IMAGENET_STD = [0.229, 0.224, 0.225];

const JOINT_NAMES = [
  "Wrist",
  "Thumb_CMC", "Thumb_MCP", "Thumb_IP", "Thumb_Tip",
  "Index_MCP", "Index_PIP", "Index_DIP", "Index_Tip",
  "Middle_MCP", "Middle_PIP", "Middle_DIP", "Middle_Tip",
  "Ring_MCP", "Ring_PIP", "Ring_DIP", "Ring_Tip",
  "Pinky_MCP", "Pinky_PIP", "Pinky_DIP", "Pinky_Tip",
];

const HAND_BONES = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [0, 9], [9, 10], [10, 11], [11, 12],
  [0, 13], [13, 14], [14, 15], [15, 16],
  [0, 17], [17, 18], [18, 19], [19, 20],
  [5, 9], [9, 13], [13, 17],
];

const SUBSCORE_META = [
  { key: "thumb", label: "Thumb Comfort" },
  { key: "finger_posture", label: "Four-Finger Posture" },
  { key: "splay_synergy", label: "Inter-Finger Splay" },
  { key: "grip_arch", label: "Grip Arch Stability" },
  { key: "com_balance", label: "CoM Torque Balance" },
];

const SAMPLE_IMAGES = [
  { file: "examples/sample_portrait.jpg", label: "Portrait" },
  { file: "examples/sample_strain.jpg", label: "Cantilever" },
  { file: "examples/sample_dual.jpg", label: "Dual-hand" },
  { file: "examples/sample_negative.jpg", label: "Non-hand" },
];

// DOM references
const landingView = document.getElementById("landingView");
const workspaceView = document.getElementById("workspaceView");
const landingEvalCover = document.getElementById("landingEvalCover");
const statusDot = document.getElementById("statusDot");
const statusText = document.getElementById("statusText");
const progressTrack = document.getElementById("progressTrack");
const progressFill = document.getElementById("progressFill");
const fileInput = document.getElementById("fileInput");
const cameraInput = document.getElementById("cameraInput");
const landingCameraBtn = document.getElementById("landingCameraBtn");
const dropZone = document.getElementById("dropZone");
const wsDropZone = document.getElementById("wsDropZone");
const landingExamples = document.getElementById("landingExamples");
const wsExamples = document.getElementById("wsExamples");
const backBtn = document.getElementById("backBtn");
const compareBtn = document.getElementById("compareBtn");
const compareTag = document.getElementById("compareTag");
const mirrorBtn = document.getElementById("mirrorBtn");
const saveBtn = document.getElementById("saveBtn");
const overlayCanvas = document.getElementById("overlayCanvas");
const detectStrip = document.getElementById("detectStrip");
const refusalPanel = document.getElementById("refusalPanel");
const refusalReason = document.getElementById("refusalReason");
const scorePanel = document.getElementById("scorePanel");
const occNotice = document.getElementById("occNotice");
const scoreMeterFill = document.getElementById("scoreMeterFill");
const overallScoreEl = document.getElementById("overallScore");
const comfortLevelEl = document.getElementById("comfortLevel");
const handCountPill = document.getElementById("handCountPill");
const presencePill = document.getElementById("presencePill");
const latencyPill = document.getElementById("latencyPill");
const subscoresList = document.getElementById("subscoresList");
const dualTableWrap = document.getElementById("dualTableWrap");
const dualTableBody = document.getElementById("dualTableBody");
const strainChips = document.getElementById("strainChips");
const adviceList = document.getElementById("adviceList");

let ortSession = null;
let handLandmarker = null;
let objectDetector = null;
let currentSourceImg = null;
let lastAnnotatedCanvas = null;
let lastRawCanvas = null;
let pendingImg = null;
let activeExampleFile = null;
let isMirrored = false;
let isEvaluating = false;
let isReady = false;

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function round1(v) {
  return Math.round(v * 10) / 10;
}

function setStatus(state, text, pct = null) {
  statusDot.className = `status-dot ${state}`;
  statusText.textContent = text;
  if (pct !== null) {
    progressTrack.style.display = "block";
    progressFill.style.width = `${clamp(pct, 0, 100)}%`;
  } else if (state === "ready") {
    progressFill.style.width = "100%";
    setTimeout(() => { progressTrack.style.display = "none"; }, 350);
  }
}

function scoreColor(score) {
  if (score >= 8.0) return "#16a34a";
  if (score >= 6.0) return "#65a30d";
  if (score >= 4.0) return "#d97706";
  return "#dc2626";
}

function strainToRgb(strain) {
  const s = clamp(strain, 0, 1);
  if (s < 0.5) {
    const t = s / 0.5;
    return [
      Math.round(34 + t * (234 - 34)),
      Math.round(197 + t * (179 - 197)),
      Math.round(94 + t * (8 - 94)),
    ];
  }
  const t = (s - 0.5) / 0.5;
  return [
    Math.round(234 + t * (220 - 234)),
    Math.round(179 + t * (38 - 179)),
    Math.round(8 + t * (38 - 8)),
  ];
}

function comfortLevel(score) {
  if (score >= 8.0) return { label: "Very comfortable", cls: "good", color: "#16a34a" };
  if (score >= 6.0) return { label: "Comfortable", cls: "ok", color: "#65a30d" };
  if (score >= 4.0) return { label: "Mild–moderate discomfort", cls: "warn", color: "#d97706" };
  return { label: "High strain risk", cls: "bad", color: "#dc2626" };
}

function generateAdvice(scores) {
  const advice = [];
  if (scores.com_balance < 6.5) {
    advice.push(
      "Grip center is offset from the device Center of Mass (top-heavy or lateral cantilever tipping torque). Shift grip closer to the CoM or improve weight distribution and side grip friction."
    );
  }
  if (scores.thumb < 6.5) {
    advice.push(
      "Elevated thumb load (wide abduction or extreme cross-screen reach). Reduce effective grip width or lower high-frequency one-handed targets."
    );
  }
  if (scores.finger_posture < 6.5) {
    advice.push(
      "Four-finger joints deviate from neutral functional resting ROM. Refine back contour curvature and grip thickness."
    );
  }
  if (scores.splay_synergy < 6.5) {
    advice.push(
      "High inter-finger splay or ring/pinky divergence (typical of pinky-shelf support fatigue). Improve side-edge support and balance."
    );
  }
  if (scores.grip_arch < 6.5) {
    advice.push(
      "Insufficient palm-arch support (pinch-dominant or overly rigid hold). Increase palm contact area for stable load sharing."
    );
  }
  if (advice.length === 0) {
    advice.push(
      "Grasp posture stays close to neutral functional resting alignment with balanced CoM and low joint strain."
    );
  }
  return advice;
}

// Exact mirror of src/ergonomics.py zone_penalty & compute_com_balance_score
function zonePenalty(val, low, high, lowSpan, highSpan, power, lowWeight = 1.0, highWeight = 1.0) {
  if (val < low) return clamp(lowWeight * Math.pow((low - val) / Math.max(lowSpan, 1e-6), power), 0, 1);
  if (val > high) return clamp(highWeight * Math.pow((val - high) / Math.max(highSpan, 1e-6), power), 0, 1);
  return 0.0;
}

function computeComBalanceScore(overhangRatio, widthRatio = 1.0, isLandscape = false) {
  const pTorque = isLandscape
    ? zonePenalty(Math.abs(overhangRatio), 0.0, 0.11, 0.10, 0.25, 1.40, 1.0, 1.25)
    : zonePenalty(overhangRatio, -0.16, 0.14, 0.34, 0.30, 1.45, 0.90, 1.15);
  const pWidth = zonePenalty(widthRatio, 0.65, 1.18, 0.45, 0.55, 1.5, 0.55, 0.95);
  const strain = clamp(0.82 * pTorque + 0.18 * pWidth, 0, 1);
  return clamp(10.0 * (1.0 - strain), 0, 10);
}

function combineOverallComfort(thumb, finger, splay, arch, com) {
  const weighted = 0.22 * thumb + 0.22 * finger + 0.16 * splay + 0.10 * arch + 0.30 * com;
  const bottleneck = Math.min(thumb, finger, splay, arch, com);
  return clamp(0.68 * weighted + 0.32 * bottleneck, 0, 10);
}

function combineDualHandErgonomics(handScores, palmCentersNorm) {
  const [s1, s2] = handScores;
  let supportBonus = 1.0;
  if (palmCentersNorm && palmCentersNorm.length >= 2) {
    const dx = Math.abs(palmCentersNorm[0][0] - palmCentersNorm[1][0]);
    const dy = Math.abs(palmCentersNorm[0][1] - palmCentersNorm[1][1]);
    const sep = Math.hypot(dx, dy);
    supportBonus = clamp((sep - 0.06) / 0.16, 0.35, 1.0);
  }
  const rawCom = Math.max(s1.com_balance, s2.com_balance);
  const dualCom = clamp(rawCom + supportBonus * (9.5 - rawCom) * 0.78, rawCom, 9.6);
  const merged = {};
  for (const key of ["thumb", "finger_posture", "splay_synergy", "grip_arch"]) {
    const v1 = s1[key];
    const v2 = s2[key];
    merged[key] = round1(0.65 * (0.5 * (v1 + v2)) + 0.35 * Math.min(v1, v2));
  }
  merged.com_balance = round1(dualCom);
  merged.overall = round1(
    combineOverallComfort(
      merged.thumb, merged.finger_posture, merged.splay_synergy, merged.grip_arch, merged.com_balance
    )
  );
  return merged;
}

/**
 * Download an asset from the first reachable mirror, with Cache API persistence & progress callback.
 */
async function fetchAssetWithCache(urls, label, basePct, spanPct) {
  const useCache = "caches" in window && !IS_LOCAL;
  if (useCache) {
    try {
      const cache = await caches.open(CACHE_NAME);
      for (const u of urls) {
        const hit = await cache.match(u);
        if (hit) {
          setStatus("loading", `Loaded ${label} from browser cache`, basePct + spanPct);
          return new Uint8Array(await hit.arrayBuffer());
        }
      }
    } catch {
      // Cache API unavailable in private browsing
    }
  }

  let lastErr = null;
  for (const url of urls) {
    try {
      setStatus("loading", `Downloading ${label}...`, basePct);
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const total = parseInt(resp.headers.get("content-length") || "0", 10);
      if (!resp.body) return new Uint8Array(await resp.arrayBuffer());

      const reader = resp.body.getReader();
      const chunks = [];
      let received = 0;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        received += value.byteLength;
        const mb = (received / 1048576).toFixed(1);
        if (total > 0) {
          const totMb = (total / 1048576).toFixed(1);
          const pct = basePct + Math.round((received / total) * spanPct);
          setStatus("loading", `Downloading ${label} (${mb} / ${totMb} MB)...`, pct);
        }
      }
      const bytes = new Uint8Array(received);
      let off = 0;
      for (const c of chunks) {
        bytes.set(c, off);
        off += c.byteLength;
      }
      if (useCache) {
        try {
          const cache = await caches.open(CACHE_NAME);
          await cache.put(url, new Response(bytes.buffer.slice(0), {
            headers: { "Content-Type": "application/octet-stream" },
          }));
        } catch {
          // Non-fatal
        }
      }
      return bytes;
    } catch (err) {
      lastErr = err;
    }
  }
  throw new Error(`Failed to fetch ${label}: ${lastErr?.message || lastErr}`);
}

async function initAllModels() {
  // Single-threaded WASM works cleanly on static hosts without COOP/COEP headers
  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
  ort.env.wasm.numThreads = 1;

  const [yohoBytes, handBytes, deviceBytes] = [
    await fetchAssetWithCache(ASSET_URLS.yoho, "YOHO v0.4 ONNX (1/3)", 2, 62),
    await fetchAssetWithCache(ASSET_URLS.hand, "HandLandmarker (2/3)", 64, 14),
    await fetchAssetWithCache(ASSET_URLS.device, "Device Detector (3/3)", 78, 10),
  ];

  setStatus("loading", "Compiling WebAssembly inference sessions...", 92);
  const [sess, visionMod] = await Promise.all([
    ort.InferenceSession.create(yohoBytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    }),
    import("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/vision_bundle.mjs"),
  ]);
  ortSession = sess;

  const fileset = await visionMod.FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm"
  );
  handLandmarker = await visionMod.HandLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetBuffer: handBytes },
    runningMode: "IMAGE",
    numHands: 2,
    minHandDetectionConfidence: 0.18,
    minHandPresenceConfidence: 0.18,
  });
  objectDetector = await visionMod.ObjectDetector.createFromOptions(fileset, {
    baseOptions: { modelAssetBuffer: deviceBytes },
    runningMode: "IMAGE",
    scoreThreshold: 0.28,
    maxResults: 5,
    categoryAllowlist: ["cell phone", "remote"],
  });

  isReady = true;
  setStatus("ready", "Ready · 3 models loaded locally (HandLandmarker, EfficientDet, YOHO v0.4)");
  if (pendingImg) {
    const next = pendingImg;
    pendingImg = null;
    await runEvaluation(next);
  }
}

function makeReplicatePaddedCanvas(srcCanvas, padL, padT, padR, padB) {
  const cw = srcCanvas.width;
  const ch = srcCanvas.height;
  const outW = cw + padL + padR;
  const outH = ch + padT + padB;
  const srcData = srcCanvas.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, cw, ch).data;

  const outCanvas = document.createElement("canvas");
  outCanvas.width = outW;
  outCanvas.height = outH;
  const outCtx = outCanvas.getContext("2d");
  const outImg = outCtx.createImageData(outW, outH);
  const dst = outImg.data;
  for (let sy = 0; sy < outH; sy++) {
    const cy = clamp(sy - padT, 0, ch - 1);
    const sRow = cy * cw;
    const dRow = sy * outW;
    for (let sx = 0; sx < outW; sx++) {
      const cx = clamp(sx - padL, 0, cw - 1);
      const si = (sRow + cx) * 4;
      const di = (dRow + sx) * 4;
      dst[di] = srcData[si];
      dst[di + 1] = srcData[si + 1];
      dst[di + 2] = srcData[si + 2];
      dst[di + 3] = 255;
    }
  }
  outCtx.putImageData(outImg, 0, 0);
  return outCanvas;
}

function parseMpHands(res, w, h, padOffset = 0) {
  if (!res || !res.landmarks || res.landmarks.length === 0) return [];
  return res.landmarks.map((lms, idx) => {
    const uv = lms.map((p) => [p.x * w - padOffset, p.y * h - padOffset]);
    const world = res.worldLandmarks && res.worldLandmarks[idx] ? res.worldLandmarks[idx] : null;
    let label = "right";
    let conf = 0.5;
    if (res.handedness && res.handedness[idx] && res.handedness[idx][0]) {
      const cat = res.handedness[idx][0];
      label = String(cat.categoryName || "").toLowerCase() === "left" ? "left" : "right";
      conf = Number(cat.score || 0.5);
    }
    return { uv, world, anatomical_hand: label, conf };
  });
}

/**
 * Robust orig -> 30% BORDER_REPLICATE padded MediaPipe HandLandmarker (rescues tight close-ups).
 */
function detectHandsRobust(srcCanvas) {
  if (!handLandmarker) return [];
  const w = srcCanvas.width;
  const h = srcCanvas.height;
  let raw = parseMpHands(handLandmarker.detect(srcCanvas), w, h, 0);
  if (raw.length === 0) {
    const pad = Math.round(Math.max(w, h) * 0.30);
    const padded = makeReplicatePaddedCanvas(srcCanvas, pad, pad, pad, pad);
    raw = parseMpHands(handLandmarker.detect(padded), padded.width, padded.height, pad);
  }

  let hands = raw.map((item) => {
    const xs = item.uv.map((p) => p[0]);
    const ys = item.uv.map((p) => p[1]);
    const minX = Math.min(...xs), maxX = Math.max(...xs);
    const minY = Math.min(...ys), maxY = Math.max(...ys);
    const span = Math.max(maxX - minX, maxY - minY, 1.0);
    const cx = 0.5 * (minX + maxX);
    const cy = 0.5 * (minY + maxY);
    return {
      ...item,
      span,
      rel_span: span / Math.max(w, h),
      center_px: [cx, cy],
      center_norm: [cx / Math.max(w, 1), cy / Math.max(h, 1)],
    };
  });

  if (hands.length === 2) {
    const dist = Math.hypot(
      hands[0].center_px[0] - hands[1].center_px[0],
      hands[0].center_px[1] - hands[1].center_px[1]
    );
    if (dist < 0.35 * Math.min(hands[0].span, hands[1].span)) {
      hands = [hands[0].conf >= hands[1].conf ? hands[0] : hands[1]];
    }
  }
  hands.sort((a, b) => a.center_px[0] - b.center_px[0]);
  if (hands.length === 2 && hands[0].anatomical_hand === hands[1].anatomical_hand) {
    hands[0].anatomical_hand = "left";
    hands[1].anatomical_hand = "right";
  }
  return hands;
}

function detectDevices(srcCanvas) {
  if (!objectDetector) return [];
  const w = srcCanvas.width;
  const h = srcCanvas.height;
  const res = objectDetector.detect(srcCanvas);
  if (!res || !res.detections || res.detections.length === 0) return [];
  const out = [];
  for (const det of res.detections) {
    const bb = det.boundingBox;
    const x1 = Math.max(0, Math.floor(bb.originX));
    const y1 = Math.max(0, Math.floor(bb.originY));
    const x2 = Math.min(w, Math.ceil(bb.originX + bb.width));
    const y2 = Math.min(h, Math.ceil(bb.originY + bb.height));
    if (x2 - x1 < 18 || y2 - y1 < 18) continue;
    const cat = det.categories[0];
    out.push({ box: [x1, y1, x2, y2], score: Number(cat.score), label: String(cat.categoryName) });
  }
  out.sort((a, b) => b.score - a.score);
  return out;
}

function matchDeviceAndPhysicalCom(uv, handSpan, devices) {
  if (!devices || devices.length === 0) return null;
  const idxs = [0, 5, 9, 13, 17];
  let gx = 0, gy = 0;
  for (const i of idxs) {
    gx += uv[i][0];
    gy += uv[i][1];
  }
  gx /= idxs.length;
  gy /= idxs.length;

  let bestDev = null;
  let bestDist = Infinity;
  for (const dev of devices) {
    const [x1, y1, x2, y2] = dev.box;
    const dw = Math.max(1, x2 - x1);
    const dh = Math.max(1, y2 - y1);
    const dxOut = Math.max(x1 - gx, 0, gx - x2);
    const dyOut = Math.max(y1 - gy, 0, gy - y2);
    const dBox = Math.hypot(dxOut, dyOut);
    if (dBox <= 0.48 * Math.max(dw, dh) && dBox < bestDist) {
      bestDist = dBox;
      bestDev = dev;
    }
  }
  if (!bestDev) return null;

  const [x1, y1, x2, y2] = bestDev.box;
  const dw = Math.max(1, x2 - x1);
  const dh = Math.max(1, y2 - y1);
  const pcx = 0.5 * (x1 + x2);
  const pcy = 0.5 * (y1 + y2);

  let physCom;
  if (dw > dh * 1.15) {
    const latOh = Math.abs(pcx - gx) / dw;
    const vertOh = (gy - pcy) / dh;
    if (latOh >= Math.abs(vertOh) * 0.72) {
      physCom = computeComBalanceScore(latOh, 1.0, true);
    } else {
      const widthR = clamp(Math.max(1.08, (dw / Math.max(handSpan, 1)) * 0.65), 0.85, 1.55);
      physCom = computeComBalanceScore(vertOh * 0.85, widthR, false);
    }
  } else {
    const vertOh = (gy - pcy) / dh;
    const widthR = clamp((dw / Math.max(handSpan, 1)) * 0.78, 0.70, 1.35);
    physCom = computeComBalanceScore(vertOh, widthR, false);
  }
  return { device: bestDev, physCom, deviceCenter: [pcx, pcy], palmCenter: [gx, gy] };
}

function computeHandCropBox(hand, imgW, imgH, otherHand = null, expandFactor = 2.75) {
  const [cx, cy] = hand.center_px;
  const span = hand.span;
  const dx = hand.uv[9][0] - hand.uv[0][0];
  const dy = hand.uv[9][1] - hand.uv[0][1];
  const dNorm = Math.hypot(dx, dy) + 1e-6;
  const cxS = cx + (dx / dNorm) * (0.22 * span);
  const cyS = cy + (dy / dNorm) * (0.22 * span);

  let x1, y1, x2, y2;
  if (otherHand) {
    const side = Math.max(span * 2.35, Math.min(imgW, imgH) * 0.34);
    const ox = otherHand.center_px[0];
    const midX = 0.5 * (cx + ox);
    const half = side * 0.5;
    if (cx < ox) {
      x1 = Math.max(0, Math.round(cxS - half));
      x2 = Math.min(imgW, Math.max(Math.round(cx + 0.68 * span), Math.round(midX + 0.12 * span)));
      x2 = Math.min(imgW, Math.max(x2, x1 + Math.floor(span * 1.4)));
    } else {
      x2 = Math.min(imgW, Math.round(cxS + half));
      x1 = Math.max(0, Math.min(Math.round(cx - 0.68 * span), Math.round(midX - 0.12 * span)));
      x1 = Math.max(0, Math.min(x1, x2 - Math.floor(span * 1.4)));
    }
    y1 = Math.max(0, Math.round(cyS - half));
    y2 = Math.min(imgH, Math.round(cyS + half));
  } else {
    const side = Math.max(span * expandFactor, Math.min(imgW, imgH) * 0.44);
    const half = side * 0.5;
    x1 = Math.max(0, Math.round(cxS - half));
    y1 = Math.max(0, Math.round(cyS - half));
    x2 = Math.min(imgW, Math.round(cxS + half));
    y2 = Math.min(imgH, Math.round(cyS + half));
  }
  if (x2 - x1 < 24 || y2 - y1 < 24) return [0, 0, imgW, imgH];
  return [x1, y1, x2, y2];
}

function preprocessCrop(srcCanvas, box) {
  const [x1, y1, x2, y2] = box;
  const cw = x2 - x1;
  const ch = y2 - y1;
  const side = Math.max(cw, ch);
  const padL = Math.floor((side - cw) / 2);
  const padT = Math.floor((side - ch) / 2);
  const padR = side - cw - padL;
  const padB = side - ch - padT;

  const cropCanvas = document.createElement("canvas");
  cropCanvas.width = cw;
  cropCanvas.height = ch;
  cropCanvas.getContext("2d").drawImage(srcCanvas, x1, y1, cw, ch, 0, 0, cw, ch);

  const sqCanvas = (cw === ch)
    ? cropCanvas
    : makeReplicatePaddedCanvas(cropCanvas, padL, padT, padR, padB);

  const resCanvas = document.createElement("canvas");
  resCanvas.width = IMG_SIZE;
  resCanvas.height = IMG_SIZE;
  const resCtx = resCanvas.getContext("2d", { willReadFrequently: true });
  resCtx.imageSmoothingEnabled = true;
  resCtx.imageSmoothingQuality = "medium";
  resCtx.drawImage(sqCanvas, 0, 0, side, side, 0, 0, IMG_SIZE, IMG_SIZE);
  const px = resCtx.getImageData(0, 0, IMG_SIZE, IMG_SIZE).data;

  const chw = new Float32Array(3 * IMG_SIZE * IMG_SIZE);
  const plane = IMG_SIZE * IMG_SIZE;
  for (let i = 0; i < plane; i++) {
    const p4 = i * 4;
    chw[i] = (px[p4] / 255 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
    chw[plane + i] = (px[p4 + 1] / 255 - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
    chw[2 * plane + i] = (px[p4 + 2] / 255 - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
  }
  return new ort.Tensor("float32", chw, [1, 3, IMG_SIZE, IMG_SIZE]);
}

async function evaluateSingleRoi(srcCanvas, box, mpHand) {
  const tensor = preprocessCrop(srcCanvas, box);
  const outputs = await ortSession.run({ [ortSession.inputNames[0]]: tensor });
  const outNames = ortSession.outputNames;
  const scoresRaw = Array.from(outputs[outNames[0]].data);
  const strain = Array.from(outputs[outNames[1]].data);
  const presence = outNames.length >= 4 ? Number(outputs[outNames[3]].data[0]) : 1.0;

  const scores = {
    overall: round1(scoresRaw[0]),
    thumb: round1(scoresRaw[1]),
    finger_posture: round1(scoresRaw[2]),
    splay_synergy: round1(scoresRaw[3]),
    grip_arch: round1(scoresRaw[4]),
    com_balance: round1(scoresRaw.length >= 6 ? scoresRaw[5] : 8.5),
  };

  const indexedStrain = strain.map((v, i) => ({ name: JOINT_NAMES[i], val: v }));
  indexedStrain.sort((a, b) => b.val - a.val);

  return {
    box,
    anatomical_hand: mpHand ? mpHand.anatomical_hand : "right",
    scores,
    joint_strain: strain,
    joints_2d_orig: mpHand ? mpHand.uv : null,
    hand_presence: Math.round(presence * 1000) / 1000,
    top3: indexedStrain.slice(0, 3),
  };
}

function drawDeviceCom(ctx, comOverlay, scale) {
  const [dx1, dy1, dx2, dy2] = comOverlay.device.box;
  ctx.save();
  ctx.strokeStyle = "#38bdf8";
  ctx.lineWidth = Math.max(1.5, 2.0 * scale);
  ctx.setLineDash([Math.max(8, 10 * scale), Math.max(6, 7 * scale)]);
  ctx.strokeRect(dx1, dy1, dx2 - dx1, dy2 - dy1);
  ctx.setLineDash([]);

  if (comOverlay.drawLever && comOverlay.deviceCenter && comOverlay.palmCenter) {
    const [pcx, pcy] = comOverlay.deviceCenter;
    const [gx, gy] = comOverlay.palmCenter;
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = Math.max(2, 2.4 * scale);
    ctx.beginPath();
    ctx.moveTo(gx, gy);
    ctx.lineTo(pcx, pcy);
    ctx.stroke();

    const r = Math.max(6, 8 * scale);
    ctx.fillStyle = "rgba(15, 23, 42, 0.9)";
    ctx.beginPath();
    ctx.arc(pcx, pcy, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = Math.max(1.8, 2 * scale);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(pcx - r, pcy); ctx.lineTo(pcx + r, pcy);
    ctx.moveTo(pcx, pcy - r); ctx.lineTo(pcx, pcy + r);
    ctx.stroke();

    ctx.font = `700 ${Math.round(12 * scale)}px Inter, sans-serif`;
    ctx.lineWidth = 3 * scale;
    ctx.strokeStyle = "rgba(15, 23, 42, 0.9)";
    ctx.strokeText("CoM", pcx + r + 5, pcy + 4 * scale);
    ctx.fillStyle = "#38bdf8";
    ctx.fillText("CoM", pcx + r + 5, pcy + 4 * scale);
  }

  if (comOverlay.occluded) {
    const lbl = "DEVICE · OCCLUDED GRASP";
    ctx.font = `700 ${Math.round(12 * scale)}px Inter, sans-serif`;
    const tw = ctx.measureText(lbl).width;
    const tx = dx1 + 4;
    const ty = Math.max(4, dy1 - 24 * scale);
    ctx.fillStyle = "rgba(15, 23, 42, 0.85)";
    ctx.fillRect(tx, ty, tw + 12, 20 * scale);
    ctx.fillStyle = "#38bdf8";
    ctx.fillText(lbl, tx + 6, ty + 14 * scale);
  }
  ctx.restore();
}

function drawOverlay(srcCanvas, handResults, comOverlay, skeletonVisible) {
  const w = srcCanvas.width;
  const h = srcCanvas.height;

  // Preserve raw source for "Hold for original" comparison
  lastRawCanvas = document.createElement("canvas");
  lastRawCanvas.width = w;
  lastRawCanvas.height = h;
  lastRawCanvas.getContext("2d").drawImage(srcCanvas, 0, 0);

  overlayCanvas.width = w;
  overlayCanvas.height = h;
  overlayCanvas.classList.add("active");
  compareTag.classList.add("hidden");

  const ctx = overlayCanvas.getContext("2d");
  ctx.drawImage(srcCanvas, 0, 0);
  const scale = Math.max(1.0, Math.min(w, h) / 480.0);

  if (comOverlay) drawDeviceCom(ctx, comOverlay, scale);
  if (skeletonVisible) {
    for (const hr of handResults) {
      if (!hr.joints_2d_orig) continue;
      if (handResults.length === 2) {
        const [x1, y1, x2, y2] = hr.box;
        ctx.strokeStyle = "rgba(255, 255, 255, 0.72)";
        ctx.lineWidth = Math.max(1.4, 1.6 * scale);
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

        const tag = `${hr.anatomical_hand.toUpperCase()} ${hr.scores.overall.toFixed(1)}`;
        ctx.font = `600 ${Math.round(13 * scale)}px Inter, ui-sans-serif, sans-serif`;
        const tw = ctx.measureText(tag).width;
        const ty = Math.max(6, y1 + 6);
        const bh = 21 * scale;
        ctx.fillStyle = "rgba(20, 20, 19, 0.86)";
        if (ctx.roundRect) {
          ctx.beginPath();
          ctx.roundRect(x1 + 6, ty, tw + 14, bh, 5 * scale);
          ctx.fill();
        } else {
          ctx.fillRect(x1 + 6, ty, tw + 14, bh);
        }
        ctx.fillStyle = "#ffffff";
        ctx.fillText(tag, x1 + 13, ty + 14.5 * scale);
      }

      for (const [a, b] of HAND_BONES) {
        const [ax, ay] = hr.joints_2d_orig[a];
        const [bx, by] = hr.joints_2d_orig[b];
        const [r, g, bl] = strainToRgb(0.5 * (hr.joint_strain[a] + hr.joint_strain[b]));
        ctx.strokeStyle = `rgb(${r},${g},${bl})`;
        ctx.lineWidth = Math.max(2, 2.6 * scale);
        ctx.lineCap = "round";
        ctx.beginPath();
        ctx.moveTo(ax, ay);
        ctx.lineTo(bx, by);
        ctx.stroke();
      }

      for (let i = 0; i < 21; i++) {
        const [jx, jy] = hr.joints_2d_orig[i];
        const s = hr.joint_strain[i];
        const [r, g, bl] = strainToRgb(s);
        const rad = Math.max(3, (3.8 + 4.4 * s) * scale);
        ctx.fillStyle = "#ffffff";
        ctx.beginPath();
        ctx.arc(jx, jy, rad + Math.max(1, scale), 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = `rgb(${r},${g},${bl})`;
        ctx.beginPath();
        ctx.arc(jx, jy, rad, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  lastAnnotatedCanvas = document.createElement("canvas");
  lastAnnotatedCanvas.width = w;
  lastAnnotatedCanvas.height = h;
  lastAnnotatedCanvas.getContext("2d").drawImage(overlayCanvas, 0, 0);
}

function renderReport(result) {
  landingView.classList.add("hidden");
  workspaceView.classList.remove("hidden");
  landingEvalCover.classList.add("hidden");
  detectStrip.textContent = result.statusText;
  compareBtn.disabled = !result.valid;
  saveBtn.disabled = false;

  if (!result.valid) {
    refusalPanel.classList.remove("hidden");
    scorePanel.classList.add("hidden");
    refusalReason.textContent = result.statusText;
    return;
  }

  refusalPanel.classList.add("hidden");
  scorePanel.classList.remove("hidden");
  occNotice.classList.toggle("hidden", result.skeletonVisible);

  const s = result.scores;
  const lvl = comfortLevel(s.overall);
  overallScoreEl.textContent = s.overall.toFixed(1);
  comfortLevelEl.textContent = lvl.label;
  comfortLevelEl.className = `level-tag ${lvl.cls}`;
  scoreMeterFill.style.width = `${clamp(s.overall * 10, 0, 100)}%`;
  scoreMeterFill.style.backgroundColor = lvl.color;

  if (!result.skeletonVisible) {
    handCountPill.textContent = "Occluded estimate";
  } else {
    handCountPill.textContent = result.numHands === 2 ? "2 hands · 42 joints" : "1 hand · 21 joints";
  }
  presencePill.textContent = result.comSource;
  latencyPill.textContent = `${result.elapsedMs} ms`;

  subscoresList.innerHTML = SUBSCORE_META.map(({ key, label }) => {
    const val = s[key];
    const col = scoreColor(val);
    return `
      <div class="sub-item">
        <div class="sub-head">
          <span class="sub-name">${label}</span>
          <span class="sub-val" style="color:${col}">${val.toFixed(1)}</span>
        </div>
        <div class="bar-bg">
          <div class="bar-fg" style="width:${clamp(val * 10, 0, 100)}%;background:${col}"></div>
        </div>
      </div>`;
  }).join("");

  if (result.numHands === 2 && result.hands.length === 2) {
    dualTableWrap.classList.remove("hidden");
    const [h0, h1] = result.hands;
    const rows = [
      { label: "Overall", k: "overall" },
      ...SUBSCORE_META.map((m) => ({ label: m.label, k: m.key })),
    ];
    dualTableBody.innerHTML = rows.map(({ label, k }) => `
      <tr>
        <td>${label}</td>
        <td>${h0.scores[k].toFixed(1)}</td>
        <td>${h1.scores[k].toFixed(1)}</td>
        <td><strong>${s[k].toFixed(1)}</strong></td>
      </tr>`).join("");
  } else {
    dualTableWrap.classList.add("hidden");
  }

  strainChips.innerHTML = result.top3.map(({ name, val }) => {
    const cls = val >= 0.55 ? "high" : val <= 0.25 ? "low" : "mid";
    const nice = name.replace(/_/g, " ");
    return `<span class="chip ${cls}">${nice} &middot; ${Math.round(val * 100)}%</span>`;
  }).join("");

  adviceList.innerHTML = generateAdvice(s).map((line) => `<li>${line}</li>`).join("");
}

function submitImage(imgEl, exampleFile = null) {
  activeExampleFile = exampleFile;
  syncActiveExampleStyles();
  currentSourceImg = imgEl;
  if (!isReady) {
    pendingImg = imgEl;
    landingEvalCover.classList.remove("hidden");
    return;
  }
  runEvaluation(imgEl);
}

async function runEvaluation(imgEl) {
  if (!isReady || isEvaluating) return;
  isEvaluating = true;
  currentSourceImg = imgEl;
  if (!workspaceView.classList.contains("hidden")) {
    detectStrip.textContent = "Analyzing...";
  } else {
    landingEvalCover.classList.remove("hidden");
  }

  try {
    const t0 = performance.now();
    const maxEdge = 1280;
    const scaleDown = Math.min(1.0, maxEdge / Math.max(imgEl.naturalWidth, imgEl.naturalHeight));
    const w = Math.max(1, Math.round(imgEl.naturalWidth * scaleDown));
    const h = Math.max(1, Math.round(imgEl.naturalHeight * scaleDown));

    const srcCanvas = document.createElement("canvas");
    srcCanvas.width = w;
    srcCanvas.height = h;
    const sCtx = srcCanvas.getContext("2d", { willReadFrequently: true });
    if (isMirrored) {
      sCtx.translate(w, 0);
      sCtx.scale(-1, 1);
    }
    sCtx.drawImage(imgEl, 0, 0, w, h);

    const mpHands = detectHandsRobust(srcCanvas);
    const devices = detectDevices(srcCanvas);

    const handResults = [];
    const notes = [];
    let comOverlay = null;
    let skeletonVisible = true;
    let comSource = "Visual CoM";

    if (mpHands.length >= 2) {
      const [h0, h1] = mpHands;
      for (const [cur, oth] of [[h0, h1], [h1, h0]]) {
        const box = computeHandCropBox(cur, w, h, oth);
        handResults.push(await evaluateSingleRoi(srcCanvas, box, cur));
      }
      notes.push(
        `Dual-hand grasp (${handResults[0].anatomical_hand} + ${handResults[1].anatomical_hand}, 42 joints, MediaPipe 2D + YOHO)`
      );
      comSource = "Bilateral CoM";
      if (devices.length > 0) comOverlay = { device: devices[0], drawLever: false };
    } else if (mpHands.length === 1) {
      const mh = mpHands[0];
      const offset = Math.max(Math.abs(mh.center_norm[0] - 0.5), Math.abs(mh.center_norm[1] - 0.5));
      let box, cropNote;
      if (mh.rel_span < 0.34 || offset > 0.22) {
        box = computeHandCropBox(mh, w, h, null, 2.75);
        cropNote = `Smart wide crop (${mh.anatomical_hand} hand, span ${Math.round(mh.rel_span * 100)}%)`;
      } else {
        box = [0, 0, w, h];
        cropNote = `Single-hand (${mh.anatomical_hand} hand, conf ${mh.conf.toFixed(2)})`;
      }
      const r = await evaluateSingleRoi(srcCanvas, box, mh);
      const phys = matchDeviceAndPhysicalCom(mh.uv, mh.span, devices);
      if (phys) {
        const blendedCom = round1(clamp(0.65 * phys.physCom + 0.35 * r.scores.com_balance, 0, 10));
        r.scores.com_balance = blendedCom;
        r.scores.overall = round1(
          combineOverallComfort(
            r.scores.thumb, r.scores.finger_posture, r.scores.splay_synergy, r.scores.grip_arch, blendedCom
          )
        );
        comOverlay = { ...phys, drawLever: true };
        comSource = "Device CoM";
        notes.push(`${cropNote} | Device CoM grounded (${phys.device.label} ${phys.device.score.toFixed(2)})`);
      } else {
        notes.push(`${cropNote} | Visual CoM (no phone box detected)`);
      }
      handResults.push(r);
    } else if (devices.length > 0) {
      const dev = devices[0];
      const [dx1, dy1, dx2, dy2] = dev.box;
      const dcx = 0.5 * (dx1 + dx2), dcy = 0.5 * (dy1 + dy2);
      const side = Math.max(dx2 - dx1, dy2 - dy1) * 1.65;
      const rx1 = Math.max(0, Math.round(dcx - side * 0.5));
      const ry1 = Math.max(0, Math.round(dcy - side * 0.5));
      const rx2 = Math.min(w, Math.round(dcx + side * 0.5));
      const ry2 = Math.min(h, Math.round(dcy + side * 0.5));
      const box = (rx2 - rx1 >= 32 && ry2 - ry1 >= 32) ? [rx1, ry1, rx2, ry2] : [0, 0, w, h];
      const rOcc = await evaluateSingleRoi(srcCanvas, box, null);
      comOverlay = { device: dev, drawLever: false, occluded: rOcc.hand_presence >= OCCLUDED_PRESENCE_THRESHOLD };
      if (rOcc.hand_presence >= OCCLUDED_PRESENCE_THRESHOLD) {
        skeletonVisible = false;
        handResults.push(rOcc);
        notes.push(
          `Occluded grasp estimate (${dev.label} detected, presence=${rOcc.hand_presence.toFixed(2)}) — 2D skeleton hidden`
        );
      } else {
        notes.push(
          `Standalone ${dev.label} detected without a visible supporting hand (presence=${rOcc.hand_presence.toFixed(2)} < ${OCCLUDED_PRESENCE_THRESHOLD}).`
        );
      }
    } else {
      notes.push("No hand or handheld device detected. Please upload a photo of one or both hands holding a device.");
    }

    const elapsedMs = Math.round(performance.now() - t0);
    drawOverlay(srcCanvas, handResults, comOverlay, skeletonVisible);

    if (handResults.length === 0) {
      renderReport({ valid: false, statusText: notes.join(" | "), elapsedMs });
      return;
    }

    if (handResults.length === 1) {
      const hr = handResults[0];
      renderReport({
        valid: true,
        numHands: 1,
        skeletonVisible,
        comSource,
        scores: hr.scores,
        hands: handResults,
        top3: hr.top3,
        statusText: notes.join(" | "),
        elapsedMs,
      });
      return;
    }

    const palmCenters = handResults.map((hr) => [
      hr.joints_2d_orig[9][0] / Math.max(w, 1),
      hr.joints_2d_orig[9][1] / Math.max(h, 1),
    ]);
    const mergedScores = combineDualHandErgonomics(handResults.map((hr) => hr.scores), palmCenters);
    const allJoints = [];
    for (const hr of handResults) {
      const pref = hr.anatomical_hand === "left" ? "L:" : "R:";
      for (let i = 0; i < 21; i++) {
        allJoints.push({ name: `${pref}${JOINT_NAMES[i]}`, val: hr.joint_strain[i] });
      }
    }
    allJoints.sort((a, b) => b.val - a.val);

    renderReport({
      valid: true,
      numHands: 2,
      skeletonVisible: true,
      comSource,
      scores: mergedScores,
      hands: handResults,
      top3: allJoints.slice(0, 3),
      statusText: notes.join(" | "),
      elapsedMs,
    });
  } catch (err) {
    console.error("[YOHO] Inference error:", err);
    landingEvalCover.classList.add("hidden");
    detectStrip.textContent = `Error: ${err.message || err}`;
  } finally {
    isEvaluating = false;
  }
}

function loadImageFromUrl(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Failed to load ${url}`));
    img.src = url;
  });
}

function handleFile(file) {
  if (!file || !file.type.startsWith("image/")) return;
  const reader = new FileReader();
  reader.onload = async (ev) => {
    const img = await loadImageFromUrl(ev.target.result);
    submitImage(img, null);
  };
  reader.readAsDataURL(file);
}

function syncActiveExampleStyles() {
  document.querySelectorAll("[data-example-file]").forEach((el) => {
    el.classList.toggle("active", el.dataset.exampleFile === activeExampleFile);
  });
}

function populateExamples() {
  for (const item of SAMPLE_IMAGES) {
    const onPick = async () => {
      const img = await loadImageFromUrl(item.file);
      submitImage(img, item.file);
    };

    const card = document.createElement("button");
    card.type = "button";
    card.className = "ex-card";
    card.dataset.exampleFile = item.file;
    card.innerHTML = `<img src="${item.file}" alt="${item.label}" loading="lazy" /><span>${item.label}</span>`;
    card.addEventListener("click", onPick);
    landingExamples.appendChild(card);

    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "ws-ex-chip";
    chip.dataset.exampleFile = item.file;
    chip.innerHTML = `<img src="${item.file}" alt="${item.label}" loading="lazy" /><span>${item.label}</span>`;
    chip.addEventListener("click", onPick);
    wsExamples.appendChild(chip);
  }
}

function wireDropTarget(el) {
  el.addEventListener("dragover", (e) => {
    e.preventDefault();
    el.classList.add("drag-over");
  });
  el.addEventListener("dragleave", () => el.classList.remove("drag-over"));
  el.addEventListener("drop", (e) => {
    e.preventDefault();
    el.classList.remove("drag-over");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFile(e.dataTransfer.files[0]);
    }
  });
}

// File pickers & dropzones
fileInput.addEventListener("change", (e) => {
  handleFile(e.target.files[0]);
  fileInput.value = "";
});
cameraInput.addEventListener("change", (e) => {
  handleFile(e.target.files[0]);
  cameraInput.value = "";
});
dropZone.addEventListener("click", (e) => {
  if (e.target.closest("#landingCameraBtn")) return;
  fileInput.click();
});
dropZone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    fileInput.click();
  }
});
landingCameraBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  cameraInput.click();
});
wireDropTarget(dropZone);
wireDropTarget(wsDropZone);

// Clipboard paste (Ctrl+V / Cmd+V)
window.addEventListener("paste", (e) => {
  const items = e.clipboardData && e.clipboardData.items;
  if (!items) return;
  for (const it of items) {
    if (it.type.startsWith("image/")) {
      handleFile(it.getAsFile());
      break;
    }
  }
});

// Workspace toolbar actions
backBtn.addEventListener("click", () => {
  workspaceView.classList.add("hidden");
  landingView.classList.remove("hidden");
  activeExampleFile = null;
  syncActiveExampleStyles();
});

mirrorBtn.addEventListener("click", () => {
  isMirrored = !isMirrored;
  mirrorBtn.setAttribute("aria-pressed", String(isMirrored));
  if (currentSourceImg && isReady) runEvaluation(currentSourceImg);
});

function showOriginal(on) {
  if (!lastRawCanvas || !lastAnnotatedCanvas) return;
  const ctx = overlayCanvas.getContext("2d");
  ctx.drawImage(on ? lastRawCanvas : lastAnnotatedCanvas, 0, 0);
  compareTag.classList.toggle("hidden", !on);
}
compareBtn.addEventListener("pointerdown", () => showOriginal(true));
compareBtn.addEventListener("pointerup", () => showOriginal(false));
compareBtn.addEventListener("pointerleave", () => showOriginal(false));
compareBtn.addEventListener("pointercancel", () => showOriginal(false));

saveBtn.addEventListener("click", () => {
  if (!lastAnnotatedCanvas) return;
  const a = document.createElement("a");
  a.download = "yoho-ergonomics.png";
  a.href = lastAnnotatedCanvas.toDataURL("image/png");
  a.click();
});

populateExamples();
initAllModels().catch((err) => {
  console.error("[YOHO] Boot error:", err);
  setStatus("error", `Failed to load YOHO bundle: ${err.message || err}`);
});
