/**
 * YOHO v2.0 (You Only Hold Once) — Pure-ONNX Client-Side Musculoskeletal Engine
 *   Stage 1: yoho_det.onnx (4.58M MobileNetV3-Large Class-Decoupled BiFPN, 384x384, 10-col) -> open-world 0/1/2-hand + device boxes
 *   Stage 2: yoho_biomech.onnx (10.83M ConvNeXt-Pico 64x64 FPN + 512-bin SimCC + v2.0 heads, 256x256) -> sub-pixel 2D, refined 3D, %MVC, 5-finger contact, 3D gravity pitch & presence
 *   Stage 3: myohand_solver.js (Exact-BPP 23-DoF x 39-Muscle MyoHand QP + 3CC-r fatigue) -> live N*m torque, N grip force & %MVC recruitment at 60 FPS!
 *
 * 100% local in-browser inference with zero server uploads. Mirrors Python src/app.py 1-to-1.
 */

import {
  DEFAULT_DEVICE_MASS_G,
  DEFAULT_PITCH_DEG,
  MUSCLE_GROUP_META,
  ThreeCompartmentFatigueModel,
  assessDiscomfortRisk,
  formatEndurance,
  solveDeviceComMechanics,
  solveVisualFallbackMechanics,
  sweepMassThresholds,
} from "./myohand_solver.js?v=2.0.0";

const CACHE_NAME = "yoho-pure-onnx-v2.0";
const IS_LOCAL = location.hostname === "127.0.0.1" || location.hostname === "localhost";
const HF_BASE = "https://huggingface.co/feedseawave/YOHO/resolve/main";

const ASSET_URLS = {
  det: IS_LOCAL ? ["./yoho_det.onnx"] : [`${HF_BASE}/yoho_det.onnx`],
  biomech: IS_LOCAL ? ["./yoho_biomech.onnx"] : [`${HF_BASE}/yoho_biomech.onnx`],
};

const DET_IMG_SIZE = 384;
const POSE_IMG_SIZE = 256;
const CROP_EXPAND = 1.80;
const DET_HAND_THRESH = 0.34;
const DET_DEV_THRESH = 0.30;
const STAGE2_PRESENCE_THRESH = 0.48;
const OCCLUDED_PRESENCE_THRESH = 0.80;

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
  { key: "thumb", label: "Thumb Load & Reach" },
  { key: "finger_posture", label: "Four-Finger Posture" },
  { key: "splay_synergy", label: "Intrinsic Splay & Synergy" },
  { key: "grip_arch", label: "Palm Arch & Force Closure" },
  { key: "com_balance", label: "CoM Torque & Wrist Balance" },
];

const SAMPLE_IMAGES = [
  { file: "examples/sample_portrait.jpg", label: "Portrait" },
  { file: "examples/sample_strain.jpg", label: "Cantilever" },
  { file: "examples/sample_dual.jpg", label: "Dual-hand" },
  { file: "examples/sample_negative.jpg", label: "Non-hand" },
];

// DOM elements
const landingView = document.getElementById("landingView");
const workspaceView = document.getElementById("workspaceView");
const landingEvalCover = document.getElementById("landingEvalCover");
const statusDot = document.getElementById("statusDot");
const statusText = document.getElementById("statusText");
const progressTrack = document.getElementById("progressTrack");
const progressFill = document.getElementById("progressFill");
const fileInput = document.getElementById("fileInput");
const cameraInput = document.getElementById("cameraInput");
const webcamVideo = document.getElementById("webcamVideo");
const landingCameraBtn = document.getElementById("landingCameraBtn");
const landingLiveCamBtn = document.getElementById("landingLiveCamBtn");
const liveCamBtn = document.getElementById("liveCamBtn");
const liveCamBtnText = document.getElementById("liveCamBtnText");
const liveBadge = document.getElementById("liveBadge");
const hudBackendBtn = document.getElementById("hudBackendBtn");
const hudBackendText = document.getElementById("hudBackendText");
const hudFps = document.getElementById("hudFps");
const hudMs = document.getElementById("hudMs");
const hudSize = document.getElementById("hudSize");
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
const massSlider = document.getElementById("massSlider");
const massVal = document.getElementById("massVal");
const massZoneTrack = document.getElementById("massZoneTrack");
const massBudgetSummary = document.getElementById("massBudgetSummary");
const massPresets = document.getElementById("massPresets");
const comSlider = document.getElementById("comSlider");
const comVal = document.getElementById("comVal");
const pitchSlider = document.getElementById("pitchSlider");
const pitchVal = document.getElementById("pitchVal");
const pitchPresets = document.getElementById("pitchPresets");
const pitchPhoneGroup = document.getElementById("pitchPhoneGroup");
const pitchPalmArc = document.getElementById("pitchPalmArc");
const pitchDropArrow = document.getElementById("pitchDropArrow");
const pitchModeBadge = document.getElementById("pitchModeBadge");
const pitchPhysDesc = document.getElementById("pitchPhysDesc");
const fatigueBlock = document.getElementById("fatigueBlock");
const fatigueModeTag = document.getElementById("fatigueModeTag");
const fatigueCapacityVal = document.getElementById("fatigueCapacityVal");
const fatigueStatusVal = document.getElementById("fatigueStatusVal");
const fatigueTimerVal = document.getElementById("fatigueTimerVal");
const fatigueCanvas = document.getElementById("fatigueCanvas");
const fatigueSpeedWrap = document.getElementById("fatigueSpeedWrap");
const fatigueResetBtn = document.getElementById("fatigueResetBtn");
const refusalPanel = document.getElementById("refusalPanel");
const refusalReason = document.getElementById("refusalReason");
const scorePanel = document.getElementById("scorePanel");
const scoreMeterFill = document.getElementById("scoreMeterFill");
const peakHeroNumEl = document.getElementById("peakHeroNum");
const riskBadgeEl = document.getElementById("riskBadge");
const riskBannerEl = document.getElementById("riskBanner");
const riskHeadlineEl = document.getElementById("riskHeadline");
const riskTriggersEl = document.getElementById("riskTriggers");
const handCountPill = document.getElementById("handCountPill");
const presencePill = document.getElementById("presencePill");
const latencyPill = document.getElementById("latencyPill");
const torqueValEl = document.getElementById("torqueVal");
const leverValEl = document.getElementById("leverVal");
const clampValEl = document.getElementById("clampVal");
const enduranceValEl = document.getElementById("enduranceVal");
const mvcList = document.getElementById("mvcList");
const dualTableWrap = document.getElementById("dualTableWrap");
const dualTableBody = document.getElementById("dualTableBody");
const contactBlock = document.getElementById("contactBlock");
const contactPitchBadge = document.getElementById("contactPitchBadge");
const contactChips = document.getElementById("contactChips");
const strainChips = document.getElementById("strainChips");
const adviceList = document.getElementById("adviceList");

const FINGER_CONTACT_NAMES = ["Thumb", "Index", "Middle", "Ring", "Pinky"];

let detSession = null;
let biomechSession = null;
let cachedDetBytes = null;
let cachedBioBytes = null;
let totalModelMb = 59.0;
let webgpuSupported = false;
let activeBackend = "wasm"; // "webgpu" | "wasm"
let isSwitchingBackend = false;

let currentSourceImg = null;
let lastAnnotatedCanvas = null;
let lastRawCanvas = null;
let cachedEvalState = null; // Stores CNN outputs so mass/CoM sliders re-solve instantaneously!
let pendingImg = null;
let pendingLiveStart = false;
let activeExampleFile = null;
let isMirrored = false;
let isEvaluating = false;
let isReady = false;

// Live Webcam real-time inference & 3CC-r dynamic fatigue state
let webcamStream = null;
let isLiveWebcam = false;
let liveRafId = null;
let liveFrameCanvas = null;
let emaFps = 0;
let lastReportDomTs = 0;
const liveFatigueModel = new ThreeCompartmentFatigueModel();
let liveFatigueLastTs = 0;
let liveFatigueSpeed = 1;
let liveFatigueHistory = []; // Array of { t, rc, mvc }

function formatPitchLabel(deg) {
  const d = Math.round(Number(deg));
  if (d <= -45) return `${d}° (Lying overhead)`;
  if (d < 0) return `${d}° (Overhead tilt)`;
  if (d <= 25) return `+${d}° (Desk flat)`;
  if (d <= 70) return `+${d}° (Seated)`;
  return `+${d}° (Upright)`;
}

function formatClock(sec) {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
}

function drawFatigueSparkline(points, maxSec, modeLabel) {
  if (!fatigueCanvas) return;
  const ctx = fatigueCanvas.getContext("2d");
  const w = fatigueCanvas.width;
  const h = fatigueCanvas.height;
  ctx.clearRect(0, 0, w, h);

  // Clean light editorial background + horizontal reference grid (100%, 75%, 50%, 25%)
  ctx.fillStyle = "#fafaf8";
  ctx.fillRect(0, 0, w, h);

  const padL = 30;
  const padR = 8;
  const padT = 8;
  const padB = 16;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  ctx.strokeStyle = "#e4e4de";
  ctx.lineWidth = 1;
  ctx.font = "500 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillStyle = "#76766f";
  for (const pct of [100, 75, 50, 25]) {
    const y = padT + plotH * (1 - pct / 100);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(w - padR, y);
    ctx.stroke();
    ctx.fillText(`${pct}%`, 2, y + 3);
  }

  // 15% Rohmert sustained reference line
  const y15 = padT + plotH * (1 - 0.15);
  ctx.save();
  ctx.strokeStyle = "rgba(180, 83, 9, 0.35)";
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(padL, y15);
  ctx.lineTo(w - padR, y15);
  ctx.stroke();
  ctx.restore();

  if (!points || points.length < 2) {
    ctx.fillStyle = "#76766f";
    ctx.fillText(modeLabel, padL + 8, padT + plotH * 0.5);
    return;
  }

  const tMin = points[0].t;
  const tSpan = Math.max(maxSec, points[points.length - 1].t - tMin, 1.0);
  const toX = (t) => padL + clamp((t - tMin) / tSpan, 0, 1) * plotW;
  const toY = (v) => padT + (1 - clamp(v, 0, 100) / 100) * plotH;

  // Target %MVC load dashed trace
  ctx.save();
  ctx.strokeStyle = "rgba(2, 132, 199, 0.65)";
  ctx.lineWidth = 1.4;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  points.forEach((pt, idx) => {
    const x = toX(pt.t);
    const y = toY(pt.mvc);
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.restore();

  // Remaining Capacity (% RC) filled area + solid curve
  const lastRc = points[points.length - 1].rc;
  const rcStroke = lastRc >= 85 ? "#15803d" : (lastRc >= 60 ? "#b45309" : "#b91c1c");
  const rcFill = lastRc >= 85 ? "rgba(21, 128, 61, 0.10)" : (lastRc >= 60 ? "rgba(180, 83, 9, 0.11)" : "rgba(185, 28, 28, 0.12)");

  ctx.beginPath();
  points.forEach((pt, idx) => {
    const x = toX(pt.t);
    const y = toY(pt.rc);
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.lineTo(toX(points[points.length - 1].t), padT + plotH);
  ctx.lineTo(toX(points[0].t), padT + plotH);
  ctx.closePath();
  ctx.fillStyle = rcFill;
  ctx.fill();

  ctx.beginPath();
  points.forEach((pt, idx) => {
    const x = toX(pt.t);
    const y = toY(pt.rc);
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = rcStroke;
  ctx.lineWidth = 2.0;
  ctx.stroke();

  // Legend & x-axis end label
  ctx.fillStyle = "#76766f";
  ctx.fillText("— Capacity %   --- Load %MVC", padL, h - 3);
  const endLbl = modeLabel;
  const tw = ctx.measureText(endLbl).width;
  ctx.fillText(endLbl, w - padR - tw, h - 3);
}

function renderStaticFatigueProjection(peakMvcPct) {
  const sim = new ThreeCompartmentFatigueModel();
  const totalSec = 300; // 5-minute projection
  const stepSec = 5;
  const pts = [{ t: 0, rc: 100.0, mvc: peakMvcPct }];
  let exhaustSec = null;
  for (let t = stepSec; t <= totalSec; t += stepSec) {
    const st = sim.step(peakMvcPct, stepSec);
    pts.push({ t, rc: st.remainingCapacityPct, mvc: peakMvcPct });
    if (exhaustSec === null && st.exhausted) exhaustSec = t;
  }
  const endRc = pts[pts.length - 1].rc;
  fatigueModeTag.textContent = "5-MIN PROJECTION";
  fatigueModeTag.className = "fatigue-mode-tag";
  fatigueSpeedWrap.classList.add("hidden");
  fatigueCapacityVal.textContent = `${endRc.toFixed(1)}% @ 5m`;
  fatigueTimerVal.textContent = "0–5 min";
  if (exhaustSec !== null) {
    fatigueStatusVal.textContent = `Exhaustion ~${formatEndurance(exhaustSec / 60.0)}`;
  } else if (peakMvcPct <= 13.5) {
    fatigueStatusVal.textContent = "Aerobic steady-state";
  } else {
    fatigueStatusVal.textContent = `−${(100 - endRc).toFixed(1)}% in 5 min`;
  }
  drawFatigueSparkline(pts, totalSec, "5 min");
}

function renderLiveFatigueState(currentMvcPct, handDetected) {
  const now = performance.now();
  if (liveFatigueLastTs === 0) liveFatigueLastTs = now;
  const dtReal = clamp((now - liveFatigueLastTs) / 1000.0, 0.0, 0.5);
  liveFatigueLastTs = now;

  const effMvc = handDetected ? currentMvcPct : 0.0;
  const st = liveFatigueModel.step(effMvc, dtReal * liveFatigueSpeed);
  liveFatigueHistory.push({ t: st.elapsedSec, rc: st.remainingCapacityPct, mvc: effMvc });
  // Keep rolling last 120 simulated seconds (at most 600 samples)
  while (liveFatigueHistory.length > 600 || (liveFatigueHistory.length > 2 && st.elapsedSec - liveFatigueHistory[0].t > 120)) {
    liveFatigueHistory.shift();
  }

  fatigueModeTag.textContent = liveFatigueSpeed > 1 ? `LIVE 3CC-r (${liveFatigueSpeed}×)` : "LIVE 3CC-r";
  fatigueModeTag.className = "fatigue-mode-tag live";
  fatigueSpeedWrap.classList.remove("hidden");
  fatigueCapacityVal.textContent = `${st.remainingCapacityPct.toFixed(1)}%`;
  fatigueTimerVal.textContent = formatClock(st.elapsedSec);
  if (st.exhausted) {
    fatigueStatusVal.textContent = "Exhausted (< load)";
  } else if (!handDetected || effMvc <= 1.5) {
    fatigueStatusVal.textContent = st.fatiguedPct > 0.5 ? "Recovering (30× rest)" : "Rested (100%)";
  } else if (effMvc <= 13.5) {
    fatigueStatusVal.textContent = "Sustaining OK";
  } else {
    fatigueStatusVal.textContent = "Fatiguing";
  }
  drawFatigueSparkline(liveFatigueHistory, Math.max(30, Math.min(120, st.elapsedSec)), formatClock(st.elapsedSec));
}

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

function mvcColor(mvc) {
  if (mvc < 8.0) return "#16a34a";
  if (mvc < 15.0) return "#65a30d";
  if (mvc < 26.0) return "#d97706";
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
  if (score >= 8.0) return { label: "Effortless (<8% MVC)", cls: "good", color: "#16a34a" };
  if (score >= 6.0) return { label: "Comfortable", cls: "ok", color: "#65a30d" };
  if (score >= 4.0) return { label: "Moderate fatigue (>15% MVC)", cls: "warn", color: "#d97706" };
  return { label: "High musculoskeletal load", cls: "bad", color: "#dc2626" };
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
    supportBonus = clamp((Math.hypot(dx, dy) - 0.06) / 0.16, 0.35, 1.0);
  }
  const rawCom = Math.max(s1.com_balance, s2.com_balance);
  const dualCom = clamp(rawCom + supportBonus * (9.5 - rawCom) * 0.78, rawCom, 9.6);
  const merged = {};
  for (const key of ["thumb", "finger_posture", "splay_synergy", "grip_arch"]) {
    merged[key] = round1(0.65 * (0.5 * (s1[key] + s2[key])) + 0.35 * Math.min(s1[key], s2[key]));
  }
  merged.com_balance = round1(dualCom);
  merged.overall = round1(
    combineOverallComfort(merged.thumb, merged.finger_posture, merged.splay_synergy, merged.grip_arch, merged.com_balance)
  );
  return merged;
}

function generateAdvice(mvc, mech, risk, sweep, massG) {
  const advice = [];

  if (sweep && sweep.discomfortOnsetG !== null && massG >= sweep.discomfortOnsetG) {
    const targetG = sweep.sustainedLimitG !== null ? sweep.sustainedLimitG : Math.max(60, sweep.discomfortOnsetG - 40);
    advice.push(
      `Current mass (${massG} g) exceeds this posture's discomfort threshold (≥${sweep.discomfortOnsetG} g). Reducing device weight toward ≤${targetG} g or shifting CoM closer to the palm brings peak load back inside the 15% MVC sustained-hold envelope.`
    );
  } else if (sweep && sweep.discomfortOnsetG !== null) {
    advice.push(
      `Mass margin: this grip remains below multi-factor discomfort up to ~${sweep.discomfortOnsetG} g (drag the Device mass bar or CoM shift slider to inspect the exact transition).`
    );
  }

  if (mech.tippingTorqueNm > 0.045) {
    advice.push(
      `Overturning torque is ${mech.tippingTorqueNm.toFixed(3)} N·m (${mech.leverArmMm.toFixed(1)} mm lever arm, ${mech.requiredGripForceN.toFixed(1)} N anti-slip clamp), driving wrist stabilizers (ECR/ECU/FCU) and extrinsic flexor effort. Move hand closer to CoM or lower top-heavy camera mass.`
    );
  }

  // Highlight whichever anatomical muscle groups cross Rohmert's 15% MVC sustained-hold limit
  const sortedGroups = MUSCLE_GROUP_META.map((g, i) => ({ label: g.label, val: mvc[i] || 0 }))
    .filter((g) => g.val > 15.0)
    .sort((a, b) => b.val - a.val);
  if (sortedGroups.length > 0) {
    const topStr = sortedGroups.slice(0, 2).map((g) => `${g.label} (${g.val.toFixed(1)}% MVC)`).join(" and ");
    advice.push(
      `Primary fatigue bottleneck: ${topStr} exceed Rohmert's 15% MVC sustained-endurance threshold (${formatEndurance(risk.enduranceMin)} estimated hold before localized fatigue).`
    );
  }

  if (mvc[5] > 18.0) {
    advice.push(
      "Elevated Pinky & Hypothenar load (ADM/FDM/ODM) indicates fifth-digit shelf compensation. Increase side-bezel friction or grip contour so weight does not rest on the pinky edge."
    );
  }

  if (advice.length === 0) {
    advice.push(
      "All 6 MyoHand muscle groups stay within the low-fatigue aerobic envelope (≤15% MVC) with minimal overturning torque and neutral joint alignment."
    );
  }
  return advice;
}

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
      // Private browsing fallback
    }
  }

  let lastErr = null;
  for (const url of urls) {
    try {
      setStatus("loading", `Downloading ${label}...`, basePct);
      const resp = await fetch(url, { credentials: "omit", referrerPolicy: "no-referrer" });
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
        if (total > 0) {
          const mb = (received / 1048576).toFixed(1);
          const totMb = (total / 1048576).toFixed(1);
          setStatus("loading", `Downloading ${label} (${mb} / ${totMb} MB)...`, basePct + Math.round((received / total) * spanPct));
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
          await cache.put(url, new Response(bytes.buffer.slice(0), { headers: { "Content-Type": "application/octet-stream" } }));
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

function updateHud({ backend = activeBackend, ms = null, fps = null, sizeMb = totalModelMb, state = null } = {}) {
  if (state === "loading") {
    hudBackendBtn.className = "hud-chip hud-backend loading";
    hudBackendText.textContent = "Loading...";
  } else if (state === "error") {
    hudBackendBtn.className = "hud-chip hud-backend error";
    hudBackendText.textContent = "Error";
  } else {
    const toggleCls = webgpuSupported ? " toggleable" : "";
    hudBackendBtn.className = `hud-chip hud-backend ${backend}${toggleCls}`;
    hudBackendText.textContent = backend === "webgpu" ? "WebGPU" : "WASM";
    hudBackendBtn.title = webgpuSupported
      ? `Running on ${backend.toUpperCase()} — click to switch to ${backend === "webgpu" ? "WASM" : "WebGPU"}`
      : "Running on WebAssembly SIMD (WebGPU adapter unavailable in this browser)";
  }
  if (ms !== null) {
    hudMs.textContent = `${Math.round(ms)} ms`;
  }
  if (fps !== null) {
    hudFps.textContent = `${fps >= 100 ? Math.round(fps) : fps.toFixed(1)} FPS`;
  }
  if (sizeMb) {
    hudSize.textContent = `${sizeMb.toFixed(1)} MB`;
  }
}

async function probeWebGpuAdapter() {
  if (!("gpu" in navigator) || !navigator.gpu) return false;
  try {
    const adapter = await navigator.gpu.requestAdapter();
    return Boolean(adapter);
  } catch {
    return false;
  }
}

async function createAndVerifySessions(targetEp) {
  const opts = { executionProviders: [targetEp], graphOptimizationLevel: "all" };
  const [sDet, sBio] = await Promise.all([
    ort.InferenceSession.create(cachedDetBytes, opts),
    ort.InferenceSession.create(cachedBioBytes, opts),
  ]);

  // 1-shot numerical sanity warmup (ensures WebGPU shaders compile & emit finite values before accepting)
  const zDet = new ort.Tensor("float32", new Float32Array(3 * DET_IMG_SIZE * DET_IMG_SIZE), [1, 3, DET_IMG_SIZE, DET_IMG_SIZE]);
  const zBio = new ort.Tensor("float32", new Float32Array(3 * POSE_IMG_SIZE * POSE_IMG_SIZE), [1, 3, POSE_IMG_SIZE, POSE_IMG_SIZE]);
  const rDet = await sDet.run({ [sDet.inputNames[0]]: zDet });
  const rBio = await sBio.run({ [sBio.inputNames[0]]: zBio });
  const d0 = rDet[sDet.outputNames[0]].data;
  const b0 = rBio[sBio.outputNames[0]].data;
  if (!Number.isFinite(d0[0]) || !Number.isFinite(b0[0])) {
    throw new Error(`Non-finite output detected on ${targetEp} warmup`);
  }
  return [sDet, sBio];
}

async function fallbackToWasm(reason) {
  if (activeBackend === "wasm" && detSession && biomechSession) return;
  console.warn("[YOHO] Falling back to WASM:", reason);
  const prevDet = detSession;
  const prevBio = biomechSession;
  const [sDet, sBio] = await createAndVerifySessions("wasm");
  detSession = sDet;
  biomechSession = sBio;
  activeBackend = "wasm";
  await Promise.allSettled([prevDet?.release?.(), prevBio?.release?.()]);
  updateHud({ backend: "wasm" });
}

async function initAllModels() {
  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
  ort.env.wasm.simd = true;
  ort.env.wasm.numThreads = 1; // Safe without COOP/COEP headers on static HF Spaces
  updateHud({ state: "loading" });

  // Purge stale v1.0 browser caches so returning visitors automatically receive v2.0 ONNX weights
  if ("caches" in window) {
    try {
      const keys = await caches.keys();
      await Promise.all(keys.filter((k) => k.startsWith("yoho-pure-onnx-") && k !== CACHE_NAME).map((k) => caches.delete(k)));
    } catch { /* ignore */ }
  }

  webgpuSupported = await probeWebGpuAdapter();
  cachedDetBytes = await fetchAssetWithCache(ASSET_URLS.det, "YOHO Detector ONNX (1/2)", 2, 28);
  cachedBioBytes = await fetchAssetWithCache(ASSET_URLS.biomech, "YOHO SimCC+MyoHand ONNX (2/2)", 30, 60);
  totalModelMb = (cachedDetBytes.byteLength + cachedBioBytes.byteLength) / 1048576;
  updateHud({ state: "loading", sizeMb: totalModelMb });

  if (webgpuSupported) {
    setStatus("loading", "Compiling Pure-ONNX WebGPU shaders...", 92);
    try {
      const [sDet, sBio] = await createAndVerifySessions("webgpu");
      detSession = sDet;
      biomechSession = sBio;
      activeBackend = "webgpu";
    } catch (err) {
      console.warn("[YOHO] WebGPU session init/warmup failed; switching cleanly to WASM:", err);
      webgpuSupported = false;
      setStatus("loading", "WebGPU unavailable for shaders; compiling WASM SIMD...", 95);
      const [sDet, sBio] = await createAndVerifySessions("wasm");
      detSession = sDet;
      biomechSession = sBio;
      activeBackend = "wasm";
    }
  } else {
    setStatus("loading", "Compiling Pure-ONNX WebAssembly SIMD sessions...", 92);
    const [sDet, sBio] = await createAndVerifySessions("wasm");
    detSession = sDet;
    biomechSession = sBio;
    activeBackend = "wasm";
  }

  isReady = true;
  const epLabel = activeBackend === "webgpu" ? "WebGPU" : "WASM SIMD";
  updateHud({ backend: activeBackend, sizeMb: totalModelMb });
  setStatus("ready", `Ready · ${epLabel} · 100% Pure ONNX (${totalModelMb.toFixed(1)} MB)`);

  if (pendingLiveStart) {
    pendingLiveStart = false;
    await startWebcam();
  } else if (pendingImg) {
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

function canvasToImageNetTensor(canvas, size) {
  const px = canvas.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, size, size).data;
  const plane = size * size;
  const chw = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    const p4 = i * 4;
    chw[i] = (px[p4] / 255 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
    chw[plane + i] = (px[p4 + 1] / 255 - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
    chw[2 * plane + i] = (px[p4 + 2] / 255 - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
  }
  return new ort.Tensor("float32", chw, [1, 3, size, size]);
}

function nmsBoxes(items, iouThresh, maxKeep) {
  const sorted = [...items].sort((a, b) => b.score - a.score);
  const keep = [];
  const suppressed = new Uint8Array(sorted.length);
  for (let i = 0; i < sorted.length && keep.length < maxKeep; i++) {
    if (suppressed[i]) continue;
    const bi = sorted[i].bbox;
    keep.push(sorted[i]);
    const areaI = Math.max(0, bi[2] - bi[0]) * Math.max(0, bi[3] - bi[1]);
    for (let j = i + 1; j < sorted.length; j++) {
      if (suppressed[j]) continue;
      const bj = sorted[j].bbox;
      const ix1 = Math.max(bi[0], bj[0]), iy1 = Math.max(bi[1], bj[1]);
      const ix2 = Math.min(bi[2], bj[2]), iy2 = Math.min(bi[3], bj[3]);
      const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
      const areaJ = Math.max(0, bj[2] - bj[0]) * Math.max(0, bj[3] - bj[1]);
      if (inter / (areaI + areaJ - inter + 1e-7) > iouThresh) suppressed[j] = 1;
    }
  }
  return keep;
}

async function runDetectorPass(srcCanvas) {
  const w = srcCanvas.width;
  const h = srcCanvas.height;
  const scale = Math.min(DET_IMG_SIZE / Math.max(w, 1), DET_IMG_SIZE / Math.max(h, 1));
  const nw = Math.max(1, Math.round(w * scale));
  const nh = Math.max(1, Math.round(h * scale));
  const padX = Math.floor((DET_IMG_SIZE - nw) / 2);
  const padY = Math.floor((DET_IMG_SIZE - nh) / 2);

  const lb = document.createElement("canvas");
  lb.width = DET_IMG_SIZE;
  lb.height = DET_IMG_SIZE;
  const lCtx = lb.getContext("2d", { willReadFrequently: true });
  lCtx.fillStyle = "rgb(114, 114, 114)";
  lCtx.fillRect(0, 0, DET_IMG_SIZE, DET_IMG_SIZE);
  lCtx.drawImage(srcCanvas, 0, 0, w, h, padX, padY, nw, nh);

  const tensor = canvasToImageNetTensor(lb, DET_IMG_SIZE);
  const outs = await detSession.run({ [detSession.inputNames[0]]: tensor });
  const outTensor = outs[detSession.outputNames[0]];
  const data = outTensor.data;
  const cols = outTensor.dims && outTensor.dims.length >= 3 ? outTensor.dims[2] : 6;
  const N = data.length / cols;
  const isDecoupled = cols >= 10;

  const candHands = [];
  const candDevs = [];
  for (let i = 0; i < N; i++) {
    const off = i * cols;
    const hs = isDecoupled ? data[off + 4] : data[off + 4];
    const ds = isDecoupled ? data[off + 9] : data[off + 5];
    if (hs < DET_HAND_THRESH && ds < DET_DEV_THRESH) continue;

    if (hs >= DET_HAND_THRESH) {
      const x1 = clamp((data[off] * DET_IMG_SIZE - padX) / scale, 0, w);
      const y1 = clamp((data[off + 1] * DET_IMG_SIZE - padY) / scale, 0, h);
      const x2 = clamp((data[off + 2] * DET_IMG_SIZE - padX) / scale, 0, w);
      const y2 = clamp((data[off + 3] * DET_IMG_SIZE - padY) / scale, 0, h);
      if (x2 - x1 >= 8 && y2 - y1 >= 8) {
        candHands.push({
          category: "hand",
          score: hs,
          bbox: [x1, y1, x2, y2],
          center: [0.5 * (x1 + x2), 0.5 * (y1 + y2)],
          size: [x2 - x1, y2 - y1],
        });
      }
    }
    if (ds >= DET_DEV_THRESH) {
      const dOff = isDecoupled ? off + 5 : off;
      const x1 = clamp((data[dOff] * DET_IMG_SIZE - padX) / scale, 0, w);
      const y1 = clamp((data[dOff + 1] * DET_IMG_SIZE - padY) / scale, 0, h);
      const x2 = clamp((data[dOff + 2] * DET_IMG_SIZE - padX) / scale, 0, w);
      const y2 = clamp((data[dOff + 3] * DET_IMG_SIZE - padY) / scale, 0, h);
      if (x2 - x1 >= 8 && y2 - y1 >= 8) {
        candDevs.push({
          category: "device",
          score: ds,
          bbox: [x1, y1, x2, y2],
          center: [0.5 * (x1 + x2), 0.5 * (y1 + y2)],
          size: [x2 - x1, y2 - y1],
        });
      }
    }
  }
  return {
    hands: nmsBoxes(candHands, 0.45, 2),
    devices: nmsBoxes(candDevs, 0.45, 3),
  };
}

async function detectHandsAndDevices(srcCanvas, { allowPadRetry = true } = {}) {
  const w = srcCanvas.width;
  const h = srcCanvas.height;
  let { hands, devices } = await runDetectorPass(srcCanvas);

  if (allowPadRetry && hands.length === 0) {
    const pad = Math.round(Math.max(w, h) * 0.35);
    const padded = makeReplicatePaddedCanvas(srcCanvas, pad, pad, pad, pad);
    const resPad = await runDetectorPass(padded);
    const remap = (arr, minSz) =>
      arr
        .map((d) => {
          const x1 = clamp(d.bbox[0] - pad, 0, w);
          const y1 = clamp(d.bbox[1] - pad, 0, h);
          const x2 = clamp(d.bbox[2] - pad, 0, w);
          const y2 = clamp(d.bbox[3] - pad, 0, h);
          return { ...d, bbox: [x1, y1, x2, y2], center: [0.5 * (x1 + x2), 0.5 * (y1 + y2)], size: [x2 - x1, y2 - y1] };
        })
        .filter((d) => d.size[0] >= minSz && d.size[1] >= minSz);

    const pHands = remap(resPad.hands, 16);
    if (pHands.length > 0) hands = pHands;
    if (devices.length === 0) devices = remap(resPad.devices, 18);
  }

  if (hands.length === 2) {
    const dist = Math.hypot(hands[0].center[0] - hands[1].center[0], hands[0].center[1] - hands[1].center[1]);
    const minSpan = Math.min(Math.max(...hands[0].size), Math.max(...hands[1].size));
    if (dist < 0.34 * minSpan) {
      hands = [hands[0].score >= hands[1].score ? hands[0] : hands[1]];
    }
  }
  hands.sort((a, b) => a.center[0] - b.center[0]);
  return { hands, devices };
}

/**
 * Exact mirror of Python extract_hand_context_crop (1.80x square crop with BORDER_REPLICATE).
 */
function extractHandContextCropCanvas(srcCanvas, handBbox, outSize = POSE_IMG_SIZE, expand = CROP_EXPAND) {
  const [x1, y1, x2, y2] = handBbox;
  const cx = 0.5 * (x1 + x2);
  const cy = 0.5 * (y1 + y2);
  const side = Math.max(x2 - x1, y2 - y1, 16.0) * expand;
  const half = 0.5 * side;
  const x0 = cx - half;
  const y0 = cy - half;

  const w = srcCanvas.width;
  const h = srcCanvas.height;
  const padL = Math.max(0, Math.ceil(-x0));
  const padT = Math.max(0, Math.ceil(-y0));
  const padR = Math.max(0, Math.ceil(x0 + side - w));
  const padB = Math.max(0, Math.ceil(y0 + side - h));

  const workCanvas = (padL > 0 || padT > 0 || padR > 0 || padB > 0)
    ? makeReplicatePaddedCanvas(srcCanvas, padL, padT, padR, padB)
    : srcCanvas;

  const outCanvas = document.createElement("canvas");
  outCanvas.width = outSize;
  outCanvas.height = outSize;
  const ctx = outCanvas.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "medium";
  ctx.drawImage(workCanvas, x0 + padL, y0 + padT, side, side, 0, 0, outSize, outSize);

  return { cropCanvas: outCanvas, meta: { cx, cy, side, x0, y0, outSize } };
}

async function runBiomechCrop(srcCanvas, handBbox, detScore) {
  const { cropCanvas, meta } = extractHandContextCropCanvas(srcCanvas, handBbox);
  const tensor = canvasToImageNetTensor(cropCanvas, POSE_IMG_SIZE);
  const outs = await biomechSession.run({ [biomechSession.inputNames[0]]: tensor });
  const names = biomechSession.outputNames;

  // Outputs: [scores (6), muscle_mvc (6), joint_strain (21), joints_2d (21,2), joints_3d (21,3), hand_meta (2)]
  // Optional v2.0 outputs: [finger_contact (5), gravity_pitch (2)]
  const scoresVis = Array.from(outs[names[0]].data);
  const mvcVis = Array.from(outs[names[1]].data);
  const strainVis = Array.from(outs[names[2]].data);
  const j2dRaw = outs[names[3]].data;
  const metaRaw = outs[names[5]].data;

  let fingerContact = null;
  let predictedPitchDeg = null;
  const hasV2 = names.length >= 8 && (names.includes("finger_contact") || names.includes("gravity_pitch"));
  if (hasV2) {
    const fcName = names.includes("finger_contact") ? "finger_contact" : names[6];
    const gpName = names.includes("gravity_pitch") ? "gravity_pitch" : names[7];
    fingerContact = Array.from(outs[fcName].data).slice(0, 5).map((v) => clamp(Number(v) || 0, 0, 1));
    const gpRaw = outs[gpName].data;
    predictedPitchDeg = clamp((Math.atan2(Number(gpRaw[0]), Number(gpRaw[1])) * 180.0) / Math.PI, -75.0, 90.0);
  }

  const uvOrig = [];
  for (let i = 0; i < 21; i++) {
    uvOrig.push([
      meta.x0 + j2dRaw[i * 2] * meta.side,
      meta.y0 + j2dRaw[i * 2 + 1] * meta.side,
    ]);
  }

  return {
    box: handBbox.map((v) => Math.round(v)),
    detScore,
    scoresVis,
    mvcVis,
    strainVis,
    uvOrig,
    fingerContact,
    predictedPitchDeg,
    handPresence: Number(metaRaw[0]),
    isRightProb: Number(metaRaw[1]),
    anatomical_hand: Number(metaRaw[1]) >= 0.5 ? "right" : "left",
  };
}

function matchDeviceGeometry(uvOrig, devices) {
  if (!devices || devices.length === 0) return null;
  const palmIds = [0, 5, 9, 13, 17];
  let gx = 0, gy = 0;
  for (const idx of palmIds) {
    gx += uvOrig[idx][0];
    gy += uvOrig[idx][1];
  }
  gx /= palmIds.length;
  gy /= palmIds.length;

  const xs = uvOrig.map((p) => p[0]);
  const ys = uvOrig.map((p) => p[1]);
  const handSpan = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys), 24.0);

  let bestDev = null;
  let bestDist = Infinity;
  for (const dev of devices) {
    const [x1, y1, x2, y2] = dev.bbox;
    const dw = Math.max(1, x2 - x1), dh = Math.max(1, y2 - y1);
    const dxOut = Math.max(x1 - gx, 0, gx - x2);
    const dyOut = Math.max(y1 - gy, 0, gy - y2);
    const dBox = Math.hypot(dxOut, dyOut);
    if (dBox <= 0.50 * Math.max(dw, dh) && dBox < bestDist) {
      bestDist = dBox;
      bestDev = dev;
    }
  }
  if (!bestDev) return null;

  const [x1, y1, x2, y2] = bestDev.bbox;
  const dw = Math.max(1, x2 - x1), dh = Math.max(1, y2 - y1);
  const pcx = 0.5 * (x1 + x2), pcy = 0.5 * (y1 + y2);

  let isLandscape, overhangRatio, widthRatio, aspectRatio;
  if (dw > dh * 1.15) {
    const latOh = Math.abs(pcx - gx) / dw;
    const vertOh = (gy - pcy) / dh;
    if (latOh >= Math.abs(vertOh) * 0.72) {
      isLandscape = true;
      overhangRatio = latOh;
      widthRatio = clamp((dh / handSpan) * 0.80, 0.62, 1.35);
      aspectRatio = clamp(dw / dh, 1.25, 2.50);
    } else {
      isLandscape = false;
      overhangRatio = vertOh * 0.85;
      widthRatio = clamp(Math.max(1.08, (dw / handSpan) * 0.65), 0.85, 1.55);
      aspectRatio = clamp(dw / dh, 1.25, 2.50);
    }
  } else {
    isLandscape = false;
    overhangRatio = (gy - pcy) / dh;
    widthRatio = clamp((dw / handSpan) * 0.78, 0.68, 1.38);
    aspectRatio = clamp(dh / dw, 1.25, 2.50);
  }
  return { device: bestDev, pcx, pcy, dw, dh, gx, gy, isLandscape, overhangRatio, widthRatio, aspectRatio };
}

function evaluateStateAtMass(srcCanvas, rawHands, devices, massG, comShiftRatio, pitchDeg = DEFAULT_PITCH_DEG) {
  const w = srcCanvas.width;
  const h = srcCanvas.height;

  let bilat = 0.0;
  if (rawHands.length === 2) {
    const dx = Math.abs(rawHands[0].uvOrig[9][0] - rawHands[1].uvOrig[9][0]) / Math.max(w, 1);
    const dy = Math.abs(rawHands[0].uvOrig[9][1] - rawHands[1].uvOrig[9][1]) / Math.max(h, 1);
    bilat = clamp((Math.hypot(dx, dy) - 0.06) / 0.16, 0.35, 1.0);
  }

  let comOverlay = null;
  const solvedHands = rawHands.map((rh) => {
    const geom = matchDeviceGeometry(rh.uvOrig, devices);
    let mech, refMech;
    if (geom) {
      mech = solveDeviceComMechanics({
        overhangRatio: geom.overhangRatio,
        widthRatio: geom.widthRatio,
        isLandscape: geom.isLandscape,
        massG,
        comShiftRatio,
        aspectRatio: geom.aspectRatio,
        bilateralSupport: bilat,
        pitchDeg,
        fingerContact: rh.fingerContact || null,
      });
      refMech = solveDeviceComMechanics({
        overhangRatio: geom.overhangRatio,
        widthRatio: geom.widthRatio,
        isLandscape: geom.isLandscape,
        massG: DEFAULT_DEVICE_MASS_G,
        comShiftRatio: 0.0,
        aspectRatio: geom.aspectRatio,
        bilateralSupport: bilat,
        pitchDeg: DEFAULT_PITCH_DEG,
        fingerContact: rh.fingerContact || null,
      });
      if (rawHands.length === 1) {
        const shiftX = geom.isLandscape ? comShiftRatio * geom.dw : 0;
        const shiftY = geom.isLandscape ? 0 : -comShiftRatio * geom.dh;
        comOverlay = {
          device: geom.device,
          drawLever: true,
          deviceCenter: [geom.pcx + shiftX, geom.pcy + shiftY],
          palmCenter: [geom.gx, geom.gy],
        };
      }
    } else {
      // Bare hand / no detected handheld device: zero ghost external gravity load (matches Python src/app.py & training prior)
      const zeroGroups = [0, 0, 0, 0, 0, 0];
      mech = {
        comBalance: 10.0,
        tippingTorqueNm: 0.0,
        leverArmMm: 0.0,
        requiredGripForceN: 0.0,
        deviceGroupMvc: zeroGroups,
        devicePeakMvcPct: 0.0,
      };
      refMech = mech;
    }

    // Separate baseline postural recruitment from mass-dependent MyoHand 39-muscle recruitment
    const postureMvc = rh.mvcVis.map((v, i) => Math.max(0.0, v - 0.85 * refMech.deviceGroupMvc[i]));
    const mvc = MUSCLE_GROUP_META.map((_, i) =>
      round1(clamp(0.55 * postureMvc[i] + 0.95 * mech.deviceGroupMvc[i], 0.0, 100.0))
    );
    const peakMvcPct = round1(Math.max(mech.devicePeakMvcPct, ...mvc));

    const strain = rh.strainVis.slice();
    const torqueStrain = clamp(mech.tippingTorqueNm / 0.11, 0, 1);
    strain[0] = Math.max(strain[0], 0.85 * torqueStrain);
    strain[17] = Math.max(strain[17], 0.75 * torqueStrain);
    strain[20] = Math.max(strain[20], 0.70 * torqueStrain);
    if (pitchDeg < 0 && mech.requiredGripForceN > 2.0) {
      const antiDropStrain = clamp((mech.requiredGripForceN - 2.0) / 8.5, 0, 1);
      strain[3] = Math.max(strain[3], 0.78 * antiDropStrain);
      strain[4] = Math.max(strain[4], 0.82 * antiDropStrain);
      strain[6] = Math.max(strain[6], 0.72 * antiDropStrain);
      strain[10] = Math.max(strain[10], 0.70 * antiDropStrain);
    }
    const maxJointStrain = Math.max(...strain);

    const risk = assessDiscomfortRisk({
      peakMvcPct,
      tippingTorqueNm: mech.tippingTorqueNm,
      requiredGripForceN: mech.requiredGripForceN,
      maxJointStrain,
      groupMvc: mvc,
    });

    const indexed = strain.map((v, i) => ({ name: JOINT_NAMES[i], val: v })).sort((a, b) => b.val - a.val);
    return {
      ...rh,
      mvc,
      mechanics: { ...mech, peakMvcPct },
      risk,
      maxJointStrain,
      joint_strain: strain,
      joints_2d_orig: rh.uvOrig,
      top3: indexed.slice(0, 3),
    };
  });

  if (solvedHands.length === 2 && devices.length > 0) {
    comOverlay = { device: devices[0], drawLever: false };
  }

  if (solvedHands.length === 1) {
    const sh = solvedHands[0];
    return {
      solvedHands,
      comOverlay,
      mvc: sh.mvc,
      mechanics: sh.mechanics,
      risk: sh.risk,
      top3: sh.top3,
      comSource: `${massG}g · ${comOverlay ? "Device CoM" : "MyoHand QP"}`,
    };
  }

  const mergedMvc = MUSCLE_GROUP_META.map((_, i) => round1(Math.max(solvedHands[0].mvc[i], solvedHands[1].mvc[i])));
  const mergedMech = {
    tippingTorqueNm: Math.max(solvedHands[0].mechanics.tippingTorqueNm, solvedHands[1].mechanics.tippingTorqueNm),
    leverArmMm: Math.max(solvedHands[0].mechanics.leverArmMm, solvedHands[1].mechanics.leverArmMm),
    requiredGripForceN: solvedHands[0].mechanics.requiredGripForceN + solvedHands[1].mechanics.requiredGripForceN,
    peakMvcPct: round1(Math.max(solvedHands[0].mechanics.peakMvcPct, solvedHands[1].mechanics.peakMvcPct)),
  };
  const maxJoint = Math.max(solvedHands[0].maxJointStrain, solvedHands[1].maxJointStrain);
  const mergedRisk = assessDiscomfortRisk({
    peakMvcPct: mergedMech.peakMvcPct,
    tippingTorqueNm: mergedMech.tippingTorqueNm,
    requiredGripForceN: mergedMech.requiredGripForceN,
    maxJointStrain: maxJoint,
    groupMvc: mergedMvc,
  });

  const allJoints = [];
  for (const sh of solvedHands) {
    const pref = sh.anatomical_hand === "left" ? "L:" : "R:";
    for (let i = 0; i < 21; i++) allJoints.push({ name: `${pref}${JOINT_NAMES[i]}`, val: sh.joint_strain[i] });
  }
  allJoints.sort((a, b) => b.val - a.val);

  return {
    solvedHands,
    comOverlay,
    mvc: mergedMvc,
    mechanics: mergedMech,
    risk: mergedRisk,
    top3: allJoints.slice(0, 3),
    comSource: `${massG}g · Bilateral CoM`,
  };
}

function updateMassThresholdBar(sweep, currentMassG, currentRisk) {
  const { minMassG, maxMassG, sustainedLimitG, discomfortOnsetG } = sweep;
  const span = maxMassG - minMassG;
  const pct = (g) => clamp(((g - minMassG) / span) * 100, 0, 100);

  const gEnd = sustainedLimitG === null ? 0 : pct(sustainedLimitG);
  const aEnd = discomfortOnsetG === null ? 100 : Math.max(gEnd, pct(discomfortOnsetG));

  massZoneTrack.style.background = `linear-gradient(to right, #22c55e 0%, #22c55e ${gEnd.toFixed(1)}%, #f59e0b ${gEnd.toFixed(1)}%, #f59e0b ${aEnd.toFixed(1)}%, #ef4444 ${aEnd.toFixed(1)}%, #ef4444 100%)`;

  massVal.textContent = `${currentMassG} g`;
  massVal.className = `phys-val mass-badge ${currentRisk.cls}`;

  const safeStr = sustainedLimitG === null
    ? "Posture already >15% MVC at 60 g"
    : (sustainedLimitG >= maxMassG ? "Safe across 60–650 g" : `Sustained safe ≤ ${sustainedLimitG} g`);
  const discStr = discomfortOnsetG === null
    ? "No discomfort up to 650 g"
    : (discomfortOnsetG <= minMassG ? "Discomfort risk from 60 g+" : `Discomfort onset ≥ ${discomfortOnsetG} g`);
  massBudgetSummary.textContent = `${safeStr} · ${discStr}`;

  massPresets.querySelectorAll(".preset-chip").forEach((btn) => {
    btn.classList.toggle("active", Number(btn.dataset.mass) === Number(currentMassG));
  });
}

/**
 * Re-solve Newtonian device torque + 39-muscle MyoHand %MVC + mass discomfort bar at 60 FPS!
 */
function solveAndRenderFromState() {
  if (!cachedEvalState) return;
  const { srcCanvas, rawHands, devices, elapsedMs } = cachedEvalState;
  const massG = Number(massSlider.value || DEFAULT_DEVICE_MASS_G);
  const comShiftPct = Number(comSlider.value || 0);
  const comShiftRatio = comShiftPct / 100.0;
  const pitchDeg = Number(pitchSlider.value ?? DEFAULT_PITCH_DEG);

  if (rawHands.length === 0) {
    const comOverlay = devices.length > 0 ? { device: devices[0], drawLever: false, occluded: false } : null;
    drawOverlay(srcCanvas, [], comOverlay, false);
    massZoneTrack.style.background = "#e5e5e0";
    massBudgetSummary.textContent = "Upload a valid hand grasp to compute mass budget";
    massVal.textContent = `${massG} g`;
    massVal.className = "phys-val mass-badge";
    if (isLiveWebcam) {
      renderLiveFatigueState(0.0, false);
    }
    const reason = devices.length > 0
      ? "Standalone handheld device detected without a visible supporting human hand."
      : "No hand or handheld device detected. Please upload a photo showing one or both hands holding a device.";
    renderReport({ valid: false, statusText: reason, elapsedMs });
    return;
  }

  // Cache 60-point mass sweep per (CoM shift, pitch angle) so dragging mass stays < 0.3 ms (120+ FPS)!
  if (!cachedEvalState.sweepCache) cachedEvalState.sweepCache = new Map();
  const sweepKey = `${comShiftPct}|${pitchDeg}`;
  let sweep = cachedEvalState.sweepCache.get(sweepKey);
  if (!sweep) {
    sweep = sweepMassThresholds(
      (m) => evaluateStateAtMass(srcCanvas, rawHands, devices, m, comShiftRatio, pitchDeg).risk,
      60, 650, 10
    );
    cachedEvalState.sweepCache.set(sweepKey, sweep);
  }
  const cur = evaluateStateAtMass(srcCanvas, rawHands, devices, massG, comShiftRatio, pitchDeg);
  updateMassThresholdBar(sweep, massG, cur.risk);
  drawOverlay(srcCanvas, cur.solvedHands, cur.comOverlay, true, pitchDeg);

  if (isLiveWebcam) {
    renderLiveFatigueState(cur.mechanics.peakMvcPct, true);
  } else {
    renderStaticFatigueProjection(cur.mechanics.peakMvcPct);
  }

  const pitchTag = pitchDeg >= 0 ? `+${pitchDeg}°` : `${pitchDeg}°`;
  const statusText = cur.solvedHands.length === 2
    ? `Dual-hand Pure-ONNX SimCC (42 joints, bilateral MyoHand QP, ${massG}g, ${pitchTag})`
    : `Pure-ONNX SimCC (${cur.solvedHands[0].anatomical_hand} hand, det=${cur.solvedHands[0].detScore.toFixed(2)}, pres=${cur.solvedHands[0].handPresence.toFixed(2)}) · τ=${cur.mechanics.tippingTorqueNm.toFixed(3)} N·m (${massG}g, ${pitchTag})`;

  renderReport({
    valid: true,
    numHands: cur.solvedHands.length,
    skeletonVisible: true,
    comSource: cur.comSource,
    mvc: cur.mvc,
    mechanics: cur.mechanics,
    risk: cur.risk,
    sweep,
    massG,
    hands: cur.solvedHands,
    top3: cur.top3,
    statusText,
    elapsedMs,
  });
}

function drawDeviceCom(ctx, comOverlay, scale) {
  const [dx1, dy1, dx2, dy2] = comOverlay.device.bbox;
  ctx.save();
  ctx.strokeStyle = "#0284c7";
  ctx.lineWidth = Math.max(1.6, 2.1 * scale);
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

function drawPitchCanvasHud(ctx, w, h, pitchDeg, scale) {
  const s = clamp(scale, 0.85, 1.55);
  const pad = Math.round(10 * s);
  const bw = Math.round(126 * s);
  const bh = Math.round(44 * s);
  const x0 = pad;
  const y0 = Math.max(pad, h - bh - pad);

  ctx.save();
  ctx.fillStyle = "rgba(15, 23, 42, 0.82)";
  if (ctx.roundRect) {
    ctx.beginPath();
    ctx.roundRect(x0, y0, bw, bh, 7 * s);
    ctx.fill();
  } else {
    ctx.fillRect(x0, y0, bw, bh);
  }
  ctx.strokeStyle = pitchDeg < 0 ? "rgba(248, 113, 113, 0.65)" : "rgba(56, 189, 248, 0.45)";
  ctx.lineWidth = Math.max(1, 1.1 * s);
  ctx.stroke();

  // Mini side-view rotating phone (cyan = screen face)
  const cx = x0 + 22 * s;
  const cy = y0 + 22 * s;
  const rotDeg = pitchDeg >= 0 ? -pitchDeg : -(180 + pitchDeg);
  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate((rotDeg * Math.PI) / 180);
  ctx.fillStyle = "#e2e8f0";
  ctx.fillRect(-10 * s, -2.2 * s, 20 * s, 4.4 * s);
  ctx.fillStyle = "#38bdf8";
  ctx.fillRect(-8.5 * s, -2.6 * s, 17 * s, 1.8 * s);
  ctx.restore();

  // Mini downward gravity arrow g
  const gx = x0 + 42 * s;
  const gy1 = y0 + 10 * s;
  const gy2 = y0 + 33 * s;
  ctx.strokeStyle = pitchDeg < 0 ? "#f87171" : "#94a3b8";
  ctx.lineWidth = Math.max(1.2, 1.4 * s);
  ctx.beginPath();
  ctx.moveTo(gx, gy1);
  ctx.lineTo(gx, gy2);
  ctx.moveTo(gx - 2.6 * s, gy2 - 3.2 * s);
  ctx.lineTo(gx, gy2);
  ctx.lineTo(gx + 2.6 * s, gy2 - 3.2 * s);
  ctx.stroke();

  // Text readout
  const signStr = pitchDeg > 0 ? `+${pitchDeg}°` : `${pitchDeg}°`;
  const subTxt = pitchDeg < 0 ? "Face-down" : (pitchDeg >= 78 ? "Upright" : (pitchDeg <= 28 ? "Palm tray" : "Seated"));
  ctx.fillStyle = "#ffffff";
  ctx.font = `700 ${Math.round(11.5 * s)}px ui-monospace, monospace`;
  ctx.fillText(`TILT ${signStr}`, x0 + 50 * s, y0 + 19 * s);
  ctx.fillStyle = pitchDeg < 0 ? "#fca5a5" : "#93c5fd";
  ctx.font = `600 ${Math.round(10 * s)}px Inter, ui-sans-serif, sans-serif`;
  ctx.fillText(subTxt, x0 + 50 * s, y0 + 33 * s);
  ctx.restore();
}

function drawOverlay(srcCanvas, handResults, comOverlay, skeletonVisible, pitchDeg = DEFAULT_PITCH_DEG) {
  const w = srcCanvas.width;
  const h = srcCanvas.height;

  lastRawCanvas = document.createElement("canvas");
  lastRawCanvas.width = w;
  lastRawCanvas.height = h;
  lastRawCanvas.getContext("2d").drawImage(srcCanvas, 0, 0);

  overlayCanvas.width = w;
  overlayCanvas.height = h;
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

        const tag = `${hr.anatomical_hand.toUpperCase()} · ${Math.round(hr.mechanics.peakMvcPct)}% MVC`;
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
    drawPitchCanvasHud(ctx, w, h, pitchDeg, scale);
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
  compareBtn.disabled = !result.valid || isLiveWebcam;
  saveBtn.disabled = false;

  if (!result.valid) {
    refusalPanel.classList.remove("hidden");
    scorePanel.classList.add("hidden");
    refusalReason.textContent = result.statusText;
    return;
  }

  refusalPanel.classList.add("hidden");
  scorePanel.classList.remove("hidden");

  const m = result.mechanics;
  const risk = result.risk;
  peakHeroNumEl.textContent = m.peakMvcPct.toFixed(1);
  riskBadgeEl.textContent = risk.badge;
  riskBadgeEl.className = `level-tag ${risk.cls}`;
  // Hero meter spans 0..60% MVC so the 15% Rohmert dashed line sits cleanly at 25% width
  scoreMeterFill.style.width = `${clamp((m.peakMvcPct / 60.0) * 100, 2, 100)}%`;
  scoreMeterFill.style.backgroundColor = risk.color;

  riskBannerEl.className = `risk-banner ${risk.level}`;
  riskHeadlineEl.textContent = risk.headline;
  if (risk.triggers.length > 0) {
    riskTriggersEl.classList.remove("hidden");
    riskTriggersEl.innerHTML = risk.triggers.map((t) => `<li>${t}</li>`).join("");
  } else {
    riskTriggersEl.classList.add("hidden");
    riskTriggersEl.innerHTML = "";
  }

  handCountPill.textContent = result.numHands === 2 ? "2 hands · 42 SimCC joints" : "1 hand · 21 SimCC joints";
  presencePill.textContent = result.comSource;
  latencyPill.textContent = `${result.elapsedMs} ms (${activeBackend === "webgpu" ? "WebGPU" : "WASM"})`;

  torqueValEl.textContent = `${m.tippingTorqueNm.toFixed(3)} N·m`;
  leverValEl.textContent = `${m.leverArmMm.toFixed(1)} mm`;
  clampValEl.textContent = `${m.requiredGripForceN.toFixed(2)} N`;
  enduranceValEl.textContent = formatEndurance(risk.enduranceMin);

  // 6 Muscle Groups (%MVC) on a 0..50% visual bar scale -> 15% Rohmert line sits at 30%
  mvcList.innerHTML = MUSCLE_GROUP_META.map((g, i) => {
    const val = result.mvc[i] || 0;
    const col = mvcColor(val);
    return `
      <div class="sub-item">
        <div class="sub-head">
          <span class="sub-name">${g.label}</span>
          <span class="sub-val" style="color:${col}">${val.toFixed(1)}%</span>
        </div>
        <div class="bar-bg">
          <div class="bar-fg" style="width:${clamp((val / 50.0) * 100, 2, 100)}%;background:${col}"></div>
          <span class="rohmert-tick" style="left: 30%;" title="15% MVC Rohmert sustained limit"></span>
        </div>
      </div>`;
  }).join("");

  if (result.numHands === 2 && result.hands.length === 2) {
    dualTableWrap.classList.remove("hidden");
    const [h0, h1] = result.hands;
    const rows = [
      {
        label: "Peak Muscle Load",
        l: `${h0.mechanics.peakMvcPct.toFixed(1)}%`,
        r: `${h1.mechanics.peakMvcPct.toFixed(1)}%`,
        c: `${m.peakMvcPct.toFixed(1)}%`,
      },
      {
        label: "Tipping Torque",
        l: `${h0.mechanics.tippingTorqueNm.toFixed(3)} N·m`,
        r: `${h1.mechanics.tippingTorqueNm.toFixed(3)} N·m`,
        c: `${m.tippingTorqueNm.toFixed(3)} N·m`,
      },
      ...MUSCLE_GROUP_META.map((g, idx) => ({
        label: g.label.split(" (")[0],
        l: `${(h0.mvc[idx] || 0).toFixed(1)}%`,
        r: `${(h1.mvc[idx] || 0).toFixed(1)}%`,
        c: `${(result.mvc[idx] || 0).toFixed(1)}%`,
      })),
    ];
    dualTableBody.innerHTML = rows.map(({ label, l, r, c }) => `
      <tr>
        <td>${label}</td>
        <td>${l}</td>
        <td>${r}</td>
        <td><strong>${c}</strong></td>
      </tr>`).join("");
  } else {
    dualTableWrap.classList.add("hidden");
  }

  if (contactBlock && contactChips) {
    const contactHand = (result.hands || []).find((h) => Array.isArray(h.fingerContact) && h.fingerContact.length === 5);
    if (contactHand) {
      contactBlock.classList.remove("hidden");
      if (contactPitchBadge) {
        const pd = contactHand.predictedPitchDeg;
        contactPitchBadge.textContent = Number.isFinite(pd)
          ? `Auto 3D pitch: ${pd >= 0 ? "+" : ""}${Math.round(pd)}°`
          : "v2.0 contact";
      }
      contactChips.innerHTML = contactHand.fingerContact.map((prob, idx) => {
        const pct = Math.round(clamp(prob, 0, 1) * 100);
        const cls = prob >= 0.55 ? "contact-on" : "contact-off";
        return `<li class="chip ${cls}">${FINGER_CONTACT_NAMES[idx]} &middot; ${pct}%</li>`;
      }).join("");
    } else {
      contactBlock.classList.add("hidden");
      contactChips.innerHTML = "";
    }
  }

  strainChips.innerHTML = result.top3.map(({ name, val }) => {
    const cls = val >= 0.58 ? "high" : val <= 0.28 ? "low" : "mid";
    return `<span class="chip ${cls}">${name.replace(/_/g, " ")} &middot; ${Math.round(val * 100)}%</span>`;
  }).join("");

  adviceList.innerHTML = generateAdvice(result.mvc, m, risk, result.sweep, result.massG).map((line) => `<li>${line}</li>`).join("");
}

function submitImage(imgEl, exampleFile = null) {
  stopWebcam();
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

async function inferCanvasPipeline(srcCanvas, { allowPadRetry = true } = {}) {
  const t0 = performance.now();
  const { hands: detHands, devices } = await detectHandsAndDevices(srcCanvas, { allowPadRetry });

  const verifiedHands = [];
  for (const dh of detHands) {
    const cand = await runBiomechCrop(srcCanvas, dh.bbox, dh.score);
    if (cand.handPresence >= STAGE2_PRESENCE_THRESH && (dh.score * cand.handPresence) >= 0.20) {
      verifiedHands.push(cand);
    }
  }
  if (verifiedHands.length === 2 && verifiedHands[0].anatomical_hand === verifiedHands[1].anatomical_hand) {
    verifiedHands[0].anatomical_hand = "left";
    verifiedHands[1].anatomical_hand = "right";
  }

  const elapsedMs = Math.max(1, Math.round(performance.now() - t0));
  return { rawHands: verifiedHands, devices, elapsedMs };
}

async function runEvaluation(imgEl) {
  if (!isReady || isEvaluating) return;
  isEvaluating = true;
  currentSourceImg = imgEl;
  if (!workspaceView.classList.contains("hidden")) {
    detectStrip.textContent = `Solving Pure-ONNX (${activeBackend.toUpperCase()}) & MyoHand equilibrium...`;
  } else {
    landingEvalCover.classList.remove("hidden");
  }

  try {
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

    let res;
    try {
      res = await inferCanvasPipeline(srcCanvas, { allowPadRetry: true });
    } catch (gpuErr) {
      if (activeBackend === "webgpu") {
        await fallbackToWasm(gpuErr);
        res = await inferCanvasPipeline(srcCanvas, { allowPadRetry: true });
      } else {
        throw gpuErr;
      }
    }

    const instFps = 1000.0 / Math.max(res.elapsedMs, 1);
    updateHud({ ms: res.elapsedMs, fps: instFps });
    // Auto-initialize 3D viewing pitch from YOHO v2.0 gravity pitch head when available
    const v2Pitches = res.rawHands.map((h) => h.predictedPitchDeg).filter((v) => Number.isFinite(v));
    if (v2Pitches.length > 0) {
      const avgPitch = v2Pitches.reduce((a, b) => a + b, 0) / v2Pitches.length;
      const snappedPitch = clamp(Math.round(avgPitch / 5) * 5, -75, 90);
      pitchSlider.value = String(snappedPitch);
      syncPitchPresetStyles(snappedPitch);
    }
    cachedEvalState = { srcCanvas, rawHands: res.rawHands, devices: res.devices, occludedHand: null, elapsedMs: res.elapsedMs };
    solveAndRenderFromState();
  } catch (err) {
    console.error("[YOHO] Inference error:", err);
    landingEvalCover.classList.add("hidden");
    detectStrip.textContent = `Error: ${err.message || err}`;
  } finally {
    isEvaluating = false;
  }
}

function stopWebcam() {
  isLiveWebcam = false;
  if (liveRafId !== null) {
    cancelAnimationFrame(liveRafId);
    liveRafId = null;
  }
  if (webcamStream) {
    webcamStream.getTracks().forEach((t) => t.stop());
    webcamStream = null;
  }
  webcamVideo.srcObject = null;
  liveCamBtn.classList.remove("live-active");
  liveCamBtn.setAttribute("aria-pressed", "false");
  liveCamBtnText.textContent = "Live webcam";
  liveBadge.classList.add("hidden");
  compareBtn.disabled = !(lastRawCanvas && cachedEvalState && cachedEvalState.rawHands && cachedEvalState.rawHands.length > 0);
}

async function startWebcam() {
  if (!isReady) {
    pendingLiveStart = true;
    landingEvalCover.classList.remove("hidden");
    return;
  }
  if (isLiveWebcam) {
    stopWebcam();
    return;
  }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    detectStrip.textContent = "Live webcam is not supported in this browser; please upload or take a photo.";
    return;
  }

  try {
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment", width: { ideal: 960 }, height: { ideal: 720 } },
        audio: false,
      });
    } catch {
      stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    }

    webcamStream = stream;
    webcamVideo.srcObject = stream;
    await webcamVideo.play();

    // Auto-mirror front-facing laptop/selfie webcams unless user explicitly toggled
    const trackSettings = stream.getVideoTracks()[0]?.getSettings?.() || {};
    if (trackSettings.facingMode === "user" || !trackSettings.facingMode) {
      isMirrored = true;
      mirrorBtn.setAttribute("aria-pressed", "true");
    }

    isLiveWebcam = true;
    currentSourceImg = null;
    activeExampleFile = null;
    syncActiveExampleStyles();
    emaFps = 0;
    lastReportDomTs = 0;
    liveFatigueModel.reset();
    liveFatigueLastTs = performance.now();
    liveFatigueHistory = [{ t: 0, rc: 100.0, mvc: 0.0 }];

    landingView.classList.add("hidden");
    workspaceView.classList.remove("hidden");
    landingEvalCover.classList.add("hidden");
    liveCamBtn.classList.add("live-active");
    liveCamBtn.setAttribute("aria-pressed", "true");
    liveCamBtnText.textContent = "Stop webcam";
    liveBadge.classList.remove("hidden");
    compareBtn.disabled = true;

    const tick = async () => {
      if (!isLiveWebcam) return;
      if (!isEvaluating && webcamVideo.readyState >= 2 && webcamVideo.videoWidth > 0) {
        isEvaluating = true;
        try {
          const vw = webcamVideo.videoWidth;
          const vh = webcamVideo.videoHeight;
          const scaleDown = Math.min(1.0, 768 / Math.max(vw, vh));
          const cw = Math.max(1, Math.round(vw * scaleDown));
          const ch = Math.max(1, Math.round(vh * scaleDown));

          if (!liveFrameCanvas || liveFrameCanvas.width !== cw || liveFrameCanvas.height !== ch) {
            liveFrameCanvas = document.createElement("canvas");
            liveFrameCanvas.width = cw;
            liveFrameCanvas.height = ch;
          }
          const fCtx = liveFrameCanvas.getContext("2d", { willReadFrequently: true });
          fCtx.save();
          if (isMirrored) {
            fCtx.translate(cw, 0);
            fCtx.scale(-1, 1);
          }
          fCtx.drawImage(webcamVideo, 0, 0, cw, ch);
          fCtx.restore();

          let res;
          try {
            res = await inferCanvasPipeline(liveFrameCanvas, { allowPadRetry: false });
          } catch (gpuErr) {
            if (activeBackend === "webgpu") {
              await fallbackToWasm(gpuErr);
              res = await inferCanvasPipeline(liveFrameCanvas, { allowPadRetry: false });
            } else {
              throw gpuErr;
            }
          }

          if (!isLiveWebcam) return;
          const instFps = 1000.0 / Math.max(res.elapsedMs, 1);
          emaFps = emaFps === 0 ? instFps : (0.72 * emaFps + 0.28 * instFps);
          updateHud({ ms: res.elapsedMs, fps: emaFps });

          cachedEvalState = { srcCanvas: liveFrameCanvas, rawHands: res.rawHands, devices: res.devices, occludedHand: null, elapsedMs: res.elapsedMs };
          const now = performance.now();
          if (now - lastReportDomTs >= 140 || res.rawHands.length === 0) {
            lastReportDomTs = now;
            solveAndRenderFromState();
          } else {
            // Fast canvas-only skeleton refresh between throttled report table updates
            const massG = Number(massSlider.value || DEFAULT_DEVICE_MASS_G);
            const comShiftRatio = Number(comSlider.value || 0) / 100.0;
            const pitchDeg = Number(pitchSlider.value ?? DEFAULT_PITCH_DEG);
            const cur = evaluateStateAtMass(liveFrameCanvas, res.rawHands, res.devices, massG, comShiftRatio, pitchDeg);
            drawOverlay(liveFrameCanvas, cur.solvedHands, cur.comOverlay, true, pitchDeg);
          }
        } catch (err) {
          console.error("[YOHO] Webcam inference error:", err);
          detectStrip.textContent = `Webcam error: ${err.message || err}`;
        } finally {
          isEvaluating = false;
        }
      }
      if (isLiveWebcam) {
        liveRafId = requestAnimationFrame(tick);
      }
    };
    liveRafId = requestAnimationFrame(tick);
  } catch (err) {
    console.warn("[YOHO] Webcam denied/unavailable:", err);
    landingEvalCover.classList.add("hidden");
    landingView.classList.add("hidden");
    workspaceView.classList.remove("hidden");
    renderReport({
      valid: false,
      statusText: `Camera access unavailable (${err.message || err}). Allow webcam permission or drop/select a photo instead.`,
      elapsedMs: 0,
    });
  }
}

// Clickable HUD backend toggle (WebGPU <-> WASM live benchmark!)
hudBackendBtn.addEventListener("click", async () => {
  if (!isReady || !webgpuSupported || isSwitchingBackend || isEvaluating) return;
  const nextEp = activeBackend === "webgpu" ? "wasm" : "webgpu";
  isSwitchingBackend = true;
  updateHud({ state: "loading" });
  try {
    const prevDet = detSession;
    const prevBio = biomechSession;
    const [sDet, sBio] = await createAndVerifySessions(nextEp);
    detSession = sDet;
    biomechSession = sBio;
    activeBackend = nextEp;
    await Promise.allSettled([prevDet?.release?.(), prevBio?.release?.()]);
    updateHud({ backend: activeBackend });
    if (currentSourceImg && !isLiveWebcam) {
      await runEvaluation(currentSourceImg);
    }
  } catch (err) {
    console.warn("[YOHO] Backend switch failed:", err);
    updateHud({ backend: activeBackend });
  } finally {
    isSwitchingBackend = false;
  }
});

// Live physical sliders & mass preset buttons -> 60 FPS instant MyoHand 39-muscle re-solve!
massSlider.addEventListener("input", () => {
  massVal.textContent = `${massSlider.value} g`;
  solveAndRenderFromState();
});
massPresets.addEventListener("click", (ev) => {
  const btn = ev.target.closest(".preset-chip");
  if (!btn) return;
  massSlider.value = btn.dataset.mass;
  massVal.textContent = `${massSlider.value} g`;
  solveAndRenderFromState();
});
comSlider.addEventListener("input", () => {
  const v = Number(comSlider.value);
  comVal.textContent = v === 0 ? "0% (uniform)" : (v > 0 ? `+${v}% (top-heavy)` : `${v}% (bottom)`);
  solveAndRenderFromState();
});
function updatePitchDiagram(val) {
  const p = Number(val);
  // Screen stripe is on top edge at 0 deg: rot = -p for p>=0 (up-facing), -(180+p) for p<0 (down-facing overhead)
  const rotDeg = p >= 0 ? -p : -(180 + p);
  if (pitchPhoneGroup) {
    pitchPhoneGroup.setAttribute("transform", `translate(30 27) rotate(${rotDeg})`);
  }
  if (pitchPalmArc) {
    pitchPalmArc.setAttribute("opacity", p >= 0 ? String(clamp(1.0 - p / 115.0, 0.25, 1.0)) : "0");
  }
  if (pitchDropArrow) {
    pitchDropArrow.setAttribute("opacity", p < 0 ? "1" : "0");
  }
  if (pitchModeBadge && pitchPhysDesc) {
    if (p < 0) {
      pitchModeBadge.textContent = "Zero palm tray · anti-drop surge";
      pitchModeBadge.className = "pitch-mode-tag supine";
      pitchPhysDesc.textContent = "Screen faces down (lying overhead): gravity pulls device straight out of fingers, spiking thumb & flexor pinch.";
    } else if (p <= 25) {
      pitchModeBadge.textContent = "Passive palm tray";
      pitchModeBadge.className = "pitch-mode-tag support";
      pitchPhysDesc.textContent = "Screen faces up: palm passively cradles weight with minimal slip force, while CoM overhang still drives wrist torque.";
    } else if (p >= 78) {
      pitchModeBadge.textContent = "Vertical shear + pinky shelf";
      pitchModeBadge.className = "pitch-mode-tag upright";
      pitchPhysDesc.textContent = "Screen upright: full gravity pulls straight down onto finger friction and bottom pinky support.";
    } else {
      pitchModeBadge.textContent = "Palm + friction balance";
      pitchModeBadge.className = "pitch-mode-tag support";
      pitchPhysDesc.textContent = "Seated tilt: weight splits between passive palm support and active finger friction.";
    }
  }
}

function syncPitchPresetStyles(val) {
  pitchVal.textContent = formatPitchLabel(val);
  updatePitchDiagram(val);
  pitchPresets.querySelectorAll(".preset-chip").forEach((btn) => {
    btn.classList.toggle("active", Number(btn.dataset.pitch) === Number(val));
  });
}
pitchSlider.addEventListener("input", () => {
  syncPitchPresetStyles(pitchSlider.value);
  solveAndRenderFromState();
});
pitchPresets.addEventListener("click", (ev) => {
  const btn = ev.target.closest(".preset-chip");
  if (!btn) return;
  pitchSlider.value = btn.dataset.pitch;
  syncPitchPresetStyles(pitchSlider.value);
  solveAndRenderFromState();
});
fatigueSpeedWrap.addEventListener("click", (ev) => {
  const btn = ev.target.closest(".fatigue-speed-btn");
  if (!btn) return;
  liveFatigueSpeed = Number(btn.dataset.speed || 1);
  fatigueSpeedWrap.querySelectorAll(".fatigue-speed-btn").forEach((b) => {
    b.classList.toggle("active", Number(b.dataset.speed) === liveFatigueSpeed);
  });
});
fatigueResetBtn.addEventListener("click", () => {
  liveFatigueModel.reset();
  liveFatigueLastTs = performance.now();
  liveFatigueHistory = [{ t: 0, rc: 100.0, mvc: 0.0 }];
  renderLiveFatigueState(0.0, false);
});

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
  el.addEventListener("dragover", (e) => { e.preventDefault(); el.classList.add("drag-over"); });
  el.addEventListener("dragleave", () => el.classList.remove("drag-over"));
  el.addEventListener("drop", (e) => {
    e.preventDefault();
    el.classList.remove("drag-over");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
  });
}

fileInput.addEventListener("change", (e) => { handleFile(e.target.files[0]); fileInput.value = ""; });
cameraInput.addEventListener("change", (e) => { handleFile(e.target.files[0]); cameraInput.value = ""; });
dropZone.addEventListener("click", (e) => { if (!e.target.closest("#landingCameraBtn") && !e.target.closest("#landingLiveCamBtn")) fileInput.click(); });
dropZone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); }
});
landingCameraBtn.addEventListener("click", (e) => { e.stopPropagation(); cameraInput.click(); });
landingLiveCamBtn.addEventListener("click", (e) => { e.stopPropagation(); startWebcam(); });
liveCamBtn.addEventListener("click", () => { startWebcam(); });
wireDropTarget(dropZone);
wireDropTarget(wsDropZone);

window.addEventListener("paste", (e) => {
  const items = e.clipboardData && e.clipboardData.items;
  if (!items) return;
  for (const it of items) {
    if (it.type.startsWith("image/")) { handleFile(it.getAsFile()); break; }
  }
});

backBtn.addEventListener("click", () => {
  stopWebcam();
  workspaceView.classList.add("hidden");
  landingView.classList.remove("hidden");
  activeExampleFile = null;
  syncActiveExampleStyles();
});

mirrorBtn.addEventListener("click", () => {
  isMirrored = !isMirrored;
  mirrorBtn.setAttribute("aria-pressed", String(isMirrored));
  if (currentSourceImg && isReady && !isLiveWebcam) runEvaluation(currentSourceImg);
});

function showOriginal(on) {
  if (!lastRawCanvas || !lastAnnotatedCanvas) return;
  overlayCanvas.getContext("2d").drawImage(on ? lastRawCanvas : lastAnnotatedCanvas, 0, 0);
  compareTag.classList.toggle("hidden", !on);
}
compareBtn.addEventListener("pointerdown", () => showOriginal(true));
compareBtn.addEventListener("pointerup", () => showOriginal(false));
compareBtn.addEventListener("pointerleave", () => showOriginal(false));
compareBtn.addEventListener("pointercancel", () => showOriginal(false));

saveBtn.addEventListener("click", () => {
  if (!lastAnnotatedCanvas) return;
  const a = document.createElement("a");
  a.download = "yoho-musculoskeletal.png";
  a.href = lastAnnotatedCanvas.toDataURL("image/png");
  a.click();
});

populateExamples();
syncPitchPresetStyles(pitchSlider.value ?? DEFAULT_PITCH_DEG);
initAllModels().catch((err) => {
  console.error("[YOHO] Boot error:", err);
  updateHud({ state: "error" });
  setStatus("error", `Failed to load YOHO Pure-ONNX bundle: ${err.message || err}`);
});
