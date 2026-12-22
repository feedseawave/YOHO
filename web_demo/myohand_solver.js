/**
 * 23-DoF x 39-Muscle MyoHand Inverse Static-Equilibrium Solver (Client-Side ES Module for YOHO v1.0).
 *
 * Moment-arm matrix R (23x39, meters/rad) and peak isometric forces F_max (39, Newtons) extracted
 * directly from compiled MuJoCo MyoHand (`myohub/myo_sim`, Apache-2.0; OpenSim MoBL-ARMS, Holzbaur et al., 2005).
 * Mirrors Python `src/biomechanics.py` 1-to-1 and runs in < 0.3 ms in browser JavaScript.
 */

export const GRAVITY_M_S2 = 9.80665;
export const ANTHROPOMETRIC_PALM_LEN_M = 0.085;
export const SKIN_DEVICE_FRICTION_MU = 0.65;
export const GRIP_SAFETY_FACTOR = 1.22;
export const DEFAULT_DEVICE_MASS_G = 200.0;

export const MYOHAND_FMAX_N = [337.3, 252.2, 192.9, 407.9, 479.8, 101.0, 557.2, 284.7, 75.3, 171.2, 258.8, 162.5, 236.8, 172.9, 212.4, 197.3, 139.4, 109.2, 94.4, 48.8, 72.4, 47.3, 88.3, 46.0, 201.0, 116.7, 180.0, 61.2, 61.2, 61.2, 61.2, 98.0, 98.0, 97.0, 76.9, 76.9, 59.9, 47.9, 47.9];
export const MYOHAND_LENGTH_RANGE_M = [[0.313191, 0.341072], [0.26997, 0.301495], [0.279041, 0.306754], [0.295866, 0.331494], [0.293357, 0.332707], [0.311593, 0.362396], [0.147243, 0.170204], [0.022079, 0.037167], [0.354916, 0.423992], [0.422088, 0.480218], [0.328489, 0.390589], [0.330149, 0.392331], [0.387224, 0.450745], [0.348164, 0.417976], [0.336078, 0.398672], [0.336953, 0.40261], [0.381709, 0.426592], [0.391706, 0.456154], [0.399791, 0.456735], [0.395914, 0.455475], [0.37707, 0.417549], [0.245809, 0.291046], [0.253147, 0.327478], [0.146292, 0.199276], [0.22287, 0.27967], [0.204756, 0.228384], [0.031426, 0.051871], [0.031409, 0.042363], [0.089859, 0.099807], [0.091326, 0.105141], [0.035837, 0.050972], [0.08276, 0.098832], [0.085343, 0.099726], [0.043557, 0.058459], [0.07979, 0.090959], [0.081992, 0.096903], [0.042513, 0.046266], [0.097014, 0.100417], [0.091023, 0.097684]];
export const MYOHAND_R_FUNC_M = [[-0.003562, -0.001562, -0.000679, 0.002616, 0.001085, 0.003182, 0.011627, 0.006966, 0.001859, 0.002189, 0.002887, 0.003153, 0.00186, 0.001986, 0.002438, 0.002581, -0.001207, -0.001842, -0.001695, -0.001366, -0.000584, -0.000289, -0.001809, -0.0, -0.0, -0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, 0.0], [0.022747, 0.013438, -0.028242, 0.003658, -0.01023, 0.006791, -0.0, -0.0, -0.000338, 0.001391, 0.007265, 0.009526, 0.000836, 0.002599, 0.005163, 0.009444, -0.010404, -0.008947, -0.002052, 0.002451, -0.014694, -0.00247, 0.023617, 0.034621, 0.021087, 0.027384, -0.0, -0.0, -0.0, 0.0, -0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.0], [-0.012151, -0.016387, -0.008601, 0.017849, 0.017004, 0.02318, -0.0, -0.0, 0.013148, 0.01294, 0.012236, 0.011934, 0.009126, 0.009184, 0.009201, 0.009043, -0.012806, -0.020371, -0.020828, -0.019887, -0.0116, -0.013935, -0.014358, -0.001923, 0.010253, 0.004923, -0.0, 0.0, -0.0, -0.0, 0.0, -0.0, 0.0, -0.0, -0.0, -0.0, -0.0, -0.0, 0.0], [-0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, 0.007263, 0.011455, -0.003034, -0.004262, -0.012674, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0], [-0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.008317, -0.002007, 0.001659, -0.000719, 0.003824, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0], [-0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, 0.010335, 0.009616, -0.006109, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0], [-0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, 0.005166, -0.0, -0.008406, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0], [-0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, 0.011485, -0.0, -0.0, -0.0, 0.010657, -0.0, -0.0, -0.0, -0.007755, -0.0, -0.007687, -0.0, -0.0, -0.0, -0.0, -0.0, 0.00569, 0.003715, 0.003585, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0], [-0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, 0.00086, -0.0, -0.0, -0.0, 0.001141, -0.0, -0.0, -0.0, 0.000152, -0.0, 0.001311, -0.0, -0.0, -0.0, -0.0, -0.0, 0.004266, 0.006221, -0.006873, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0], [-0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, 0.00638, -0.0, -0.0, -0.0, 0.009058, -0.0, -0.0, -0.0, -0.003949, -0.0, -0.005414, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.003412, -0.002025, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0], [-0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, 0.005186, -0.0, -0.0, -0.0, -0.003362, -0.0, -0.003014, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0], [-0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, 0.014492, -0.0, -0.0, -0.0, 0.011824, -0.0, -0.0, -0.0, -0.008615, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, 0.007554, 0.004809, 0.004066, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0], [-0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.001045, -0.0, -0.0, -0.0, -0.000258, -0.0, -0.0, -0.0, 0.000938, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, 0.006292, 0.008228, -0.004242, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0], [-0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, 0.009347, -0.0, -0.0, -0.0, 0.011642, -0.0, -0.0, -0.0, -0.004085, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.001433, -0.000561, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0], [-0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, 0.003533, -0.0, -0.0, -0.0, -0.003033, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0], [-0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, 0.009566, -0.0, -0.0, -0.0, 0.009382, -0.0, -0.0, -0.0, -0.006377, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, 0.007128, 0.002931, 0.001717, -0.0, -0.0, -0.0], [-0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.000105, -0.0, -0.0, -0.0, -0.002438, -0.0, -0.0, -0.0, 0.003713, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, 0.007294, 0.004123, -0.004337, -0.0, -0.0, -0.0], [-0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, 0.004913, -0.0, -0.0, -0.0, 0.009502, -0.0, -0.0, -0.0, -0.003237, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.000632, -0.002349, -0.0, -0.0, -0.0], [-0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, 0.003646, -0.0, -0.0, -0.0, -0.005043, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0], [-0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, 0.009454, -0.0, -0.0, -0.0, 0.008885, -0.0, -0.0, -0.0, -0.004905, -0.0, -0.0, -0.0, -0.004609, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, 0.008651, 0.003509, 0.003457], [-0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.003377, -0.0, -0.0, -0.0, -0.002001, -0.0, -0.0, -0.0, 0.002555, -0.0, -0.0, -0.0, -0.001428, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, 0.002885, 0.006822, -0.006301], [-0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, 0.007821, -0.0, -0.0, -0.0, 0.007008, -0.0, -0.0, -0.0, -0.003075, -0.0, -0.0, -0.0, -0.002496, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.003642, -0.002245], [-0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, 0.004031, -0.0, -0.0, -0.0, -0.002679, -0.0, -0.0, -0.0, -0.002218, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0]];

export const MUSCLE_GROUP_META = [
  { key: "thenar_thumb_base", label: "Thenar & Thumb Base (OP/APL/EPB)", indices: [26, 25, 23] },
  { key: "thumb_flex_ext", label: "Thumb Pinch & Reach (FPL/EPL)", indices: [24, 22] },
  { key: "index_fdi_intrinsics", label: "Index & Arch Intrinsics (FDI/LUM)", indices: [27, 28, 29, 30, 31, 32] },
  { key: "extrinsic_flexors", label: "Extrinsic Flexors (FDS/FDP)", indices: [8, 9, 10, 11, 12, 13, 14, 15] },
  { key: "pinky_hypothenar", label: "Pinky & Hypothenar Shelf (ADM/FDS5)", indices: [38, 37, 36, 8, 20] },
  { key: "wrist_stabilizers", label: "Wrist Torque Stabilizers (ECR/ECU/FCU)", indices: [0, 1, 2, 3, 4, 5, 6, 7] },
];

const FATIGUE_WEIGHTS = (() => {
  const w = new Float64Array(39).fill(1.0);
  for (let i = 23; i < 27; i++) w[i] = 1.15;
  for (let i = 27; i < 39; i++) w[i] = 1.30;
  w[8] = 1.25;
  return w;
})();

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function zoneExcess(val, low, high, lowSpan, highSpan, power = 1.55, lowW = 1.0, highW = 1.0) {
  if (val < low) {
    const r = (low - val) / Math.max(lowSpan, 1e-6);
    return [-1.0, clamp(lowW * Math.pow(r, power), 0, 1)];
  }
  if (val > high) {
    const r = (val - high) / Math.max(highSpan, 1e-6);
    return [1.0, clamp(highW * Math.pow(r, power), 0, 1)];
  }
  return [0.0, 0.0];
}

function mvcToDiscomfort(mvcPct, effortless = 5.5, span = 34.0, power = 1.35) {
  if (mvcPct <= effortless) return 0.0;
  return clamp(Math.pow((mvcPct - effortless) / Math.max(span, 1e-6), power), 0, 1);
}

export function solveBoundedMuscleQp(G, tauReq, gamma = 180.0, nIters = 24) {
  const M = 39;
  const D = 23;
  let maxTau = 0;
  for (let j = 0; j < D; j++) maxTau = Math.max(maxTau, Math.abs(tauReq[j]));
  const a = new Float64Array(M);
  if (maxTau < 1e-7) return a;

  const H = new Float64Array(M * M);
  const rhs = new Float64Array(M);
  let maxRowSum = 0;

  for (let i = 0; i < M; i++) {
    let rSum = 0;
    let bVal = 0;
    for (let d = 0; d < D; d++) bVal += G[d][i] * tauReq[d];
    rhs[i] = gamma * bVal;

    for (let k = 0; k < M; k++) {
      let dot = 0;
      for (let d = 0; d < D; d++) dot += G[d][i] * G[d][k];
      let hVal = gamma * dot + (i === k ? FATIGUE_WEIGHTS[i] : 0.0);
      H[i * M + k] = hVal;
      rSum += Math.abs(hVal);
    }
    if (rSum > maxRowSum) maxRowSum = rSum;
  }

  const step = 1.0 / (maxRowSum + 1e-6);
  // Diagonal warm start
  const y = new Float64Array(M);
  for (let i = 0; i < M; i++) {
    a[i] = clamp(rhs[i] / Math.max(H[i * M + i], 1e-6), 0, 1);
    y[i] = a[i];
  }

  let t = 1.0;
  const grad = new Float64Array(M);
  for (let it = 0; it < nIters; it++) {
    for (let i = 0; i < M; i++) {
      let s = -rhs[i];
      const rowOff = i * M;
      for (let k = 0; k < M; k++) s += H[rowOff + k] * y[k];
      grad[i] = s;
    }
    const tNext = 0.5 * (1.0 + Math.sqrt(1.0 + 4.0 * t * t));
    const mom = (t - 1.0) / tNext;
    for (let i = 0; i < M; i++) {
      const aNext = clamp(y[i] - step * grad[i], 0, 1);
      y[i] = aNext + mom * (aNext - a[i]);
      a[i] = aNext;
    }
    t = tNext;
  }
  return a;
}

function buildDeviceJointTorques(weightEffN, tippingTorqueNm, antiSlipN, antiTipN, isLandscape, effOffset) {
  const tau = new Float64Array(23);
  tau[1] = -(tippingTorqueNm * (isLandscape ? 1.20 : 1.00) + 0.008 * weightEffN);
  tau[2] = -(0.60 * tippingTorqueNm + 0.014 * weightEffN);

  const slipW = [0.25, 0.28, 0.25, 0.22];
  const tipW = isLandscape ? [0.34, 0.16, 0.22, 0.28] : [0.26, 0.14, 0.24, 0.36];
  for (let d = 0; d < 4; d++) {
    const base = 7 + 4 * d;
    const fd = antiSlipN * slipW[d] + antiTipN * tipW[d];
    tau[base] = fd * 0.025;
    tau[base + 2] = fd * 0.016;
    tau[base + 3] = fd * 0.009;
  }
  tau[8] += antiTipN * 0.018;
  tau[20] -= antiTipN * (isLandscape ? 0.018 : 0.022);
  if (!isLandscape && effOffset > 0.10) {
    const shelfNm = tippingTorqueNm * 0.55;
    tau[19] += shelfNm;
    tau[20] -= 0.52 * shelfNm;
  }
  const thumbF = 0.55 * antiSlipN + 0.72 * antiTipN;
  tau[3] = -thumbF * 0.022;
  tau[5] = -thumbF * 0.017;
  tau[6] = -thumbF * 0.013;
  return tau;
}

const G_NEUTRAL = MYOHAND_R_FUNC_M.map((row) =>
  row.map((rVal, u) => rVal * MYOHAND_FMAX_N[u])
);

export function solveDeviceComMechanics({
  overhangRatio,
  widthRatio = 0.92,
  isLandscape = false,
  massG = DEFAULT_DEVICE_MASS_G,
  comShiftRatio = 0.0,
  aspectRatio = 2.05,
  bilateralSupport = 0.0,
}) {
  const massKg = Math.max(massG, 10.0) / 1000.0;
  const bilat = clamp(bilateralSupport, 0, 1);
  const weightEffN = massKg * GRAVITY_M_S2 * (1.0 - 0.50 * bilat);

  const devWidthM = clamp(widthRatio, 0.35, 2.20) * ANTHROPOMETRIC_PALM_LEN_M;
  const devLengthM = devWidthM * clamp(aspectRatio, 1.20, 2.60);
  const effOffset = overhangRatio + comShiftRatio;

  let activeLeverM, orientFactor;
  if (isLandscape) {
    const rawM = Math.abs(effOffset) * devLengthM;
    const deadM = 0.035 * devLengthM;
    activeLeverM = Math.max(0, rawM - deadM) + 0.25 * Math.min(rawM, deadM);
    orientFactor = 1.22;
  } else {
    const asym = effOffset >= 0 ? effOffset : 0.80 * Math.abs(effOffset);
    const rawM = asym * devLengthM * 0.84;
    const deadM = 0.065 * devLengthM * 0.84;
    activeLeverM = Math.max(0, rawM - deadM) + 0.16 * Math.min(rawM, deadM);
    orientFactor = 1.0;
  }

  const leverEffM = activeLeverM * (1.0 - 0.80 * bilat);
  const tippingTorqueNm = weightEffN * leverEffM * orientFactor;
  const coupleSpanM = Math.max(0.42 * devWidthM, 0.028);
  const antiSlipN = (GRIP_SAFETY_FACTOR * weightEffN) / (2.0 * SKIN_DEVICE_FRICTION_MU);
  const antiTipN = tippingTorqueNm / coupleSpanM;
  const gripForceN = antiSlipN + antiTipN;

  const tauDev = buildDeviceJointTorques(weightEffN, tippingTorqueNm, antiSlipN, antiTipN, isLandscape, effOffset);
  const aDev = solveBoundedMuscleQp(G_NEUTRAL, tauDev);

  const groupMvc = MUSCLE_GROUP_META.map((g) => {
    let mx = 0, sq = 0;
    for (const idx of g.indices) {
      const v = 100.0 * aDev[idx];
      if (v > mx) mx = v;
      sq += v * v;
    }
    return 0.72 * mx + 0.28 * Math.sqrt(sq / g.indices.length);
  });

  let peakDevMvc = 0;
  for (let u = 0; u < 39; u++) peakDevMvc = Math.max(peakDevMvc, 100.0 * aDev[u]);

  const pTorque = zoneExcess(tippingTorqueNm, 0.0, 0.014, 0.02, 0.052, 1.50)[1];
  const pMvc = mvcToDiscomfort(peakDevMvc, 7.0, 10.5, 1.45);
  const pWidth = zoneExcess(widthRatio, 0.65, 1.18, 0.45, 0.55, 1.50, 0.55, 0.95)[1];
  const strain = clamp(0.62 * pTorque + 0.38 * pMvc + 0.18 * pWidth, 0, 1);

  return {
    comBalance: clamp(10.0 * (1.0 - strain), 0, 10),
    tippingTorqueNm,
    leverArmMm: leverEffM * 1000.0,
    requiredGripForceN: gripForceN,
    deviceGroupMvc: groupMvc,
    devicePeakMvcPct: peakDevMvc,
  };
}

export function solveVisualFallbackMechanics(visComScore, massG = DEFAULT_DEVICE_MASS_G, bilateralSupport = 0.0) {
  const torqueStrain = clamp(1.0 - clamp(visComScore, 0, 10) / 10.0, 0, 1);
  const massScale = Math.max(massG, 10.0) / DEFAULT_DEVICE_MASS_G;
  const bilat = clamp(bilateralSupport, 0, 1);
  const weightEffN = (DEFAULT_DEVICE_MASS_G * massScale / 1000.0) * GRAVITY_M_S2 * (1.0 - 0.50 * bilat);

  let tippingTorqueNm = (0.014 + 0.052 * Math.pow(torqueStrain, 1.0 / 1.50)) * massScale * (1.0 - 0.80 * bilat);
  if (torqueStrain < 0.03) tippingTorqueNm = 0.008 * massScale * (1.0 - 0.80 * bilat);
  const leverArmMm = (tippingTorqueNm / Math.max(weightEffN, 1e-4)) * 1000.0;
  const antiSlipN = (GRIP_SAFETY_FACTOR * weightEffN) / (2.0 * SKIN_DEVICE_FRICTION_MU);
  const antiTipN = tippingTorqueNm / 0.034;
  const gripForceN = antiSlipN + antiTipN;

  const tauDev = buildDeviceJointTorques(weightEffN, tippingTorqueNm, antiSlipN, antiTipN, false, torqueStrain > 0.22 ? 0.25 : 0.06);
  const aDev = solveBoundedMuscleQp(G_NEUTRAL, tauDev);
  const groupMvc = MUSCLE_GROUP_META.map((g) => {
    let mx = 0, sq = 0;
    for (const idx of g.indices) {
      const v = 100.0 * aDev[idx];
      if (v > mx) mx = v;
      sq += v * v;
    }
    return 0.72 * mx + 0.28 * Math.sqrt(sq / g.indices.length);
  });
  let peakDevMvc = 0;
  for (let u = 0; u < 39; u++) peakDevMvc = Math.max(peakDevMvc, 100.0 * aDev[u]);

  let effCom = visComScore;
  if (Math.abs(massScale - 1.0) > 1e-3 || bilat > 1e-3) {
    const pT = zoneExcess(tippingTorqueNm, 0.0, 0.014, 0.02, 0.052, 1.50)[1];
    effCom = clamp(10.0 * (1.0 - (0.84 * pT + 0.16 * torqueStrain * (1.0 - 0.75 * bilat))), 0, 10);
  }
  return {
    comBalance: effCom,
    tippingTorqueNm,
    leverArmMm,
    requiredGripForceN: gripForceN,
    deviceGroupMvc: groupMvc,
    devicePeakMvcPct: peakDevMvc,
  };
}

/**
 * Classical Rohmert (1973) static isometric endurance curve.
 * Returns Infinity for sustained-safe loads (<= 15% MVC), otherwise minutes until localized fatigue.
 */
export function rohmertEnduranceMin(peakMvcPct) {
  const f = peakMvcPct / 100.0;
  if (f <= 0.15) return Infinity;
  const fc = clamp(f, 0.151, 1.0);
  const t = -1.5 + 2.1 / fc - 0.6 / (fc * fc) + 0.1 / (fc * fc * fc);
  return Math.max(0.1, t);
}

export function formatEndurance(minutes) {
  if (!Number.isFinite(minutes) || minutes >= 15.0) return ">15 min";
  if (minutes >= 1.0) return `~${minutes.toFixed(1)} min`;
  return `~${Math.max(5, Math.round(minutes * 60))} sec`;
}

/**
 * Multi-factor objective biomechanical discomfort risk assessment (zero arbitrary 0-10 score).
 * Flags potential discomfort when >= 2 physiological/mechanical criteria exceed sustained thresholds
 * OR any single factor reaches severe overload.
 */
export function assessDiscomfortRisk({
  peakMvcPct,
  tippingTorqueNm,
  requiredGripForceN,
  maxJointStrain = 0.0,
  groupMvc = [],
}) {
  const triggers = [];
  let severeCount = 0;

  if (peakMvcPct > 28.0) {
    severeCount++;
    triggers.push(`Peak muscle load ${peakMvcPct.toFixed(1)}% MVC (>28% rapid fatigue)`);
  } else if (peakMvcPct > 15.0) {
    triggers.push(`Peak muscle load ${peakMvcPct.toFixed(1)}% MVC (>15% Rohmert sustained limit)`);
  }

  if (tippingTorqueNm > 0.085) {
    severeCount++;
    triggers.push(`Overturning torque ${tippingTorqueNm.toFixed(3)} N·m (>0.085 N·m severe)`);
  } else if (tippingTorqueNm > 0.045) {
    triggers.push(`Overturning torque ${tippingTorqueNm.toFixed(3)} N·m (>0.045 N·m elevated)`);
  }

  if (requiredGripForceN > 9.5) {
    severeCount++;
    triggers.push(`Anti-slip clamp ${requiredGripForceN.toFixed(1)} N (>9.5 N high pinch)`);
  } else if (requiredGripForceN > 5.0) {
    triggers.push(`Anti-slip clamp ${requiredGripForceN.toFixed(1)} N (>5.0 N elevated)`);
  }

  if (maxJointStrain > 0.78) {
    severeCount++;
    triggers.push(`Joint ROM load ${Math.round(maxJointStrain * 100)}% (extreme posture)`);
  } else if (maxJointStrain > 0.58) {
    triggers.push(`Joint ROM load ${Math.round(maxJointStrain * 100)}% (strained posture)`);
  }

  const highGroups = groupMvc.filter((v) => v > 15.0).length;
  if (highGroups >= 3 && peakMvcPct <= 28.0) {
    triggers.push(`${highGroups}/6 muscle groups above 15% MVC simultaneously`);
  }

  let level, cls, badge, color, headline;
  if (severeCount >= 1 || triggers.length >= 2) {
    level = "discomfort";
    cls = "bad";
    color = "#dc2626";
    badge = peakMvcPct > 45.0 ? "Severe static overload" : "Potential discomfort risk";
    headline = `Potential discomfort — ${triggers.length} biomechanical threshold${triggers.length > 1 ? "s" : ""} exceeded`;
  } else if (triggers.length === 1) {
    level = "elevated";
    cls = "warn";
    color = "#d97706";
    badge = "Elevated static load";
    headline = "Elevated load — 1 factor above sustained-hold threshold";
  } else {
    level = "safe";
    cls = "good";
    color = "#16a34a";
    badge = "Sustained hold OK";
    headline = "Within sustained-hold envelope (≤15% MVC)";
  }

  return {
    level,
    cls,
    badge,
    color,
    headline,
    triggeredCount: triggers.length,
    severeCount,
    triggers,
    enduranceMin: rohmertEnduranceMin(peakMvcPct),
  };
}

/**
 * Sweep device mass [minMassG..maxMassG] to pinpoint exact gram breakpoints where this grip
 * exits the sustained-hold zone (green -> amber) and enters likely discomfort (amber -> red).
 */
export function sweepMassThresholds(evalAtMassFn, minMassG = 60, maxMassG = 650, stepG = 10) {
  let sustainedLimitG = null;  // Highest mass still 'safe'
  let discomfortOnsetG = null; // Lowest mass that reaches 'discomfort'

  for (let m = minMassG; m <= maxMassG; m += stepG) {
    const risk = evalAtMassFn(m);
    if (risk.level === "safe") {
      sustainedLimitG = m;
    }
    if (discomfortOnsetG === null && risk.level === "discomfort") {
      discomfortOnsetG = m;
    }
  }
  return { minMassG, maxMassG, sustainedLimitG, discomfortOnsetG };
}

