import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const HEAD_COLORS = [0x38bdf8, 0xa78bfa, 0x34d399, 0xfbbf24];
const TRACK_COLORS = [
  0x22d3ee, // Ego (cyan)
  0xfacc15, // Ball (gold)
  0x60a5fa, // Tm0 (blue)
  0x818cf8, // Tm1 (indigo)
  0xfb923c, // Opp0 (orange)
  0xf87171, // Opp1 (coral)
  0xf472b6, // Opp2 (pink)
  0x94a3b8, // Context (slate)
];

const state = {
  sourceMode: "snapshots", // "snapshots" | "match"
  trace: null,
  matchStatus: null,
  liveFrame: null,         // ONLY single active frame payload in Live Match mode (zero caching!)
  matchCausalCache: new Map(), // ckptName -> causal_graph (fetched once per checkpoint)
  matchFrameIdx: 0,
  isPlaying: false,
  playbackSpeed: 1,
  eventSource: null,
  scrubInFlight: false,
  scrubPendingIdx: null,
  isScrubbing: false,
  frameIdx: 0,
  ckptMode: "",            // checkpoint name OR "__diff__"
  focusTrack: 0,           // 0..7 or -1 for All 8 Overview
  explosion: 0.85,
  cameraMode: "fly",       // "fly" (free-look default) | "orbit"
  layers: {
    pitch: true,
    rails: true,
    attn: true,
    mlp: true,
    resid: true,
    labels: true,
  },
  selectedNode: null,      // meta object from instanceMeta
  circuitMode: "hop1",     // "hop1" | "circuit"
  circuitBeamK: 5,         // Top-K nodes per layer in Full Circuit cascade
  hoveredId: -1,
  hoveredTrack: -1,
};

let scene, camera, renderer, controls;
let rootGroup, pitchGroup, railsGroup, attnGroup, attnArcGroup, slabGroup, rayGroup, labelGroup;
let neuronMesh = null;
let attnTileMesh = null;
let attnTileMeta = [];      // index -> { x, y, z, l, h, q, k, valid }
let pitchPadMeshes = [];    // 34 pad meshes
let pitchCarMeshes = new Map(); // slot -> car mesh
let pitchBallMesh = null;
let pitchEgoHalo = null;
let top1RingMesh = null;
let actorHeadLabelEl = null;
let instanceMeta = [];      // index -> { id, layerKey, blockIdx, trackIdx, neuronIdx, x, y, z, baseSize, val, primVal, secVal, isDiff }
let nodeLookup = new Map(); // `${layerKey}:${blockIdx}:${trackIdx}:${neuronIdx}` -> instanceId
let stageLabels = [];       // [{ el, pos: THREE.Vector3, layerTag }]
let trackHitTargets = [];   // 3D meshes with userData.trackIdx for direct viewport clicking
let railVisualMeshes = [];  // trackIdx -> visible rail Mesh
let invertedGraphs = null;
let pointerDownPos = { x: 0, y: 0 };

const raycaster = new THREE.Raycaster();
const pointerNDC = new THREE.Vector2();
const dummy = new THREE.Object3D();
const tmpColor = new THREE.Color();

// ---------------------------------------------------------------------------
// Data & Causal Graph Helpers
// ---------------------------------------------------------------------------
function getArch() {
  return state.sourceMode === "match" ? state.matchStatus.arch : state.trace.arch;
}

function getQuantScale() {
  if (state.sourceMode === "match") {
    return state.liveFrame?.quant_scale || state.matchStatus?.quant_scale || 250.0;
  }
  return state.trace?.quant_scale || 250.0;
}

function getCheckpointOrder() {
  return state.sourceMode === "match" ? state.matchStatus.checkpoints : state.trace.checkpoint_order;
}

function getPrimaryCkptName() {
  if (state.sourceMode === "match") {
    if (state.ckptMode && state.ckptMode !== "__diff__") return state.ckptMode;
    return state.matchStatus.default_checkpoint || state.matchStatus.checkpoints[0];
  }
  return state.trace.default_checkpoint || state.trace.checkpoint_order[0];
}

function getSecondaryCkptName() {
  const order = getCheckpointOrder();
  if (order.length <= 1) return null;
  if (state.sourceMode === "match") {
    const prim = getPrimaryCkptName();
    return order[0] === prim ? order[1] : order[0];
  }
  return order[1];
}

function getBaseFrame(ckptName, frameIdx) {
  if (state.sourceMode === "match") {
    if (!state.liveFrame) return null;
    if (ckptName === state.liveFrame.checkpoint) return state.liveFrame.frame;
    return state.liveFrame.secondary_frame || state.liveFrame.frame;
  }
  const ck = state.trace.checkpoints[ckptName];
  return ck.frames[frameIdx];
}

function getMetaFrame(frameIdx) {
  if (state.sourceMode === "match") {
    return state.liveFrame ? state.liveFrame.frame : null;
  }
  return getBaseFrame(getPrimaryCkptName(), frameIdx);
}

function getCausalGraph() {
  if (state.sourceMode === "match") {
    return state.matchCausalCache.get(getPrimaryCkptName());
  }
  return state.trace.checkpoints[getPrimaryCkptName()].causal_graph;
}

function buildInvertedGraphs(cg) {
  const invertList = (rows, outCount, scale) => {
    const buckets = Array.from({ length: outCount }, () => []);
    for (let dst = 0; dst < rows.i.length; dst++) {
      const idxs = rows.i[dst];
      const ws = rows.w[dst];
      for (let r = 0; r < idxs.length; r++) {
        const src = idxs[r];
        if (src >= 0 && src < outCount) {
          buckets[src].push({ idx: dst, w: ws[r] / scale });
        }
      }
    }
    for (const b of buckets) {
      b.sort((a, b2) => Math.abs(b2.w) - Math.abs(a.w));
    }
    return buckets;
  };

  const wScale = cg.quant_scale || 500.0;
  const blocks = cg.blocks.map((blk) => ({
    residToMlpDn: invertList({ i: blk.fc1_up_i, w: blk.fc1_up_w }, 256, wScale),
    mlpToResidUp: invertList({ i: blk.fc2_dn_i, w: blk.fc2_dn_w }, 256, wScale),
  }));

  return {
    featDn: invertList({ i: cg.in_proj_up_i, w: cg.in_proj_up_w }, 26, wScale),
    blocks,
    poolInDn: invertList({ i: cg.pool_up_i, w: cg.pool_up_w }, 1024, wScale),
    poolOutDn: invertList({ i: cg.head_up_i, w: cg.head_up_w }, 256, wScale),
  };
}

function qVal(arr, idx, scale) {
  if (!arr || idx < 0 || idx >= arr.length) return 0.0;
  return arr[idx] / scale;
}

function getNodeActivation(ckptName, frameIdx, layerKey, blockIdx, trackIdx, neuronIdx) {
  const f = getBaseFrame(ckptName, frameIdx);
  const metaF = getMetaFrame(frameIdx);
  if (!f || !metaF) return 0.0;
  const s = getQuantScale();

  if (layerKey === "feat") {
    return qVal(metaF.dyn_features_q, trackIdx * 26 + neuronIdx, s);
  }
  if (layerKey === "in_proj") {
    return qVal(f.in_proj_q, trackIdx * 256 + neuronIdx, s);
  }
  if (layerKey === "pad_out") {
    return qVal(f.pad_out_q, trackIdx * 256 + neuronIdx, s);
  }
  if (layerKey === "mlp") {
    return qVal(f.blocks[blockIdx].ffn_act_q, trackIdx * 768 + neuronIdx, s);
  }
  if (layerKey === "resid") {
    return qVal(f.blocks[blockIdx].resid_q, trackIdx * 256 + neuronIdx, s);
  }
  if (layerKey === "pool_in") {
    return qVal(f.pool_in_q, neuronIdx, s);
  }
  if (layerKey === "pool_out") {
    return qVal(f.pool_out_q, neuronIdx, s);
  }
  if (layerKey === "actor_head") {
    return qVal(f.actor_probs_q, neuronIdx, s);
  }
  return 0.0;
}

function getNodeDisplayValues(layerKey, blockIdx, trackIdx, neuronIdx) {
  const primName = getPrimaryCkptName();
  const secName = getSecondaryCkptName();
  const primVal = getNodeActivation(primName, state.frameIdx, layerKey, blockIdx, trackIdx, neuronIdx);
  const secVal = secName
    ? getNodeActivation(secName, state.frameIdx, layerKey, blockIdx, trackIdx, neuronIdx)
    : primVal;

  if (state.ckptMode === "__diff__" && secName) {
    return { val: primVal - secVal, primVal, secVal, isDiff: true };
  }
  const activeCkpt = state.ckptMode === "__diff__" ? primName : state.ckptMode;
  const val = getNodeActivation(activeCkpt, state.frameIdx, layerKey, blockIdx, trackIdx, neuronIdx);
  return { val, primVal, secVal, isDiff: false };
}

function getFeatureName(trackIdx, featIdx) {
  const arch = getArch();
  if (trackIdx === 1) return arch.ball_feature_names[featIdx] || `f${featIdx}`;
  if (trackIdx === 7) return arch.context_feature_names[featIdx] || `f${featIdx}`;
  return arch.car_feature_names[featIdx] || `f${featIdx}`;
}

function formatNodeName(meta) {
  const arch = getArch();
  const slot = meta.trackIdx >= 0 ? arch.slot_names[meta.trackIdx] : "Global";
  if (meta.layerKey === "feat") return `${slot}.in[${getFeatureName(meta.trackIdx, meta.neuronIdx)}]`;
  if (meta.layerKey === "in_proj") return `${slot}.in_proj[${meta.neuronIdx}]`;
  if (meta.layerKey === "pad_out") return `${slot}.pad_out[${meta.neuronIdx}]`;
  if (meta.layerKey === "mlp") return `${slot}.blk${meta.blockIdx}.mlp[${meta.neuronIdx}]`;
  if (meta.layerKey === "resid") return `${slot}.blk${meta.blockIdx}.resid[${meta.neuronIdx}]`;
  if (meta.layerKey === "pool_in") {
    const slotTag = ["Ego", "Ball", "Ctx", "Mean"][Math.floor(meta.neuronIdx / 256)];
    return `pool_in.${slotTag}[${meta.neuronIdx % 256}]`;
  }
  if (meta.layerKey === "pool_out") return `pool_out[${meta.neuronIdx}]`;
  if (meta.layerKey === "actor_head") {
    return `act[${meta.neuronIdx}:${arch.action_labels[meta.neuronIdx]}]`;
  }
  return `${meta.layerKey}[${meta.neuronIdx}]`;
}

function findNodeKey(layerKey, blockIdx, trackIdx, neuronIdx) {
  return `${layerKey}:${blockIdx}:${trackIdx}:${neuronIdx}`;
}

function computeTopLinks(meta, k = 16) {
  const cg = getCausalGraph();
  const arch = getArch();
  const wScale = cg.quant_scale || 500.0;
  const s = getQuantScale();
  const primName = getPrimaryCkptName();
  const activeCkpt = state.ckptMode === "__diff__" ? primName : state.ckptMode;
  const f = getBaseFrame(activeCkpt, state.frameIdx);
  const metaF = getMetaFrame(state.frameIdx);

  const up = [];
  const down = [];
  const geva = [];

  const pushUniqueSort = (arr, limit = k) => {
    arr.sort((a, b) => Math.abs(b.contrib) - Math.abs(a.contrib));
    return arr.slice(0, limit);
  };

  const t = meta.trackIdx;
  const j = meta.neuronIdx;
  const b = meta.blockIdx;

  if (meta.layerKey === "feat") {
    const a_i = qVal(metaF.dyn_features_q, t * 26 + j, s);
    for (const e of invertedGraphs.featDn[j] || []) {
      down.push({
        layerKey: "in_proj",
        blockIdx: -1,
        trackIdx: t,
        neuronIdx: e.idx,
        a: a_i,
        w: e.w,
        contrib: a_i * e.w,
      });
    }
  } else if (meta.layerKey === "in_proj") {
    const idxs = cg.in_proj_up_i[j] || [];
    const ws = cg.in_proj_up_w[j] || [];
    for (let r = 0; r < idxs.length; r++) {
      const fi = idxs[r];
      const w = ws[r] / wScale;
      const a = qVal(metaF.dyn_features_q, t * 26 + fi, s);
      up.push({ layerKey: "feat", blockIdx: -1, trackIdx: t, neuronIdx: fi, a, w, contrib: a * w });
    }
    const a_j = qVal(f.in_proj_q, t * 256 + j, s);
    down.push({
      layerKey: "pad_out",
      blockIdx: -1,
      trackIdx: t,
      neuronIdx: j,
      a: a_j,
      w: 1.0,
      contrib: a_j,
    });
  } else if (meta.layerKey === "pad_out") {
    const a_in = qVal(f.in_proj_q, t * 256 + j, s);
    up.push({ layerKey: "in_proj", blockIdx: -1, trackIdx: t, neuronIdx: j, a: a_in, w: 1.0, contrib: a_in });
    const a_pad = qVal(f.pad_out_q, t * 256 + j, s);
    down.push({ layerKey: "resid", blockIdx: 0, trackIdx: t, neuronIdx: j, a: a_pad, w: 1.0, contrib: a_pad });
    const h2_val = f.blocks[0].h2_q ? qVal(f.blocks[0].h2_q, t * 256 + j, s) : a_pad;
    for (const e of invertedGraphs.blocks[0].residToMlpDn[j] || []) {
      down.push({
        layerKey: "mlp",
        blockIdx: 0,
        trackIdx: t,
        neuronIdx: e.idx,
        a: h2_val,
        w: e.w,
        contrib: h2_val * e.w,
      });
    }
  } else if (meta.layerKey === "mlp") {
    const blkCG = cg.blocks[b];
    const upIdxs = blkCG.fc1_up_i[j] || [];
    const upWs = blkCG.fc1_up_w[j] || [];
    const prevLayerKey = b === 0 ? "pad_out" : "resid";
    const prevBlockIdx = b === 0 ? -1 : b - 1;
    const h2Arr = f.blocks[b].h2_q;

    for (let r = 0; r < upIdxs.length; r++) {
      const src = upIdxs[r];
      const w = upWs[r] / wScale;
      const a = h2Arr
        ? qVal(h2Arr, t * 256 + src, s)
        : getNodeActivation(activeCkpt, state.frameIdx, prevLayerKey, prevBlockIdx, t, src);
      up.push({
        layerKey: prevLayerKey,
        blockIdx: prevBlockIdx,
        trackIdx: t,
        neuronIdx: src,
        a,
        w,
        contrib: a * w,
      });
    }

    const dnIdxs = blkCG.fc2_dn_i[j] || [];
    const dnWs = blkCG.fc2_dn_w[j] || [];
    const actVal = qVal(f.blocks[b].ffn_act_q, t * 768 + j, s);
    for (let r = 0; r < dnIdxs.length; r++) {
      const dst = dnIdxs[r];
      const w = dnWs[r] / wScale;
      down.push({
        layerKey: "resid",
        blockIdx: b,
        trackIdx: t,
        neuronIdx: dst,
        a: actVal,
        w,
        contrib: actVal * w,
      });
    }

    const gIdxs = blkCG.geva_i[j] || [];
    const gWs = blkCG.geva_w[j] || [];
    for (let r = 0; r < gIdxs.length; r++) {
      const actIdx = gIdxs[r];
      const w = gWs[r] / wScale;
      geva.push({
        actionIdx: actIdx,
        label: arch.action_labels[actIdx],
        w,
        push: actVal * w,
      });
    }
  } else if (meta.layerKey === "resid") {
    const prevKey = b === 0 ? "pad_out" : "resid";
    const prevBlk = b === 0 ? -1 : b - 1;
    const prevVal = getNodeActivation(activeCkpt, state.frameIdx, prevKey, prevBlk, t, j);
    up.push({ layerKey: prevKey, blockIdx: prevBlk, trackIdx: t, neuronIdx: j, a: prevVal, w: 1.0, contrib: prevVal });

    for (const e of invertedGraphs.blocks[b].mlpToResidUp[j] || []) {
      const aMlp = qVal(f.blocks[b].ffn_act_q, t * 768 + e.idx, s);
      up.push({ layerKey: "mlp", blockIdx: b, trackIdx: t, neuronIdx: e.idx, a: aMlp, w: e.w, contrib: aMlp * e.w });
    }

    const curVal = qVal(f.blocks[b].resid_q, t * 256 + j, s);
    if (b < 2) {
      down.push({ layerKey: "resid", blockIdx: b + 1, trackIdx: t, neuronIdx: j, a: curVal, w: 1.0, contrib: curVal });
      const h2Next = f.blocks[b + 1].h2_q ? qVal(f.blocks[b + 1].h2_q, t * 256 + j, s) : curVal;
      for (const e of invertedGraphs.blocks[b + 1].residToMlpDn[j] || []) {
        down.push({
          layerKey: "mlp",
          blockIdx: b + 1,
          trackIdx: t,
          neuronIdx: e.idx,
          a: h2Next,
          w: e.w,
          contrib: h2Next * e.w,
        });
      }
    } else {
      // Block 2 -> pool_in slots [Ego(0), Ball(1), Context(7), Mean]
      const poolSlotMap = { 0: 0, 1: 256, 7: 512 };
      if (t in poolSlotMap) {
        down.push({
          layerKey: "pool_in",
          blockIdx: -1,
          trackIdx: -1,
          neuronIdx: poolSlotMap[t] + j,
          a: curVal,
          w: 1.0,
          contrib: curVal,
        });
      }
      down.push({
        layerKey: "pool_in",
        blockIdx: -1,
        trackIdx: -1,
        neuronIdx: 768 + j,
        a: curVal,
        w: 0.167,
        contrib: curVal * 0.167,
      });
    }
  } else if (meta.layerKey === "pool_in") {
    const part = Math.floor(j / 256);
    const dim = j % 256;
    const srcTrack = part === 0 ? 0 : part === 1 ? 1 : part === 2 ? 7 : 0;
    const srcVal = qVal(f.blocks[2].resid_q, srcTrack * 256 + dim, s);
    up.push({
      layerKey: "resid",
      blockIdx: 2,
      trackIdx: srcTrack,
      neuronIdx: dim,
      a: srcVal,
      w: part === 3 ? 0.167 : 1.0,
      contrib: srcVal * (part === 3 ? 0.167 : 1.0),
    });

    const aIn = qVal(f.pool_in_q, j, s);
    for (const e of invertedGraphs.poolInDn[j] || []) {
      down.push({
        layerKey: "pool_out",
        blockIdx: -1,
        trackIdx: -1,
        neuronIdx: e.idx,
        a: aIn,
        w: e.w,
        contrib: aIn * e.w,
      });
    }
  } else if (meta.layerKey === "pool_out") {
    const idxs = cg.pool_up_i[j] || [];
    const ws = cg.pool_up_w[j] || [];
    for (let r = 0; r < idxs.length; r++) {
      const src = idxs[r];
      const w = ws[r] / wScale;
      const a = qVal(f.pool_in_q, src, s);
      up.push({ layerKey: "pool_in", blockIdx: -1, trackIdx: -1, neuronIdx: src, a, w, contrib: a * w });
    }

    const aOut = qVal(f.pool_out_q, j, s);
    const perm = arch.action_mirror_perm;
    for (const e of invertedGraphs.poolOutDn[j] || []) {
      const worldAct = f.x_mirrored ? perm[e.idx] : e.idx;
      down.push({
        layerKey: "actor_head",
        blockIdx: -1,
        trackIdx: -1,
        neuronIdx: worldAct,
        a: aOut,
        w: e.w,
        contrib: aOut * e.w,
      });
    }
  } else if (meta.layerKey === "actor_head") {
    const perm = arch.action_mirror_perm;
    const canonAct = f.x_mirrored ? perm[j] : j;
    const idxs = cg.head_up_i[canonAct] || [];
    const ws = cg.head_up_w[canonAct] || [];
    for (let r = 0; r < idxs.length; r++) {
      const src = idxs[r];
      const w = ws[r] / wScale;
      const a = qVal(f.pool_out_q, src, s);
      up.push({ layerKey: "pool_out", blockIdx: -1, trackIdx: -1, neuronIdx: src, a, w, contrib: a * w });
    }
  }

  return {
    up: pushUniqueSort(up, k),
    down: pushUniqueSort(down, k),
    geva: geva.sort((a, b2) => Math.abs(b2.push || b2.w) - Math.abs(a.push || a.w)),
  };
}

// ---------------------------------------------------------------------------
// 3D Geometry Coordinates & Color Mapping (Artifact-Free Opaque Cubes)
// ---------------------------------------------------------------------------
function zCoords() {
  const E = state.explosion;
  return {
    pitch: 0,
    feat: 3.0 * E,
    in_proj: 5.5 * E,
    pad_attn: 9.0 * E,
    pad_out: 11.2 * E,
    blocks: [0, 1, 2].map((l) => ({
      attn: (16.5 + l * 10.0) * E,
      mlp: (19.6 + l * 10.0) * E,
      resid: (22.7 + l * 10.0) * E,
    })),
    pool_in: 47.0 * E,
    pool_out: 51.2 * E,
    actor_head: 55.5 * E,
  };
}

function getDefaultCameraPose() {
  const zSpan = zCoords().actor_head;
  const zTarget = zSpan * 0.46;
  return {
    pos: new THREE.Vector3(19.5, 11.0, zTarget + 18.5),
    target: new THREE.Vector3(0, 0.4, zTarget),
  };
}

let flyYaw = 0;
let flyPitch = 0;
let isCameraDragging = false;
let dragButton = 0;
let lastDragPos = { x: 0, y: 0 };
const flyEuler = new THREE.Euler(0, 0, 0, "YXZ");

function syncFlyAnglesFromCamera() {
  flyEuler.setFromQuaternion(camera.quaternion, "YXZ");
  flyPitch = THREE.MathUtils.clamp(flyEuler.x, -1.48, 1.48);
  flyYaw = flyEuler.y;
}

function applyFlyRotation() {
  flyEuler.set(flyPitch, flyYaw, 0, "YXZ");
  camera.quaternion.setFromEuler(flyEuler);
}

function resetCameraToDefault() {
  const pose = getDefaultCameraPose();
  camera.position.copy(pose.pos);
  controls.target.copy(pose.target);
  camera.lookAt(pose.target);
  syncFlyAnglesFromCamera();
  if (state.cameraMode === "orbit") {
    controls.update();
  }
}

function setCameraMode(mode) {
  state.cameraMode = mode;
  isCameraDragging = false;
  const btn = document.getElementById("cam-mode-btn");
  if (btn) {
    btn.textContent = mode === "fly" ? "Cam: Fly" : "Cam: Orbit";
    btn.classList.toggle("active", mode === "fly");
  }
  if (mode === "fly") {
    controls.enabled = false;
    syncFlyAnglesFromCamera();
  } else {
    camera.getWorldDirection(flyFwd).normalize();
    controls.target.copy(camera.position).addScaledVector(flyFwd, 16.0);
    clampCameraBounds();
    controls.enabled = true;
    controls.update();
  }
}

function railX(trackIdx) {
  return (trackIdx - 3.5) * 1.48;
}

const RAIL_Y = -2.95;
const SLAB_Y = 2.35;

function setCubeColorAndScale(val, layerKey, isMasked) {
  if (isMasked) {
    tmpColor.setHex(0x111724);
    return { scale: 0.22, color: tmpColor };
  }
  if (layerKey === "actor_head") {
    const p = Math.max(0, Math.min(1, val));
    if (p < 0.015) {
      tmpColor.setHex(0x1b2436);
      return { scale: 0.34, color: tmpColor };
    }
    const t = Math.pow(p, 0.5);
    tmpColor.setRGB(0.05 + 0.2 * t, 0.55 + 0.45 * t, 0.75 + 0.25 * t);
    return { scale: 0.45 + 0.55 * t, color: tmpColor };
  }

  const mag = Math.abs(val);
  const norm = Math.min(1.0, mag / 1.45);
  if (norm < 0.06) {
    tmpColor.setHex(0x1c2536);
    return { scale: 0.30, color: tmpColor };
  }
  if (val >= 0) {
    tmpColor.setRGB(0.02 + 0.35 * norm * norm, 0.62 + 0.38 * norm, 0.85 + 0.15 * norm);
  } else {
    tmpColor.setRGB(0.88 + 0.12 * norm, 0.32 + 0.42 * norm, 0.08 + 0.18 * norm * norm);
  }
  return { scale: 0.38 + 0.56 * norm, color: tmpColor };
}

function clearGroup(grp) {
  while (grp.children.length > 0) {
    const child = grp.children[0];
    grp.remove(child);
    if (child.geometry) child.geometry.dispose();
    if (child.material) {
      if (Array.isArray(child.material)) child.material.forEach((m) => m.dispose());
      else child.material.dispose();
    }
  }
}

function addGlassFrame(grp, w, h, x, y, z, borderColor = 0x3b82f6) {
  const planeGeo = new THREE.PlaneGeometry(w, h);
  const planeMat = new THREE.MeshBasicMaterial({
    color: borderColor,
    transparent: true,
    opacity: 0.04,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  const plane = new THREE.Mesh(planeGeo, planeMat);
  plane.position.set(x, y, z);
  grp.add(plane);

  const edgeGeo = new THREE.EdgesGeometry(planeGeo);
  const edgeMat = new THREE.LineBasicMaterial({
    color: borderColor,
    transparent: true,
    opacity: 0.35,
  });
  const edges = new THREE.LineSegments(edgeGeo, edgeMat);
  edges.position.set(x, y, z);
  grp.add(edges);
}

function registerStageLabel(text, x, y, z, layerTag = "always", options = null) {
  const el = document.createElement("div");
  el.className = "stage-label";
  el.textContent = text;
  if (options && options.trackIdx !== undefined) {
    const t = options.trackIdx;
    el.classList.add("track-clickable");
    if (state.focusTrack === t) el.classList.add("active");
    if (options.masked) el.classList.add("masked");
    el.title =
      state.focusTrack === t
        ? `${text} (active track — click to return to All 8)`
        : `Click to focus ${text} track`;
    const stopProp = (ev) => ev.stopPropagation();
    el.addEventListener("pointerdown", stopProp);
    el.addEventListener("mousedown", stopProp);
    el.addEventListener("pointerenter", () => setHoveredTrack(t));
    el.addEventListener("pointerleave", () => setHoveredTrack(-1));
    el.addEventListener("click", (ev) => {
      ev.stopPropagation();
      selectTrack(t, { toggleIfActive: Boolean(options.toggleIfActive) });
    });
  }
  labelGroup.appendChild(el);
  const entry = { el, pos: new THREE.Vector3(x, y, z), layerTag };
  stageLabels.push(entry);
  return entry;
}

function selectTrack(trackIdx, { toggleIfActive = false } = {}) {
  const nextTrack = toggleIfActive && state.focusTrack === trackIdx ? -1 : trackIdx;
  if (state.focusTrack === nextTrack) return;
  state.focusTrack = nextTrack;
  state.hoveredTrack = -1;
  document.getElementById("tooltip").style.display = "none";
  buildTrackPills();
  rebuildScene();
}

function setHoveredTrack(trackIdx) {
  if (state.hoveredTrack === trackIdx) return;
  if (state.hoveredTrack >= 0 && railVisualMeshes[state.hoveredTrack]) {
    const prev = railVisualMeshes[state.hoveredTrack];
    prev.material.color.setHex(prev.userData.baseColor);
    prev.material.opacity = prev.userData.baseOpacity;
    prev.material.transparent = prev.userData.baseTransparent;
  }
  state.hoveredTrack = trackIdx;
  if (trackIdx >= 0 && railVisualMeshes[trackIdx]) {
    const cur = railVisualMeshes[trackIdx];
    cur.material.color.setHex(0xffffff);
    cur.material.opacity = 1.0;
    cur.material.transparent = false;
  }
}

// ---------------------------------------------------------------------------
// Scene Construction
// ---------------------------------------------------------------------------
function rebuildScene() {
  const metaFrame = getMetaFrame(state.frameIdx);
  if (!metaFrame) return;

  clearGroup(pitchGroup);
  clearGroup(railsGroup);
  clearGroup(attnGroup);
  clearGroup(slabGroup);
  clearGroup(rayGroup);
  attnArcGroup = new THREE.Group();
  attnGroup.add(attnArcGroup);
  labelGroup.innerHTML = "";
  stageLabels = [];
  trackHitTargets = [];
  railVisualMeshes = Array(8).fill(null);
  pitchPadMeshes = [];
  pitchCarMeshes = new Map();
  pitchBallMesh = null;
  pitchEgoHalo = null;
  top1RingMesh = null;
  actorHeadLabelEl = null;
  attnTileMeta = [];
  state.hoveredTrack = -1;

  if (neuronMesh) {
    rootGroup.remove(neuronMesh);
    neuronMesh.geometry.dispose();
    neuronMesh.material.dispose();
    neuronMesh = null;
  }
  if (attnTileMesh) {
    attnGroup.remove(attnTileMesh);
    attnTileMesh.geometry.dispose();
    attnTileMesh.material.dispose();
    attnTileMesh = null;
  }

  const Z = zCoords();
  const activeCkpt = state.ckptMode === "__diff__" ? getPrimaryCkptName() : state.ckptMode;
  const actFrame = getBaseFrame(activeCkpt, state.frameIdx);
  const validMask = metaFrame.valid_mask;
  const allTracksMode = state.focusTrack === -1;

  // 1) Z=0 Mini-Pitch
  pitchGroup.visible = state.layers.pitch;
  buildMiniPitch(metaFrame, Z.pitch);
  registerStageLabel("Z=0 Pitch & 34 Pads", 0, 5.7, Z.pitch, "pitch");

  // 2) 8 Parallel Residual Rails (Lower Deck)
  railsGroup.visible = state.layers.rails;
  buildResidualRails(validMask, Z);

  // 3) Attention Arcs & 4x(8x8) Head Tiles
  attnGroup.visible = state.layers.attn;
  buildAttentionVisuals(metaFrame, actFrame, validMask, Z);

  // 4) Collect all opaque InstancedMesh neuron cubes
  const cubes = [];
  const pushCube = (layerKey, blockIdx, trackIdx, neuronIdx, x, y, z, cubeSize) => {
    const { val, primVal, secVal, isDiff } = getNodeDisplayValues(layerKey, blockIdx, trackIdx, neuronIdx);
    const isMasked = trackIdx >= 0 && !validMask[trackIdx];
    const { scale, color } = setCubeColorAndScale(val, layerKey, isMasked);
    const id = cubes.length;
    cubes.push({
      x,
      y,
      z,
      s: cubeSize * scale,
      r: color.r,
      g: color.g,
      b: color.b,
    });
    const meta = {
      id,
      layerKey,
      blockIdx,
      trackIdx,
      neuronIdx,
      x,
      y,
      z,
      baseSize: cubeSize,
      val,
      primVal,
      secVal,
      isDiff,
      isMasked,
    };
    instanceMeta.push(meta);
    nodeLookup.set(findNodeKey(layerKey, blockIdx, trackIdx, neuronIdx), id);
  };

  instanceMeta = [];
  nodeLookup = new Map();

  const addGrid16x16 = (layerKey, blockIdx, trackIdx, cx, cy, cz, step = 0.27, cubeSize = 0.235, offsetIdx = 0) => {
    for (let i = 0; i < 256; i++) {
      const row = Math.floor(i / 16);
      const col = i % 16;
      const x = cx + (col - 7.5) * step;
      const y = cy + (7.5 - row) * step;
      pushCube(layerKey, blockIdx, trackIdx, offsetIdx + i, x, y, cz, cubeSize);
    }
  };

  const tracksToRender = allTracksMode ? [0, 1, 2, 3, 4, 5, 6, 7] : [state.focusTrack];

  if (!allTracksMode) {
    const t = state.focusTrack;
    const slotName = getArch().slot_names[t];

    // 26 Input feature cubes at Z.feat
    for (let fIdx = 0; fIdx < 26; fIdx++) {
      const row = Math.floor(fIdx / 13);
      const col = fIdx % 13;
      const x = (col - 6) * 0.34;
      const y = SLAB_Y + (0.5 - row) * 0.40;
      pushCube("feat", -1, t, fIdx, x, y, Z.feat, 0.27);
    }
    addGlassFrame(slabGroup, 4.8, 1.15, 0, SLAB_Y, Z.feat, 0x38bdf8);
    registerStageLabel(`${slotName} Features (26)`, 0, SLAB_Y + 0.95, Z.feat, "always");

    // in_proj (16x16)
    addGrid16x16("in_proj", -1, t, 0, SLAB_Y, Z.in_proj, 0.27, 0.235);
    addGlassFrame(slabGroup, 4.6, 4.6, 0, SLAB_Y, Z.in_proj, 0x38bdf8);
    registerStageLabel(`in_proj (${slotName} · 256) · All 8`, 0, SLAB_Y + 2.7, Z.in_proj, "always", {
      trackIdx: t,
      masked: !validMask[t],
      toggleIfActive: true,
    });

    // pad_out (16x16)
    addGrid16x16("pad_out", -1, t, 0, SLAB_Y, Z.pad_out, 0.27, 0.235);
    addGlassFrame(slabGroup, 4.6, 4.6, 0, SLAB_Y, Z.pad_out, 0xfacc15);
    registerStageLabel(`pad_cross_attn (${slotName} · 4h×34 → 256)`, 0, SLAB_Y + 2.7, Z.pad_out, "always");

    // Blocks 0..2
    for (let l = 0; l < 3; l++) {
      if (state.layers.mlp) {
        // 3 x (16x16) = 768 MLP neurons side-by-side
        for (let g = 0; g < 3; g++) {
          const gx = (g - 1) * 4.75;
          addGrid16x16("mlp", l, t, gx, SLAB_Y, Z.blocks[l].mlp, 0.265, 0.23, g * 256);
          addGlassFrame(slabGroup, 4.4, 4.4, gx, SLAB_Y, Z.blocks[l].mlp, 0x22d3ee);
        }
        registerStageLabel(`Block ${l} MLP (768 SiLU)`, 0, SLAB_Y + 2.6, Z.blocks[l].mlp, "mlp");
      }

      if (state.layers.resid) {
        addGrid16x16("resid", l, t, 0, SLAB_Y, Z.blocks[l].resid, 0.27, 0.235);
        addGlassFrame(slabGroup, 4.6, 4.6, 0, SLAB_Y, Z.blocks[l].resid, 0x60a5fa);
        registerStageLabel(`Block ${l} Resid (256)`, 0, SLAB_Y + 2.7, Z.blocks[l].resid, "resid");
      }
    }
  } else {
    // All 8 Tracks Overview: 8 compact columns along X
    const colSpacing = 4.9;
    for (const t of tracksToRender) {
      const cx = (t - 3.5) * colSpacing;
      const slotName = getArch().slot_names[t];
      addGrid16x16("in_proj", -1, t, cx, SLAB_Y, Z.in_proj, 0.21, 0.175);
      addGrid16x16("pad_out", -1, t, cx, SLAB_Y, Z.pad_out, 0.21, 0.175);
      for (let l = 0; l < 3; l++) {
        if (state.layers.mlp) {
          // Compact 24 x 32 grid per track per block
          for (let i = 0; i < 768; i++) {
            const row = Math.floor(i / 24);
            const col = i % 24;
            const x = cx + (col - 11.5) * 0.175;
            const y = SLAB_Y + (15.5 - row) * 0.175;
            pushCube("mlp", l, t, i, x, y, Z.blocks[l].mlp, 0.15);
          }
        }
        if (state.layers.resid) {
          addGrid16x16("resid", l, t, cx, SLAB_Y, Z.blocks[l].resid, 0.21, 0.175);
        }
      }
      registerStageLabel(slotName, cx, SLAB_Y + 3.25, Z.in_proj, "always", {
        trackIdx: t,
        masked: !validMask[t],
        toggleIfActive: false,
      });

      // Invisible column hit volume for easy direct track clicking in All 8 mode
      const colSpanZ = Z.blocks[2].resid - Z.in_proj + 3.0;
      const colHitGeo = new THREE.BoxGeometry(4.5, 5.6, colSpanZ);
      const colHitMat = new THREE.MeshBasicMaterial({ visible: false });
      const colHit = new THREE.Mesh(colHitGeo, colHitMat);
      colHit.position.set(cx, SLAB_Y, (Z.in_proj + Z.blocks[2].resid) * 0.5);
      colHit.userData = { trackIdx: t, kind: "column" };
      slabGroup.add(colHit);
      trackHitTargets.push(colHit);
    }
    addGlassFrame(slabGroup, 40.5, 4.8, 0, SLAB_Y, Z.in_proj, 0x38bdf8);
    addGlassFrame(slabGroup, 40.5, 4.8, 0, SLAB_Y, Z.pad_out, 0xfacc15);
    for (let l = 0; l < 3; l++) {
      if (state.layers.mlp) addGlassFrame(slabGroup, 40.5, 6.0, 0, SLAB_Y, Z.blocks[l].mlp, 0x22d3ee);
      if (state.layers.resid) addGlassFrame(slabGroup, 40.5, 4.8, 0, SLAB_Y, Z.blocks[l].resid, 0x60a5fa);
    }
    registerStageLabel("All 8 Tracks · Block 0..2", 0, SLAB_Y + 3.6, Z.blocks[1].mlp, "mlp");
  }

  // pool_in (2x2 grid of 16x16 = 1024: [Ego (TL), Ball (TR), Ctx (BL), Mean (BR)])
  const poolSlotColors = [0x22d3ee, 0xfacc15, 0x94a3b8, 0xa78bfa];
  const poolSlotNames = ["Ego", "Ball", "Ctx", "Mean"];
  const poolOffsets = [
    { px: -2.25, py: SLAB_Y + 2.25, ly: SLAB_Y + 4.55 },
    { px: 2.25, py: SLAB_Y + 2.25, ly: SLAB_Y + 4.55 },
    { px: -2.25, py: SLAB_Y - 2.25, ly: SLAB_Y - 4.55 },
    { px: 2.25, py: SLAB_Y - 2.25, ly: SLAB_Y - 4.55 },
  ];
  for (let p = 0; p < 4; p++) {
    const { px, py, ly } = poolOffsets[p];
    addGrid16x16("pool_in", -1, -1, px, py, Z.pool_in, 0.245, 0.215, p * 256);
    addGlassFrame(slabGroup, 4.2, 4.2, px, py, Z.pool_in, poolSlotColors[p]);
    registerStageLabel(poolSlotNames[p], px, ly, Z.pool_in, "always");
  }
  registerStageLabel("pool_in (2×2 · 1,024)", 0, SLAB_Y + 4.95, Z.pool_in, "always");

  // pool_proj (16x16 = 256)
  addGrid16x16("pool_out", -1, -1, 0, SLAB_Y, Z.pool_out, 0.27, 0.235);
  addGlassFrame(slabGroup, 4.6, 4.6, 0, SLAB_Y, Z.pool_out, 0xa78bfa);
  registerStageLabel("pool_proj (1024 → 256 SiLU)", 0, SLAB_Y + 2.7, Z.pool_out, "always");

  // actor_head (9 x 10 = 90 actions)
  const top1Idx = actFrame.top_actions[0].idx;
  for (let a = 0; a < 90; a++) {
    const row = Math.floor(a / 10);
    const col = a % 10;
    const x = (col - 4.5) * 0.49;
    const y = SLAB_Y + (4.0 - row) * 0.49;
    pushCube("actor_head", -1, -1, a, x, y, Z.actor_head, 0.40);

    if (a === top1Idx) {
      const ringGeo = new THREE.RingGeometry(0.24, 0.30, 24);
      const ringMat = new THREE.MeshBasicMaterial({ color: 0x34d399, side: THREE.DoubleSide });
      top1RingMesh = new THREE.Mesh(ringGeo, ringMat);
      top1RingMesh.position.set(x, y, Z.actor_head + 0.23);
      slabGroup.add(top1RingMesh);
    }
  }
  addGlassFrame(slabGroup, 5.3, 4.8, 0, SLAB_Y, Z.actor_head, 0x34d399);
  const headLbl = registerStageLabel(`actor_head (90) → ${actFrame.top_actions[0].label}`, 0, SLAB_Y + 2.9, Z.actor_head, "always");
  actorHeadLabelEl = headLbl.el;

  // Build single opaque InstancedMesh for all neuron cubes
  const boxGeo = new THREE.BoxGeometry(1, 1, 1);
  const boxMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: 0.35,
    metalness: 0.15,
    transparent: false,
    depthWrite: true,
  });
  neuronMesh = new THREE.InstancedMesh(boxGeo, boxMat, cubes.length);
  neuronMesh.instanceMatrix.setUsage(THREE.StaticDrawUsage);
  for (let i = 0; i < cubes.length; i++) {
    const c = cubes[i];
    dummy.position.set(c.x, c.y, c.z);
    dummy.scale.set(c.s, c.s, c.s);
    dummy.updateMatrix();
    neuronMesh.setMatrixAt(i, dummy.matrix);
    tmpColor.setRGB(c.r, c.g, c.b);
    neuronMesh.setColorAt(i, tmpColor);
  }
  neuronMesh.instanceMatrix.needsUpdate = true;
  if (neuronMesh.instanceColor) neuronMesh.instanceColor.needsUpdate = true;
  rootGroup.add(neuronMesh);

  // Restore or clear selection cleanly
  if (state.selectedNode) {
    const key = findNodeKey(
      state.selectedNode.layerKey,
      state.selectedNode.blockIdx,
      state.selectedNode.trackIdx,
      state.selectedNode.neuronIdx
    );
    const newId = nodeLookup.get(key);
    if (newId !== undefined) {
      state.selectedNode = instanceMeta[newId];
    } else {
      state.selectedNode = null;
    }
  }

  refreshCausalRays();
  updateInspectorUI();
  updateStageLabels();
}

function buildMiniPitch(metaFrame, zPitch) {
  const pitchW = 8.2;
  const pitchH = 10.24;
  const scaleX = (wx) => (wx / 4096.0) * (pitchW * 0.5);
  const scaleY = (wy) => (wy / 5120.0) * (pitchH * 0.5);

  // Pitch floor & crisp markings
  const boardGeo = new THREE.PlaneGeometry(pitchW, pitchH);
  const boardMat = new THREE.MeshBasicMaterial({
    color: 0x0b1526,
    transparent: true,
    opacity: 0.88,
    side: THREE.DoubleSide,
  });
  const board = new THREE.Mesh(boardGeo, boardMat);
  board.position.set(0, 0, zPitch);
  pitchGroup.add(board);

  const linePts = [
    // Perimeter
    new THREE.Vector3(-pitchW / 2, -pitchH / 2, zPitch + 0.02),
    new THREE.Vector3(pitchW / 2, -pitchH / 2, zPitch + 0.02),
    new THREE.Vector3(pitchW / 2, -pitchH / 2, zPitch + 0.02),
    new THREE.Vector3(pitchW / 2, pitchH / 2, zPitch + 0.02),
    new THREE.Vector3(pitchW / 2, pitchH / 2, zPitch + 0.02),
    new THREE.Vector3(-pitchW / 2, pitchH / 2, zPitch + 0.02),
    new THREE.Vector3(-pitchW / 2, pitchH / 2, zPitch + 0.02),
    new THREE.Vector3(-pitchW / 2, -pitchH / 2, zPitch + 0.02),
    // Midfield line
    new THREE.Vector3(-pitchW / 2, 0, zPitch + 0.02),
    new THREE.Vector3(pitchW / 2, 0, zPitch + 0.02),
  ];
  const lineGeo = new THREE.BufferGeometry().setFromPoints(linePts);
  pitchGroup.add(new THREE.LineSegments(lineGeo, new THREE.LineBasicMaterial({ color: 0x3b608c })));

  // Goal bars (Blue -Y, Orange +Y)
  const makeGoal = (gy, col) => {
    const gGeo = new THREE.BoxGeometry(1.9, 0.16, 0.25);
    const gMat = new THREE.MeshBasicMaterial({ color: col });
    const mesh = new THREE.Mesh(gGeo, gMat);
    mesh.position.set(0, gy, zPitch + 0.12);
    pitchGroup.add(mesh);
  };
  makeGoal(-pitchH / 2, 0x3b82f6);
  makeGoal(pitchH / 2, 0xf97316);

  // 34 Boost Pads
  const pads = metaFrame.pitch.pads;
  pitchPadMeshes = [];
  for (let k = 0; k < pads.length; k++) {
    const pad = pads[k];
    const px = scaleX(pad.pos[0]);
    const py = scaleY(pad.pos[1]);
    const r = pad.is_big ? 0.16 : 0.095;
    const pGeo = new THREE.CylinderGeometry(r, r, 0.08, pad.is_big ? 8 : 6);
    const pMat = new THREE.MeshStandardMaterial({
      color: pad.is_active ? (pad.is_big ? 0xfacc15 : 0xf59e0b) : 0x293548,
      emissive: pad.is_active ? 0x854d0e : 0x000000,
      roughness: 0.4,
    });
    const pMesh = new THREE.Mesh(pGeo, pMat);
    pMesh.rotation.x = Math.PI / 2;
    pMesh.position.set(px, py, zPitch + 0.06);
    pMesh.userData = { isBig: pad.is_big };
    pitchGroup.add(pMesh);
    pitchPadMeshes.push(pMesh);
  }

  // Cars & Ball
  for (const ent of metaFrame.pitch.entities) {
    if (!ent.valid || ent.slot === 7) continue;
    const ex = scaleX(ent.pos[0]);
    const ey = scaleY(ent.pos[1]);
    const ez = zPitch + 0.15 + (ent.pos[2] / 2044.0) * 1.4;

    if (ent.slot === 1) {
      const bGeo = new THREE.SphereGeometry(0.24, 16, 16);
      const bMat = new THREE.MeshStandardMaterial({
        color: 0xfef08a,
        emissive: 0xca8a04,
        roughness: 0.25,
      });
      const ball = new THREE.Mesh(bGeo, bMat);
      ball.position.set(ex, ey, ez);
      ball.userData = { trackIdx: ent.slot, kind: "pitch_entity" };
      pitchGroup.add(ball);
      trackHitTargets.push(ball);
      pitchBallMesh = ball;
    } else {
      const isBlue = ent.slot === 0 || ent.slot === 2 || ent.slot === 3;
      const carColor = ent.slot === 0 ? 0x22d3ee : isBlue ? 0x3b82f6 : 0xf97316;
      const cGeo = new THREE.BoxGeometry(0.28, 0.42, 0.16);
      const cMat = new THREE.MeshStandardMaterial({
        color: carColor,
        emissive: ent.slot === 0 ? 0x0e7490 : 0x000000,
        roughness: 0.35,
      });
      const car = new THREE.Mesh(cGeo, cMat);
      car.position.set(ex, ey, ez);
      if (ent.fwd) {
        const yaw = Math.atan2(ent.fwd[0], ent.fwd[1]);
        car.rotation.z = -yaw;
      }
      car.userData = { trackIdx: ent.slot, kind: "pitch_entity" };
      pitchGroup.add(car);
      trackHitTargets.push(car);
      pitchCarMeshes.set(ent.slot, car);

      if (ent.slot === 0) {
        const haloGeo = new THREE.RingGeometry(0.30, 0.36, 20);
        const haloMat = new THREE.MeshBasicMaterial({ color: 0x22d3ee, side: THREE.DoubleSide });
        const halo = new THREE.Mesh(haloGeo, haloMat);
        halo.position.set(ex, ey, ez + 0.09);
        halo.userData = { trackIdx: ent.slot, kind: "pitch_entity" };
        pitchGroup.add(halo);
        trackHitTargets.push(halo);
        pitchEgoHalo = halo;
      }
    }
  }
}

function updateMiniPitchInPlace(metaFrame, zPitch) {
  const pitchW = 8.2;
  const pitchH = 10.24;
  const scaleX = (wx) => (wx / 4096.0) * (pitchW * 0.5);
  const scaleY = (wy) => (wy / 5120.0) * (pitchH * 0.5);

  const pads = metaFrame.pitch.pads;
  for (let k = 0; k < pitchPadMeshes.length && k < pads.length; k++) {
    const pad = pads[k];
    const pm = pitchPadMeshes[k];
    pm.position.set(scaleX(pad.pos[0]), scaleY(pad.pos[1]), zPitch + 0.06);
    pm.material.color.setHex(pad.is_active ? (pad.is_big ? 0xfacc15 : 0xf59e0b) : 0x293548);
    pm.material.emissive.setHex(pad.is_active ? 0x854d0e : 0x000000);
  }

  for (const ent of metaFrame.pitch.entities) {
    if (!ent.valid || ent.slot === 7) continue;
    const ex = scaleX(ent.pos[0]);
    const ey = scaleY(ent.pos[1]);
    const ez = zPitch + 0.15 + (ent.pos[2] / 2044.0) * 1.4;
    if (ent.slot === 1 && pitchBallMesh) {
      pitchBallMesh.position.set(ex, ey, ez);
    } else {
      const car = pitchCarMeshes.get(ent.slot);
      if (car) {
        car.position.set(ex, ey, ez);
        if (ent.fwd) car.rotation.z = -Math.atan2(ent.fwd[0], ent.fwd[1]);
      }
      if (ent.slot === 0 && pitchEgoHalo) {
        pitchEgoHalo.position.set(ex, ey, ez + 0.09);
      }
    }
  }
}

function buildResidualRails(validMask, Z) {
  const zEnd = Z.pool_in;
  for (let t = 0; t < 8; t++) {
    const x = railX(t);
    const active = validMask[t];
    const isFocused = state.focusTrack === -1 || state.focusTrack === t;
    const col = TRACK_COLORS[t];

    const pts = [
      new THREE.Vector3(x, RAIL_Y, Z.in_proj),
      new THREE.Vector3(x, RAIL_Y, Z.pad_out),
      new THREE.Vector3(x, RAIL_Y, Z.blocks[0].resid),
      new THREE.Vector3(x, RAIL_Y, Z.blocks[1].resid),
      new THREE.Vector3(x, RAIL_Y, Z.blocks[2].resid),
      new THREE.Vector3(x, RAIL_Y, zEnd),
    ];
    const curve = new THREE.CatmullRomCurve3(pts);
    const radius = isFocused && active ? 0.075 : 0.032;
    const baseColor = active ? col : 0x1e293b;
    const baseTransparent = !isFocused || !active;
    const baseOpacity = !active ? 0.25 : isFocused ? 1.0 : 0.38;
    const tubeGeo = new THREE.TubeGeometry(curve, 32, radius, 6, false);
    const tubeMat = new THREE.MeshBasicMaterial({
      color: baseColor,
      transparent: baseTransparent,
      opacity: baseOpacity,
    });
    const railMesh = new THREE.Mesh(tubeGeo, tubeMat);
    railMesh.userData = { baseColor, baseTransparent, baseOpacity };
    railsGroup.add(railMesh);
    railVisualMeshes[t] = railMesh;

    // Generous invisible hit envelope along each residual rail for effortless 3D clicking
    const hitGeo = new THREE.TubeGeometry(curve, 16, 0.38, 6, false);
    const hitMat = new THREE.MeshBasicMaterial({ visible: false });
    const hitMesh = new THREE.Mesh(hitGeo, hitMat);
    hitMesh.userData = { trackIdx: t, kind: "rail" };
    railsGroup.add(hitMesh);
    trackHitTargets.push(hitMesh);

    // Entry line from Mini-Pitch entity to rail start
    if (active) {
      const linkGeo = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(x * 0.4, -1.5, Z.pitch + 0.1),
        new THREE.Vector3(x, RAIL_Y, Z.in_proj),
      ]);
      railsGroup.add(
        new THREE.Line(
          linkGeo,
          new THREE.LineBasicMaterial({ color: col, transparent: true, opacity: isFocused ? 0.45 : 0.15 })
        )
      );
    }

    // Vertical tap connecting focused rail to upper deck slabs
    if (state.focusTrack === t && active) {
      const zStops = [Z.in_proj, Z.pad_out, Z.blocks[0].resid, Z.blocks[1].resid, Z.blocks[2].resid];
      for (const zs of zStops) {
        const tapGeo = new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(x, RAIL_Y, zs),
          new THREE.Vector3(0, SLAB_Y - 2.3, zs),
        ]);
        railsGroup.add(
          new THREE.Line(tapGeo, new THREE.LineBasicMaterial({ color: col, transparent: true, opacity: 0.45 }))
        );
      }
    }

    registerStageLabel(getArch().slot_names[t], x, RAIL_Y - 0.55, Z.in_proj - 0.4, "rails", {
      trackIdx: t,
      masked: !active,
      toggleIfActive: true,
    });
  }

  // Converging pool rails from Block 2 -> 2x2 pool_in slots [Ego(TL), Ball(TR), Context(BL), Mean(BR)]
  const poolTargets = [
    { t: 0, px: -2.25, py: SLAB_Y + 0.15 },
    { t: 1, px: 2.25, py: SLAB_Y + 0.15 },
    { t: 7, px: -2.25, py: SLAB_Y - 4.35 },
  ];
  for (const pt of poolTargets) {
    const pGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(railX(pt.t), RAIL_Y, Z.blocks[2].resid),
      new THREE.Vector3(pt.px, pt.py, Z.pool_in),
    ]);
    railsGroup.add(new THREE.Line(pGeo, new THREE.LineBasicMaterial({ color: TRACK_COLORS[pt.t], transparent: true, opacity: 0.6 })));
  }
  for (let t = 0; t < 8; t++) {
    if (!validMask[t]) continue;
    const mGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(railX(t), RAIL_Y, Z.blocks[2].resid),
      new THREE.Vector3(2.25, SLAB_Y - 4.35, Z.pool_in),
    ]);
    railsGroup.add(new THREE.Line(mGeo, new THREE.LineBasicMaterial({ color: 0xa78bfa, transparent: true, opacity: 0.25 })));
  }
}

function rebuildAttentionArcs(metaFrame, actFrame, validMask, Z) {
  clearGroup(attnArcGroup);
  const s = getQuantScale();
  const focusT = state.focusTrack;
  const pitchW = 8.2;
  const pitchH = 10.24;

  // 1) Pad Cross-Attention Arcs (Z.pad_attn -> Z=0 Mini-Pitch pads)
  const padAttn = actFrame.pad_attn_q; // [4, 8, 34]
  const pads = metaFrame.pitch.pads;
  for (let t = 0; t < 8; t++) {
    if (!validMask[t]) continue;
    if (focusT !== -1 && focusT !== t) continue;
    const sx = railX(t);
    for (let h = 0; h < 4; h++) {
      const pairs = [];
      for (let p = 0; p < 34; p++) {
        const w = qVal(padAttn, (h * 8 + t) * 34 + p, s);
        if (w > 0.065) pairs.push({ p, w });
      }
      pairs.sort((a, b) => b.w - a.w);
      for (const item of pairs.slice(0, 3)) {
        const pad = pads[item.p];
        const px = (pad.pos[0] / 4096.0) * (pitchW * 0.5);
        const py = (pad.pos[1] / 5120.0) * (pitchH * 0.5);
        const curve = new THREE.QuadraticBezierCurve3(
          new THREE.Vector3(sx, RAIL_Y, Z.pad_attn),
          new THREE.Vector3((sx + px) * 0.5, RAIL_Y - 1.8 - h * 0.35, Z.pad_attn * 0.48),
          new THREE.Vector3(px, py, Z.pitch + 0.08)
        );
        const geo = new THREE.BufferGeometry().setFromPoints(curve.getPoints(18));
        const mat = new THREE.LineBasicMaterial({
          color: HEAD_COLORS[h],
          transparent: true,
          opacity: Math.min(0.95, 0.22 + item.w * 1.4),
        });
        attnArcGroup.add(new THREE.Line(geo, mat));
      }
    }
  }

  // 2) Cross-Track Self-Attention Arcs
  for (let l = 0; l < 3; l++) {
    const zAttn = Z.blocks[l].attn;
    const sa = actFrame.blocks[l].self_attn_q; // [4, 8, 8]
    for (let q = 0; q < 8; q++) {
      if (!validMask[q]) continue;
      if (focusT !== -1 && focusT !== q) continue;
      for (let h = 0; h < 4; h++) {
        for (let k = 0; k < 8; k++) {
          if (!validMask[k] || k === q) continue;
          const w = qVal(sa, (h * 8 + q) * 8 + k, s);
          if (w < 0.11) continue;
          const x1 = railX(q);
          const x2 = railX(k);
          const archH = 0.7 + Math.abs(k - q) * 0.42 + h * 0.18;
          const curve = new THREE.QuadraticBezierCurve3(
            new THREE.Vector3(x1, RAIL_Y, zAttn),
            new THREE.Vector3((x1 + x2) * 0.5, RAIL_Y + archH, zAttn),
            new THREE.Vector3(x2, RAIL_Y, zAttn)
          );
          const geo = new THREE.BufferGeometry().setFromPoints(curve.getPoints(16));
          const mat = new THREE.LineBasicMaterial({
            color: HEAD_COLORS[h],
            transparent: true,
            opacity: Math.min(0.95, 0.2 + w * 1.2),
          });
          attnArcGroup.add(new THREE.Line(geo, mat));
        }
      }
    }
  }
}

function buildAttentionVisuals(metaFrame, actFrame, validMask, Z) {
  const s = getQuantScale();
  rebuildAttentionArcs(metaFrame, actFrame, validMask, Z);

  // Self-Attention Head Matrices (4 x 8x8 per block)
  attnTileMeta = [];
  for (let l = 0; l < 3; l++) {
    const zAttn = Z.blocks[l].attn;
    const sa = actFrame.blocks[l].self_attn_q; // [4, 8, 8]

    for (let h = 0; h < 4; h++) {
      const hx = (h - 1.5) * 2.25;
      const hy = RAIL_Y - 1.6;
      for (let q = 0; q < 8; q++) {
        for (let k = 0; k < 8; k++) {
          const w = qVal(sa, (h * 8 + q) * 8 + k, s);
          const x = hx + (k - 3.5) * 0.16;
          const y = hy + (3.5 - q) * 0.16;
          attnTileMeta.push({ x, y, z: zAttn, w, l, h, q, k, valid: validMask[q] && validMask[k] });
        }
      }
    }
    registerStageLabel(`Blk ${l} Self-Attn (4h · 8×8)`, 0, RAIL_Y - 2.75, zAttn, "attn");
  }

  // Opaque InstancedMesh for all 12 * 8 * 8 = 768 attention matrix cells
  const cellGeo = new THREE.BoxGeometry(0.14, 0.14, 0.08);
  const cellMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
  attnTileMesh = new THREE.InstancedMesh(cellGeo, cellMat, attnTileMeta.length);
  for (let i = 0; i < attnTileMeta.length; i++) {
    const tc = attnTileMeta[i];
    dummy.position.set(tc.x, tc.y, tc.z);
    const sc = tc.valid ? 0.45 + 0.55 * Math.min(1, tc.w * 2.0) : 0.25;
    dummy.scale.set(sc, sc, 1);
    dummy.updateMatrix();
    attnTileMesh.setMatrixAt(i, dummy.matrix);

    if (!tc.valid) {
      tmpColor.setHex(0x111724);
    } else {
      tmpColor.setHex(HEAD_COLORS[tc.h]).multiplyScalar(0.15 + 0.85 * Math.min(1, tc.w * 2.2));
    }
    attnTileMesh.setColorAt(i, tmpColor);
  }
  attnTileMesh.instanceMatrix.needsUpdate = true;
  if (attnTileMesh.instanceColor) attnTileMesh.instanceColor.needsUpdate = true;
  attnGroup.add(attnTileMesh);
}

function updateAttentionInPlace(metaFrame, actFrame, validMask, Z) {
  if (!state.layers.attn) return;
  const s = getQuantScale();
  if (attnTileMesh) {
    for (let i = 0; i < attnTileMeta.length; i++) {
      const tc = attnTileMeta[i];
      const sa = actFrame.blocks[tc.l].self_attn_q;
      const w = qVal(sa, (tc.h * 8 + tc.q) * 8 + tc.k, s);
      const valid = validMask[tc.q] && validMask[tc.k];
      dummy.position.set(tc.x, tc.y, tc.z);
      const sc = valid ? 0.45 + 0.55 * Math.min(1, w * 2.0) : 0.25;
      dummy.scale.set(sc, sc, 1);
      dummy.updateMatrix();
      attnTileMesh.setMatrixAt(i, dummy.matrix);
      if (!valid) {
        tmpColor.setHex(0x111724);
      } else {
        tmpColor.setHex(HEAD_COLORS[tc.h]).multiplyScalar(0.15 + 0.85 * Math.min(1, w * 2.2));
      }
      attnTileMesh.setColorAt(i, tmpColor);
    }
    attnTileMesh.instanceMatrix.needsUpdate = true;
    if (attnTileMesh.instanceColor) attnTileMesh.instanceColor.needsUpdate = true;
  }
  rebuildAttentionArcs(metaFrame, actFrame, validMask, Z);
}

function updateFrameInPlace() {
  const metaFrame = getMetaFrame(state.frameIdx);
  if (!metaFrame || !neuronMesh) {
    rebuildScene();
    return;
  }
  const activeCkpt = state.ckptMode === "__diff__" ? getPrimaryCkptName() : state.ckptMode;
  const actFrame = getBaseFrame(activeCkpt, state.frameIdx);
  const validMask = metaFrame.valid_mask;
  const Z = zCoords();

  // 1) Update all neuron cubes in place (0.5 ms, zero geometry alloc)
  for (let i = 0; i < instanceMeta.length; i++) {
    const m = instanceMeta[i];
    const { val, primVal, secVal, isDiff } = getNodeDisplayValues(
      m.layerKey,
      m.blockIdx,
      m.trackIdx,
      m.neuronIdx
    );
    const isMasked = m.trackIdx >= 0 && !validMask[m.trackIdx];
    m.val = val;
    m.primVal = primVal;
    m.secVal = secVal;
    m.isDiff = isDiff;
    m.isMasked = isMasked;

    const { scale, color } = setCubeColorAndScale(val, m.layerKey, isMasked);
    const s = m.baseSize * scale;
    dummy.position.set(m.x, m.y, m.z);
    dummy.scale.set(s, s, s);
    dummy.updateMatrix();
    neuronMesh.setMatrixAt(i, dummy.matrix);
    neuronMesh.setColorAt(i, color);
  }
  neuronMesh.instanceMatrix.needsUpdate = true;
  if (neuronMesh.instanceColor) neuronMesh.instanceColor.needsUpdate = true;

  // 2) Update Mini-Pitch cars, ball, and pads in place
  if (state.layers.pitch) {
    updateMiniPitchInPlace(metaFrame, Z.pitch);
  }

  // 3) Update Attention tiles & arcs in place
  updateAttentionInPlace(metaFrame, actFrame, validMask, Z);

  // 4) Update Top-1 Action ring & label
  const top1 = actFrame.top_actions[0];
  if (top1RingMesh) {
    const row = Math.floor(top1.idx / 10);
    const col = top1.idx % 10;
    top1RingMesh.position.set((col - 4.5) * 0.49, SLAB_Y + (4.0 - row) * 0.49, Z.actor_head + 0.23);
  }
  if (actorHeadLabelEl) {
    actorHeadLabelEl.textContent = `actor_head (90) → ${top1.label}`;
  }

  // 5) Update selected causal rays & inspector + transport UI
  refreshCausalRays();
  updateInspectorUI();
  updateTransportUI();
}

function computeCircuitCascade(rootMeta, beamK = 5) {
  const maxHops = 12;
  const runDir = (isUp) => {
    const edges = [];
    const visitedNodes = new Map(); // key -> { meta, score, hop }
    const actionImpact = new Map(); // actionIdx -> signed attribution
    let frontier = new Map();
    const rootKey = findNodeKey(rootMeta.layerKey, rootMeta.blockIdx, rootMeta.trackIdx, rootMeta.neuronIdx);
    frontier.set(rootKey, {
      layerKey: rootMeta.layerKey,
      blockIdx: rootMeta.blockIdx,
      trackIdx: rootMeta.trackIdx,
      neuronIdx: rootMeta.neuronIdx,
      score: 1.0,
    });

    for (let hop = 0; hop < maxHops && frontier.size > 0; hop++) {
      const nextMap = new Map();
      for (const [srcKey, node] of frontier.entries()) {
        const linksObj = computeTopLinks(node, 16);
        const links = isUp ? linksObj.up : linksObj.down;
        if (links.length === 0) continue;

        let denom = 0.0;
        for (const l of links) denom += Math.abs(l.contrib);
        if (denom < 1e-6) continue;

        for (const l of links) {
          const share = Math.abs(l.contrib) / denom;
          const childScore = node.score * share;
          if (childScore < 0.008) continue;
          const dstKey = findNodeKey(l.layerKey, l.blockIdx, l.trackIdx, l.neuronIdx);
          const sign = l.contrib >= 0 ? 1 : -1;

          edges.push({
            fromKey: srcKey,
            toKey: dstKey,
            score: childScore,
            hop,
            sign,
          });

          if (!isUp && l.layerKey === "actor_head") {
            actionImpact.set(l.neuronIdx, (actionImpact.get(l.neuronIdx) || 0) + childScore * sign);
          }

          const prev = nextMap.get(dstKey);
          if (prev) {
            prev.score += childScore;
          } else {
            nextMap.set(dstKey, {
              layerKey: l.layerKey,
              blockIdx: l.blockIdx,
              trackIdx: l.trackIdx,
              neuronIdx: l.neuronIdx,
              score: childScore,
            });
          }
        }
      }

      if (nextMap.size === 0) break;
      const pruned = Array.from(nextMap.entries())
        .sort((a, b) => b[1].score - a[1].score)
        .slice(0, beamK);

      frontier = new Map();
      for (const [k2, n2] of pruned) {
        frontier.set(k2, n2);
        const existing = visitedNodes.get(k2);
        if (!existing || n2.score > existing.score) {
          visitedNodes.set(k2, { ...n2, hop });
        }
      }
    }

    const keptKeys = new Set([rootKey, ...visitedNodes.keys()]);
    const filteredEdges = edges.filter((e) => keptKeys.has(e.fromKey) && keptKeys.has(e.toKey));
    return { edges: filteredEdges, visitedNodes, actionImpact };
  };

  return {
    up: runDir(true),
    down: runDir(false),
  };
}

// ---------------------------------------------------------------------------
// Selection Rays & Residual Rail Highlight
// ---------------------------------------------------------------------------
function refreshCausalRays() {
  clearGroup(rayGroup);
  if (!state.selectedNode) return;

  const sel = state.selectedNode;

  // Selection bright bounding cube
  const selGeo = new THREE.BoxGeometry(0.34, 0.34, 0.34);
  const selEdge = new THREE.EdgesGeometry(selGeo);
  const selWire = new THREE.LineSegments(selEdge, new THREE.LineBasicMaterial({ color: 0xffffff }));
  selWire.position.set(sel.x, sel.y, sel.z);
  rayGroup.add(selWire);

  if (state.circuitMode === "circuit") {
    const cascade = computeCircuitCascade(sel, state.circuitBeamK);
    const drawCascade = (res, colorHex, isUpstream) => {
      for (const e of res.edges) {
        const idA = nodeLookup.get(e.fromKey);
        const idB = nodeLookup.get(e.toKey);
        if (idA === undefined || idB === undefined) continue;
        const nA = instanceMeta[idA];
        const nB = instanceMeta[idB];
        const fade = Math.pow(0.82, e.hop);
        const opacity = Math.max(0.16, Math.min(0.95, (0.22 + 0.78 * Math.min(1, e.score * 2.5)) * fade));
        const midZ = (nA.z + nB.z) * 0.5;
        const curve = new THREE.QuadraticBezierCurve3(
          new THREE.Vector3(nA.x, nA.y, nA.z),
          new THREE.Vector3((nA.x + nB.x) * 0.5, (nA.y + nB.y) * 0.5 + (isUpstream ? 0.38 : -0.38), midZ),
          new THREE.Vector3(nB.x, nB.y, nB.z)
        );
        const geo = new THREE.BufferGeometry().setFromPoints(curve.getPoints(12));
        const mat = new THREE.LineBasicMaterial({ color: colorHex, transparent: true, opacity });
        rayGroup.add(new THREE.Line(geo, mat));
      }
      const boxGeo = new THREE.BoxGeometry(0.28, 0.28, 0.28);
      const boxEdge = new THREE.EdgesGeometry(boxGeo);
      for (const key of res.visitedNodes.keys()) {
        const nid = nodeLookup.get(key);
        if (nid === undefined) continue;
        const m = instanceMeta[nid];
        const wMesh = new THREE.LineSegments(
          boxEdge,
          new THREE.LineBasicMaterial({ color: colorHex, transparent: true, opacity: 0.72 })
        );
        wMesh.position.set(m.x, m.y, m.z);
        rayGroup.add(wMesh);
      }
    };
    drawCascade(cascade.up, 0x38bdf8, true);
    drawCascade(cascade.down, 0xfb923c, false);
  } else {
    const { up, down } = computeTopLinks(sel, 16);
    const drawLinks = (links, colorHex, isUpstream) => {
      if (links.length === 0) return;
      const maxAbs = Math.max(1e-6, ...links.map((l) => Math.abs(l.contrib)));
      for (const l of links) {
        const targetId = nodeLookup.get(findNodeKey(l.layerKey, l.blockIdx, l.trackIdx, l.neuronIdx));
        if (targetId === undefined) continue;
        const dst = instanceMeta[targetId];
        const strength = Math.min(1.0, Math.abs(l.contrib) / maxAbs);
        const midZ = (sel.z + dst.z) * 0.5;
        const curve = new THREE.QuadraticBezierCurve3(
          new THREE.Vector3(sel.x, sel.y, sel.z),
          new THREE.Vector3((sel.x + dst.x) * 0.5, (sel.y + dst.y) * 0.5 + (isUpstream ? 0.45 : -0.45), midZ),
          new THREE.Vector3(dst.x, dst.y, dst.z)
        );
        const geo = new THREE.BufferGeometry().setFromPoints(curve.getPoints(14));
        const mat = new THREE.LineBasicMaterial({
          color: colorHex,
          transparent: true,
          opacity: 0.25 + 0.75 * strength,
        });
        rayGroup.add(new THREE.Line(geo, mat));
      }
    };
    drawLinks(up, 0x38bdf8, true);    // Cyan upstream
    drawLinks(down, 0xfb923c, false); // Orange downstream
  }

  // Highlight active track residual rail segment
  if (sel.trackIdx >= 0) {
    const Z = zCoords();
    const rx = railX(sel.trackIdx);
    const hlGeo = new THREE.CylinderGeometry(0.11, 0.11, Z.pool_in - Z.in_proj, 8);
    const hlMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.42,
    });
    const hl = new THREE.Mesh(hlGeo, hlMat);
    hl.rotation.x = Math.PI / 2;
    hl.position.set(rx, RAIL_Y, (Z.in_proj + Z.pool_in) * 0.5);
    rayGroup.add(hl);
  }
}

// ---------------------------------------------------------------------------
// Inspector & HUD Updates
// ---------------------------------------------------------------------------
function updateInspectorUI() {
  const metaF = getMetaFrame(state.frameIdx);
  const activeCkpt = state.ckptMode === "__diff__" ? getPrimaryCkptName() : state.ckptMode;
  const actF = getBaseFrame(activeCkpt, state.frameIdx);

  const egoEnt = metaF.pitch.entities[0];
  const ballEnt = metaF.pitch.entities[1];
  const frameGrid = document.getElementById("frame-meta-grid");
  frameGrid.innerHTML = `
    <span class="kv-k">Mode / Mirror</span>
    <span class="kv-v">${metaF.mode} · ${metaF.x_mirrored ? "X-Mirrored" : "Canonical"}</span>
    <span class="kv-k">Ego Boost / Gnd</span>
    <span class="kv-v">${egoEnt.boost.toFixed(0)}% · ${egoEnt.on_ground ? "Ground" : "Airborne"}</span>
    <span class="kv-k">Ball (x,y,z)</span>
    <span class="kv-v">${ballEnt.pos.map((v) => Math.round(v)).join(", ")}</span>
    <span class="kv-k">Critic V_sparse</span>
    <span class="kv-v">${actF.critic.v_sparse.toFixed(3)} (shape ${actF.critic.v_shape.toFixed(3)})</span>
  `;

  const barsEl = document.getElementById("top-actions-bars");
  barsEl.innerHTML = actF.top_actions
    .map(
      (a) => `
      <div class="action-row">
        <span title="Action #${a.idx}">${a.label}</span>
        <div class="action-bar-bg"><div class="action-bar-fill" style="width:${(a.prob * 100).toFixed(1)}%"></div></div>
        <span style="text-align:right">${(a.prob * 100).toFixed(1)}%</span>
      </div>`
    )
    .join("");

  const emptyBox = document.getElementById("selection-empty");
  const detailsBox = document.getElementById("selection-details");
  const clearBtn = document.getElementById("clear-sel-btn");

  if (!state.selectedNode) {
    emptyBox.style.display = "block";
    detailsBox.style.display = "none";
    clearBtn.style.display = "none";
    return;
  }

  emptyBox.style.display = "none";
  detailsBox.style.display = "flex";
  clearBtn.style.display = "inline-block";

  const sel = state.selectedNode;
  const valClass = sel.val >= 0 ? "pos" : "neg";
  const secName = getSecondaryCkptName();
  const selGrid = document.getElementById("sel-meta-grid");
  selGrid.innerHTML = `
    <span class="kv-k">Node</span>
    <span class="kv-v">${formatNodeName(sel)}</span>
    <span class="kv-k">${sel.isDiff ? "Diff (Δ)" : "Activation"}</span>
    <span class="kv-v ${valClass}">${sel.val >= 0 ? "+" : ""}${sel.val.toFixed(4)}</span>
    ${
      secName
        ? `<span class="kv-k">${getPrimaryCkptName()} / ${secName}</span>
           <span class="kv-v">${sel.primVal.toFixed(3)} / ${sel.secVal.toFixed(3)}</span>`
        : ""
    }
  `;

  const { up, down, geva } = computeTopLinks(sel, 16);

  const circuitSec = document.getElementById("circuit-summary-section");
  const circuitList = document.getElementById("circuit-impact-list");
  if (state.circuitMode === "circuit") {
    const cascade = computeCircuitCascade(sel, state.circuitBeamK);
    const arch = getArch();
    const impacts = Array.from(cascade.actionImpact.entries())
      .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
      .slice(0, 6);
    circuitSec.style.display = "flex";
    const summaryRow = `<div style="font-size:11px;color:#94a3b8;padding:2px 0 4px;">Top-${state.circuitBeamK} cascade: ${cascade.up.visitedNodes.size} upstream · ${cascade.down.visitedNodes.size} downstream nodes</div>`;
    if (impacts.length > 0) {
      circuitList.innerHTML =
        summaryRow +
        impacts
          .map(([actIdx, val]) => {
            const cls = val >= 0 ? "link-val-pos" : "link-val-neg";
            return `
              <div class="link-item" data-jump-action="${actIdx}">
                <span class="link-name">#${actIdx} ${arch.action_labels[actIdx]}</span>
                <span class="${cls}">${val >= 0 ? "+" : ""}${(val * 100).toFixed(1)}% share</span>
              </div>`;
          })
          .join("");
      circuitList.querySelectorAll("[data-jump-action]").forEach((row) => {
        row.addEventListener("click", () => {
          const id = nodeLookup.get(findNodeKey("actor_head", -1, -1, Number(row.dataset.jumpAction)));
          if (id !== undefined) {
            state.selectedNode = instanceMeta[id];
            refreshCausalRays();
            updateInspectorUI();
          }
        });
      });
    } else {
      circuitList.innerHTML =
        summaryRow + `<div style="color:#64748b;font-size:11px;">No direct path reached actor_head within beam.</div>`;
    }
  } else {
    circuitSec.style.display = "none";
  }

  const gevaSec = document.getElementById("geva-section");
  const gevaList = document.getElementById("geva-list");
  if (geva.length > 0) {
    gevaSec.style.display = "flex";
    gevaList.innerHTML = geva
      .map(
        (g) => `
        <div class="link-item" data-jump-action="${g.actionIdx}">
          <span class="link-name">#${g.actionIdx} ${g.label}</span>
          <span class="${g.push >= 0 ? "link-val-pos" : "link-val-neg"}">
            ${g.push >= 0 ? "+" : ""}${g.push.toFixed(3)} <span style="color:#64748b">(w ${g.w.toFixed(2)})</span>
          </span>
        </div>`
      )
      .join("");
    gevaList.querySelectorAll("[data-jump-action]").forEach((row) => {
      row.addEventListener("click", () => {
        const id = nodeLookup.get(findNodeKey("actor_head", -1, -1, Number(row.dataset.jumpAction)));
        if (id !== undefined) {
          state.selectedNode = instanceMeta[id];
          refreshCausalRays();
          updateInspectorUI();
        }
      });
    });
  } else {
    gevaSec.style.display = "none";
  }

  const renderLinks = (containerId, links) => {
    const el = document.getElementById(containerId);
    if (links.length === 0) {
      el.innerHTML = `<div style="color:#64748b;font-size:11px;padding:4px 0;">None (boundary layer)</div>`;
      return;
    }
    el.innerHTML = links
      .map((l) => {
        const name = formatNodeName({
          layerKey: l.layerKey,
          blockIdx: l.blockIdx,
          trackIdx: l.trackIdx,
          neuronIdx: l.neuronIdx,
        });
        const cls = l.contrib >= 0 ? "link-val-pos" : "link-val-neg";
        return `
          <div class="link-item" data-node-key="${findNodeKey(l.layerKey, l.blockIdx, l.trackIdx, l.neuronIdx)}">
            <span class="link-name" title="${name}">${name}</span>
            <span class="${cls}">${l.contrib >= 0 ? "+" : ""}${l.contrib.toFixed(3)}</span>
          </div>`;
      })
      .join("");

    el.querySelectorAll("[data-node-key]").forEach((row) => {
      row.addEventListener("click", () => {
        const id = nodeLookup.get(row.dataset.nodeKey);
        if (id !== undefined) {
          state.selectedNode = instanceMeta[id];
          refreshCausalRays();
          updateInspectorUI();
        }
      });
    });
  };

  renderLinks("upstream-list", up);
  renderLinks("downstream-list", down);
}

function updateStageLabels() {
  if (!state.layers.labels) {
    labelGroup.style.display = "none";
    return;
  }
  labelGroup.style.display = "block";
  const w = window.innerWidth;
  const h = window.innerHeight;
  const proj = new THREE.Vector3();

  for (const lbl of stageLabels) {
    const vis = lbl.layerTag === "always" || state.layers[lbl.layerTag];
    if (!vis) {
      lbl.el.style.display = "none";
      continue;
    }
    proj.copy(lbl.pos).project(camera);
    if (proj.z > 1.0 || proj.z < -1.0) {
      lbl.el.style.display = "none";
      continue;
    }
    const sx = (proj.x * 0.5 + 0.5) * w;
    const sy = (-proj.y * 0.5 + 0.5) * h;
    if (sx < -40 || sx > w + 40 || sy < -40 || sy > h + 40) {
      lbl.el.style.display = "none";
      continue;
    }
    lbl.el.style.display = "block";
    lbl.el.style.left = `${sx.toFixed(1)}px`;
    lbl.el.style.top = `${sy.toFixed(1)}px`;
  }
}

// ---------------------------------------------------------------------------
// Live Match Streaming & Zero-Cache Transport Controls
// ---------------------------------------------------------------------------
function formatMatchClock(seconds) {
  const s = Math.max(0, Number(seconds) || 0);
  const mins = Math.floor(s / 60);
  const rem = (s - mins * 60).toFixed(1).padStart(4, "0");
  return `${String(mins).padStart(2, "0")}:${rem}`;
}

function updateTransportUI() {
  const bar = document.getElementById("transport-bar");
  const frameGroup = document.getElementById("frame-group");
  if (state.sourceMode !== "match" || !state.matchStatus) {
    bar.style.display = "none";
    frameGroup.style.display = "flex";
    return;
  }
  bar.style.display = "flex";
  frameGroup.style.display = "none";

  const m = state.liveFrame?.match;
  const numFrames = state.matchStatus.num_frames;
  document.getElementById("sb-blue-name").textContent = state.matchStatus.blue_name;
  document.getElementById("sb-orange-name").textContent = state.matchStatus.orange_name;
  if (m) {
    document.getElementById("sb-score").textContent = `${m.score[0]} - ${m.score[1]}`;
    document.getElementById("sb-clock").textContent = formatMatchClock(m.time_remaining);
    const displayIdx = state.isScrubbing ? Number(document.getElementById("scrub-slider").value) : m.idx;
    document.getElementById("sb-tick").textContent = `#${displayIdx} / ${numFrames - 1}`;
    if (!state.isScrubbing) {
      document.getElementById("scrub-slider").value = String(m.idx);
    }
  }
  const playBtn = document.getElementById("play-pause-btn");
  playBtn.textContent = state.isPlaying ? "⏸ Pause" : "▶ Play";
  playBtn.classList.toggle("active", state.isPlaying);
}

function renderGoalMarkers() {
  const wrap = document.getElementById("goal-markers");
  if (!state.matchStatus) {
    wrap.innerHTML = "";
    return;
  }
  const maxIdx = Math.max(1, state.matchStatus.num_frames - 1);
  wrap.innerHTML = (state.matchStatus.goal_frames || [])
    .map((g) => {
      const pct = Math.max(0, Math.min(100, (g.frame / maxIdx) * 100));
      const cls = g.team === 0 ? "blue" : "orange";
      return `<span class="goal-tick ${cls}" style="left:${pct.toFixed(2)}%" title="Goal @ #${g.frame} (${g.blue_score}-${g.orange_score})"></span>`;
    })
    .join("");
}

function stopStream() {
  if (state.eventSource) {
    state.eventSource.close();
    state.eventSource = null;
  }
  state.isPlaying = false;
  updateTransportUI();
}

async function ensureMatchCausalGraph(ckptName) {
  if (state.matchCausalCache.has(ckptName)) return;
  const resp = await fetch(`/api/match/causal_graph?ckpt=${encodeURIComponent(ckptName)}`, {
    cache: "no-store",
  });
  if (!resp.ok) throw new Error(`Failed to load causal_graph for ${ckptName}`);
  const payload = await resp.json();
  state.matchCausalCache.set(payload.checkpoint, payload.causal_graph);
}

async function fetchSingleMatchFrame(idx, { fullRebuild = false } = {}) {
  const maxIdx = Math.max(0, (state.matchStatus?.num_frames || 1) - 1);
  state.scrubPendingIdx = Math.max(0, Math.min(maxIdx, Math.round(idx)));
  if (state.scrubInFlight) return;
  state.scrubInFlight = true;
  try {
    while (state.scrubPendingIdx !== null) {
      const targetIdx = state.scrubPendingIdx;
      state.scrubPendingIdx = null;
      const prim = getPrimaryCkptName();
      const isDiff = state.ckptMode === "__diff__" ? 1 : 0;
      const resp = await fetch(
        `/api/match/frame?idx=${targetIdx}&ckpt=${encodeURIComponent(prim)}&diff=${isDiff}`,
        { cache: "no-store" }
      );
      if (!resp.ok) break;
      const payload = await resp.json();
      state.liveFrame = payload;
      state.matchFrameIdx = payload.match.idx;
      if (fullRebuild || !neuronMesh) {
        fullRebuild = false;
        buildTrackPills();
        rebuildScene();
      } else {
        updateFrameInPlace();
      }
    }
  } finally {
    state.scrubInFlight = false;
  }
}

function startStream() {
  if (state.sourceMode !== "match" || !state.matchStatus) return;
  stopStream();
  if (state.matchFrameIdx >= state.matchStatus.num_frames - 1) {
    state.matchFrameIdx = 0;
  }
  const prim = getPrimaryCkptName();
  const isDiff = state.ckptMode === "__diff__" ? 1 : 0;
  const fps = (state.matchStatus.fps || 15) * state.playbackSpeed;
  const url = `/api/match/stream?start=${state.matchFrameIdx}&fps=${fps}&ckpt=${encodeURIComponent(prim)}&diff=${isDiff}`;
  const es = new EventSource(url);
  state.eventSource = es;
  state.isPlaying = true;
  updateTransportUI();

  es.addEventListener("frame", (ev) => {
    const payload = JSON.parse(ev.data);
    state.liveFrame = payload;
    state.matchFrameIdx = payload.match.idx;
    updateFrameInPlace();
  });
  es.addEventListener("end", () => {
    stopStream();
  });
  es.onerror = () => {
    stopStream();
  };
}

async function switchSourceMode(mode) {
  if (state.sourceMode === mode) return;
  stopStream();
  state.sourceMode = mode;
  document.getElementById("mode-match-btn").classList.toggle("active", mode === "match");
  document.getElementById("mode-snap-btn").classList.toggle("active", mode === "snapshots");

  if (mode === "snapshots" && !state.trace) {
    const resp = await fetch("./sample_trace.json", { cache: "no-store" });
    if (!resp.ok) throw new Error(`Failed to fetch sample_trace.json: ${resp.status}`);
    state.trace = await resp.json();
  }
  if (mode === "match") {
    state.liveFrame = null;
  }
  populateCheckpointAndArchUI();
  if (mode === "match") {
    await ensureMatchCausalGraph(getPrimaryCkptName());
    invertedGraphs = buildInvertedGraphs(getCausalGraph());
    await fetchSingleMatchFrame(state.matchFrameIdx, { fullRebuild: true });
  } else {
    invertedGraphs = buildInvertedGraphs(getCausalGraph());
    buildTrackPills();
    rebuildScene();
  }
  updateTransportUI();
}

function populateCheckpointAndArchUI() {
  const arch = getArch();
  document.getElementById("arch-summary").textContent =
    `d=${arch.d_model} · h=${arch.n_heads} · L=${arch.n_layers} · ffn=${arch.ffn_dim} · ${(arch.actor_params / 1e6).toFixed(2)}M actor`;

  const ckptSel = document.getElementById("ckpt-select");
  const order = getCheckpointOrder();
  const ckptOpts = order.map((name) => `<option value="${name}">${name}</option>`);
  if (order.length > 1) {
    ckptOpts.push(`<option value="__diff__">Diff (${order[0]} − ${order[1]})</option>`);
  }
  ckptSel.innerHTML = ckptOpts.join("");
  if (!order.includes(state.ckptMode) && state.ckptMode !== "__diff__") {
    state.ckptMode = getPrimaryCkptName();
  }
  ckptSel.value = state.ckptMode;
}

// ---------------------------------------------------------------------------
// UI Wiring & Raycasting Events
// ---------------------------------------------------------------------------
function populateControls() {
  populateCheckpointAndArchUI();

  if (state.trace) {
    const frameSel = document.getElementById("frame-select");
    const primFrames = state.trace.checkpoints[state.trace.default_checkpoint || state.trace.checkpoint_order[0]].frames;
    frameSel.innerHTML = primFrames
      .map((f, i) => `<option value="${i}">${f.label}</option>`)
      .join("");
  }

  document.getElementById("frame-select").addEventListener("change", (e) => {
    state.frameIdx = Number(e.target.value);
    buildTrackPills();
    rebuildScene();
  });

  document.getElementById("ckpt-select").addEventListener("change", async (e) => {
    state.ckptMode = e.target.value;
    if (state.sourceMode === "match") {
      const wasPlaying = state.isPlaying;
      stopStream();
      await ensureMatchCausalGraph(getPrimaryCkptName());
      invertedGraphs = buildInvertedGraphs(getCausalGraph());
      await fetchSingleMatchFrame(state.matchFrameIdx, { fullRebuild: false });
      if (wasPlaying) startStream();
    } else {
      invertedGraphs = buildInvertedGraphs(getCausalGraph());
      rebuildScene();
    }
  });

  document.getElementById("mode-match-btn").addEventListener("click", (e) => {
    e.currentTarget.blur();
    switchSourceMode("match");
  });
  document.getElementById("mode-snap-btn").addEventListener("click", (e) => {
    e.currentTarget.blur();
    switchSourceMode("snapshots");
  });

  document.getElementById("play-pause-btn").addEventListener("click", (e) => {
    e.currentTarget.blur();
    if (state.isPlaying) stopStream();
    else startStream();
  });
  document.getElementById("step-back-btn").addEventListener("click", (e) => {
    e.currentTarget.blur();
    stopStream();
    fetchSingleMatchFrame(state.matchFrameIdx - 1);
  });
  document.getElementById("step-fwd-btn").addEventListener("click", (e) => {
    e.currentTarget.blur();
    stopStream();
    fetchSingleMatchFrame(state.matchFrameIdx + 1);
  });
  document.getElementById("speed-select").addEventListener("change", (e) => {
    state.playbackSpeed = Number(e.target.value);
    if (state.isPlaying) startStream();
  });
  const scrubEl = document.getElementById("scrub-slider");
  const startScrub = () => {
    state.isScrubbing = true;
    if (state.isPlaying || state.eventSource) stopStream();
  };
  const endScrub = () => {
    if (!state.isScrubbing) return;
    state.isScrubbing = false;
  };
  scrubEl.addEventListener("pointerdown", startScrub);
  scrubEl.addEventListener("mousedown", startScrub);
  window.addEventListener("pointerup", endScrub);
  window.addEventListener("pointercancel", endScrub);
  scrubEl.addEventListener("change", (e) => {
    endScrub();
    if (state.isPlaying || state.eventSource) stopStream();
    fetchSingleMatchFrame(Number(e.target.value));
  });
  scrubEl.addEventListener("input", (e) => {
    state.isScrubbing = true;
    if (state.isPlaying || state.eventSource) stopStream();
    const targetIdx = Number(e.target.value);
    const numFrames = Math.max(1, state.matchStatus?.num_frames || 1);
    document.getElementById("sb-tick").textContent = `#${targetIdx} / ${numFrames - 1}`;
    fetchSingleMatchFrame(targetIdx);
  });

  const explodeSlider = document.getElementById("explode-slider");
  const explodeVal = document.getElementById("explode-val");
  explodeSlider.addEventListener("input", (e) => {
    state.explosion = Number(e.target.value);
    explodeVal.textContent = `${state.explosion.toFixed(2)}x`;
    rebuildScene();
  });

  document.getElementById("cam-mode-btn").addEventListener("click", (e) => {
    e.currentTarget.blur();
    setCameraMode(state.cameraMode === "fly" ? "orbit" : "fly");
  });

  document.getElementById("reset-cam-btn").addEventListener("click", (e) => {
    e.currentTarget.blur();
    resetCameraToDefault();
  });

  document.getElementById("clear-sel-btn").addEventListener("click", (e) => {
    e.currentTarget.blur();
    state.selectedNode = null;
    refreshCausalRays();
    updateInspectorUI();
  });

  const setCircuitBtns = () => {
    document.getElementById("circuit-hop1-btn").classList.toggle("active", state.circuitMode === "hop1");
    document.getElementById("circuit-full-btn").classList.toggle("active", state.circuitMode === "circuit");
  };
  document.getElementById("circuit-hop1-btn").addEventListener("click", (e) => {
    e.currentTarget.blur();
    state.circuitMode = "hop1";
    setCircuitBtns();
    refreshCausalRays();
    updateInspectorUI();
  });
  document.getElementById("circuit-full-btn").addEventListener("click", (e) => {
    e.currentTarget.blur();
    state.circuitMode = "circuit";
    setCircuitBtns();
    refreshCausalRays();
    updateInspectorUI();
  });
  document.getElementById("beam-k-select").addEventListener("change", (e) => {
    state.circuitBeamK = Number(e.target.value);
    if (state.circuitMode === "circuit") {
      refreshCausalRays();
      updateInspectorUI();
    }
  });

  document.querySelectorAll("#layer-toggles input[type='checkbox']").forEach((cb) => {
    cb.addEventListener("change", (e) => {
      state.layers[e.target.dataset.layer] = e.target.checked;
      rebuildScene();
    });
  });
}

function buildTrackPills() {
  const pillsEl = document.getElementById("track-pills");
  const metaF = getMetaFrame(state.frameIdx);
  if (!metaF) return;
  const validMask = metaF.valid_mask;
  const items = getArch().slot_names.map((name, idx) => ({ name, idx, masked: !validMask[idx] }));
  items.push({ name: "All 8", idx: -1, masked: false });

  pillsEl.innerHTML = items
    .map(
      (it) =>
        `<button class="pill-btn ${state.focusTrack === it.idx ? "active" : ""} ${it.masked ? "masked" : ""}" data-track="${it.idx}">${it.name}</button>`
    )
    .join("");

  pillsEl.querySelectorAll("button").forEach((btn) => {
    btn.addEventListener("click", () => {
      selectTrack(Number(btn.dataset.track), { toggleIfActive: false });
    });
  });
}

function isObjVisible(obj) {
  let cur = obj;
  while (cur) {
    if (!cur.visible) return false;
    cur = cur.parent;
  }
  return true;
}

function getTrackHit() {
  if (trackHitTargets.length === 0) return null;
  const visibleTargets = trackHitTargets.filter(isObjVisible);
  if (visibleTargets.length === 0) return null;
  const hits = raycaster.intersectObjects(visibleTargets, false);
  if (hits.length > 0 && hits[0].object.userData.trackIdx !== undefined) {
    return hits[0].object.userData;
  }
  return null;
}

function setupRaycasting(domElement) {
  const tooltip = document.getElementById("tooltip");
  const camUp = new THREE.Vector3();

  domElement.addEventListener("contextmenu", (e) => {
    e.preventDefault();
  });

  // Prevent browser middle-click auto-scroll icon on canvas
  domElement.addEventListener("mousedown", (e) => {
    if (e.button === 1) e.preventDefault();
  });

  domElement.addEventListener("pointerdown", (e) => {
    if (e.button === 1) e.preventDefault();
    pointerDownPos = { x: e.clientX, y: e.clientY };
    lastDragPos = { x: e.clientX, y: e.clientY };
    dragButton = e.button;
    isCameraDragging = true;
  });

  window.addEventListener("pointerup", () => {
    isCameraDragging = false;
  });

  domElement.addEventListener("wheel", (e) => {
    if (state.cameraMode !== "fly") return;
    e.preventDefault();
    const step = THREE.MathUtils.clamp(-e.deltaY * 0.02, -4.5, 4.5);
    camera.getWorldDirection(flyFwd).normalize();
    camera.position.addScaledVector(flyFwd, step);
    clampCameraBounds();
  }, { passive: false });

  domElement.addEventListener("pointermove", (e) => {
    if (state.cameraMode === "fly" && isCameraDragging) {
      const dx = e.clientX - lastDragPos.x;
      const dy = e.clientY - lastDragPos.y;
      lastDragPos = { x: e.clientX, y: e.clientY };

      if (dragButton === 1) {
        // Middle-drag: free-look yaw & pitch in place
        flyYaw -= dx * 0.0042;
        flyPitch = THREE.MathUtils.clamp(flyPitch - dy * 0.0042, -1.48, 1.48);
        applyFlyRotation();
      } else if (dragButton === 0 || dragButton === 2) {
        // Left-drag (or right-drag): pan/strafe camera
        camera.getWorldDirection(flyFwd).normalize();
        flyRight.crossVectors(flyFwd, worldUp).normalize();
        camUp.crossVectors(flyRight, flyFwd).normalize();
        camera.position.addScaledVector(flyRight, -dx * 0.032);
        camera.position.addScaledVector(camUp, dy * 0.032);
        clampCameraBounds();
      }
      domElement.style.cursor = "grabbing";
      tooltip.style.display = "none";
      return;
    }

    if (!neuronMesh) return;
    const rect = domElement.getBoundingClientRect();
    pointerNDC.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    pointerNDC.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;

    raycaster.setFromCamera(pointerNDC, camera);
    const hits = raycaster.intersectObject(neuronMesh, false);
    if (hits.length > 0 && hits[0].instanceId !== undefined) {
      setHoveredTrack(-1);
      const meta = instanceMeta[hits[0].instanceId];
      state.hoveredId = hits[0].instanceId;
      domElement.style.cursor = "pointer";
      tooltip.style.display = "block";
      tooltip.style.left = `${e.clientX + 14}px`;
      tooltip.style.top = `${e.clientY + 14}px`;
      const sign = meta.val >= 0 ? "+" : "";
      tooltip.textContent = `${formatNodeName(meta)} · ${meta.isDiff ? "Δ" : "act"} ${sign}${meta.val.toFixed(3)}`;
      return;
    }

    state.hoveredId = -1;
    const trackHit = getTrackHit();
    if (trackHit) {
      const t = trackHit.trackIdx;
      const slotName = getArch().slot_names[t];
      const valid = getMetaFrame(state.frameIdx).valid_mask[t];
      setHoveredTrack(t);
      domElement.style.cursor = "pointer";
      tooltip.style.display = "block";
      tooltip.style.left = `${e.clientX + 14}px`;
      tooltip.style.top = `${e.clientY + 14}px`;
      const maskNote = valid ? "" : " [masked]";
      tooltip.textContent =
        state.focusTrack === t
          ? `Track: ${slotName}${maskNote} (active · click label or All 8 for overview)`
          : `Click track: ${slotName}${maskNote} (switch view)`;
      return;
    }

    setHoveredTrack(-1);
    domElement.style.cursor = "grab";
    tooltip.style.display = "none";
  });

  domElement.addEventListener("pointerup", (e) => {
    if (e.button !== 0) return;
    const moved = Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y);
    if (moved > 5 || !neuronMesh) return;

    const rect = domElement.getBoundingClientRect();
    pointerNDC.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    pointerNDC.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointerNDC, camera);

    const hits = raycaster.intersectObject(neuronMesh, false);
    if (hits.length > 0 && hits[0].instanceId !== undefined) {
      state.selectedNode = instanceMeta[hits[0].instanceId];
      refreshCausalRays();
      updateInspectorUI();
      return;
    }

    const trackHit = getTrackHit();
    if (trackHit) {
      selectTrack(trackHit.trackIdx, { toggleIfActive: false });
      return;
    }

    state.selectedNode = null;
    refreshCausalRays();
    updateInspectorUI();
  });
}

// ---------------------------------------------------------------------------
// Bounded WASD + Space / Ctrl (+ Shift) Camera Fly Controls
// ---------------------------------------------------------------------------
const pressedKeys = new Set();
const flyFwd = new THREE.Vector3();
const flyRight = new THREE.Vector3();
const flyMove = new THREE.Vector3();
const worldUp = new THREE.Vector3(0, 1, 0);

function setupFlyControls() {
  window.addEventListener("keydown", (e) => {
    const tag = document.activeElement?.tagName;
    if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA" || tag === "BUTTON") return;
    if (e.metaKey || e.altKey) return;

    if (e.code === "Space" || e.key === " ") {
      e.preventDefault();
      pressedKeys.add("space");
      return;
    }

    if (e.key === "Control") {
      // Never call preventDefault() on Control so browser shortcuts stay intact
      pressedKeys.add("control");
      return;
    }

    const key = e.key.toLowerCase();
    if (e.ctrlKey) {
      // Allow browser shortcuts like Ctrl+R / Ctrl+Shift+I / Ctrl+C without downward camera drift
      if (key !== "w" && key !== "a" && key !== "s" && key !== "d" && key !== "shift") {
        pressedKeys.delete("control");
      }
      return;
    }

    if (key === "w" || key === "a" || key === "s" || key === "d" || key === "q" || key === "e" || key === "shift") {
      pressedKeys.add(key);
    }
  });
  window.addEventListener("keyup", (e) => {
    if (e.code === "Space" || e.key === " ") {
      pressedKeys.delete("space");
    } else if (e.key === "Control") {
      pressedKeys.delete("control");
    } else {
      pressedKeys.delete(e.key.toLowerCase());
    }
    if (!e.ctrlKey) pressedKeys.delete("control");
  });
  window.addEventListener("blur", () => {
    pressedKeys.clear();
  });
}

function clampCameraBounds() {
  const maxZ = zCoords().actor_head + 12.0;

  if (state.cameraMode === "fly") {
    camera.position.x = THREE.MathUtils.clamp(camera.position.x, -46, 46);
    camera.position.y = THREE.MathUtils.clamp(camera.position.y, -24, 30);
    camera.position.z = THREE.MathUtils.clamp(camera.position.z, -24, maxZ + 22);
    return;
  }

  const tMinX = -28, tMaxX = 28, tMinY = -14, tMaxY = 18, tMinZ = -8, tMaxZ = maxZ;
  const prevTargetX = controls.target.x;
  const prevTargetY = controls.target.y;
  const prevTargetZ = controls.target.z;
  controls.target.x = THREE.MathUtils.clamp(controls.target.x, tMinX, tMaxX);
  controls.target.y = THREE.MathUtils.clamp(controls.target.y, tMinY, tMaxY);
  controls.target.z = THREE.MathUtils.clamp(controls.target.z, tMinZ, tMaxZ);

  camera.position.x += controls.target.x - prevTargetX;
  camera.position.y += controls.target.y - prevTargetY;
  camera.position.z += controls.target.z - prevTargetZ;

  camera.position.x = THREE.MathUtils.clamp(camera.position.x, -46, 46);
  camera.position.y = THREE.MathUtils.clamp(camera.position.y, -24, 30);
  camera.position.z = THREE.MathUtils.clamp(camera.position.z, -24, maxZ + 22);
}

function updateFlyNavigation(dt) {
  if (pressedKeys.size === 0) return;
  const speed = pressedKeys.has("shift") ? 36.0 : 18.0;

  camera.getWorldDirection(flyFwd).normalize();
  flyRight.crossVectors(flyFwd, worldUp).normalize();
  flyMove.set(0, 0, 0);

  if (pressedKeys.has("w")) flyMove.add(flyFwd);
  if (pressedKeys.has("s")) flyMove.sub(flyFwd);
  if (pressedKeys.has("d")) flyMove.add(flyRight);
  if (pressedKeys.has("a")) flyMove.sub(flyRight);
  if (pressedKeys.has("space") || pressedKeys.has("e")) flyMove.add(worldUp);
  if (pressedKeys.has("control") || pressedKeys.has("q")) flyMove.sub(worldUp);

  if (flyMove.lengthSq() > 0) {
    flyMove.normalize().multiplyScalar(speed * dt);
    camera.position.add(flyMove);
    if (state.cameraMode === "orbit") {
      controls.target.add(flyMove);
    }
    clampCameraBounds();
  }
}

// ---------------------------------------------------------------------------
// Bootstrap Three.js WebGL Engine
// ---------------------------------------------------------------------------
async function init() {
  const container = document.getElementById("canvas-container");
  labelGroup = document.getElementById("labels-layer");

  scene = new THREE.Scene();
  scene.background = new THREE.Color(0x080c14);
  scene.fog = new THREE.FogExp2(0x080c14, 0.0032);

  camera = new THREE.PerspectiveCamera(48, window.innerWidth / window.innerHeight, 0.2, 400);
  camera.rotation.order = "YXZ";
  const initPose = getDefaultCameraPose();
  camera.position.copy(initPose.pos);

  renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  container.appendChild(renderer.domElement);

  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.minDistance = 2.0;
  controls.maxDistance = 75.0;
  controls.mouseButtons = {
    LEFT: THREE.MOUSE.PAN,
    MIDDLE: THREE.MOUSE.ROTATE,
    RIGHT: THREE.MOUSE.PAN,
  };
  controls.target.copy(initPose.target);
  camera.lookAt(initPose.target);
  syncFlyAnglesFromCamera();
  controls.enabled = state.cameraMode === "orbit";

  // Lighting for crisp opaque cube facets
  scene.add(new THREE.AmbientLight(0xdbeafe, 0.72));
  const dir1 = new THREE.DirectionalLight(0xffffff, 1.05);
  dir1.position.set(22, 35, 38);
  scene.add(dir1);
  const dir2 = new THREE.DirectionalLight(0x38bdf8, 0.45);
  dir2.position.set(-20, -12, 60);
  scene.add(dir2);

  rootGroup = new THREE.Group();
  pitchGroup = new THREE.Group();
  railsGroup = new THREE.Group();
  attnGroup = new THREE.Group();
  slabGroup = new THREE.Group();
  rayGroup = new THREE.Group();
  rootGroup.add(pitchGroup, railsGroup, attnGroup, slabGroup, rayGroup);
  scene.add(rootGroup);

  window.addEventListener("resize", () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
    updateStageLabels();
  });

  setupRaycasting(renderer.domElement);
  setupFlyControls();

  // Check if live 300s match streaming is available on serve.py
  let matchAvailable = false;
  try {
    const stResp = await fetch("/api/match/status", { cache: "no-store" });
    if (stResp.ok) {
      const st = await stResp.json();
      if (st && st.available) {
        state.matchStatus = st;
        matchAvailable = true;
      }
    }
  } catch (_err) {
    matchAvailable = false;
  }

  if (matchAvailable) {
    state.sourceMode = "match";
    state.ckptMode = state.matchStatus.default_checkpoint || state.matchStatus.checkpoints[0];
    document.getElementById("source-mode-group").style.display = "flex";
    document.getElementById("mode-match-btn").classList.add("active");
    document.getElementById("mode-snap-btn").classList.remove("active");
    const scrub = document.getElementById("scrub-slider");
    scrub.max = String(Math.max(0, state.matchStatus.num_frames - 1));
    scrub.value = "0";
    renderGoalMarkers();
    populateControls();
    await ensureMatchCausalGraph(getPrimaryCkptName());
    invertedGraphs = buildInvertedGraphs(getCausalGraph());
    await fetchSingleMatchFrame(0, { fullRebuild: true });
    updateTransportUI();
  } else {
    const resp = await fetch("./sample_trace.json", { cache: "no-store" });
    if (!resp.ok) {
      throw new Error(`Failed to fetch sample_trace.json: ${resp.status}`);
    }
    state.trace = await resp.json();
    state.sourceMode = "snapshots";
    state.ckptMode = getPrimaryCkptName();
    invertedGraphs = buildInvertedGraphs(getCausalGraph());
    populateControls();
    buildTrackPills();
    rebuildScene();
    updateTransportUI();
  }

  let lastTimeMs = performance.now();
  const animate = (nowMs) => {
    requestAnimationFrame(animate);
    const dt = Math.min(0.05, Math.max(0.0, (nowMs - lastTimeMs) / 1000.0));
    lastTimeMs = nowMs;
    updateFlyNavigation(dt);
    if (state.cameraMode === "orbit") {
      controls.update();
      clampCameraBounds();
    }
    updateStageLabels();
    renderer.render(scene, camera);
  };
  requestAnimationFrame(animate);
}

init().catch((err) => {
  console.error("EntityTx 3D Visualizer error:", err);
  document.getElementById("selection-empty").textContent = `Load error: ${err.message}`;
});
