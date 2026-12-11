// Behavioral self-check for skills/sprite-stacking/scripts/runtime.js.
// Run: node tests/check_runtime.mjs

import assert from "node:assert/strict";
import {
  MAT_MATTE,
  MAT_CHROME,
  packRgba,
  rotZXY,
  createStage,
  decodeStripVolume,
  decodeAtlasPart,
  decodeVfxStrip,
  blitVfxFrame,
  composeHierarchy,
  makeLight,
  drawVolumeInverse,
  drawProjectedShadow,
  applyOutlines,
  solveLimbIK2,
  solveLimbIK3,
  createGaitController,
  auditGait,
  createMonotoneSpline,
  stepRotorcraftCoupled,
  stepFlexibleProps,
  auditKinematics,
} from "../skills/sprite-stacking/scripts/runtime.js";

// Helper: build an in-memory horizontal RGBA strip of a solid box (w x l x h)
function makeBoxStrip(w, l, h, rgb = [180, 90, 60]) {
  const sw = w * h;
  const data = new Uint8ClampedArray(sw * l * 4);
  for (let z = 0; z < h; z++) {
    for (let y = 0; y < l; y++) {
      for (let x = 0; x < w; x++) {
        const pi = (y * sw + z * w + x) * 4;
        data[pi] = rgb[0];
        data[pi + 1] = rgb[1];
        data[pi + 2] = rgb[2];
        data[pi + 3] = 255;
      }
    }
  }
  return { width: sw, height: l, data };
}

// 1. decodeStripVolume validates strip dimensions and rejects mismatches loudly.
const strip = makeBoxStrip(10, 12, 14, [190, 80, 60]);
assert.throws(
  () => decodeStripVolume(strip, { name: "bad", w: 10, l: 12, h: 12 }),
  /Strip mismatch/,
);
const vol = decodeStripVolume(strip, { name: "box", w: 10, l: 12, h: 14 });
assert.equal(vol.surf.count > 400, true, "expected exposed surface voxels");

// 2. Watertight inverse-mapped rendering + projected shadow + outline + per-slice sway + sliceSpread.
const stage = createStage(96, 96);
const light = makeLight([-0.52, -0.40, 0.75], 0.68);
const M45 = rotZXY(Math.PI / 4, 0.15, -0.1);
stage.clear(packRgba(246, 244, 238));
const inst = { vol, M: M45, bx: -5, by: -6, bz: 0, partId: 1 };
drawProjectedShadow(stage, [inst], { originX: 48, originY: 62, squash: 0.68 });
drawVolumeInverse(stage, vol, inst, { originX: 48, originY: 62, squash: 0.68, light });
applyOutlines(stage);

let bodyPx = 0, outPx = 0, holes = 0;
const outlineCol = packRgba(22, 26, 32);
for (let y = 1; y < 95; y++) {
  for (let x = 1; x < 95; x++) {
    const i = y * 96 + x;
    if (stage.idBuf[i] > 0) bodyPx++;
    else if (stage.buf32[i] === outlineCol) outPx++;
    // An empty pixel surrounded on all 4 cardinal sides by body pixels is an interior pinhole!
    if (
      stage.idBuf[i] === 0 &&
      stage.idBuf[i - 1] > 0 && stage.idBuf[i + 1] > 0 &&
      stage.idBuf[i - 96] > 0 && stage.idBuf[i + 96] > 0
    ) holes++;
  }
}
assert.equal(holes, 0, `watertight inverse rasterizer left ${holes} interior pinholes`);
assert.equal(bodyPx > 140 && outPx > 30, true, `unexpected render counts body=${bodyPx}, outline=${outPx}`);

// Per-slice sway shifts top pixels horizontally while pinning z=0 ground slice.
const baseX = (swayX) => {
  stage.clear(packRgba(255, 255, 255));
  drawVolumeInverse(stage, vol, { M: rotZXY(0, 0, 0), bx: -5, by: -6, bz: 0, partId: 1, swayX }, { originX: 48, originY: 64, squash: 0.70, light });
  let topSum = 0, topN = 0, botSum = 0, botN = 0;
  for (let y = 0; y < 96; y++) {
    for (let x = 0; x < 96; x++) {
      if (!stage.idBuf[y * 96 + x]) continue;
      if (y < 52) { topSum += x; topN++; }
      if (y > 62) { botSum += x; botN++; }
    }
  }
  return { topMean: topSum / Math.max(1, topN), botMean: botSum / Math.max(1, botN) };
};
const straight = baseX(0);
const bent = baseX(12);
assert.equal(bent.topMean - straight.topMean > 6.5, true, "per-slice sway did not bend top of volume");
assert.equal(Math.abs(bent.botMean - straight.botMean) < 1.2, true, "per-slice sway unpinned z=0 base");

// Vertical sliceSpread increases vertical span cleanly.
const spanY = (sliceSpread) => {
  stage.clear(packRgba(255, 255, 255));
  drawVolumeInverse(stage, vol, { M: rotZXY(0.5, 0, 0), bx: -5, by: -6, bz: 0, partId: 1, sliceSpread, spreadZ0: 7 }, { originX: 48, originY: 56, squash: 0.68, light });
  let yMin = 96, yMax = -1;
  for (let y = 0; y < 96; y++) for (let x = 0; x < 96; x++) if (stage.idBuf[y * 96 + x]) { if (y < yMin) yMin = y; if (y > yMax) yMax = y; }
  return yMax - yMin;
};
assert.equal(spanY(2.2) > spanY(1.0) + 10, true, "sliceSpread did not vertically expand slices");

// 3. composeHierarchy resolves 3-level parent -> child rotation & visibility cascading.
const hParts = [
  { name: "fuselage", w: 20, l: 20, h: 10, offset: [0, 0, 0], pivot: [10, 10, 5], axis: null },
  { name: "wing", parent: "fuselage", w: 6, l: 4, h: 2, offset: [15, 8, 5], pivot: [15, 10, 5], axis: "y", initialAngle: -90 },
  { name: "pod", parent: "wing", w: 4, l: 6, h: 3, offset: [20, 8, 4], pivot: [20, 10, 5], axis: "x" },
];
const xf = composeHierarchy(hParts, {}, [10, 10, 0], 0);
const pod = xf.get("pod");
for (let i = 0; i < 3; i++) {
  assert.equal(Math.abs(pod.base[i] - [6, -2, 10][i]) < 1e-6, true, `pod.base[${i}] mismatch: ${pod.base}`);
}
const xfHidden = composeHierarchy(hParts, { wing: { visible: false } }, [10, 10, 0], 0);
assert.equal(xfHidden.get("pod").visible, false, "child did not inherit parent hidden state");

// 4. Analytical 2-bone & 3-bone limb IK + 8-legged spider gait over uneven mossy log (zero foot-sliding!).
const ik2 = solveLimbIK2([0, 0, 14], [30, 0, 0], 22, 24, { nomYaw: 0, maxYawDelta: 0.5 });
assert.equal(ik2.knee[2] > 14, true, "2-bone arachnid IK knee should arch upward");
assert.equal(ik2.reachRatio < 0.9, true, `unexpected reachRatio ${ik2.reachRatio}`);

const degs = [32, 66, 108, 144, -32, -66, -108, -144];
const spiderLegs = degs.map((deg, idx) => {
  const rad = (-90 + deg) * (Math.PI / 180);
  const r = (idx % 4 === 2) ? 34 : 44;
  return {
    localYaw: rad,
    hip: [Math.cos(rad) * 7, Math.sin(rad) * 7, -1],
    stanceLocal: [Math.cos(rad) * r, Math.sin(rad) * r],
    L1: 24, L2: 23, L3: 15,
  };
});
// Raised log plateau for x > 20
const logGroundZ = (x, y) => {
  if (x < 10 || Math.abs(y) > 48) return 0;
  const ramp = Math.min(1, Math.max(0, (x - 10) / 24));
  return 10 * ramp * ramp * (3 - 2 * ramp);
};
const gait = createGaitController(spiderLegs, { stepDur: 0.125, stepHeight: 7.5, strideThresh: 5.5, groundZ: logGroundZ });
gait.reset(-20, 0, Math.PI / 2);
const gaitFrames = [];
const dtG = 1 / 240;
for (let step = 0; step < Math.round(2.8 / dtG); step++) {
  const t = step * dtG;
  const bx = -20 + t * 32;
  const by = Math.sin(t * 1.5) * 4;
  const turn = Math.PI / 2;
  const bz = logGroundZ(bx, by) + 11.5;
  const gs = gait.step(t, { bx, by, turn, vx: 32, vy: Math.cos(t * 1.5) * 6, walkMode: 1 });
  if (step % 4 === 0) {
    const legsSnap = spiderLegs.map((sp, li) => {
      const c = Math.cos(turn), s = Math.sin(turn);
      const hip = [bx + c * sp.hip[0] - s * sp.hip[1], by + s * sp.hip[0] + c * sp.hip[1], bz + sp.hip[2]];
      const foot = [gs.fx[li], gs.fy[li], gs.fz[li]];
      const ik = solveLimbIK3(hip, foot, sp.L1, sp.L2, sp.L3, { nomYaw: turn + sp.localYaw, maxYawDelta: 0.24 });
      return { ...ik, foot, active: gs.active[li] === 1 };
    });
    gaitFrames.push({ legs: legsSnap });
  }
}
const gAudit = auditGait(gaitFrames);
assert.equal(gAudit.maxStanceSlide, 0, `stance foot slipped by ${gAudit.maxStanceSlide}px`);
assert.equal(gAudit.minClearanceDeg >= 10, true, `legs came too close: ${gAudit.minClearanceDeg.toFixed(1)} deg`);
assert.equal(gAudit.maxReach < 0.96, true, `leg over-extended: ${gAudit.maxReach.toFixed(2)}`);
assert.equal(gait.stepEvents.length >= 20, true, `too few step events: ${gait.stepEvents.length}`);
assert.equal(gait.stepEvents.some((e) => e.z > 8.0), true, "spider feet never climbed onto the raised log surface");

// 5. Monotone spline (zero overshoot) + acceleration-coupled helicopter dynamics + flexible downwash pines.
const spline = createMonotoneSpline(
  [
    { t: 0.0, x: 0, y: 0, alt: 0 },
    { t: 1.5, x: 0, y: 0, alt: 24 },
    { t: 4.0, x: 180, y: -120, alt: 24 },
    { t: 6.5, x: 240, y: -120, alt: 24 },
    { t: 8.0, x: 240, y: -120, alt: 0 },
  ],
  ["x", "y", "alt"],
);
for (let t = 0; t <= 8.0; t += 0.05) {
  const { val } = spline(t);
  assert.equal(val.alt >= -1e-6 && val.alt <= 24.001, true, `monotone spline overshot alt=${val.alt} at t=${t}`);
}

const heli = { x: 0, y: 0, vx: 0, vy: 0, alt: 0, vz: 0, turn: 1.0, turnV: 0, pitch: 0, pitchV: 0, roll: 0, rollV: 0 };
const pineEast = { x: 42, y: 0, flex: 1.0, freq: 1.6, bx: 0, vbx: 0, by: 0, vby: 0 };
const samples = [];
const dtH = 1 / 240;
let accelPitchPeak = 0, brakePitchTrough = 0, maxPineBend = 0;
let holdTurn = 1.0;

for (let i = 0; i <= Math.round(8.0 / dtH); i++) {
  const t = i * dtH;
  const { val, vel } = spline(t);
  const spd = Math.hypot(vel.x, vel.y);
  if (spd > 8) holdTurn = Math.atan2(vel.x, -vel.y);
  stepRotorcraftCoupled(heli, { x: val.x, y: val.y, alt: val.alt, turn: holdTurn }, dtH);
  stepFlexibleProps([pineEast], {
    t, dt: dtH,
    downwash: { x: heli.x, y: heli.y, alt: heli.alt, strength: 14.0, radius: 95, geHeight: 24 },
    wind: [0, 0],
    blasts: [{ t: 5.0, x: 20, y: 0, power: 1.2 }],
  });
  if (t > 1.7 && t < 2.8 && heli.pitch > accelPitchPeak) accelPitchPeak = heli.pitch;
  if (t > 4.2 && t < 6.0 && heli.pitch < brakePitchTrough) brakePitchTrough = heli.pitch;
  if (pineEast.bx > maxPineBend) maxPineBend = pineEast.bx;
  samples.push({ x: heli.x, y: heli.y, turn: heli.turn, pitch: heli.pitch, roll: heli.roll });
}
const kAudit = auditKinematics(samples, dtH);
assert.equal(accelPitchPeak > 0.06, true, `expected positive forward-accel pitch, got ${accelPitchPeak}`);
assert.equal(brakePitchTrough < -0.02, true, `expected opposite braking-flare pitch, got ${brakePitchTrough}`);
assert.equal(kAudit.maxTurnRateDeg < 90, true, `sudden yaw spike detected: ${kAudit.maxTurnRateDeg.toFixed(1)} deg/s`);
assert.equal(maxPineBend > 4.0, true, `downwash failed to bend east pine outward: max bx=${maxPineBend}`);

// 6. decodeAtlasPart matches per-part strip decode pixel-for-pixel, and blitVfxFrame depth-tests inside zBuf.
const sA = makeBoxStrip(6, 8, 4, [200, 70, 50]);
const sB = makeBoxStrip(4, 6, 3, [60, 180, 220]);
const atlasW = Math.max(sA.width, sB.width);
const atlasH = sA.height + sB.height;
const atlasData = new Uint8ClampedArray(atlasW * atlasH * 4);
for (let y = 0; y < sA.height; y++) {
  atlasData.set(sA.data.subarray(y * sA.width * 4, (y + 1) * sA.width * 4), y * atlasW * 4);
}
for (let y = 0; y < sB.height; y++) {
  atlasData.set(sB.data.subarray(y * sB.width * 4, (y + 1) * sB.width * 4), (sA.height + y) * atlasW * 4);
}
const rigMeta = { atlas: { parts: { a: { y: 0, w: 6, l: 8, h: 4 }, b: { y: 8, w: 4, l: 6, h: 3 } } } };
const vADirect = decodeStripVolume(sA, { name: "a", w: 6, l: 8, h: 4 });
const vAAtlas = decodeAtlasPart({ slices: { width: atlasW, height: atlasH, data: atlasData } }, rigMeta, { name: "a", w: 6, l: 8, h: 4 });
assert.deepEqual(Array.from(vAAtlas.occ), Array.from(vADirect.occ), "atlas decode row-0 occupancy mismatch");
const vBDirect = decodeStripVolume(sB, { name: "b", w: 4, l: 6, h: 3 });
const vBAtlas = decodeAtlasPart({ slices: { width: atlasW, height: atlasH, data: atlasData } }, rigMeta, { name: "b", w: 4, l: 6, h: 3 });
assert.deepEqual(Array.from(vBAtlas.occ), Array.from(vBDirect.occ), "atlas decode occupancy mismatch");
assert.deepEqual(Array.from(vBAtlas.rgb), Array.from(vBDirect.rgb), "atlas decode rgb mismatch");

// Depth-tested VFX blit: foreground occluder at depth=20 blocks VFX at depth=10, while VFX at depth=30 draws over it.
const vfxRaw = makeBoxStrip(6, 6, 2, [255, 220, 60]);
const vfxSheet = decodeVfxStrip(vfxRaw, { frames: 2, fw: 6, fh: 6, anchor: [3, 3] });
stage.clear(packRgba(0, 0, 0));
stage.zBuf[48 * 96 + 48] = 20;
stage.buf32[48 * 96 + 48] = packRgba(10, 20, 30);
blitVfxFrame(stage, vfxSheet, 0, 48, 48, 10);
assert.equal(stage.buf32[48 * 96 + 48], packRgba(10, 20, 30), "VFX behind depth=20 wrongly overwrote foreground");
blitVfxFrame(stage, vfxSheet, 1, 48, 48, 30);
assert.equal(stage.buf32[48 * 96 + 48], packRgba(255, 220, 60), "VFX in front of depth=20 failed to render");

console.log(
  `runtime check ok (holes=0, stanceSlide=0, minLegSep=${gAudit.minClearanceDeg.toFixed(1)}deg, ` +
  `maxTurn=${kAudit.maxTurnRateDeg.toFixed(1)}deg/s, pineBend=${maxPineBend.toFixed(1)}px)`,
);
