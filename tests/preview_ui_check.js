const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const source = path.resolve(__dirname, "../Data_collection/webapp/static/preview.js");
assert.ok(fs.existsSync(source), "live preview must render reference and prediction rows");
const elements = {};
let now = 10000;
let watchdog;
const context = {
  $: (id) => elements[id] ||= { textContent: "", title: "" },
  performance: { now: () => now },
  setInterval: (fn) => { watchdog = fn; },
};
vm.createContext(context);
vm.runInContext(fs.readFileSync(source, "utf8"), context);
const text = (id) => elements[id].textContent;
const status = {
  camera_on: true, infer_enabled: true, oximeter_on: true, ble_on: true,
  oximeter: { finger: true, spo2: 97, pr: 76 }, ble: { hr: 75 },
  bcg: { heart_rate: 55, respiration_rate: 11 },
  rppg: { results: { pos: { bpm: 101 }, chrom: { bpm: 102 } } },
  rhythmformer: { heart_rate: 79.4, status: "processing", age_seconds: 9.3 },
  respiration_visual: { rate: 16.8, status: "face_missing", age_seconds: 2.1 },
  respiration_rppg: { rate: 21 }, respiration: { rate: 22 },
  vitals: { sbp: 120, dbp: 80, spo2: 97.4, model_sbp: 140, model_dbp: 90 },
};
context.initPreview();
assert.equal(context.receivePreviewStatus(status, now), true);
assert.equal(text("previewSpo2"), "97");
assert.equal(text("previewPr"), "76");
assert.equal(text("previewOh1"), "75");
assert.equal(text("previewHr"), "79.4");
assert.equal(text("previewResp"), "16.8");
assert.equal(text("previewBp"), "120/80");
assert.equal(text("previewVideoSpo2"), "97.4");
assert.match(text("previewHrAge"), /9\.3/);
assert.match(text("previewHrAge"), /计算/);
context.renderPreview({ ...status, rhythmformer: { status: "stale", age_seconds: 12 } });
assert.equal(text("previewHr"), "--");
assert.match(text("previewHrAge"), /等待新读数/);
assert.equal(elements.previewRespAge, undefined);
const template = fs.readFileSync(path.join(path.dirname(source), "../templates/index.html"), "utf8");
assert.match(template, /id="previewResp">--<\/b> 次\/分/);
assert.doesNotMatch(template, /id="previewRespAge"/);
context.receivePreviewStatus({ ...status,
  respiration_visual: { rate: 16.8, status: "face_missing", age_seconds: 5 },
}, ++now);
assert.equal(text("previewResp"), "16.8");
context.receivePreviewStatus({ ...status,
  respiration_visual: { rate: null, status: "waiting_face" },
}, ++now);
assert.equal(text("previewResp"), "--");

context.receivePreviewStatus({ ...status, vitals: { model_sbp: 140, model_dbp: 90 } }, ++now);
assert.equal(text("previewBp"), "140/90");
assert.match(text("previewBpLabel"), /未校准/);
const held = { sbp: 119, dbp: 79, spo2: 97.3, calibrated: true, held: true, age_seconds: 6.2 };
context.receivePreviewStatus({ ...status, vitals: { display: held } }, ++now);
assert.equal(text("previewBp"), "119/79");
assert.equal(text("previewVideoSpo2"), "97.3");
assert.match(text("previewBpLabel"), /已校准/);
assert.match(text("previewVitalsAge"), /上次.*6\.2/);
context.receivePreviewStatus({ ...status, vitals: { model_sbp: 134, model_dbp: 81, spo2: 96.4 } }, ++now);
assert.equal(text("previewVitalsAge"), "");
assert.equal(text("previewBp"), "134/81");
assert.equal(text("previewVideoSpo2"), "96.4");
context.receivePreviewStatus({ ...status, oximeter_on: false, ble_on: false, camera_on: false }, ++now);
for (const id of ["previewSpo2", "previewPr", "previewOh1", "previewHr", "previewResp", "previewVideoSpo2"]) {
  assert.equal(text(id), "--", id);
}
assert.equal(context.receivePreviewStatus(status, now - 1), false, "older responses must not restore cleared readings");
assert.equal(text("previewHr"), "--");
context.receivePreviewStatus({ ...status, infer_enabled: false }, ++now);
assert.equal(text("previewHr"), "--");
assert.equal(text("previewResp"), "--");
assert.equal(text("previewSpo2"), "97", "reference devices are independent of inference");
context.receivePreviewStatus({ ...status, oximeter: { ...status.oximeter, error: "USB disconnected" }, ble: { hr: 75, error: "BLE error" }, vitals: { ...status.vitals, error: "error" } }, ++now);
assert.equal(text("previewSpo2"), "--");
assert.equal(text("previewOh1"), "--");
assert.equal(text("previewBp"), "--/--");
context.receivePreviewStatus({ ...status, oximeter: { finger: false, spo2: 97, pr: 76 } }, ++now);
assert.equal(text("previewSpo2"), "--");
context.receivePreviewStatus(status, ++now);
now += 4000;
watchdog();
assert.equal(text("previewHr"), "--");
assert.equal(text("previewSpo2"), "--");
assert.equal(text("previewResp"), "--");
assert.equal(context.receivePreviewStatus(status, now - 4000), false);
assert.equal(text("previewHr"), "--");
assert.equal(context.receivePreviewStatus(status, now), true);
assert.equal(text("previewHr"), "79.4");
console.log("Preview data sources, calibration, missing data and stale responses passed.");

async function checkSlowStatusStillUpdatesControls() {
  const ui = {}, timers = [], pending = [];
  let clock = 50000, slow = false, deferred = false;
  const current = { ...status, camera: { index: 0 }, recording: false };
  const element = id => ui[id] ||= {
    textContent: "", value: "", style: {}, classList: { add() {}, remove() {} }, appendChild() {},
  };
  const appContext = {
    document: { getElementById: element, createElement: () => ({}) },
    performance: { now: () => clock },
    setInterval: (fn, ms) => timers.push({ fn, ms }), setTimeout() {}, clearTimeout() {},
    initBcg() {}, initVitals() {}, initRespiration() {}, receiveBcgStatus() {}, renderVitals() {},
    receiveRhythmformerStatus() {}, receiveRespirationStatus() {}, receivePosRespirationStatus() {},
    fetch: async url => {
      if (url === "/api/status" && deferred) return new Promise(resolve => pending.push(resolve));
      if (url === "/api/status" && slow) clock += 4000;
      return { ok: true, json: async () => url === "/api/status" ? current : { sessions: [] } };
    },
  };
  vm.createContext(appContext);
  vm.runInContext(fs.readFileSync(source, "utf8"), appContext);
  vm.runInContext(fs.readFileSync(path.join(path.dirname(source), "app.js"), "utf8"), appContext);
  await new Promise(resolve => setImmediate(resolve));
  await appContext.pollStatus();
  slow = true;
  current.recording = true;
  current.record = { subject_id: "test", environment_id: "room", frames_written: 20 };
  await appContext.pollStatus();
  timers.find(timer => timer.ms === 1000).fn();
  assert.equal(element("recPill").textContent, "录制中", "slow successful status must still refresh recording state");
  assert.equal(element("previewHr").textContent, "--", "slow status must not restore expired preview readings");

  deferred = true;
  const older = appContext.pollStatus();
  clock += 100;
  const newer = appContext.pollStatus();
  pending[1]({ ok: true, json: async () => ({ ...current, recording: false }) });
  await newer;
  pending[0]({ ok: true, json: async () => current });
  await older;
  assert.equal(element("recPill").textContent, "未录制", "out-of-order status must not restore an old recording state");
  console.log("Slow status and out-of-order control updates passed.");
}
checkSlowStatusStillUpdatesControls().catch(error => { console.error(error); process.exitCode = 1; });
