const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const elements = {};
let now = 10000;
let watchdog;
let sdnnAbsent = false;
const context = {
  $: (id) => id === "rhythmSdnn" && sdnnAbsent ? null : (elements[id] ||= { textContent: "" }),
  performance: { now: () => now },
  setInterval: (fn) => { watchdog = fn; },
};
vm.createContext(context);
vm.runInContext(fs.readFileSync(process.argv[2], "utf8"), context);
const template = fs.readFileSync(path.join(path.dirname(process.argv[2]), "../templates/index.html"), "utf8");
for (const id of ["cameraResp", "rppgResp", "posAmResp"]) {
  assert.match(template, new RegExp(`id="${id}">--</span><span class="unit">次/分`));
}
assert.match(template, /id="neuralRespStatus">RRWaveNet \/ 视觉 TCN · 等待人脸/);
assert.match(template, /POS \+ AM · <span id="posAmRespStatus">等待人脸/);
assert.doesNotMatch(template, /单次失脸|标注旧值延迟/);

const visualReading = { rate: 15.2, status: "measuring", seconds: 32, window_seconds: 32 };
const rppgReading = { ...visualReading, rate: 12.4 };
context.renderRespiration(null);
context.renderPosRespiration(null);
assert.equal(elements.cameraResp.textContent, "--");
assert.equal(elements.rppgResp.textContent, "--");
assert.equal(elements.posAmResp.textContent, "--");
for (const [status, seconds, rate, message] of [
  ["collecting", 15.2, null, "采集中：15.2 / 32.0 秒"],
  ["face_missing", 15.2, null, "等待人脸 · 15.2 / 32.0 秒"],
  ["processing", 32, null, "采集完成，计算中"],
  ["waiting_worker", 32, null, "等待计算"],
  ["measuring", 32, 15.2, "正在测量"],
  ["face_missing", 32, 15.2, "等待人脸"],
  ["waiting_frame", 32, 15.2, "等待画面"],
  ["waiting_face", 0, null, "等待人脸"],
  ["low_signal", 15.2, null, "等待有效读数 · 15.2 / 32.0 秒"],
  ["low_signal", 32, null, "等待有效读数"],
  ["error", 0, null, "计算失败"],
  ["disabled", 0, null, "推理已关闭"],
]) {
  const snapshot = { status, seconds, window_seconds: 32, rate, age_seconds: 3.5, error: "测试错误" };
  context.renderRespiration({ visual: snapshot, rppg: snapshot });
  context.renderPosRespiration(snapshot);
  for (const id of ["cameraResp", "rppgResp", "posAmResp"]) {
    assert.equal(elements[id].textContent, rate == null ? "--" : "15.2", `${id} ${status}`);
  }
  assert.equal(elements.neuralRespStatus.textContent, `RRWaveNet / 视觉 TCN · ${message}`);
  assert.equal(elements.posAmRespStatus.textContent, message);
}
const shortWindow = { status: "collecting", seconds: 2.5, window_seconds: 160 / 30, rate: null };
context.renderRespiration({ visual: shortWindow, rppg: shortWindow });
assert.equal(elements.neuralRespStatus.textContent, "RRWaveNet / 视觉 TCN · 采集中：2.5 / 5.3 秒");
const pausedShortWindow = { ...shortWindow, seconds: 5.3, status: "face_missing", rate: 15.2 };
context.renderRespiration({ visual: pausedShortWindow, rppg: pausedShortWindow });
assert.equal(elements.neuralRespStatus.textContent, "RRWaveNet / 视觉 TCN · 等待人脸");
assert.equal(elements.cameraResp.textContent, "15.2");
context.renderRespiration({ visual: visualReading, rppg: { rate: null, status: "error" } });
assert.equal(elements.cameraResp.textContent, "15.2");
assert.equal(elements.rppgResp.textContent, "--");
assert.equal(elements.neuralRespStatus.textContent, "RRWaveNet · 计算失败；视觉 TCN · 正在测量");

context.initRespiration();
context.receiveRespirationStatus(visualReading, rppgReading, now);
assert.equal(elements.cameraResp.textContent, "15.2");
now += 4000;
watchdog();
assert.equal(elements.cameraResp.textContent, "--");
assert.match(elements.neuralRespStatus.textContent, /连接中断/);
context.receiveRespirationStatus(visualReading, rppgReading, now - 4000);
assert.equal(elements.cameraResp.textContent, "--");
const waitingFace = { rate: null, status: "waiting_face", seconds: 0 };
context.receiveRespirationStatus(waitingFace, waitingFace, now);
context.receiveRespirationStatus(visualReading, rppgReading, now - 1000);
assert.equal(elements.cameraResp.textContent, "--");
assert.match(elements.neuralRespStatus.textContent, /等待人脸/);

assert.equal(typeof context.renderRhythmformer, "function", "RhythmFormer heart/PRV route must render independently");
sdnnAbsent = true;
assert.doesNotThrow(() => context.renderRhythmformer({ heart_rate: 72.5, status: "measuring", age_seconds: 1.2,
  sdnn_ms: null, rmssd_ms: null, hrv_status: "collecting", hrv_seconds: 32 }),
  "heart rate and RMSSD must render when the SDNN element is absent");
assert.equal(elements.rhythmHr.textContent, "72.5");
assert.equal(elements.rhythmRmssd.textContent, "--");
assert.match(elements.rhythmHrMeta.textContent, /1\.2 秒/);
assert.match(elements.rhythmHrvMeta.textContent, /32\.0\s*\/\s*60 秒/);
context.renderRhythmformer({ status: "stale", age_seconds: 12 });
assert.equal(elements.rhythmHr.textContent, "--");
assert.match(elements.rhythmHrMeta.textContent, /已过期/);
context.renderRhythmformer({ heart_rate: 72.5, status: "measuring", age_seconds: 1.2,
  sdnn_ms: 36.2, rmssd_ms: 22.4, hrv_status: "ok", hrv_age_seconds: 4.8 });
assert.equal(elements.rhythmRmssd.textContent, "22.4");
assert.match(elements.rhythmHrvMeta.textContent, /4\.8 秒/);
context.renderRhythmformer({ status: "error", error: "模型不可用", hrv_status: "low_quality" });
assert.equal(elements.rhythmHr.textContent, "--");
assert.equal(elements.rhythmRmssd.textContent, "--");
assert.match(elements.rhythmHrMeta.textContent, /模型不可用/);
assert.match(elements.rhythmHrvMeta.textContent, /质量/);
context.receiveRespirationStatus(visualReading, rppgReading, now);
context.receivePosRespirationStatus({ rate: 18.8, status: "measuring" }, now);
context.receiveRhythmformerStatus({ heart_rate: 72.5, sdnn_ms: 36.2, rmssd_ms: 22.4,
  status: "measuring", hrv_status: "ok" }, now);
now += 4000;
watchdog();
assert.equal(elements.rppgResp.textContent, "--");
assert.equal(elements.posAmResp.textContent, "--");
assert.equal(elements.rhythmHr.textContent, "--");
assert.equal(elements.rhythmRmssd.textContent, "--");
assert.match(elements.rhythmHrMeta.textContent, /平台/);
context.receiveRespirationStatus(visualReading, rppgReading, now - 4000);
context.receivePosRespirationStatus({ rate: 18.8, status: "measuring" }, now - 4000);
context.receiveRhythmformerStatus({ heart_rate: 72.5, rmssd_ms: 22.4, status: "measuring" }, now - 4000);
assert.equal(elements.rppgResp.textContent, "--", "late response must not restore RRWaveNet rate");
assert.equal(elements.posAmResp.textContent, "--", "late response must not restore POS rate");
assert.equal(elements.rhythmHr.textContent, "--", "late response must not restore heart rate");
assert.equal(elements.rhythmRmssd.textContent, "--", "late response must not restore RMSSD");
context.renderRhythmformer({ heart_rate: 72.5, status: "measuring", age_seconds: 1,
  sdnn_ms: 36.2, rmssd_ms: 22.4, hrv_status: "low_quality", hrv_age_seconds: 5.3 });
assert.match(elements.rhythmHrvMeta.textContent, /质量/);
assert.match(elements.rhythmHrvMeta.textContent, /5\.3 秒/, "retained PRV values must show their own age");
context.renderRhythmformer({ heart_rate: 72.5, status: "measuring", age_seconds: 1 });
assert.match(elements.rhythmHrvMeta.textContent, /等待/, "missing HRV must not look measured");

async function checkMainPolling() {
  const ui = {};
  const element = (id) => id === "rhythmSdnn" ? null : (ui[id] ||= {
    textContent: "", className: "", value: "", style: {}, checked: true,
    classList: { add() {}, remove() {} }, appendChild() {},
  });
  const status = {
    camera_on: false,
    rhythmformer: { heart_rate: 71.8, sdnn_ms: 35.1, rmssd_ms: 23.4,
      status: "measuring", age_seconds: 1, hrv_status: "ok", hrv_age_seconds: 4 },
    respiration_rppg: { rate: 12.1, status: "measuring", age_seconds: 1.5 },
    respiration_visual: { rate: 13.2, status: "measuring", age_seconds: 2 },
    respiration: { rate: 14.3, status: "measuring" },
  };
  const appContext = {
    document: { getElementById: element, createElement: () => ({}) },
    performance: { now: () => 20000 },
    fetch: async (url) => ({ ok: true, json: async () =>
      url === "/api/status" ? status : url === "/api/cameras" ? { cameras: [] } : { sessions: [] } }),
    setInterval() {}, setTimeout() {}, clearTimeout() {},
    initBcg() {}, initVitals() {}, receiveBcgStatus() {}, renderVitals() {},
  };
  vm.createContext(appContext);
  vm.runInContext(fs.readFileSync(process.argv[2], "utf8"), appContext);
  const appPath = process.argv[3] || path.join(path.dirname(process.argv[2]), "app.js");
  vm.runInContext(fs.readFileSync(path.join(path.dirname(appPath), "preview.js"), "utf8"), appContext);
  vm.runInContext(fs.readFileSync(appPath, "utf8"), appContext);
  await vm.runInContext("pollStatus()", appContext);
  assert.equal(element("rhythmHr").textContent, "71.8");
  assert.equal(element("rhythmRmssd").textContent, "23.4");
  assert.equal(element("rppgResp").textContent, "12.1");
  assert.equal(element("cameraResp").textContent, "13.2");
  assert.equal(element("posAmResp").textContent, "14.3");
  status.respiration_rppg = status.respiration_visual = { status: "collecting", seconds: 15.2, window_seconds: 32 };
  await vm.runInContext("pollStatus()", appContext);
  assert.match(element("neuralRespStatus").textContent, /采集中：15\.2 \/ 32\.0 秒/);
  assert.equal(element("posAmRespStatus").textContent, "正在测量");
}
checkMainPolling().catch((error) => { console.error(error); process.exitCode = 1; });
context.renderRhythmformer({ heart_rate: 72.5, status: "measuring", age_seconds: 1,
  sdnn_ms: null, rmssd_ms: null, hrv_status: "disabled" });
assert.match(elements.rhythmHrvMeta.textContent, /关闭/, "HRV uses its own status");
context.renderRhythmformer({ heart_rate: 72.5, status: "measuring", age_seconds: 1,
  sdnn_ms: 36.2, rmssd_ms: 22.4, hrv_status: "waiting_frame", hrv_age_seconds: 6.5 });
assert.match(elements.rhythmHrvMeta.textContent, /画面/);
assert.match(elements.rhythmHrvMeta.textContent, /6\.5 秒/, "HRV uses its own data age");

context.renderRhythmformer({ heart_rate: 72.5, status: "measuring", age_seconds: 1,
  sdnn_ms: 36.2, rmssd_ms: null, hrv_status: "processing", hrv_age_seconds: 5.3 });
assert.equal(elements.rhythmRmssd.textContent, "--");
assert.match(elements.rhythmHrvMeta.textContent, /尚无有效读数/, "SDNN alone is not a displayed previous RMSSD");

context.renderRhythmformer({ heart_rate: 72.5, status: "measuring", rmssd_ms: null,
  hrv_status: "collecting", hrv_seconds: 9.5, hrv_busy: true });
assert.equal(elements.rhythmRmssd.textContent, "--");
assert.match(elements.rhythmHrvMeta.textContent, /正在计算上一段完整窗口；新窗口采集中 9\.5 \/ 60 秒/);
context.renderRhythmformer({ heart_rate: 72.5, status: "measuring", rmssd_ms: 22.4,
  hrv_status: "collecting", hrv_seconds: 12, hrv_busy: true, hrv_age_seconds: 4.8 });
assert.equal(elements.rhythmRmssd.textContent, "22.4");
assert.match(elements.rhythmHrvMeta.textContent, /正在计算上一段完整窗口；新窗口采集中 12\.0 \/ 60 秒/);
assert.match(elements.rhythmHrvMeta.textContent, /保留上次估计.*4\.8 秒/);
context.renderRhythmformer({ heart_rate: 72.5, status: "measuring", rmssd_ms: null,
  hrv_status: "collecting", hrv_seconds: 9.5, hrv_busy: false });
assert.equal(elements.rhythmHrvMeta.textContent, "PRV 采集中：9.5 / 60 秒。");
context.renderRhythmformer({ heart_rate: 72.5, status: "measuring", rmssd_ms: null,
  hrv_status: "collecting", hrv_seconds: 9.5, hrv_window_seconds: 20, hrv_busy: false });
assert.equal(elements.rhythmHrvMeta.textContent, "PRV 采集中：9.5 / 20 秒。");
context.renderRhythmformer({ heart_rate: 72.5, status: "measuring", rmssd_ms: 28.4,
  hrv_status: "ok", hrv_duration_s: 25.3, hrv_age_seconds: 1.5 });
assert.equal(elements.rhythmRmssd.textContent, "28.4");
assert.match(elements.rhythmHrvMeta.textContent, /25\.3 秒窗/);
assert.match(elements.rhythmHrvMeta.textContent, /1\.5 秒/);
