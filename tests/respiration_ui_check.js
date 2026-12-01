const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const elements = {};
let now = 10000;
let watchdog;
const context = {
  $: (id) => elements[id] ||= { textContent: "" },
  performance: { now: () => now },
  setInterval: (fn) => { watchdog = fn; },
};
vm.createContext(context);
vm.runInContext(fs.readFileSync(process.argv[2], "utf8"), context);
context.renderRespiration({ rate: 15.2, method: "POS+AM", status: "measuring", seconds: 32 });
assert.equal(elements.cameraResp.textContent, "15.2");
context.renderRespiration({ rate: null, method: "POS+AM", status: "waiting_face", seconds: 0 });
assert.equal(elements.cameraResp.textContent, "--");
assert.match(elements.cameraRespMeta.textContent, /人脸/);
context.renderRespiration({ rate: 15.2, status: "face_missing", age_seconds: 1.5 });
assert.equal(elements.cameraResp.textContent, "15.2");
assert.match(elements.cameraRespMeta.textContent, /暂时.*人脸/);
assert.match(elements.cameraRespMeta.textContent, /1\.5 秒/);
context.renderRespiration({ rate: 15.2, status: "waiting_frame", age_seconds: 0.7 });
assert.equal(elements.cameraResp.textContent, "15.2");
assert.match(elements.cameraRespMeta.textContent, /画面/);
assert.match(elements.cameraRespMeta.textContent, /0\.7 秒/);
context.renderRespiration(null);
assert.equal(elements.cameraResp.textContent, "--");
context.initRespiration();
context.receiveRespirationStatus({ rate: 15.2, status: "measuring", seconds: 32 }, now);
assert.equal(elements.cameraResp.textContent, "15.2");
now += 4000;
watchdog();
assert.equal(elements.cameraResp.textContent, "--");
assert.match(elements.cameraRespMeta.textContent, /平台/);
context.receiveRespirationStatus({ rate: 15.2, status: "measuring", seconds: 32 }, now - 4000);
assert.equal(elements.cameraResp.textContent, "--");
context.receiveRespirationStatus({ rate: null, status: "waiting_face", seconds: 0 }, now);
context.receiveRespirationStatus({ rate: 15.2, status: "measuring", seconds: 32 }, now - 1000);
assert.equal(elements.cameraResp.textContent, "--");
