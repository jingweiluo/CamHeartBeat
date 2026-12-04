const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

async function check(cameraOn) {
  const calls = [];
  const elements = {};
  const element = (id) => elements[id] ||= {
    value: "", textContent: "", innerHTML: "", children: [],
    classList: { add() {}, remove() {} },
    appendChild(child) { this.children.push(child); },
  };
  const context = {
    document: { getElementById: element, createElement: () => ({}) },
    fetch: async (path) => {
      calls.push(path);
      return { ok: true, json: async () => path === "/api/status"
        ? { camera_on: cameraOn, camera: { index: 0 } }
        : path === "/api/cameras" ? { cameras: [0] } : { sessions: [] } };
    },
    initBcg: () => {}, initVitals: () => {}, initRespiration: () => {}, initPreview: () => {},
    performance: { now: () => 0 }, setInterval: () => {}, setTimeout: () => {}, clearTimeout: () => {},
  };
  vm.createContext(context);
  vm.runInContext(fs.readFileSync(process.argv[2], "utf8"), context);
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(calls.includes("/api/cameras"), !cameraOn);
}

(async () => { await check(true); await check(false); })().catch((error) => { console.error(error); process.exitCode = 1; });
