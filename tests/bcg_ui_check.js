const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const elements = {};
function element(id) {
  if (!elements[id]) {
    elements[id] = {
      value: "", textContent: "", className: "", children: [],
      set innerHTML(value) { this.children = []; this.value = ""; },
      appendChild(option) {
        this.children.push(option);
        if (this.children.length === 1) this.value = option.value;
      },
    };
  }
  return elements[id];
}
let drawn;
let now = 10000;
let watchdog;
const context = {
  $: element,
  document: { createElement: () => ({ value: "", textContent: "" }) },
  api: async () => ({ serial_available: true, ports: [{ device: "COM1", description: "other device" }] }),
  toast: () => {},
  drawSeries: (canvas, values) => { drawn = values; },
  performance: { now: () => now },
  setInterval: (fn) => { watchdog = fn; },
};
vm.createContext(context);
vm.runInContext(fs.readFileSync(process.argv[2], "utf8"), context);

(async () => {
  await context.scanBcgPorts();
  assert.equal(element("bcgPort").value, "", "user must select the BCG port explicitly");
  assert.equal(element("bcgPort").children.length, 2);
  context.renderBcg({ connected: true, port: "COM7", state: 3, state_name: "弱呼吸",
    hr: 80, respiration: 0, pressure: 3988, sequence: 16, sample_count: 1, waveform: [-1, 1] });
  assert.equal(element("bcgHr").textContent, 80);
  assert.equal(element("bcgResp").textContent, "0.0");
  assert.match(element("bcgMeta").textContent, /弱呼吸/);
  assert.equal(drawn.length, 2);
  assert.equal(drawn[0], 0);
  assert.equal(drawn[1], 1);
  context.renderBcg({ connected: true, port: "COM7", stale: true, age_seconds: 4,
    hr: null, respiration: null, waveform: [] });
  assert.equal(element("bcgHr").textContent, "--");
  assert.equal(element("bcgPill").textContent, "信号中断");
  context.renderBcg({ connected: false, error: "串口断开", waveform: [] });
  assert.equal(element("bcgPill").textContent, "错误");
  assert.equal(element("bcgMeta").textContent, "串口断开");
  context.initBcg();
  context.receiveBcgStatus({ connected: true, port: "COM7", state: 0, state_name: "在床",
    hr: 80, respiration: 15.3, pressure: 3988, sequence: 16, sample_count: 1, waveform: [-1, 1] }, now);
  now += 4000;
  watchdog();
  assert.equal(element("bcgHr").textContent, "--");
  assert.equal(element("bcgResp").textContent, "--");
  assert.equal(element("bcgPill").textContent, "错误");
  assert.match(element("bcgMeta").textContent, /平台/);
  context.receiveBcgStatus({ connected: true, state: 0, state_name: "在床", hr: 80,
    respiration: 15.3, waveform: [-1, 1] }, now - 4000);
  assert.equal(element("bcgHr").textContent, "--", "late responses must not restore stale values");
  context.receiveBcgStatus({ connected: true, state: 0, state_name: "在床", hr: 90,
    respiration: 16, waveform: [-1, 1] }, now);
  context.receiveBcgStatus({ connected: true, state: 0, state_name: "在床", hr: 80,
    respiration: 15.3, waveform: [-1, 1] }, now - 1000);
  assert.equal(element("bcgHr").textContent, 90, "older requests must not override newer ones");
})().catch((error) => { console.error(error); process.exitCode = 1; });
