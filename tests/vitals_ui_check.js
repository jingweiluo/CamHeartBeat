const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const elements = {};
function element(id) {
  return elements[id] ||= { value: "", textContent: "" };
}
const context = { $: element, api: async () => ({}), toast: () => {} };
vm.createContext(context);
vm.runInContext(fs.readFileSync(process.argv[2], "utf8"), context);

context.renderVitals({ sbp: 120, dbp: 80, spo2: 97.5, subject: "test", bp_windows: 5 });
assert.equal(element("bpVal").textContent, "120/80");
assert.equal(element("bpLabel").textContent, "血压（袖带校准后）");
assert.equal(element("vSpo2Val").textContent, "97.5");
context.renderVitals({ model_sbp: 122, model_dbp: 78 });
assert.equal(element("bpVal").textContent, "122/78");
assert.equal(element("bpLabel").textContent, "血压（未校准模型估计）");
context.renderVitals(null);
assert.equal(element("bpVal").textContent, "--/--");
assert.equal(element("vSpo2Val").textContent, "--");
