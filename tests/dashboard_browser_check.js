// Deterministic browser check: all requests are intercepted; no device is opened.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || "playwright");
const app = path.resolve(__dirname, "../Data_collection/webapp");
const output = process.argv[2];
const status = {
  camera_on: true, infer_enabled: true, oximeter_on: true, ble_on: true,
  camera: { index: 0, actual_width: 640, actual_height: 480, measured_fps: 25, req_fps: 30, frame_count: 22528 },
  rppg: { samples: 233, results: {
    pos: { bpm: 80.2, raw_bpm: 80.2, confidence: 0.8 }, chrom: { bpm: 80.2, raw_bpm: 80.2, confidence: 0.7 },
  } },
  oximeter: { finger: true, spo2: 97, pr: 76, model: "CMS50E", sample_count: 48, ppg_sample_count: 2883 },
  ble: { hr: 75, rr: [], sample_count: 10 },
  bcg: { connected: true, port: "COM3", state: 1, state_name: "在床", hr: 72, respiration: 14.7,
    pressure: 4026, sequence: 45, sample_count: 1126, waveform: [0, 1, 3, 1, 0, 4, 0, 1, 3, 0] },
  rhythmformer: { heart_rate: 79.4, rmssd_ms: 55.9, status: "measuring", age_seconds: 9.3, hrv_status: "ok", hrv_age_seconds: 60 },
  respiration_visual: { rate: 16.8, status: "measuring", age_seconds: 2.1 },
  respiration_rppg: { rate: 16.2, status: "measuring", age_seconds: 3.1 },
  respiration: { rate: 17.1, status: "measuring", age_seconds: 0.1 },
  vitals: { sbp: 120, dbp: 80, spo2: 97.4, status: "估计中", subject: "subject01",
    calibration: { model_sbp: 140, cuff_sbp: 120, cuff_dbp: 80, time: "2026-12-04" } },
};
const waveform = Array.from({ length: 100 }, (_, i) => (Math.sin(i / 4) + 1) / 2);

(async () => {
  const browser = await chromium.launch({ headless: true, ...(process.env.CHROME_PATH ? { executablePath: process.env.CHROME_PATH } : {}) });
  try {
    const page = await browser.newPage({ viewport: { width: 1680, height: 1500 } });
    const errors = [], posts = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.route("**/*", async route => {
      const request = route.request(), url = new URL(request.url());
      if (request.method() === "POST") posts.push({ path: url.pathname, body: request.postDataJSON() });
      if (url.pathname === "/") return route.fulfill({ contentType: "text/html", body: fs.readFileSync(path.join(app, "templates/index.html")) });
      if (url.pathname.startsWith("/static/")) return route.fulfill({
        contentType: url.pathname.endsWith(".css") ? "text/css" : "application/javascript",
        body: fs.readFileSync(path.join(app, url.pathname.slice(1))),
      });
      if (url.pathname === "/video_feed") return route.fulfill({ contentType: "image/svg+xml", body:
        '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="480"><rect width="640" height="480" fill="#202a36"/><rect x="200" y="80" width="240" height="300" rx="12" stroke="#50dc8c" stroke-width="2" fill="none"/><text x="320" y="245" text-anchor="middle" fill="#97a0ad" font-size="20">UI TEST FRAME</text></svg>' });
      const data = url.pathname === "/api/status" ? status
        : url.pathname === "/api/cameras" ? { cameras: [0] }
        : url.pathname === "/api/bcg/ports" ? { serial_available: true, ports: [{ device: "COM3", description: "Silicon Labs CP210x USB to UART Bridge" }] }
        : url.pathname === "/api/recordings" ? { sessions: [] }
        : url.pathname === "/api/oximeter/waveform" ? { pleth: waveform, finger: true }
        : url.pathname === "/api/waveform" ? { waveform, spectrum: waveform, peak_bpm: 80.2, hr_min_bpm: 40, hr_max_bpm: 180 }
        : url.pathname === "/api/vitals/calibrate" ? { calibration: { cuff_sbp: 120, cuff_dbp: 80 } }
        : { ok: true };
      return route.fulfill({ json: data });
    });
    await page.goto("http://dashboard.test/");
    await page.waitForFunction(() => document.getElementById("previewHr").textContent === "79.4");
    assert.deepEqual(errors, []);
    assert.equal(await page.locator("#methodSelect").count(), 0);
    assert.deepEqual(await page.locator(".index-badge").allTextContents(), ["1", "2"]);
    assert.equal(await page.locator(".preview-column .index-badge").count(), 0);
    assert.equal(await page.locator(".truth-panel #plethCanvas").count(), 1);
    assert.equal(await page.locator(".truth-panel .reference-card").count(), 2);
    assert.equal(await page.locator(".camera-panel #rhythmRmssd").textContent(), "55.9");
    assert.equal(await page.locator("#previewResp").textContent(), "16.8");
    const dimensions = await page.evaluate(() => {
      const rect = s => document.querySelector(s).getBoundingClientRect().toJSON();
      const ids = [...document.querySelectorAll("[id]")].map(e => e.id);
      return { video: rect(".video-box"), left: rect(".preview-column"), bcg: rect(".bcg-panel"), camera: rect(".camera-panel"),
        duplicateIds: ids.filter((id, i) => ids.indexOf(id) !== i), fit: getComputedStyle(document.querySelector("#videoFeed")).objectFit };
    });
    assert.deepEqual(dimensions.duplicateIds, []);
    assert.equal(dimensions.video.height, 620);
    assert.equal(dimensions.fit, "contain");
    assert.ok(dimensions.bcg.x > dimensions.left.x && dimensions.bcg.y < dimensions.camera.y);
    if (output) {
      fs.mkdirSync(output, { recursive: true });
      await page.screenshot({ path: path.join(output, "dashboard-desktop.png"), fullPage: true });
    }
    await page.locator("#inferToggle").uncheck();
    await page.waitForFunction(() => !document.getElementById("inferToggle").checked);
    await page.locator("#cuffSbp").fill("120");
    await page.locator("#cuffDbp").fill("80");
    await page.locator("#calibBp").click();
    await page.waitForFunction(() => document.getElementById("toast").textContent.includes("已记录袖带"));
    assert.ok(posts.some(x => x.path === "/api/infer" && x.body.enabled === false && !("method" in x.body)));
    assert.ok(posts.some(x => x.path === "/api/vitals/calibrate" && x.body.sbp === 120 && x.body.dbp === 80));
    for (const width of [1366, 1024, 390, 320]) {
      await page.setViewportSize({ width, height: 900 });
      const overflow = await page.evaluate(() => document.documentElement.scrollWidth > innerWidth);
      assert.equal(overflow, false, `horizontal overflow at ${width}px`);
      for (const id of ["posBpm", "chromBpm", "rhythmHr", "bpVal"]) {
        const lines = await page.locator(`#${id}`).evaluate(element => {
          const range = document.createRange(); range.selectNodeContents(element);
          return range.getClientRects().length;
        });
        assert.equal(lines, 1, `${id} digits must not break across lines at ${width}px`);
      }
    }
    if (output) await page.screenshot({ path: path.join(output, "dashboard-mobile.png"), fullPage: true });
    status.camera_on = false;
    status.oximeter_on = false;
    status.ble_on = false;
    await page.waitForFunction(() => document.getElementById("previewHr").textContent === "--" && document.getElementById("previewSpo2").textContent === "--");
    assert.deepEqual(errors, []);
    console.log("Dashboard desktop/mobile layout, live status, inference toggle and BP calibration passed.");
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
