"use strict";

const $ = (id) => document.getElementById(id);

function toast(msg) {
  const t = $("toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(t._timer);
  t._timer = setTimeout(() => t.classList.remove("show"), 2600);
}

async function api(path, method = "GET", body = null) {
  const opt = { method, headers: { "Content-Type": "application/json" } };
  if (body) opt.body = JSON.stringify(body);
  const res = await fetch(path, opt);
  const data = await res.json().catch(() => ({}));
  if (!res.ok || data.ok === false) {
    throw new Error(data.error || `请求失败: ${path}`);
  }
  return data;
}

// ---- 摄像头 ----
let _scanningCameras = false;
async function scanCameras() {
  if (_scanningCameras) return;
  _scanningCameras = true;
  const btn = $("refreshCams");
  if (btn) btn.disabled = true;
  try {
    const status = await api("/api/status");
    const active = status.camera_on && status.camera;
    let devices;
    if (active) {
      devices = [{ index: status.camera.index, name: null }];
    } else {
      const res = await api("/api/cameras");
      const rawDevices = Array.isArray(res.devices) && res.devices.length ? res.devices : null;
      const cameras = Array.isArray(res.cameras) ? res.cameras : [];
      devices = rawDevices || cameras.map((i) => ({ index: i, name: null }));
    }
    const sel = $("cameraSelect");
    const prev = sel.value;
    sel.innerHTML = "";
    const list = devices.length ? devices : [{ index: 0, name: null }];
    list.forEach((d) => {
      const o = document.createElement("option");
      o.value = d.index;
      o.textContent = d.name ? `摄像头 ${d.index} - ${d.name}` : `摄像头 ${d.index}`;
      sel.appendChild(o);
    });
    if (list.some((d) => String(d.index) === String(prev))) {
      sel.value = prev;
    }
    toast(active ? "摄像头运行中，关闭后可扫描其他设备" : `发现 ${devices.length} 个摄像头`);
  } catch (e) { toast(e.message); }
  finally {
    _scanningCameras = false;
    if (btn) btn.disabled = false;
  }
}

let _cameraBusy = false;
async function startCamera() {
  if (_cameraBusy) return;
  _cameraBusy = true;
  const startBtn = $("startCam"), stopBtn = $("stopCam");
  const prevText = startBtn ? startBtn.textContent : "";
  if (startBtn) { startBtn.disabled = true; startBtn.textContent = "开启中…"; }
  if (stopBtn) stopBtn.disabled = true;
  try {
    await api("/api/camera/start", "POST", {
      index: parseInt($("cameraSelect").value, 10),
      width: parseInt($("camW").value, 10),
      height: parseInt($("camH").value, 10),
      fps: parseInt($("camFps").value, 10),
    });
    toast("摄像头已开启");
  } catch (e) { toast(e.message); }
  finally {
    _cameraBusy = false;
    if (startBtn) { startBtn.disabled = false; startBtn.textContent = prevText || "开启摄像头"; }
    if (stopBtn) stopBtn.disabled = false;
  }
}

async function stopCamera() {
  if (_cameraBusy) return;
  _cameraBusy = true;
  const startBtn = $("startCam"), stopBtn = $("stopCam");
  if (startBtn) startBtn.disabled = true;
  if (stopBtn) stopBtn.disabled = true;
  try {
    await api("/api/camera/stop", "POST");
    toast("摄像头已关闭");
  } catch (e) { toast(e.message); }
  finally {
    _cameraBusy = false;
    if (startBtn) startBtn.disabled = false;
    if (stopBtn) stopBtn.disabled = false;
  }
}

// ---- 推理 ----
async function pushInfer() {
  await api("/api/infer", "POST", {
    enabled: $("inferToggle").checked,
  });
}

// ---- 录制 ----
async function startRecord() {
  try {
    const r = await api("/api/record/start", "POST", {
      subject: $("subject").value || "subject",
      environment: $("environment").value,
      notes: $("notes").value,
      save_video: $("saveVideo").checked,
      save_frames: $("saveFrames").checked,
    });
    toast("开始录制: " + r.record.session_id);
  } catch (e) { toast(e.message); }
}

async function stopRecord() {
  try {
    const r = await api("/api/record/stop", "POST");
    const m = r.metadata;
    toast(`已保存 ${m.frame_count} 帧 / ${m.duration_seconds}s / ${m.effective_fps}fps`);
    refreshSessions();
  } catch (e) { toast(e.message); }
}

async function refreshSessions() {
  try {
    const { sessions } = await api("/api/recordings");
    const tb = $("sessionRows");
    if (!sessions.length) {
      tb.innerHTML = '<tr><td colspan="5" style="color:var(--muted)">暂无</td></tr>';
      return;
    }
    tb.innerHTML = sessions
      .map((s) => `<tr><td>${s.session_path || s.session_id}</td><td>${s.subject ?? ""}</td>` +
        `<td>${s.environment || s.environment_id || ""}</td><td>${s.frame_count ?? ""}</td>` +
        `<td>${s.effective_fps ?? ""}</td></tr>`)
      .join("");
  } catch (e) { toast(e.message); }
}

// ---- 血氧仪 ----
async function startOximeter() {
  try {
    const r = await api("/api/oximeter/start", "POST");
    toast("血氧仪已连接" + (r.oximeter && r.oximeter.model ? `：${r.oximeter.model}` : ""));
  } catch (e) { toast(e.message); }
}

async function stopOximeter() {
  await api("/api/oximeter/stop", "POST");
  toast("血氧仪已断开");
}

// ---- 蓝牙心率带 OH1 ----
async function startBle() {
  try {
    toast("正在连接 OH1（数秒）…");
    const r = await api("/api/ble/start", "POST");
    toast("OH1 已连接" + (r.ble && r.ble.name ? `：${r.ble.name}` : ""));
  } catch (e) { toast(e.message); }
}

async function stopBle() {
  await api("/api/ble/stop", "POST");
  toast("OH1 已断开");
}

// ---- 状态轮询 ----
function fmtBpm(v) { return v == null ? "--" : v.toFixed(1); }
let lastStatusRequestAt = -Infinity;

async function pollStatus() {
  const requestAt = performance.now();
  try {
    const st = await api("/api/status");
    if (requestAt < lastStatusRequestAt) return;
    lastStatusRequestAt = requestAt;
    receivePreviewStatus(st, requestAt);
    receiveBcgStatus(st.bcg, requestAt);
    renderVitals(st.vitals);
    receiveRhythmformerStatus(st.rhythmformer, requestAt);
    receiveRespirationStatus(st.respiration_visual, st.respiration_rppg, requestAt);
    receivePosRespirationStatus(st.respiration, requestAt);
    const pill = $("statusPill");
    if (st.camera_on) { pill.textContent = "摄像头运行中"; pill.className = "pill on"; }
    else { pill.textContent = "摄像头关闭"; pill.className = "pill off"; }

    if (st.camera) {
      const c = st.camera;
      $("camMeta").textContent =
        `实际 ${c.actual_width || "?"}×${c.actual_height || "?"} @ ${c.measured_fps || 0}fps` +
        `（请求 ${c.req_fps}fps） 帧计数 ${c.frame_count}` +
        (c.error ? ` | ${c.error}` : "");
    } else {
      $("camMeta").textContent = "未开启。";
    }

    let displayBpm = null;
    if (st.rppg) {
      const r = st.rppg.results;
      $("posBpm").textContent = fmtBpm(r.pos.bpm);
      $("chromBpm").textContent = fmtBpm(r.chrom.bpm);
      $("posConf").style.width = ((r.pos.confidence || 0) * 100) + "%";
      $("chromConf").style.width = ((r.chrom.confidence || 0) * 100) + "%";
      $("inferMeta").textContent =
        `窗口样本 ${st.rppg.samples} | POS raw ${fmtBpm(r.pos.raw_bpm)} / CHROM raw ${fmtBpm(r.chrom.raw_bpm)}`;
      const dm = st.display_method || "pos";
      displayBpm = r[dm] ? r[dm].bpm : null;
    }

    // 血氧仪
    let oxiPr = null;
    const oxiPill = $("oxiPill");
    if (st.oximeter_on && st.oximeter) {
      const o = st.oximeter;
      if (o.error) {
        oxiPill.textContent = "错误"; oxiPill.className = "pill off";
        $("spo2Val").textContent = "--";
        $("prVal").textContent = "--";
        $("oxiMeta").textContent = o.error;
      } else if (o.finger && o.spo2 != null) {
        oxiPill.textContent = "测量中"; oxiPill.className = "pill on";
        $("spo2Val").textContent = o.spo2;
        $("prVal").textContent = o.pr;
        oxiPr = o.pr;
        $("oxiMeta").textContent =
          `${o.model || o.product || "CMS50E"} · 测量 ${o.sample_count} · PPG ${o.ppg_sample_count || 0}`;
      } else {
        oxiPill.textContent = "无手指"; oxiPill.className = "pill rec";
        $("spo2Val").textContent = "--";
        $("prVal").textContent = "--";
        $("oxiMeta").textContent = "已连接，等待手指插入…";
      }
    } else {
      oxiPill.textContent = "未连接"; oxiPill.className = "pill off";
      $("spo2Val").textContent = "--";
      $("prVal").textContent = "--";
    }

    // 蓝牙心率带 OH1
    let bleHr = null;
    const blePill = $("blePill");
    if (st.ble_on && st.ble) {
      const b = st.ble;
      if (b.error) {
        blePill.textContent = "错误"; blePill.className = "pill off";
        $("bleHr").textContent = "--";
        $("bleRr").textContent = "--";
        $("bleMeta").textContent = b.error;
      } else if (b.hr != null) {
        blePill.textContent = "测量中"; blePill.className = "pill on";
        $("bleHr").textContent = b.hr;
        $("bleRr").textContent = (b.rr && b.rr.length) ? b.rr.map((x) => x.toFixed(0)).join(" ") : "--";
        bleHr = b.hr;
        $("bleMeta").textContent = `${b.name || "Polar OH1"} · 采样 ${b.sample_count}`;
      } else {
        blePill.textContent = "等待信号"; blePill.className = "pill rec";
        $("bleHr").textContent = "--";
        $("bleRr").textContent = "--";
        $("bleMeta").textContent = "已连接，等待心率信号…";
      }
    } else {
      blePill.textContent = "未连接"; blePill.className = "pill off";
      $("bleHr").textContent = "--";
      $("bleRr").textContent = "--";
    }

    // 三路对照
    const dm = (st.display_method || "pos").toUpperCase();
    const parts = [`rPPG(${dm}) ${displayBpm == null ? "--" : displayBpm.toFixed(1)}`];
    if (oxiPr != null) {
      const d = displayBpm == null ? null : displayBpm - oxiPr;
      parts.push(`CMS50E ${oxiPr}${d == null ? "" : ` (Δ${d >= 0 ? "+" : ""}${d.toFixed(1)})`}`);
    }
    if (bleHr != null) {
      const d = displayBpm == null ? null : displayBpm - bleHr;
      parts.push(`OH1 ${bleHr}${d == null ? "" : ` (Δ${d >= 0 ? "+" : ""}${d.toFixed(1)})`}`);
    }
    $("cmpMeta").textContent = parts.join("   |   ") + " BPM";

    const recPill = $("recPill");
    if (st.recording && st.record) {
      recPill.textContent = "录制中"; recPill.className = "pill rec";
      $("recMeta").textContent =
        `会话 ${st.record.subject_id}/${st.record.environment_id} | 已写 ${st.record.frames_written} 帧` +
        ` | AVI ${st.record.save_video ? "开" : "关"} | PNG ${st.record.save_frames ? "开" : "关"}` +
        ` | 队列丢帧 ${st.record.dropped} | 源帧漏写 ${st.record.source_frame_missed || 0}` +
        ` | 队列 ${st.record.queue}`;
    } else {
      recPill.textContent = "未录制"; recPill.className = "pill off";
    }
  } catch (e) { /* 静默 */ }
}

// ---- 波形绘制 ----
function drawSeries(canvas, values, color, mark) {
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = "#2c3340";
  ctx.strokeRect(0.5, 0.5, w - 1, h - 1);
  if (!values || values.length < 2) return;
  ctx.beginPath();
  ctx.lineWidth = 2;
  ctx.strokeStyle = color;
  const n = values.length;
  for (let i = 0; i < n; i++) {
    const x = (i / (n - 1)) * (w - 4) + 2;
    const y = h - 4 - values[i] * (h - 8);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();
  if (mark != null && mark >= 0 && mark <= 1) {
    ctx.strokeStyle = "#888";
    ctx.beginPath();
    ctx.moveTo(mark * (w - 4) + 2, 2);
    ctx.lineTo(mark * (w - 4) + 2, h - 2);
    ctx.stroke();
  }
}

async function pollWaveform() {
  try {
    const method = "pos";
    const d = await api("/api/waveform?method=" + method);
    $("waveMethod").textContent = method.toUpperCase();
    drawSeries($("waveCanvas"), d.waveform, method === "pos" ? "#50dc8c" : "#5ad2fa");
    let mark = null;
    if (d.peak_bpm && d.hr_min_bpm != null) {
      mark = (d.peak_bpm - d.hr_min_bpm) / (d.hr_max_bpm - d.hr_min_bpm);
    }
    drawSeries($("specCanvas"), d.spectrum, "#6aa9ff", mark);
    $("peakBpm").textContent = d.peak_bpm == null ? "--" : d.peak_bpm.toFixed(1);
  } catch (e) { /* 静默 */ }
}

async function pollPleth() {
  try {
    const d = await api("/api/oximeter/waveform");
    if (!d.pleth || d.pleth.length < 2) {
      const ctx = $("plethCanvas").getContext("2d");
      ctx.clearRect(0, 0, $("plethCanvas").width, $("plethCanvas").height);
      ctx.strokeStyle = "#2c3340";
      ctx.strokeRect(0.5, 0.5, $("plethCanvas").width - 1, $("plethCanvas").height - 1);
      return;
    }
    const vals = d.pleth;
    const min = Math.min(...vals), max = Math.max(...vals);
    const range = max - min || 1;
    const norm = vals.map(v => (v - min) / range);
    drawSeries($("plethCanvas"), norm, d.finger ? "#f07070" : "#666");
  } catch (e) { /* 静默 */ }
}

// ---- 绑定 ----
$("refreshCams").onclick = scanCameras;
$("startCam").onclick = startCamera;
$("stopCam").onclick = stopCamera;
$("resetSig").onclick = async () => { await api("/api/reset", "POST"); toast("信号已重置"); };
$("inferToggle").onchange = pushInfer;
$("startRec").onclick = startRecord;
$("stopRec").onclick = stopRecord;
$("startOxi").onclick = startOximeter;
$("stopOxi").onclick = stopOximeter;
$("startBle").onclick = startBle;
$("stopBle").onclick = stopBle;
$("refreshSessions").onclick = refreshSessions;

initBcg();
initVitals();
initRespiration();
initPreview();
scanCameras();
refreshSessions();
setInterval(pollStatus, 250);
setInterval(pollWaveform, 120);
setInterval(pollPleth, 100);
