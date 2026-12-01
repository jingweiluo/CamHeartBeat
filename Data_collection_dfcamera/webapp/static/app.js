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
let camInfo = { cameras: [], kinds: ["uvc"], dothinkey: {} };

function populateCameraSelect() {
  const kind = $("camKind").value;
  const sel = $("cameraSelect");
  sel.innerHTML = "";
  $("videoPathRow").style.display = kind === "file" ? "" : "none";
  if (kind === "dothinkey" || kind === "car_window" || kind === "file") {
    const o = document.createElement("option");
    o.value = "0";
    o.textContent = kind === "dothinkey" ? "车机摄像头(度信 SDK)"
      : (kind === "file" ? "视频文件" : "车机预览窗口(dtTest.exe)");
    sel.appendChild(o);
    sel.disabled = true;
  } else {
    sel.disabled = false;
    const cams = camInfo.cameras || [];
    (cams.length ? cams : [0]).forEach((i) => {
      const o = document.createElement("option");
      o.value = i;
      o.textContent = `摄像头 ${i}`;
      sel.appendChild(o);
    });
  }
}

async function scanCameras() {
  try {
    camInfo = await api("/api/cameras");
    populateCameraSelect();
    const dt = camInfo.dothinkey || {};
    const opt = document.querySelector('#camKind option[value="dothinkey"]');
    if (opt) opt.textContent = dt.available ? "车机摄像头(度信 SDK)" : "车机摄像头(度信 SDK) · 不可用";
    const kind = $("camKind").value;
    if (kind === "dothinkey") {
      toast(dt.available ? "车机(度信)后端就绪" : (dt.message || "车机后端不可用"));
    } else if (kind === "car_window") {
      toast("车机窗口采集：请先打开 dtTest.exe 并让车机出画");
    } else {
      toast(`发现 ${(camInfo.cameras || []).length} 个摄像头`);
    }
  } catch (e) { toast(e.message); }
}

async function startCamera() {
  try {
    const kind = $("camKind").value;
    await api("/api/camera/start", "POST", {
      kind: kind,
      index: parseInt($("cameraSelect").value, 10),
      width: parseInt($("camW").value, 10),
      height: parseInt($("camH").value, 10),
      fps: parseInt($("camFps").value, 10),
      path: kind === "file" ? ($("videoPath").value || "").trim() : undefined,
    });
    toast(kind === "file" ? "视频文件已开始播放" : "摄像头已开启");
  } catch (e) { toast(e.message); }
}

async function stopCamera() {
  await api("/api/camera/stop", "POST");
  toast("摄像头已关闭");
}

// ---- 推理 ----
async function pushInfer() {
  await api("/api/infer", "POST", {
    enabled: $("inferToggle").checked,
    method: $("methodSelect").value,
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
      car_video: $("carVideo").value,
      fps: parseInt($("camFps").value, 10) || 30,
    });
    toast("开始录制: " + r.record.session_id);
    // 根据车机视频模式显示同步区域
    const carVideo = $("carVideo").value;
    const syncSection = $("syncSection");
    if (carVideo === "dt_test_only" || carVideo === "dt_test") {
      syncSection.style.display = "";
    } else {
      syncSection.style.display = "none";
    }
  } catch (e) { toast(e.message); }
}

async function stopRecord() {
  try {
    const r = await api("/api/record/stop", "POST");
    const m = r.metadata;
    // 显示 dtTest 视频信息
    if (m.dt_video_anchor) {
      const a = m.dt_video_anchor;
      toast(`dtTest 视频: ${a.fps}fps, ${a.frame_count}帧, 首帧PTS=${a.ffprobe_start_pts?.toFixed(4)}s`);
    }
    toast(`已保存 ${m.frame_count} 帧 / ${m.duration_seconds}s / ${m.effective_fps}fps`);
    refreshSessions();
  } catch (e) { toast(e.message); }
}

async function fireSyncMarker() {
  try {
    const r = await api("/api/sync/marker", "POST");
    toast("同步标记已触发: " + (r.marker ? r.marker.wall_time.toFixed(3) : "成功"));
  } catch (e) { toast(e.message); }
}

async function toggleSync() {
  try {
    const enabled = !$("syncStatus").classList.contains("on");
    await api("/api/sync/enable", "POST", { enabled });
    const pill = $("syncStatus");
    if (enabled) {
      pill.textContent = "已启用";
      pill.className = "pill on";
    } else {
      pill.textContent = "未启用";
      pill.className = "pill off";
    }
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

// ---- 血压 / 血氧（视频估计）----
function cuffValues() {
  return {
    subject: ($("subject").value || "").trim(),
    sbp: parseFloat($("cuffSbp").value),
    dbp: parseFloat($("cuffDbp").value),
  };
}

async function calibrateBp() {
  try {
    const r = await api("/api/vitals/calibrate", "POST", cuffValues());
    const c = r.calibration;
    toast(c.model_sbp == null
      ? `已记录袖带 ${c.cuff_sbp}/${c.cuff_dbp}，估计窗口攒够后自动完成校准`
      : `校准完成：袖带 ${c.cuff_sbp}/${c.cuff_dbp}，模型基线 ${c.model_sbp.toFixed(1)}/${c.model_dbp.toFixed(1)}`);
  } catch (e) { toast(e.message); }
}

async function logReference() {
  try {
    const v = cuffValues();
    if (isNaN(v.sbp) || isNaN(v.dbp)) { delete v.sbp; delete v.dbp; }
    const r = await api("/api/vitals/reference", "POST", v);
    const x = r.row;
    const bp = x.ref_sbp == null ? "" : `袖带 ${x.ref_sbp}/${x.ref_dbp} vs 估计 ${x.est_sbp ?? "--"}/${x.est_dbp ?? "--"}`;
    const sp = x.ref_spo2 == null ? "" : `  血氧仪 ${x.ref_spo2} vs 视频 ${x.est_spo2 ?? "--"}`;
    toast("已记录参考值：" + (bp + sp || "无参考读数"));
  } catch (e) { toast(e.message); }
}

async function clearCalibration() {
  try {
    const r = await api("/api/vitals/calibration/clear", "POST", { subject: ($("subject").value || "").trim() });
    toast(`已清除 ${r.subject || ""} 的校准`);
  } catch (e) { toast(e.message); }
}

function renderVitals(v) {
  if (!v) return;
  const n1 = (x) => (x == null ? "--" : x.toFixed(0));
  if (v.sbp != null) {
    $("bpVal").textContent = `${n1(v.sbp)}/${n1(v.dbp)}`;
    $("bpLabel").textContent = "血压（已校准）";
  } else if (v.model_sbp != null) {
    // 未校准时也显示模型原始值，避免一直是 --/--
    $("bpVal").textContent = `${n1(v.model_sbp)}/${n1(v.model_dbp)}`;
    $("bpLabel").textContent = "血压（未校准，仅模型值）";
  } else {
    $("bpVal").textContent = "--/--";
    $("bpLabel").textContent = "血压";
  }
  $("vSpo2Val").textContent = v.spo2 == null ? "--" : v.spo2.toFixed(1);
  const parts = [];
  if (v.error) parts.push(v.error);
  if (v.status) parts.push(v.status);
  if (v.detect_rate != null) parts.push(`人脸检出 ${(v.detect_rate * 100).toFixed(0)}%`);
  if (v.subject) parts.push(`受试者 ${v.subject}`);
  if (v.model_sbp != null) parts.push(`模型原始 ${v.model_sbp.toFixed(0)}/${v.model_dbp.toFixed(0)}（${v.bp_windows} 窗）`);
  const c = v.calibration;
  if (c) {
    parts.push(c.model_sbp == null
      ? `校准待完成（袖带 ${c.cuff_sbp}/${c.cuff_dbp}）`
      : `已校准 ${c.time}：袖带 ${c.cuff_sbp}/${c.cuff_dbp}`);
  } else if (v.subject) {
    parts.push("未校准：血压需先用袖带校准");
  }
  $("vitalsMeta").textContent = parts.join(" | ") || "开启摄像头后自动估计。";
}

// ---- 状态轮询 ----
function fmtBpm(v) { return v == null ? "--" : v.toFixed(1); }

async function pollStatus() {
  try {
    const st = await api("/api/status");
    const pill = $("statusPill");
    if (st.camera_on) { pill.textContent = "摄像头运行中"; pill.className = "pill on"; }
    else { pill.textContent = "摄像头关闭"; pill.className = "pill off"; }

    if (st.camera) {
      const c = st.camera;
      const kindLabel = c.kind === "dothinkey" ? "车机(度信)"
        : (c.kind === "car_window" ? "车机(窗口)" : (c.kind === "file" ? "视频文件" : "UVC"));
      const srcInfo = c.native_width
        ? ` · 抓取源 ${c.native_width}×${c.native_height}(${c.capture_method || ""})`
        : "";
      $("camMeta").textContent =
        `[${kindLabel}] 实际 ${c.actual_width || "?"}×${c.actual_height || "?"} @ ${c.measured_fps || 0}fps` +
        `（请求 ${c.req_fps}fps） 帧计数 ${c.frame_count}` + srcInfo +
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

    renderVitals(st.vitals);

    // 血氧仪
    let oxiPr = null;
    const oxiPill = $("oxiPill");
    if (st.oximeter_on && st.oximeter) {
      const o = st.oximeter;
      if (o.error) {
        oxiPill.textContent = "错误"; oxiPill.className = "pill off";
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
        let metaText =
          `会话 ${st.record.subject_id}/${st.record.environment_id} | 已写 ${st.record.frames_written} 帧` +
          ` | AVI ${st.record.save_video ? "开" : "关"} | PNG ${st.record.save_frames ? "开" : "关"}` +
          ` | 队列丢帧 ${st.record.dropped} | 源帧漏写 ${st.record.source_frame_missed || 0}` +
          ` | 队列 ${st.record.queue}` +
          (st.dt_recording ? " | dtTest 原视频录制中" : "");
        // 显示同步信息
        if (st.sync) {
          metaText += ` | 同步: ${st.sync.method}`;
          if (st.sync.markers && st.sync.markers.length > 0) {
            metaText += ` (${st.sync.markers.length}个标记)`;
          }
          if (st.sync.dt_video_anchor) {
            metaText += ` | dt视频 ${st.sync.dt_video_anchor.fps}fps`;
          }
          if (st.sync.clock_drift_info) {
            metaText += ` | 漂移: ${st.sync.clock_drift_info.note?.substring(0, 20) || "?"}`;
          }
        }
        $("recMeta").textContent = metaText;
      } else {
        recPill.textContent = "未录制"; recPill.className = "pill off";
      }
      // 同步状态按钮
      if (st.sync_enabled !== undefined) {
        const syncPill = $("syncStatus");
        if (syncPill) {
          syncPill.textContent = st.sync_enabled ? "已启用" : "未启用";
          syncPill.className = st.sync_enabled ? "pill on" : "pill off";
        }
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
    const method = $("methodSelect").value;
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
function syncCarVideo() {
  // 车机摄像头默认 dt_test_only，USB 摄像头默认 window
  const k = $("camKind").value;
  if (k === "car_window" || k === "dothinkey") {
    $("carVideo").value = "dt_test_only";
  } else {
    $("carVideo").value = "window";
  }
}
$("refreshCams").onclick = scanCameras;
$("camKind").onchange = () => { populateCameraSelect(); syncCarVideo(); };
$("startCam").onclick = startCamera;
$("stopCam").onclick = stopCamera;
$("resetSig").onclick = async () => { await api("/api/reset", "POST"); toast("信号已重置"); };
$("inferToggle").onchange = pushInfer;
$("methodSelect").onchange = pushInfer;
$("startRec").onclick = startRecord;
$("stopRec").onclick = stopRecord;
$("fireSync").onclick = fireSyncMarker;
$("syncStatus").onclick = toggleSync;
$("startOxi").onclick = startOximeter;
$("stopOxi").onclick = stopOximeter;
$("startBle").onclick = startBle;
$("stopBle").onclick = stopBle;
$("refreshSessions").onclick = refreshSessions;
$("calibBp").onclick = calibrateBp;
$("refBp").onclick = logReference;
$("clearCalib").onclick = clearCalibration;
$("subject").onchange = () => api("/api/vitals/subject", "POST", { subject: ($("subject").value || "").trim() }).catch(() => {});

scanCameras();
api("/api/vitals/subject", "POST", { subject: ($("subject").value || "").trim() }).catch(() => {});
refreshSessions();
setInterval(pollStatus, 250);
setInterval(pollWaveform, 120);
setInterval(pollPleth, 100);
