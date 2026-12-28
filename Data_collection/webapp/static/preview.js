"use strict";

let previewRequestAt = -Infinity;

function previewNumber(value, digits = 0) {
  return value == null ? "--" : value.toFixed(digits);
}

function previewAge(data, value) {
  if (data.status === "stale") return "（等待新读数）";
  if (value == null) return "";
  const age = data.age_seconds == null ? "延迟未知" : `延迟 ${data.age_seconds.toFixed(1)} 秒`;
  const state = {
    measuring: "", processing: "计算中", waiting_worker: "等待计算",
    face_missing: "短暂失脸", waiting_frame: "等待画面", collecting: "采集中",
    waiting_face: "等待人脸", low_signal: "信号不足", low_fps: "帧率不足", error: "异常",
  }[data.status] ?? "保留上次值";
  return `（${state ? state + "，" : ""}${age}）`;
}

function renderPreview(status = {}) {
  const ox = status.oximeter_on && status.oximeter?.finger && !status.oximeter.error ? status.oximeter : {};
  const oh = status.ble_on && !status.ble?.error ? status.ble || {} : {};
  const active = status.camera_on && status.infer_enabled;
  const hr = active ? status.rhythmformer || {} : {};
  const rr = active ? status.respiration_visual || {} : {};
  const v = active ? status.vitals || {} : {};
  const vitals = v.display || (v.error ? {} : v);
  $("previewSpo2").textContent = previewNumber(ox.spo2);
  $("previewPr").textContent = previewNumber(ox.pr);
  $("previewOh1").textContent = previewNumber(oh.hr);
  $("previewHr").textContent = previewNumber(hr.heart_rate, 1);
  const face = active && status.stable_face;
  const faceHint = {
    loading: "正在加载 RetinaFace", searching: "正在检测人脸",
    confirming: `${face?.roi ? "确认新位置" : "确认人脸稳定"} ${face?.collected}/30 帧`,
    checking: "正在复查人脸", missing: "未检测到人脸，正在重试",
  }[face?.state];
  $("previewHrAge").textContent = face?.error || faceHint || previewAge(hr, hr.heart_rate);
  $("previewResp").textContent = previewNumber(rr.rate, 1);
  const calibrated = vitals.calibrated ?? (vitals.sbp != null && vitals.dbp != null);
  const sbp = vitals.sbp ?? vitals.model_sbp;
  const dbp = vitals.dbp ?? vitals.model_dbp;
  const hasBp = sbp != null && dbp != null;
  $("previewBpLabel").textContent = !hasBp ? "血压" : calibrated ? "血压（已校准）" : "血压（未校准）";
  $("previewBp").textContent = hasBp ? `${previewNumber(sbp)}/${previewNumber(dbp)}` : "--/--";
  $("previewVideoSpo2").textContent = previewNumber(vitals.spo2, 1);
  $("previewVitalsAge").textContent = v.display && (vitals.held || v.error)
    ? `血压与血氧为上次估计（${previewNumber(vitals.age_seconds, 1)} 秒前）` : "";
}

function receivePreviewStatus(status, requestAt) {
  if (requestAt < previewRequestAt || performance.now() - requestAt > 3000) return false;
  previewRequestAt = requestAt;
  renderPreview(status);
  return true;
}

function initPreview() {
  setInterval(() => {
    if (performance.now() - previewRequestAt > 3000) renderPreview();
  }, 1000);
}
