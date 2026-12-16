"use strict";

const liveStatuses = {
  neural: { receivedAt: performance.now(), requestAt: 0, render: renderRespiration },
  pos: { receivedAt: performance.now(), requestAt: 0, render: renderPosRespiration },
  rhythm: { receivedAt: performance.now(), requestAt: 0, render: renderRhythmformer },
};

function receiveLiveStatus(source, data, requestAt) {
  const state = liveStatuses[source];
  if (requestAt < state.requestAt || performance.now() - requestAt > 3000) return;
  state.requestAt = requestAt;
  state.receivedAt = requestAt;
  state.render(data);
}

function receiveRespirationStatus(visual, rppg, requestAt) {
  receiveLiveStatus("neural", { visual, rppg }, requestAt);
}
function receivePosRespirationStatus(respiration, requestAt) {
  receiveLiveStatus("pos", respiration, requestAt);
}
function receiveRhythmformerStatus(rhythm, requestAt) {
  receiveLiveStatus("rhythm", rhythm, requestAt);
}

function liveValue(value) { return value == null ? "--" : value.toFixed(1); }
function liveAge(age) { return age == null ? "数据延迟未知" : `数据延迟约 ${age.toFixed(1)} 秒`; }
function retainedValue(value, age) {
  return value == null ? "尚无有效读数。" : `保留上次估计，${liveAge(age)}。`;
}

function liveStatusMessage(data, value, label) {
  const r = data || {};
  const messages = {
    waiting_face: "等待连续人脸信号。",
    stale: "上次心率已过期，正在等待新的连续人脸信号。",
    disabled: "推理已关闭。",
    collecting: `采集中：${liveValue(r.seconds ?? 0)} / ${liveValue(r.window_seconds ?? 32)} 秒。`,
    processing: `正在后台计算${label}；${retainedValue(value, r.age_seconds)}`,
    waiting_worker: `正在等待上次计算结束；${retainedValue(value, r.age_seconds)}`,
    face_missing: `暂时未检测到人脸；${retainedValue(value, r.age_seconds)}`,
    waiting_frame: `画面暂时未更新；${retainedValue(value, r.age_seconds)}`,
    measuring: `${label}实验估计；${liveAge(r.age_seconds)}` + (r.busy ? "，正在计算下一窗口。" : "。"),
    low_signal: "信号不足，请保持人脸可见并尽量静止。",
    low_fps: "有效帧率不足或画面中断，正在等待连续信号。",
    error: `${label}估计出错：${r.error || "未知错误"}`,
  };
  const message = messages[r.status] || "等待信号。";
  if (value != null && !["processing", "waiting_worker", "face_missing", "waiting_frame", "measuring"].includes(r.status)) {
    return `${message} 保留上次估计，${liveAge(r.age_seconds)}。`;
  }
  return message;
}

function respirationStatus(data) {
  const seconds = data?.seconds ?? 0;
  const windowSeconds = data?.window_seconds ?? 32;
  const collected = liveValue(seconds);
  const required = liveValue(windowSeconds);
  const progress = `${collected} / ${required} 秒`;
  const pause = seconds > 0 && seconds < windowSeconds && collected !== required ? ` · ${progress}` : "";
  switch (data?.status) {
    case "collecting": return `采集中：${progress}`;
    case "processing": return "采集完成，计算中";
    case "waiting_worker": return "等待计算";
    case "measuring": return "正在测量";
    case "face_missing": return `等待人脸${pause}`;
    case "waiting_frame": return `等待画面${pause}`;
    case "low_signal": return `等待有效读数${pause}`;
    case "disabled": return "推理已关闭";
    case "error": return data.error === "无法连接平台服务" ? "连接中断" : "计算失败";
    default: return "等待人脸";
  }
}

function renderRespiration(data) {
  $("cameraResp").textContent = liveValue(data?.visual?.rate);
  $("rppgResp").textContent = liveValue(data?.rppg?.rate);
  const visualStatus = respirationStatus(data?.visual ?? data);
  const rppgStatus = respirationStatus(data?.rppg ?? data);
  $("neuralRespStatus").textContent = visualStatus === rppgStatus
    ? `RRWaveNet / 视觉 TCN · ${visualStatus}`
    : `RRWaveNet · ${rppgStatus}；视觉 TCN · ${visualStatus}`;
}
function renderPosRespiration(respiration) {
  $("posAmResp").textContent = liveValue(respiration?.rate);
  $("posAmRespStatus").textContent = respirationStatus(respiration);
}

function renderRhythmformer(rhythm) {
  const r = rhythm || { status: "waiting_face" };
  $("rhythmHr").textContent = liveValue(r.heart_rate);
  $("rhythmRmssd").textContent = liveValue(r.rmssd_ms);
  $("rhythmHrMeta").textContent = liveStatusMessage(r, r.heart_rate, "RhythmFormer 心率");
  const previous = r.rmssd_ms;
  const hrvWindow = r.hrv_window_seconds ?? 60;
  const hrvWindowLabel = Number.isInteger(hrvWindow) ? String(hrvWindow) : liveValue(hrvWindow);
  const messages = {
    collecting: r.hrv_busy
      ? `正在计算上一段完整窗口；新窗口采集中 ${liveValue(r.hrv_seconds ?? 0)} / ${hrvWindowLabel} 秒。`
      : `PRV 采集中：${liveValue(r.hrv_seconds ?? 0)} / ${hrvWindowLabel} 秒。`,
    processing: `正在计算 PRV；${retainedValue(previous, r.hrv_age_seconds)}`,
    insufficient_data: `有效数据不足，PRV 需至少 ${hrvWindowLabel} 秒连续信号。`,
    unusable_signal: "信号不可用，请保持人脸可见并尽量静止。",
    low_quality: "信号质量不足，无法可靠估计 PRV。",
    ok: `PRV 研究估计${r.hrv_duration_s != null ? `（${liveValue(r.hrv_duration_s)} 秒窗）` : ""}；${liveAge(r.hrv_age_seconds)}。`,
  };
  let hrvMessage = messages[r.hrv_status];
  if (hrvMessage && previous != null && !["ok", "processing"].includes(r.hrv_status)) {
    hrvMessage += ` 保留上次估计，${liveAge(r.hrv_age_seconds)}。`;
  }
  if (!hrvMessage && r.hrv_status == null && previous == null && r.status === "measuring") {
    hrvMessage = "等待 PRV 信号积累。";
  }
  const hrvState = { ...r, status: r.hrv_status ?? r.status, age_seconds: r.hrv_age_seconds,
    seconds: r.hrv_seconds, window_seconds: hrvWindow };
  $("rhythmHrvMeta").textContent = hrvMessage || liveStatusMessage(hrvState, previous, "PRV");
}

function initRespiration() {
  setInterval(() => {
    for (const state of Object.values(liveStatuses)) {
      if (performance.now() - state.receivedAt > 3000) {
        state.render({ status: "error", error: "无法连接平台服务" });
      }
    }
  }, 1000);
}
