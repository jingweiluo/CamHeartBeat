"use strict";

let lastRespirationStatusAt = performance.now();
let lastRespirationRequestAt = 0;

function receiveRespirationStatus(respiration, requestAt) {
  if (requestAt < lastRespirationRequestAt || performance.now() - requestAt > 3000) return;
  lastRespirationRequestAt = requestAt;
  lastRespirationStatusAt = requestAt;
  renderRespiration(respiration);
}

function renderRespiration(respiration) {
  const r = respiration || { rate: null, status: "waiting_face", seconds: 0, window_seconds: 32 };
  $("cameraResp").textContent = r.rate == null ? "--" : r.rate.toFixed(1);
  const messages = {
    waiting_face: "等待连续人脸信号。",
    disabled: "推理已关闭。",
    collecting: `采集中：${(r.seconds || 0).toFixed(1)} / ${r.window_seconds || 32} 秒。`,
    processing: "正在后台运行视觉 TCN，首次计算可能较慢。",
    waiting_worker: "正在等待上次已过期的计算结束，随后开始新的推理。",
    face_missing: "暂时未检测到人脸；" + (r.rate == null ? "尚无有效读数。" :
      `保留上次估计，数据延迟约 ${r.age_seconds == null ? "--" : r.age_seconds.toFixed(1)} 秒。`),
    waiting_frame: "画面暂时未更新；" + (r.rate == null ? "尚无有效读数。" :
      `保留上次估计，数据延迟约 ${r.age_seconds == null ? "--" : r.age_seconds.toFixed(1)} 秒。`),
    measuring: `视觉 TCN 实验估计；数据延迟约 ${r.age_seconds == null ? "--" : r.age_seconds.toFixed(1)} 秒` +
      (r.busy ? "，正在计算下一窗口。" : "。"),
    low_signal: "信号不足，请保持人脸可见并尽量静止。",
    low_fps: "有效帧率不足或画面中断，正在等待连续信号。",
    error: `呼吸率估计出错：${r.error || "未知错误"}`,
  };
  $("cameraRespMeta").textContent = messages[r.status] || "等待信号。";
}

function initRespiration() {
  setInterval(() => {
    if (performance.now() - lastRespirationStatusAt > 3000) {
      renderRespiration({ rate: null, status: "error", error: "无法连接平台服务" });
    }
  }, 1000);
}
