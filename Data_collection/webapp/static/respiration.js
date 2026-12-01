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
    measuring: "POS + AM 实验估计，每 5 秒更新。",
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
