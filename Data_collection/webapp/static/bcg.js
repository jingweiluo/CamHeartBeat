"use strict";

let lastBcgStatusAt = performance.now();
let lastBcgRequestAt = 0;

function receiveBcgStatus(bcg, requestAt) {
  if (requestAt < lastBcgRequestAt || performance.now() - requestAt > 3000) return;
  lastBcgRequestAt = requestAt;
  lastBcgStatusAt = requestAt;
  renderBcg(bcg);
}

async function scanBcgPorts() {
  try {
    const result = await api("/api/bcg/ports");
    const select = $("bcgPort");
    const previous = select.value;
    select.innerHTML = "";
    if (!result.serial_available || !result.ports.length) {
      const option = document.createElement("option");
      option.value = "";
      option.textContent = result.serial_available ? "未发现串口" : "请安装 pyserial";
      select.appendChild(option);
      return;
    }
    const placeholder = document.createElement("option");
    placeholder.value = "";
    placeholder.textContent = "请选择 BCG 串口";
    select.appendChild(placeholder);
    result.ports.forEach((port) => {
      const option = document.createElement("option");
      option.value = port.device;
      option.textContent = `${port.device} - ${port.description}`;
      select.appendChild(option);
    });
    if (result.ports.some((port) => port.device === previous)) select.value = previous;
  } catch (e) { toast(e.message); }
}

async function startBcg() {
  try {
    if (!$("bcgPort").value) throw new Error("请选择 BCG 串口");
    toast("正在连接 BCG…");
    await api("/api/bcg/start", "POST", { port: $("bcgPort").value });
    toast("BCG 串口已连接");
  } catch (e) { toast(e.message); }
}

async function stopBcg() {
  try {
    await api("/api/bcg/stop", "POST");
    toast("BCG 已断开");
  } catch (e) { toast(e.message); }
}

function renderBcg(bcg) {
  const pill = $("bcgPill");
  let message = "未连接。打开 BCG 电源，选择对应串口。";
  let label = "未连接", cls = "off";
  if (bcg && bcg.error) {
    label = "错误"; message = bcg.error;
  } else if (bcg && bcg.connected) {
    if (bcg.stale) {
      label = "信号中断"; cls = "rec";
      message = `${bcg.port} · ${bcg.age_seconds} 秒未收到数据，请检查连接`;
    } else if (bcg.state == null) {
      label = "等待信号"; cls = "rec";
      message = `${bcg.port} · 等待设备数据…`;
    } else {
      label = "接收中"; cls = "on";
      message = `${bcg.port} · ${bcg.state_name} · 压阻 ${bcg.pressure} · 序号 ${bcg.sequence} · 数据包 ${bcg.sample_count}`;
    }
  }
  pill.textContent = label;
  pill.className = `pill ${cls}`;
  $("bcgMeta").textContent = message;
  $("bcgHr").textContent = bcg && bcg.hr != null ? bcg.hr : "--";
  $("bcgResp").textContent = bcg && bcg.respiration != null ? bcg.respiration.toFixed(1) : "--";
  const values = bcg && bcg.waveform || [];
  const low = values.length ? Math.min(...values) : 0;
  const high = values.length ? Math.max(...values) : 0;
  const span = high - low || 1;
  drawSeries($("bcgCanvas"), values.map((value) => (value - low) / span), "#d8a7ff");
}

function initBcg() {
  $("refreshBcgPorts").onclick = scanBcgPorts;
  $("startBcg").onclick = startBcg;
  $("stopBcg").onclick = stopBcg;
  scanBcgPorts();
  setInterval(() => {
    if (performance.now() - lastBcgStatusAt > 3000) {
      renderBcg({ error: "无法连接平台服务", waveform: [] });
    }
  }, 1000);
}
