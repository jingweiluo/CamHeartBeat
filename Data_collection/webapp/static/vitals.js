"use strict";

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
  v = v || {};
  const n1 = (x) => (x == null ? "--" : x.toFixed(0));
  const display = v.display || (v.error ? {} : v);
  const calibrated = display.calibrated ?? (display.sbp != null && display.dbp != null);
  const sbp = display.sbp ?? display.model_sbp;
  const dbp = display.dbp ?? display.model_dbp;
  $("bpLabel").textContent = calibrated ? "血压（袖带校准后）" : "血压（未校准模型估计）";
  $("bpVal").textContent = sbp == null || dbp == null ? "--/--" : `${n1(sbp)}/${n1(dbp)}`;
  $("vSpo2Val").textContent = display.spo2 == null ? "--" : display.spo2.toFixed(1);
  const parts = [];
  if (v.display && (display.held || v.error)) parts.push(`保留上次估计（${display.age_seconds.toFixed(1)} 秒前）`);
  if (v.error) parts.push(v.error);
  if (v.status) parts.push(v.status);
  if (v.subject) parts.push(`受试者 ${v.subject}`);
  if (calibrated && v.model_sbp != null) parts.push(`模型原始 ${v.model_sbp.toFixed(0)}/${v.model_dbp.toFixed(0)}（${v.bp_windows} 窗）`);
  const c = v.calibration;
  if (c) {
    parts.push(c.model_sbp == null
      ? `校准待完成（袖带 ${c.cuff_sbp}/${c.cuff_dbp}）`
      : `已校准 ${c.time}：袖带 ${c.cuff_sbp}/${c.cuff_dbp}`);
  } else if (v.subject) {
    parts.push("可输入袖带血压进行校准");
  }
  $("vitalsMeta").textContent = parts.join(" | ") || "开启摄像头后自动估计。";
}

function initVitals() {
  $("calibBp").onclick = calibrateBp;
  $("refBp").onclick = logReference;
  $("clearCalib").onclick = clearCalibration;
  const setSubject = () => api("/api/vitals/subject", "POST", { subject: ($("subject").value || "").trim() }).catch((e) => toast(e.message));
  $("subject").onchange = setSubject;
  setSubject();
}
