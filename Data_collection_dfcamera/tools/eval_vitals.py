"""汇总视频血压 / 血氧估计误差，对照指标要求（BP MAE <= 15 mmHg（个体校准后），SpO2 MAE <= 4%）。

数据来源：
  data/vitals_reference_log.csv            平台"记为参考值"按钮写入：袖带复测 + 血氧仪读数 vs 当时估计
  data/recordings/**/vitals_estimates.csv  录制时每窗估计 + 同刻血氧仪读数
用法：
  python tools/eval_vitals.py [--root data] [--subject 名字]
说明：校准那一次袖带读数不计入评估（只用校准之后"记为参考值"的复测）。
"""
import argparse
import csv
import glob
import os

import numpy as np

BP_TARGET = 15.0
SPO2_TARGET = 4.0


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def reference_log(root, subject=None):
    path = os.path.join(root, "vitals_reference_log.csv")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if subject is None or r["subject"] == subject]


def session_windows(root, subject=None):
    out = []
    for p in glob.glob(os.path.join(root, "recordings", "**", "vitals_estimates.csv"), recursive=True):
        if subject is not None and subject not in p.replace("\\", "/").split("/"):
            continue
        with open(p, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                out.append((p, r))
    return out


def summarize(name, err, target, unit):
    if not err:
        print(f"{name}: 无数据")
        return
    e = np.abs(np.array(err, dtype=float))
    ok = "达标" if e.mean() <= target else "未达标"
    print(f"{name}: MAE {e.mean():.2f} {unit}（n={len(e)}，中位 {np.median(e):.2f}，最大 {e.max():.2f}）"
          f"  指标 <= {target:g} {unit}：{ok}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
    ap.add_argument("--subject", default=None)
    a = ap.parse_args()

    refs = reference_log(a.root, a.subject)
    sbp_e, dbp_e, both, spo2_ref_e, uncal = [], [], [], [], 0
    for r in refs:
        rs, rd, es, ed = _f(r["ref_sbp"]), _f(r["ref_dbp"]), _f(r["est_sbp"]), _f(r["est_dbp"])
        if rs is not None and rd is not None:
            if es is None or ed is None or r.get("calibrated") not in ("True", "true", "1"):
                uncal += 1
            else:
                sbp_e.append(es - rs); dbp_e.append(ed - rd); both += [es - rs, ed - rd]
        p, q = _f(r.get("est_spo2")), _f(r.get("ref_spo2"))
        if p is not None and q is not None:
            spo2_ref_e.append(p - q)
    print(f"参考值记录 {len(refs)} 条（{a.root}）" + (f"，受试者 {a.subject}" if a.subject else ""))
    if uncal:
        print(f"  其中 {uncal} 条血压参考没有可用的校准估计，未计入")
    summarize("血压 SBP", sbp_e, BP_TARGET, "mmHg")
    summarize("血压 DBP", dbp_e, BP_TARGET, "mmHg")
    summarize("血压 SBP+DBP 平均", both, BP_TARGET, "mmHg")
    summarize("血氧（参考值记录）", spo2_ref_e, SPO2_TARGET, "%")

    wins = session_windows(a.root, a.subject)
    spo2_win = [_f(r["spo2_pred"]) - _f(r["spo2_oximeter"]) for _, r in wins
                if _f(r.get("spo2_pred")) is not None and _f(r.get("spo2_oximeter")) is not None]
    print(f"录制会话窗口 {len(wins)} 个（{len({p for p, _ in wins})} 个会话）")
    summarize("血氧（录制逐窗 vs 血氧仪）", spo2_win, SPO2_TARGET, "%")


if __name__ == "__main__":
    main()
