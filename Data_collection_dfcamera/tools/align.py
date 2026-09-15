"""多模态数据对齐工具。

用于 dtTest 录制视频与 CMS50E/Polar OH1 生理数据的精确时钟对齐。

用法：
    python -m tools.align <session_dir>          # 对齐指定会话
    python -m tools.align --list                   # 列出所有会话
    python -m tools.align --session <session_id>  # 对齐指定会话 ID
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import correlate

# 允许从项目根目录导入
_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

from webapp.recorder import SessionRecorder, DEFAULT_ROOT


def load_timestamps(session_dir):
    """加载 timestamps.csv，返回 mono_time 数组。"""
    path = os.path.join(session_dir, "timestamps.csv")
    if not os.path.isfile(path):
        return None
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "idx": int(row["idx"]),
                "mono_time": float(row["mono_time"]),
                "wall_time": float(row["wall_time"]),
                "camera_frame_id": row.get("camera_frame_id", ""),
            })
    return rows


def load_ppg_30hz(session_dir):
    """加载 ppg_30hz.csv，返回 (times, pleth, valid)。"""
    path = os.path.join(session_dir, "ppg_30hz.csv")
    if not os.path.isfile(path):
        return None, None, None
    times, pleth, valid = [], [], []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            times.append(float(row["rel_time"]))
            pleth.append(float(row["pleth_30hz"]))
            valid.append(int(row["valid"]))
    return np.array(times), np.array(pleth), np.array(valid, dtype=bool)


def load_oximeter(session_dir):
    """加载 oximeter.csv，返回 (rel_times, spo2, pr)。"""
    path = os.path.join(session_dir, "oximeter.csv")
    if not os.path.isfile(path):
        return None, None, None
    rel_times, spo2, pr = [], [], []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rel_times.append(float(row["rel_time"]))
            spo2.append(float(row["spo2"]) if row["spo2"] else None)
            pr.append(float(row["pr"]) if row["pr"] else None)
    return np.array(rel_times), np.array(spo2), np.array(pr)


def load_metadata(session_dir):
    """加载 metadata.json。"""
    path = os.path.join(session_dir, "metadata.json")
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        return json.load(f)


def compute_clock_offset(camera_times, ppg_times, max_offset=2.0):
    """通过交叉相关计算摄像头与 PPG 之间的时钟偏移。
    
    Parameters
    ----------
    camera_times : np.ndarray
        摄像头帧的单调时间（mono_time），单位秒
    ppg_times : np.ndarray
        PPG 采样时间，单位秒
    max_offset : float
        最大预期偏移（秒）
    
    Returns
    -------
    offset : float  # ppg 相对于 camera 的偏移（秒）
        正值表示 PPG 时间比摄像头时间快
    confidence : float  # 0~1，对齐置信度
    """
    if len(camera_times) < 10 or len(ppg_times) < 10:
        return 0.0, 0.0
    
    # 统一重采样到 30Hz
    t_min = max(camera_times[0], ppg_times[0])
    t_max = min(camera_times[-1], ppg_times[-1])
    if t_max <= t_min:
        return 0.0, 0.0
    
    t_grid = np.arange(t_min, t_max, 1.0 / 30.0)

    # 对 PPG 进行插值（使用有效的样本）
    valid_mask = np.isfinite(ppg_times) & np.isfinite(ppg_pleth)
    if not valid_mask.any():
        # 如果没有 valid_mask，直接用所有数据
        ppg_valid_times = ppg_times
        ppg_valid_pleth = ppg_pleth
    else:
        ppg_valid_times = ppg_times[valid_mask]
        ppg_valid_pleth = ppg_pleth[valid_mask]

    # 用 PPG 的 pleth 波形做插值（信号值）
    try:
        ppg_interp = interp1d(ppg_valid_times, ppg_valid_pleth, kind="linear",
                                bounds_error=False, fill_value=0)(t_grid)
    except Exception:
        return 0.0, 0.0

    # 对摄像头帧时间做插值（帧索引作为参考信号）
    try:
        cam_indices = np.arange(len(camera_times), dtype=np.float64)
        cam_interp = interp1d(camera_times, cam_indices, kind="linear",
                                bounds_error=False, fill_value=0)(t_grid)
    except Exception:
        return 0.0, 0.0
    
    # 归一化
    cam_norm = (cam_interp - np.mean(cam_interp)) / (np.std(cam_interp) + 1e-8)
    ppg_norm = (ppg_interp - np.mean(ppg_interp)) / (np.std(ppg_interp) + 1e-8)
    
    # 交叉相关
    corr = correlate(ppg_norm, cam_norm, mode="full")
    lags = np.arange(-len(cam_norm)+1, len(cam_norm)) / 30.0  # 帧数 → 秒
    
    # 限制范围
    valid_lags = lags[(lags >= -max_offset) & (lags <= max_offset)]
    valid_corr = corr[len(cam_norm)-1 - int(max_offset*30) : len(cam_norm)-1 + int(max_offset*30)+1]
    
    if len(valid_corr) == 0:
        return 0.0, 0.0
    
    peak_idx = np.argmax(np.abs(valid_corr))
    offset = valid_lags[peak_idx]
    
    # 置信度：最大相关值 / 平均相关值
    conf = float(np.abs(valid_corr[peak_idx]) / (np.mean(np.abs(valid_corr)) + 1e-8))
    conf = min(1.0, conf / 10.0)  # 归一化
    
    return offset, conf


def align_session(session_dir):
    """对齐一个会话的所有模态数据。
    
    返回对齐结果 dict。
    """
    meta = load_metadata(session_dir)
    timestamps = load_timestamps(session_dir)
    ppg_times, ppg_pleth, ppg_valid = load_ppg_30hz(session_dir)
    oxi_times, oxi_spo2, oxi_pr = load_oximeter(session_dir)
    
    result = {
        "session_id": meta.get("session_id", "unknown"),
        "sync_method": meta.get("sync_method", "none"),
        "dt_video_anchor": meta.get("dt_video_anchor"),
        "clock_drift_info": meta.get("clock_drift_info"),
        "offsets": {},
    }
    
    if timestamps is None or ppg_times is None:
        result["error"] = "缺少 timestamps.csv 或 ppg_30hz.csv"
        return result
    
    camera_mono = np.array([t["mono_time"] for t in timestamps])
    camera_wall = np.array([t["wall_time"] for t in timestamps])
    
    # 1. 计算摄像头 vs PPG 的时钟偏移
    if len(ppg_times) > 10:
        offset_ppg, conf_ppg = compute_clock_offset(camera_mono, ppg_times)
        result["offsets"]["camera_vs_ppg"] = {
            "offset_seconds": round(offset_ppg, 6),
            "confidence": round(conf_ppg, 4),
            "note": "正值表示 PPG 时间轴相对于摄像头时间轴偏移",
        }
    
    # 2. 计算摄像头 vs OH1 的时钟偏移
    if oxi_times is not None and len(oxi_times) > 10:
        offset_ble, conf_ble = compute_clock_offset(camera_mono, oxi_times)
        result["offsets"]["camera_vs_oh1"] = {
            "offset_seconds": round(offset_ble, 6),
            "confidence": round(conf_ble, 4),
        }
    
    # 3. 计算 dtTest 视频与 PPG 的偏移（如果有 anchor_info）
    anchor = meta.get("dt_video_anchor")
    if anchor:
        ffprobe_start = anchor.get("ffprobe_start_pts")
        if ffprobe_start is not None:
            result["offsets"]["dt_video_vs_ppg"] = {
                "ffprobe_first_frame_pts": ffprobe_start,
                "note": "使用 ffprobe 提取的首帧 PTS 作为参考",
            }
    
    # 4. 计算同步标记的偏移（如果有 sync_markers）
    sync_markers = meta.get("sync_markers", [])
    if sync_markers:
        result["offsets"]["sync_markers"] = {
            "count": len(sync_markers),
            "markers": sync_markers,
            "note": "同步标记时刻列表，用于人工校准",
        }
    
    return result


def list_sessions():
    """列出所有已采集会话。"""
    sessions = []
    root = DEFAULT_ROOT
    if not os.path.isdir(root):
        return sessions
    for current, _dirs, files in os.walk(root):
        if "metadata.json" not in files:
            continue
        meta_path = os.path.join(current, "metadata.json")
        try:
            with open(meta_path) as f:
                meta = json.load(f)
        except Exception:
            continue
        sessions.append({
            "session_id": meta.get("session_id", ""),
            "path": current,
            "subject": meta.get("subject", ""),
            "environment": meta.get("environment", ""),
            "sync_method": meta.get("sync_method", "none"),
            "dt_video_anchor": meta.get("dt_video_anchor"),
            "created_at": meta.get("created_at", ""),
        })
    sessions.sort(key=lambda s: s.get("created_at") or "", reverse=True)
    return sessions


def generate_alignment_report(result, output_path=None):
    """生成对齐报告文本。"""
    lines = [
        f"对齐报告: {result['session_id']}",
        "=" * 60,
        f"同步方法: {result['sync_method']}",
        f"dt 视频锚点: {result.get('dt_video_anchor')}",
        "",
        "时钟偏移:",
    ]
    for key, val in result.get("offsets", {}).items():
        if key == "sync_markers":
            lines.append(f"  {key}: {val['count']} 个标记")
            for m in val["markers"]:
                lines.append(f"    mono={m['mono_time']:.6f}, wall={m['wall_time']:.6f}")
        elif "offset_seconds" in val:
            lines.append(f"  {key}: {val['offset_seconds']:.6f}s (置信度 {val['confidence']:.4f})")
        else:
            lines.append(f"  {key}: {val}")
    
    report = "\n".join(lines)
    if output_path:
        with open(output_path, "w") as f:
            f.write(report + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description="多模态数据对齐工具")
    parser.add_argument("session_dir", nargs="?", default=None,
                        help="会话目录路径")
    parser.add_argument("--list", action="store_true", help="列出所有会话")
    parser.add_argument("--session", type=str, help="按 session_id 对齐")
    parser.add_argument("--report", type=str, help="输出报告文件路径")
    parser.add_argument("--json", action="store_true", help="输出 JSON 格式")
    args = parser.parse_args()
    
    if args.list or (not args.session_dir and not args.session):
        sessions = list_sessions()
        print(f"找到 {len(sessions)} 个会话:")
        for s in sessions:
            print(f"  {s['session_id']} | {s['subject']}/{s['environment']} | "
                  f"sync={s['sync_method']} | {s['created_at']}")
        return
    
    # 查找会话目录
    if args.session:
        sessions = list_sessions()
        target = None
        for s in sessions:
            if s["session_id"] == args.session:
                target = s["path"]
                break
        if target is None:
            print(f"未找到 session_id={args.session}")
            return
        session_dir = target
    else:
        session_dir = args.session_dir
    
    if not os.path.isdir(session_dir):
        print(f"目录不存在: {session_dir}")
        return
    
    # 执行对齐
    result = align_session(session_dir)
    
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        report = generate_alignment_report(result, args.report)
        print(report)
    
    # 如果有 dt_video_anchor，打印详细信息
    anchor = result.get("dt_video_anchor")
    if anchor:
        print(f"\ndtTest 视频信息:")
        print(f"  FPS: {anchor.get('fps')}")
        print(f"  帧数: {anchor.get('frame_count')}")
        print(f"  时长: {anchor.get('duration')}s")
        print(f"  ffprobe 首帧 PTS: {anchor.get('ffprobe_start_pts')}s")
        print(f"  帧时间戳数量: {len(anchor.get('frame_timestamps', []))}")


if __name__ == "__main__":
    main()
