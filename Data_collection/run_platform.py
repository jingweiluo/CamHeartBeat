r"""CamHeartBeat Web 平台入口。

用法：
    python run_platform.py                 # 默认 http://127.0.0.1:5000（默认 CPU 推理）
    python run_platform.py --device gpu    # 指定 CUDA GPU（或 --device auto 自动优先 GPU）
    python run_platform.py --port 8000
    python run_platform.py --host 0.0.0.0  # 局域网内其他机器可访问

打开浏览器后：选摄像头 → 开启摄像头 → 实时看 BPM → 填受试者信息开始/停止录制。
录制数据默认保存到当前项目的 data/recordings/<subject_id>/<environment_id>/（UBFC-rPPG 风格，rPPG-Toolbox 兼容）。
"""
import argparse
import os

from webapp.runtime import TORCH_DEVICE_ENV, configured_torch_device
from webapp.server import run


def main():
    p = argparse.ArgumentParser(description="CamHeartBeat 摄像头心率采集与在线推理平台")
    p.add_argument("--host", default="127.0.0.1", help="监听地址；0.0.0.0 可被局域网访问")
    p.add_argument("--port", type=int, default=5000, help="端口")
    p.add_argument(
        "--device",
        default=None,
        help="PyTorch 推理设备：默认 cpu；指定 gpu / cuda / cuda:0 使用 GPU，或 auto 自动优先 GPU",
    )
    p.add_argument("--debug", action="store_true", help="Flask 调试模式")
    args = p.parse_args()
    device = configured_torch_device(args.device)
    os.environ[TORCH_DEVICE_ENV] = device
    print(f"CamHeartBeat 平台启动： http://{args.host}:{args.port} (device={device})")
    run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
