r"""CamHeartBeat Web 平台入口。

用法：
    python run_platform.py                 # 默认 http://127.0.0.1:5000
    python run_platform.py --port 8000
    python run_platform.py --host 0.0.0.0  # 局域网内其他机器可访问

打开浏览器后：选摄像头 → 开启摄像头 → 实时看 BPM → 填受试者信息开始/停止录制。
录制数据默认保存到当前项目的 data/recordings/<subject_id>/<environment_id>/（UBFC-rPPG 风格，rPPG-Toolbox 兼容）。
"""
import argparse

from webapp.server import run


def main():
    p = argparse.ArgumentParser(description="CamHeartBeat 摄像头心率采集与在线推理平台")
    p.add_argument("--host", default="127.0.0.1", help="监听地址；0.0.0.0 可被局域网访问")
    p.add_argument("--port", type=int, default=5000, help="端口")
    p.add_argument("--debug", action="store_true", help="Flask 调试模式")
    args = p.parse_args()
    print(f"CamHeartBeat 平台启动： http://{args.host}:{args.port}")
    run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
