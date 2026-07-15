"""CamHeartBeat Web 平台。

在现有 base_rppg / 深度模型 demo 之上，提供一个基于浏览器的小平台：
- 调用本地摄像头并实时预览
- 采集数据并保存为 rPPG-Toolbox 兼容格式（UBFC 风格）
- 在线把帧喂给 rPPG 模型做实时心率推理

不改动仓库内既有文件，只复用 base_rppg 的人脸检测、ROI、POS/CHROM 与频谱估计函数。
"""

__all__ = ["camera", "pipeline", "recorder", "server"]
