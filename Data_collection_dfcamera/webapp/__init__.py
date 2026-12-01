"""CamHeartBeat Web 平台。

在现有 base_rppg / 深度模型 demo 之上，提供一个基于浏览器的小平台：
- 调用本地摄像头并实时预览
- 采集数据并保存为 rPPG-Toolbox 兼容格式（UBFC 风格）
- 在线把帧喂给 rPPG 模型做实时心率推理

基于仓库内既有 base_rppg 模块，复用其人脸检测、ROI、POS/CHROM 与频谱估计函数。
"""

__all__ = ["camera", "car_window", "dothinkey", "dt_recorder", "pipeline", "recorder", "server"]
