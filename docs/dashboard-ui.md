# 实时界面与读数来源

双击仓库根目录 `start_windows.bat` 启动；安装步骤见 [Windows 一键启动](../WINDOWS_SETUP.md)。更新界面后重启平台并刷新网页，避免浏览器继续使用旧脚本。

## 布局

左列为实时视频、绿色真值参考框及独立的 POS 波形/频谱。桌面视频容器高 620px，图像等比完整显示。真值框包括并排的 CMS50E、Polar OH1 和下方 CMS50E 脉搏波；左列无编号。

右列顶部是 `1 BCG`，下面为 `2 摄像头预测指标`。摄像头设置、心率、呼吸率、血压、血氧之间有分界线。POS、CHROM、RhythmFormer 心率同时显示，算法选择下拉框已移除。RMSSD、三种呼吸方案、校准、录制、会话功能保留。窄屏自动改为单列，避免数字换行。

## 视频顶部的两排读数

页面每 250ms 从 `/api/status` 获取一次快照，`static/preview.js` 显示以下字段。这里没有生成或填充测量数值的逻辑。

| 位置 | 显示 | 状态字段 |
| --- | --- | --- |
| 真值 | 指夹血氧、脉率 | `oximeter.spo2`、`oximeter.pr`，设备开启、手指有效且无错误 |
| 真值 | OH1 心率 | `ble.hr`，设备开启且无错误 |
| 预测 | RhythmFormer 心率 | `rhythmformer.heart_rate` |
| 预测 | 视觉 TCN 呼吸率 | `respiration_visual.rate` |
| 预测 | 校准后视频血压 | `vitals.sbp` / `vitals.dbp`；不回退至未校准的 `model_sbp` |
| 预测 | 视频血氧 | `vitals.spo2` |

预测行仅在摄像头和推理开启时显示。无有效值显示 `--`；心率和呼吸率旁显示 `age_seconds` 及失脸、后台计算等状态。保留值是上一窗口估计，不表示当前刚完成测量。乱序或发出超过 3 秒的状态请求不用于更新页面，视频读数在平台响应中断后清空。

`server.Engine._encode_preview` 只绘制镜像的人脸/ROI 和 REC 标记。中文真值/预测行由 HTML 渲染，不烧入 MJPEG，也不写入原始录制视频。POS 波形仍通过 `/api/waveform?method=pos` 获取；后端算法和兼容接口保持原样。

本次仅修改界面，没有改变 CPU 推理、60 秒 HRV 窗口、失脸阈值、模型权重、输入张量及数据保存格式。

## 最小验证

在仓库根目录，使用已安装依赖的 Python 环境及 Node：

```powershell
python -m pytest tests -q
node tests/preview_ui_check.js
node tests/camera_ui_check.js Data_collection/webapp/static/app.js
node tests/bcg_ui_check.js Data_collection/webapp/static/bcg.js
node tests/vitals_ui_check.js Data_collection/webapp/static/vitals.js
node tests/respiration_ui_check.js Data_collection/webapp/static/respiration.js
```

可选浏览器检查需要已安装 Playwright 和 Chrome（软件运行不依赖 Playwright）：

```powershell
# 可省略 PLAYWRIGHT_MODULE，使用正常安装的 playwright 包。
$env:PLAYWRIGHT_MODULE = 'C:/path/to/node_modules/playwright'
$env:CHROME_PATH = 'C:/Program Files/Google/Chrome/Application/chrome.exe'
node tests/dashboard_browser_check.js C:/path/to/test-screenshots
```

该检查加载真实 HTML/CSS/JS，但拦截所有请求并使用固定测试数据，不连接设备。覆盖两列布局、绿色分组、编号、窄屏数字完整性、状态更新、推理开关和血压校准。真人采集和算法准确性需要另外联调。
