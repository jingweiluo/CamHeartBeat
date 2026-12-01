# Windows 一键启动

在 x64 架构的 Windows 10/11 上克隆 `dev` 分支后，双击仓库根目录的 **`start_windows.bat`**。首次运行需要联网，会自动准备 Python 和全部平台依赖，完成后启动服务并打开浏览器。以后双击同一个文件即可；依赖没有变化时不需要重新下载。已在 Windows 11 x64 验证；Windows ARM 设备尚未验证。

```powershell
git clone -b dev https://github.com/jingweiluo/CamHeartBeat.git
```

也可双击 `Data_collection/start.bat`，或先双击 `Data_collection/install.bat` 单独安装依赖。保持启动窗口打开；关闭窗口可停止平台。默认使用 `http://127.0.0.1:5000`，端口被占用时自动尝试后续端口，实际地址显示在启动窗口。

## 安装内容

- 首次没有项目环境时，从 Python 官方 NuGet 包下载并校验 64 位 Python 3.12.10，放入 `Data_collection/.runtime/`。无需修改系统 PATH；已有兼容的项目虚拟环境会继续使用。
- 在 `Data_collection/.venv/` 安装 `requirements-platform.txt`：Flask、OpenCV、NumPy、SciPy、PyTorch、torchvision、timm、einops、hidapi、bleak、pyserial 和 imageio-ffmpeg。视觉呼吸模型需要深度学习依赖，首次下载较大；依赖文件变化或模块缺失时会自动重新安装。
- 项目和用户目录可以包含中文及空格。模型权重随仓库提供，不需额外下载。首次准备环境需要可访问 NuGet 和 PyPI；无网络时可使用此前已完成的环境。

## 设备与常见问题

- Windows 需允许桌面应用使用摄像头。康泰 CMS50E 血氧仪通过 USB HID 连接；BCG 需通电并通过 USB 转串口连接，在界面选择对应 COM 口。
- 如果 BCG 转串口芯片是 CP210x，而设备管理器中显示驱动未安装，需要安装 [Silicon Labs 官方 CP210x VCP 驱动](https://www.silabs.com/software-and-tools/usb-to-uart-bridge-vcp-drivers)。驱动安装可能需要管理员权限；本启动器不会自动修改系统驱动。
- 首次安装失败时检查网络后重试。若已有 `.venv` 不完整或 Python 版本不兼容，先备份或重命名该目录，再重新双击启动；启动器不会自动删除原环境。
- 平台数据保存在 `Data_collection/data/`。血压和视频血氧模型仅供研究展示，血压需要袖带个体校准。

仅需摄像头时，也可在 `Data_collection` 目录运行 `powershell -ExecutionPolicy Bypass -File .\install_windows.ps1 -NoHardware -InstallPython`。此模式不安装血氧仪、蓝牙和 BCG 依赖；再次使用 `start.bat` 会自动补齐完整依赖。
