# orbbec-pro — Orbbec Astra Pro 跨平台 3D 结构光 HAL、多传感器实验台与空间感知套件

> **为被官方 SDK 抛弃的经典双目结构光相机 Orbbec Astra Pro（`2bc5:0403` + `2bc5:0501`）重塑完整工业级工程栈。**  
> 无需内核扩展（kext）、无需关闭 SIP、无需 root 权限：在 **Linux (`x86_64` / `arm64`)** 与 **macOS (Apple Silicon `arm64` / Intel `x86_64`)** 上原生解锁 **0.1 mm 亚毫米级深度**、**30 FPS 同步 RGB + Depth + 原生 `1280×1024` 16-bit 850nm IR（`4.27×` 像素密度）**、**三模式散斑滤除平滑夜视与 MX400 激光硬件抑制**、**GCC-PHAT 双麦声源定位**、**5 维结构光 3D 人脸活体防伪**、**3D 人体骨骼手势追踪** 以及 **Three.js WebGL 实时 3D 工作室**。

[![Python](https://img.shields.io/badge/Python-3.11--3.14-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20macOS%20(arm64%20%2F%20x86__64)-2ea44f)](drivers/macos/MACOS_ARCHITECTURE.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](pyproject.toml)
[![Hardware](https://img.shields.io/badge/Hardware-Orbbec%20Astra%20Pro%20(2bc5%3A0403%20%2B%200501)-FF6F00)](#2-硬件拆解与复合-usb-拓扑)

### 📚 核心文档导航

| 文档 | 说明 |
| --- | --- |
| 📘 **[Linux 实战排障与开发手册](docs/LINUX_PLAYBOOK.md)** | USB 供电跌落排障、udev 非 seat SSH 权限、`systemd` 常驻部署与 Python SDK 范例 |
| 📖 **[专业术语全解词典](docs/TERMINOLOGY_GUIDE.md)** | 保留行业标准英文 + 一句话物理本质（人话解释）+ 本机实测数值与调参指南 |
| 🔬 **[Linux 硬件实测探测报告](drivers/linux/HARDWARE_PROBE.md)** | 完整 USB 描述符、V4L2 格式表、ALSA 音频实测与 `dmesg` 根因分析 |
| 🍎 **[macOS 架构与补丁指南](drivers/macos/MACOS_ARCHITECTURE.md)** | `arm64` / `x86_64` / `universal2` 编译、代码签名与 CoreML/ANE 演进路线 |
| 📝 **[更新日志 (`CHANGELOG.md`)](CHANGELOG.md)** | 逐版本记录功能演进、Bug 修复与文档同步 |

> **文档同步规范（Documentation-First Engineering Policy）**：本项目遵循“代码与文档同步演进”的永久工程约定——任何功能新增、接口变更、硬件参数调优或 Web Studio 交互升级，均**必须同步更新** `README.md`、对应 `docs/` 手册（含新专业术语词条）及 `CHANGELOG.md`。

---

## 1. 项目总览与真机实拍展示

以下图像均直接采集自真实物理设备 **Orbbec Astra Pro**（`2bc5:0403`, FW `5.8.22`, SN `17122210243`, OpenNI2 `2.3.0.86`, Ubuntu `26.04.1 LTS` / kernel `7.0.0-56-generic`，无 root 权限）：

### 1.1 四宫格多传感器实时融合仪表盘

涵盖 **RGB 彩色画面**、**Turbo 伪彩 0.1 mm 深度图**、**RGB-D 空间配准叠加** 以及 **双麦 GCC-PHAT 声源定位（DOA）与 3D 点云**：

![Multi-Sensor 4-Panel Dashboard](docs/assets/dashboard.png)

### 1.2 850nm 主动激光散斑 vs 被动红外夜视（MX400 激光器硬件抑制）

通过联合关闭 `XN_MODULE_PROPERTY_APC_ENABLED` (`0x1080FF91`) 与 `OBEXTENSION_ID_LASER_EN` (`15`) 并对抗固件看门狗，成功在同一台相机上切换 **Active DOE 散斑模式** 与 **干净的 Passive 850nm NIR 夜视模式**，拉普拉斯高频散斑能量骤降 **4655.5x**：

![850nm Active Laser Speckle vs Passive NIR](docs/assets/ir_laser_comparison.png)

| 指标（实测自 [`docs/assets/ir_report.json`](docs/assets/ir_report.json)） | 主动激光散斑 (`LASER=ON`) | 被动近红外 (`LASER=OFF`) | 对比倍比 |
| --- | ---: | ---: | ---: |
| 灰度均值 `mean_intensity` (raw 10-bit Gray16) | `145.409` | `31.139` | `4.67x` |
| 灰度标准差 `std_intensity` | `139.694` | `2.404` | `58.11x` |
| 峰值 `max_intensity` / P95 | `1022.0` / `426.0` | `79.0` / `35.0` | — |
| 散斑对比度 `speckle_contrast` (`std / mean`) | `0.96070` | `0.07721` | **`12.443x`** |
| 拉普拉斯高频能量 `laplacian_energy` | `223803.917` | `48.073` | **`4655.501x`** |

### 1.3 3D 等轴测真彩色点云（284,220 个亚毫米级空间点）

![3D Isometric Coloured Point Cloud](docs/assets/pointcloud_3d.png)

<details>
<summary>查看真机采集关键遥测快照（<code>docs/assets/capture_report.json</code>）</summary>

- **深度模式**: `100um` (`0.1 mm` / 单位)，分辨率 `640×480`
- **有效点数**: `284,220` / `307,200`（有效覆盖率 **`92.52%`**）
- **测距统计**: 中心点 **`1227.7 mm`**，最小 `915.6 mm`，中位数 `1327.7 mm`，最大 `3650.7 mm`
- **RGB-Depth 时间偏移**: `rgb_depth_skew_ms = -47.04 ms`
- **深度内参**: `fx = 570.34`, `fy = 570.34`, `cx = 320.0`, `cy = 240.0` (`HFOV 58.6° / VFOV 45.6°`)
- **双麦声源定位 (DOA)**: 方位角 **`-29.9°`**，`TDOA = -81.4 µs`，置信度 `0.49`，主频 `239.3 Hz`（左 `-43.96 dBFS` / 右 `-45.86 dBFS`）
- **硬件状态**: `laser_enabled=true`, `ldp_enabled=true`, `ir_gain=96`, `ir_exposure=1049`, `audio_alsa_device="hw:Pro,0"`

</details>

---

## 2. 硬件拆解与复合 USB 拓扑

Orbbec Astra Pro **不是一个单一 USB 设备**，其机身内部集成了一颗 **Genesys Logic USB 2.0 Hub (`05e3:0608`)**，将 3 类异构传感器挂载在同一根 USB 2.0 高速线缆（480 Mbps）上：

```text
Host USB Root Port (xHCI, 480 Mbps)
└── 05e3:0608  Genesys Logic USB 2.0 Hub (4p, MaxPower 100mA, Bus Powered)
    ├── 2bc5:0501  Astra Pro HD Camera (UVC 1.00, High-Speed, MaxPower 500mA)
    │   ├── Interface 0: Video Control  (Interrupt IN 0x83, 16 B)   ─┐
    │   └── Interface 1: Video Streaming (Isoch IN 0x81, up to 3x1024B)┴─► Linux: uvcvideo (/dev/orbbec-rgb-0)
    │                                                                      macOS: AVFoundation
    └── 2bc5:0403  ORBBEC ASTRA Pro (High-Speed, MaxPower 500mA)
        ├── Interface 0: Vendor Specific 0xFF ("ORBBEC Depth Sensor", MX400/PS1080 ASIC)
        │   ├── Bulk IN 0x81 (512 B)  ─┐
        │   └── Bulk IN 0x82 (512 B)  ─┴─► Driver: [none] (用户态 libusb → OpenNI2 驱动直连)
        ├── Interface 1: Audio Control (UAC 1.0, "ORBBEC Audio Device", 2-ch L/R + Feature Unit)
        └── Interface 2: Audio Streaming (PCM S16_LE, 2-ch, 16000 Hz, Isoch IN 0x83, 192 B / 1000 us)
                                       └─► Linux: snd-usb-audio (hw:Pro,0) / macOS: CoreAudio
```

> **供电提示**：`2bc5:0501` 与 `2bc5:0403` 各声明 `MaxPower = 500 mA`（合计 **1000 mA**），共挂在总线供电的 `05e3:0608` Hub 下。务必直连主板后置高供电端口或有源 Hub，否则会出现电压跌落引发的 `-32 / -71` 枚举错误（详见 [Linux 排障手册](docs/LINUX_PLAYBOOK.md#1-linux-下找不到相机硬件枚举权限与崩溃排查)）。

### 为什么官方 SDK 与 PyPI 包在 Astra Pro 上全部踩坑？

| 方案 | 在 Orbbec Astra Pro (`2bc5:0403` + `2bc5:0501`) 上的实际表现 | 状态 |
| --- | --- | --- |
| **`OrbbecSDK v2`** | 移除了对传统 OpenNI 架构 `0x0403`（Astra Pro）的支持矩阵，完全无法识别设备 | ❌ 不支持 |
| **`OrbbecSDK v1` (`v1.10.16`)** | 对 `0x0403` 存在 **10× 深度量化缩放 Bug**、标定表解析异常且 RGB 链路残缺 | ❌ 缺陷严重 |
| **PyPI `pyorbbecsdk`** | Linux 轮子中错误打包了 macOS `.dylib` 动态库，且缺乏 `0x0403` 完整适配 | ❌ 不可用 |
| **`orbbec-pro`（本项目）** | Linux 原生 `orbbec/OpenNI_SDK v2.3.0.86` + macOS 13 文件补丁版 `structureio/OpenNI2` + 纯用户态 `libusb` / `V4L2` / `AVFoundation` / `ALSA` / `CoreAudio` | ✅ **生产级推荐** |

### `orbbec-pro` 解锁的核心底层能力

1. **0.1 mm 亚毫米级真实物理深度 (`DEPTH_100_UM`)**：直接启用 `ONI_PIXEL_FORMAT_DEPTH_100_UM (101)`（`uint16 × 0.1 mm`），并支持与 `1 mm` (`DEPTH_1_MM`, `100`) 在运行时动态热切换；真机验证 **8 种硬件 Depth 模式**，包括 **`1280×1024 @ 7 FPS` `100µm`（1.31M 点级）** 高分辨率静态深度模式。
2. **原生 `1280×1024 @ 30 FPS` SXGA 红外与三路 30 FPS 并发流**：UVC RGB 优先协商 `MJPG` 压缩流（节省 USB 2.0 带宽），与 `640×480 @ 30 FPS` `100µm` Depth 及原生 **`1280×1024 @ 30 FPS`（1.31MP，较 `640×480` 像素密度提升 `4.27×`）** 16-bit 850nm Gray16 IR 全帧率并发（实测共 **21 种硬件 IR 模式**，常用：`1280×1024@30`、`1280×960@30`、`1280×720@30`、`640×480@30`、`320×240@60`）；可通过 `AstraProCamera.set_ir_resolution()` 热切换。若特定固件限制 Depth+IR 并发读出，HAL 会自动无感降级为时分复用切换。
3. **三模式 16-bit IR 管线与 MX400 激光看门狗抑制**：内置 `enhance_ir_frame()` 提供 **`soft`**（`gamma=0.72` + 16-bit 时域 EMA + JPEG Q88，消除 `8×8` CLAHE 分块颗粒）、**`despeckle`**（`1280×1024` 中值脉冲抑制 + 保边双边滤波 + 时域 EMA，**开着 3D 激光也能滤除 2–4px DOE 散斑获得平滑 850nm 夜视**）与 **`speckle`**（高对比度 CLAHE 散斑检视）；同时联动关闭 `XN_MODULE_PROPERTY_APC_ENABLED (0x1080FF91)` 与 `OBEXTENSION_ID_LASER_EN (15)` 抑制 ~60 ms 看门狗自动重亮，支持零散斑被动 850nm NIR 采集（拉普拉斯散斑能量降低 **4655.5x**）。
4. **GCC-PHAT 双麦声源定位 (DOA)**：面向 Astra Pro 内置双麦阵列（间距 `56 mm`，`16 kHz S16_LE`），采用带通 `[150, 7200] Hz` PHAT 加权 + **16× 频域零填充 IFFT 插值** + 抛物线亚采样峰值细化，输出 `[-90°, +90°]` 方位角、微秒级 TDOA、置信度与主频。
5. **glibc 2.40+ 安全退出机制**：Linux 预编译 `libOpenNI2.so` 在高版本 glibc 下调用 `oniShutdown()` 易触发 `dlclose` 析构崩溃；本项目底层 `openni2_bindings.py` 严格只关闭流与设备句柄，从根源消除退出段错误。

---

## 3. 快速上手（Linux & macOS）

依赖管理工具推荐使用 [`uv`](https://docs.astral.sh/uv/)，Python 支持 `3.11 – 3.14`。

### 3.1 三步完成部署

```bash
# 1) [仅 Linux] 安装 udev 规则（MODE="0666" + 禁用 USB 自动挂起 + /dev/orbbec-rgb-* 软链）
./drivers/linux/install_drivers.sh

# 2) 自动下载（Linux x86_64/arm64）或源码编译打补丁版（macOS arm64/x86_64/universal2）OpenNI2 SDK
./drivers/setup_openni2.sh

# 3) 同步 Python 环境与全部依赖
uv sync --python 3.12
```

> **提示**：执行完 `./drivers/linux/install_drivers.sh` 后，因为设置了 `MODE="0666"`，无头 SSH 会话**无需注销重登即可直接以普通用户读写所有传感器**（用户同时也被加入 `video`, `audio`, `plugdev` 组）。

### 3.2 启动 Three.js WebGL 实时 3D 工作室（推荐 SSH / 无头服务器）

```bash
uv run orbbec-pro studio --host 0.0.0.0 --port 8765
```

浏览器访问 `http://<服务器IP>:8765`，即可通过 FastAPI + WebSocket (`/ws/stream`) 实时交互浏览 3D 彩色点云、深度伪彩、IR 激光开关对比、3D 人脸活体防伪结果、3D 骨骼手势叠加与双麦声源罗盘（若需长期后台驻留，见 [`docs/LINUX_PLAYBOOK.md` — `systemd` 常驻守护进程部署](docs/LINUX_PLAYBOOK.md#26-web-3d-studio-与-systemd-常驻守护进程部署ssh-服务器)）。

**核心交互特性（v0.1.1 – v0.1.4）**：
- **`IR Res` 与 `IR Filter` 高清红外实时控制（v0.1.4）**：支持热切换 **`1280×1024@30`** / `1280×960@30` / `1280×720@30` / `640×480@30` / `320×240@60` 等原生硬件 IR 分辨率（`4.27×` 像素密度提升）；并提供 **`soft`**（Soft 16-bit `gamma=0.72` + 时域 EMA + JPEG Q88）、**`despeckle`**（散斑滤除平滑夜视，激光开启下同步获得平滑 850nm 画面与 3D 深度）与 **`speckle`**（CLAHE 原始散斑检视）三模式实时切换。
- **`EN·中 / EN / 中文` 三态专业界面 + 悬停物理百科气泡（`#pro-tooltip`）+ 内置词典抽屉（`📖 词典`）**：默认 `EN·中` 模式保留行业标准英文术语并辅以简明中文解释，鼠标悬停任意参数/按钮即可弹出硬件物理本质与本机调参提示，点击右上角 `📖 词典` 可随时按关键字检索完整术语（离线权威版见 [`docs/TERMINOLOGY_GUIDE.md`](docs/TERMINOLOGY_GUIDE.md)）。
- **`Density: 1x Full (~285k pts) / 2x / 3x` 点云密度热切换 + `Denoise` 保边多帧时域降噪**：可在全分辨率（`stride=1`）与轻量化降采样间实时切换；开启 `Denoise` 后启用边缘保护多帧指数滑动平均（EMA），有效抑制三角测距 $\sigma_z \propto Z^2$ 引起的远距深度抖动与 850nm DOE 散斑颗粒，同时保持人体与物体边缘锐利不拖影。
- **`Color: Auto (Dark Night-Vision)` 全黑关灯自动 3D 夜视热力着色**：当环境关灯或过暗导致 RGB 画面失去细节时，点云自动切换为 Turbo 深度伪彩着色，暗室里依然能清晰呈现 3D 轮廓。
- **OpenNI2 `MIRRORING=0` 几何 1:1 RGB-D 对齐修复**：显式关闭深度流默认镜像，消除彩色纹理与 3D 点云左右反相偏移。
- **四路副视窗与快照双击全屏实时放大（`#zoom-modal`）**：双击任意传感器副视窗或快照卡片即可弹出毛玻璃实时全屏放大视图，支持快捷键 **`1-4`** 直达、**`← →`** 切换及 **`ESC`** 关闭。
- **声源雷达 `Auto` 连续追踪**：双麦 GCC-PHAT 声源罗盘支持自动连续采集与实时方位角/置信度刷新。

内置硬件与服务能力一览：

| 类别 | 能力 / 接口 | 说明 |
| --- | --- | --- |
| **红外成像** | `IR Res` / `IR Filter` | 原生 `1280×1024@30` SXGA（`4.27×` 像素）与 `soft` / `despeckle` / `speckle` 三模式 16-bit 管线 |
| **页面与遥测** | `GET /` · `GET /api/telemetry` | Three.js WebGL 3D Studio 前端；硬件序列号、固件、激光/LDP/IR 增益与路径遥测 |
| **实时控制** | `POST /api/control` | 动态调节精度（`100um`/`1mm`）、IR 分辨率与滤镜、激光器、LDP、IR 曝光/增益与 V4L2 参数 |
| **实验与感知** | `POST /api/ir-compare` · `face-liveness` · `body-3d` | 一键主动/被动 NIR 对比、5 维 3D 人脸活体防伪、3D 人体骨骼与空间手势分析 |
| **声学与推流** | `GET /api/audio-doa` · `WS /ws/stream` | 双麦 GCC-PHAT 声源定位与低延迟多模态实时帧/点云推送流 |

### 3.3 全部 8 个 `orbbec-pro` CLI 子命令速查

| 子命令 | 功能说明 | 常用参数示例 |
| --- | --- | --- |
| `doctor` | 诊断 OS、OpenNI2、USB 节点读写权限、V4L2、ALSA 与设备遥测 | `uv run orbbec-pro doctor --json`（或加 `--no-open` 离线体检） |
| `capture-all` | 一键采集 RGB-D、伪彩深度、点云 PLY、四宫格仪表盘与音频 DOA | `uv run orbbec-pro capture-all --out-dir output --precision 100um --warmup 8` |
| `laser-ir-compare` | 对比主动 850nm 激光散斑与被动 NIR，输出对比图与量化指标 JSON | `uv run orbbec-pro laser-ir-compare --out-dir output` |
| `pointcloud` | 捕获 RGB-D 并导出二进制/ASCII `.ply` 点云与等轴测预览图 | `uv run orbbec-pro pointcloud --out output/scene.ply --preview output/scene_3d.png --stride 1` |
| `audio-doa` | 测量双麦 16 kHz GCC-PHAT 声源方位角与分贝表，可选导出 WAV | `uv run orbbec-pro audio-doa --duration 2.0 --gain-db 24.0 --save-wav output/mic.wav` |
| `face-liveness` | 运行 5 维结构光 3D 人脸活体防伪，输出标注图与判决详情 | `uv run orbbec-pro face-liveness --frames 3 --out output/face_liveness.png --json` |
| `body-3d` | 运行 3D 人体骨骼追踪、人体工学关节角与空间手势检测 | `uv run orbbec-pro body-3d --frames 3 --out output/body_3d.png --json` |
| `studio` | 启动 FastAPI + Three.js WebGL 实时 3D 工作室 | `uv run orbbec-pro studio --host 0.0.0.0 --port 8765` |

---

## 4. 5 维结构光 3D 人脸活体防伪与 3D 身体/手势引擎

代码位于 [`src/orbbec_pro/perception_3d.py`](src/orbbec_pro/perception_3d.py)，基于 **MediaPipe Tasks (`PoseLandmarker` / `FaceLandmarker`)**（支持离线自动降级为 OpenCV Haar/几何检测）与度量级 3D 几何学构建。

### 4.1 2 步迭代双目视差精配准（Nominal Baseline = `-25.0 mm`）

由于 Astra Pro 的独立 RGB 摄像头与 IR/深度接收器之间存在约 **`25.0 mm`** 的水平基线偏移，直接按比例缩放像素坐标会导致近距人脸与指尖产生严重视差错位。`map_rgb_pixel_to_depth_3d()` 通过 2 步迭代反演外参 $P_{\text{rgb}} = R P_{\text{depth}} + t$：

1. 在缩放后的初始坐标 `(u_d0, v_d0)` 采样鲁棒 `7×7` 中值有效深度 `z0`；
2. 沿 RGB 射线结合 `z0` 反演到深度相机平面 `(u_d1, v_d1)`，再次采样 `7×7` 中值 `z1`；
3. 以 `z1` 进行二次精配准至 `(u_d2, v_d2)`，采样 `5×5` 中值并输出度量 3D 坐标 `(x_mm, y_mm, z_mm)`。

### 4.2 金融级 5 维 3D 人脸活体防伪门禁（`FaceLivenessEngine3D`）

| 维度 | 数学方法与物理判定阈值 | 防御的攻击类型（Spoof） |
| --- | --- | --- |
| **Cue 1：测距与覆盖率** | 人脸中心有效深度 `350..2200 mm`；75% 核心椭圆有效覆盖率 `>= 55%`（±120 mm 前景去背） | 超远距噪声、黑色吸光屏、深度空洞伪造 |
| **Cue 2：姿态无关 SVD 平面残差** | 对中心化点云求 `P0^T P0` 特征分解拟合最佳 3D 平面，法向量 RMS 残差必须在 **`4.0..35.0 mm`** | 打印照片、手机/平板屏幕（**含 35° 倾斜摆放攻击**） |
| **Cue 3：鼻尖-脸颊 3D 隆起度** | 沿朝向相机的归一化法向量计算鼻尖与左右脸颊中值高度差 **`8.0..50.0 mm`** | 平面打印件、凹面空心面具 |
| **Cue 4：双轴二次曲面 Hessian 凸性门禁** | 在平面主轴 `(u1, u2)` 拟合二次曲面 $h = ax_1^2 + bx_2^2 + cx_1x_2 + \dots$，要求半 Hessian 矩阵 $\begin{bmatrix} a & c/2 \\ c/2 & b \end{bmatrix}$ 的**两个特征值均 `< -1.5e-4 mm⁻¹`** | **水平弯曲的纸筒/圆柱形照片攻击**（`CYLINDRICAL_BENT_PHOTO_SPOOF`） |
| **Cue 5：850nm NIR 反射率校验（可选）** | 自适应 8/10/12/16-bit 饱和阈值；拒绝全黑吸光（`P90 < 15`）与大面积镜面反光（饱和像素 `> 60%`） | OLED/LCD 屏幕强反光、非皮肤材质遮挡 |

### 4.3 3D 人体骨骼与空间手势引擎（`BodyGestureTracker3D`）

- 内置 **`OneEuroFilter3D`** 速度自适应低通滤波器（Casiez et al., CHI 2012），静止时抑制抖动、快速挥手时零明显滞后。
- 输出度量级 3D 关节点坐标（`mm`）、躯干距离及人体工学三维关节角。
- 原生识别 6 类空间 3D 手势触发器：`HAND_RAISED_LEFT`、`HAND_RAISED_RIGHT`、`BOTH_HANDS_UP`、`VIRTUAL_TOUCH_LEFT`、`VIRTUAL_TOUCH_RIGHT`、`CLOSE_PROXIMITY_ALERT`。

---

## 5. 跨平台架构与路线图（`Linux x86_64/arm64` → `macOS Apple Silicon & Intel`）

完整的 macOS 架构设计见 [`drivers/macos/MACOS_ARCHITECTURE.md`](drivers/macos/MACOS_ARCHITECTURE.md)。项目已在 [`drivers/macos/patches/structureio-openni2-astra-pro-macos.patch`](drivers/macos/patches/structureio-openni2-astra-pro-macos.patch) 中维护了一份针对 `structureio/OpenNI2` (`3b787cc8`) 的 **13 文件源码补丁集**，可在无需 kext / 无需关闭 SIP / 无需 `sudo` 的前提下生成自包含可重定位的 `libOpenNI2.dylib` + `libPS1080.dylib`：

1. **Orbbec VID/PID 注册**（`XnDeviceEnumeration.cpp`）：完整注册 `0x2BC5` 下 `0x0401`、`0x0402`、**`0x0403` (Astra Pro)**、`0x0404`、`0x0407`、`0x040f`、`0x060e`。
2. **Apple Silicon USB Bus-0 修复**（`XnLinuxUSB.cpp`）：M 系列芯片根控制器将 USB 设备枚举在 `bus=0`，原版代码错误拒绝 `nBus == 0` 导致静默打开失败；补丁修正为显式允许 `nBus == 0`。
3. **现代 Xcode / `Arm64` / Universal2 构建系统**（`CommonDefs.mak`, `Platform.Arm64`, `Platform.x86`, `CommonCppMakefile` 及 4 个模块 `Makefile`）：先于 `arm` 识别 `arm64`，移除已废弃的 `-arch i386`，统一 `-std=c++14`（规避 C++17 `register` 移除报错），动态解析 Homebrew `LIBUSB_PREFIX`（`/opt/homebrew/opt/libusb` 或 `/usr/local/opt/libusb`），结合 `install_name_tool` (`@loader_path`) 与强制 ad-hoc `codesign`。
4. **现代 Clang `libc++` 兼容与句柄保护**（2 份 `glh_linear.h` + `OniDevice.cpp`）：消除 `equivalent` 全局宏与 `<system_error>` 的冲突，并防止 `Device::close()` 引用计数下溢。

### 跨平台子系统映射与演进路线图

| 子系统 | Linux（已真机验证） | macOS（补丁与架构已就绪） | 后续演进 |
| --- | --- | --- | --- |
| **Depth / IR / 激光器 (`2bc5:0403`)** | `orbbec/OpenNI_SDK v2.3.0.86` + `libusb` | 补丁版 `structureio/OpenNI2` (`arm64` / `x86_64` / `universal2`) | 原生 SwiftUI / Metal App 打包公证 |
| **RGB 彩色流 (`2bc5:0501`)** | `uvcvideo` / V4L2 (`MJPG`) | **`AVFoundation`**（避开 `UVCAssistant` 独占锁） | `CVPixelBuffer` → `MTLTexture` 零拷贝管线 |
| **双麦阵列 (`2bc5:0403` UAC)** | `snd-usb-audio` / ALSA (`hw:Pro,0`) | **`CoreAudio`** (`sounddevice` / `AVAudioEngine`) | 端侧波束成形与语音唤醒 |
| **3D 感知推理** | CPU / MediaPipe Tasks | MediaPipe Tasks → **CoreML / Vision (ANE)** | 神经网络引擎 `< 8 ms` 3D 姿态与防伪 CNN |

---

## 6. 延伸阅读与文档索引

- 📘 **[Linux 实战排障与开发手册 (`docs/LINUX_PLAYBOOK.md`)](docs/LINUX_PLAYBOOK.md)** — USB 供电跌落 `-32/-71` 排障、非 seat SSH 权限、`Driver=[none]` 解析、glibc 2.40+ 崩溃规避、五大传感器实操、`systemd` 常驻部署与 `AstraProCamera` Python SDK 代码范例。
- 📖 **[专业术语全解词典 (`docs/TERMINOLOGY_GUIDE.md`)](docs/TERMINOLOGY_GUIDE.md)** — 3D 结构光、850nm 红外光学、点云几何、UVC/OpenNI2/udev、双麦声源定位与活体防伪 38 项核心英文术语的人话物理本质与本机实测指南。
- 🔬 **[Linux 硬件实测探测报告 (`drivers/linux/HARDWARE_PROBE.md`)](drivers/linux/HARDWARE_PROBE.md)** — 完整 USB 描述符、V4L2 格式表与控件清单、ALSA 音频采样实测与 `dmesg` 根因时间线。
- 🍎 **[macOS 架构指南 (`drivers/macos/MACOS_ARCHITECTURE.md`)](drivers/macos/MACOS_ARCHITECTURE.md)** — `arm64` / `x86_64` / `universal2` 编译、代码签名、供电规范与 Apple Neural Engine 演进路线。
- 📝 **[版本变更日志 (`CHANGELOG.md`)](CHANGELOG.md)** — 记录 `v0.1.0` 至今每次迭代的改动与文档同步情况。

## License

MIT License. 详见 [pyproject.toml](pyproject.toml)。
