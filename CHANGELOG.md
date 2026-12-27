# Changelog

本项目遵循“代码与文档同步演进”的工程约定（Documentation-First Engineering Policy）：每次功能迭代、Bug 修复或硬件调优均同步更新本文件、`README.md` 及对应 `docs/` 手册。

版本号采用 [Semantic Versioning](https://semver.org/)。

---

## [v0.1.4] — 2026-12-27

### Added
- **原生 `1280×1024 @ 30 FPS` SXGA（1.31MP）高清红外并发流解锁**：在真机 Orbbec Astra Pro（`2bc5:0403`, FW `5.8.22`）上实测验证 **21 种硬件 IR 模式**与 **8 种硬件 Depth 模式**；其中 `ONI_SENSOR_IR` (`Gray16`) 原生支持 **`1280×1024 @ 30 FPS`（较 `640×480` 物理像素采样率提升 `4.27×`）** 与 **`1280×960 @ 30 FPS` (4:3)**，且可与 `640×480 @ 30 FPS` `100µm` 深度流及 UVC MJPG RGB 流**三路 30 FPS 全帧率并发**。
- **高分辨率静态深度能力实测确认**：验证 `1280×1024 @ 7 FPS` `100µm`（1.31M 点级）高分辨率静态深度模式可用，适合精密三维扫描与静态建模。
- **`AstraProCamera.set_ir_resolution()`**：支持在运行时动态切换硬件红外采样分辨率（如 `1280×1024`、`1280×960`、`1280×720`、`640×480`、`320×240`）。
- **三模式 16-bit 红外信号处理管线（`enhance_ir_frame()`）**：
  - `soft`（**Soft 16-bit Gamma + Temporal EMA**）：取代生硬放大颗粒的 `8×8` CLAHE 分块增强，采用 16-bit 多帧时域降噪 + 平滑 `gamma=0.72` 色调映射 + JPEG Q88 输出；
  - `despeckle`（**De-Speckle Night-Vision 散斑滤除平滑夜视**）：基于 `1280×1024` 原生像素执行中值脉冲抑制 + 保边双边滤波 + 16-bit 时域 EMA，**在保持 3D 结构光激光器持续开启的同时滤除 2–4px DOE 激光散斑点阵**，获得平滑 850nm 单色夜视画面且不中断深度扫描；
  - `speckle`（**Raw Speckle (CLAHE)**）：保留高对比度 DOE 散斑纹理，专用于散斑光学质量与对焦检查。
- **Web 3D Studio 实时红外控制**：新增 **`IR Res`**（分辨率热切换）与 **`IR Filter`**（`soft` / `despeckle` / `speckle` 三模式滤镜热切换）实时控件。

### Changed
- 同步更新 [`docs/TERMINOLOGY_GUIDE.md`](docs/TERMINOLOGY_GUIDE.md)（第 1 节新增 2 项核心光学与信号处理术语，全词典由 36 项扩充至 **38 项**）、[`README.md`](README.md) 及 [`docs/LINUX_PLAYBOOK.md`](docs/LINUX_PLAYBOOK.md)（补齐 5 档常用硬件 IR 模式表及“开激光散斑滤除夜视 vs 关激光高曝光被动 NIR”双路径调优配方）。

---

## [v0.1.3] — 2026-12-27

### Added
- **Web 3D Studio 三态专业界面（`EN·中 / EN / 中文`）**：右上角提供三态语言/术语模式热切换，默认保留行业标准英文术语并辅以简明中文标注，兼顾工程专业度与可读性。
- **悬停硬件物理百科提示卡（`#pro-tooltip`）**：为 Studio 界面各项专业指标与控制项提供悬停浮动说明，涵盖物理本质、单位与调参建议。
- **内置可搜索术语词典抽屉（`📖 词典`）**：无需离开 Studio 页面即可按中英文关键字即时检索核心术语解释。
- **GitHub 权威术语全解词典 [`docs/TERMINOLOGY_GUIDE.md`](docs/TERMINOLOGY_GUIDE.md)**：系统整理 5 大领域（结构光与近红外光学、三维测距与点云几何、彩色图像与系统级驱动、双麦克风阵列与声源定位、三维防伪活体与空间体感）共 36 项核心术语，统一采用“英文术语与全称 | 一句话物理本质 | 本机实测数值与调参指南”格式。
- **工程变更日志 `CHANGELOG.md`** 与 **README 顶部文档导航矩阵**，建立“每次更新同步完善文档”的长期规范。

### Changed
- 更新 [`README.md`](README.md) §3.2 与 [`docs/LINUX_PLAYBOOK.md`](docs/LINUX_PLAYBOOK.md)，完整补齐 Web 3D Studio 新特性（密度切换、保边时域降噪、暗光自动夜视着色、全屏缩放模态框、连续声源追踪、三态词典与 `systemd` 常驻部署）说明。

---

## [v0.1.2] — 2026-12-27

### Added
- **四路副视窗与快照双击全屏实时放大模态框（`#zoom-modal`）**：毛玻璃全屏实时放大视图，支持全部 4 路传感器画面与实验快照；提供快捷键 `1-4` 直达、`← →` 左右切换及 `ESC` 退出。
- **点云密度热切换（`Density: 1x Full (~285k pts) / 2x / 3x`）**：可在 WebGL Studio 内按终端性能与网络带宽实时切换原始全分辨率（`stride=1`）或降采样点云密度。
- **实时保边多帧时域深度降噪（`Denoise`）**：引入边缘保护指数滑动平均（Edge-Preserving Temporal EMA），在保持物体轮廓锋利的同时抑制三角测距 $\sigma_z \propto Z^2$ 导致的远距点云抖动与 850nm DOE 散斑微噪。
- **声源雷达 `Auto` 连续追踪模式**：双麦 GCC-PHAT 声源罗盘支持持续自动采样并平滑刷新方位角与置信度。

---

## [v0.1.1] — 2026-12-27

### Added
- **全黑关灯自动 3D 夜视热力着色（`Color: Auto (Dark Night-Vision)`）**：当环境光照不足导致 RGB 画面偏暗不可用时，3D 点云自动切换为 Turbo 深度热力伪彩着色，保障无光环境下的空间可读性。
- **SSH 无头服务器 `systemd` 常驻守护进程部署方案**：完善 `orbbec-studio.service` 服务配置、开机自启与启停排障指令，便于通过内网浏览器长期访问 Web 3D Studio。

### Fixed
- **OpenNI2 `MIRRORING=0` 几何 1:1 RGB-D 对齐修复**：显式关闭深度流默认镜像（`ONI_STREAM_PROPERTY_MIRRORING = 0`），彻底修复彩色画面与深度点云左右反相/错位问题。

---

## [v0.1.0] — 2026-12-27

### Added
- **跨平台 HAL 与底层绑定**：实现 `openni2_bindings.py`（纯用户态 ctypes 绑定、glibc 2.40+ 免 `oniShutdown()` 安全退出）、`rgb_uvc.py`（`MJPG` 优先 + `BUFFERSIZE=1` + V4L2 控件）、`hal.py`（`AstraProCamera` 统一门面与 `100µm / 1mm` 热切换）。
- **MX400 激光看门狗抑制**：联动关闭 `XN_MODULE_PROPERTY_APC_ENABLED (0x1080FF91)` 与 `OBEXTENSION_ID_LASER_EN (15)` 并在稳定期周期性重申抑制，成功在同一台物理相机上解锁干净的被动 850nm NIR 夜视模式（拉普拉斯高频散斑能量骤降 **`4636x`–`4655x`**）。
- **向量化点云与双麦声源定位**：实现 `pointcloud.py`（RGB-D 配准、Turbo 伪彩、CLAHE 红外增强、二进制/ASCII PLY 导出与四宫格仪表盘）和 `audio_array.py`（ALSA `hw:Pro,0` / CoreAudio 发现、`amixer` 增益控制、带通 16× 插值 `GCC-PHAT` DOA 估计）。
- **3D 感知与防伪引擎**：实现 `perception_3d.py`（`OneEuroFilter3D`、2 步迭代双目视差反投影、金融级 5 维 `FaceLivenessEngine3D` 含防弯曲圆柱照片的双轴二次曲面 Hessian 凸性门禁、以及 `BodyGestureTracker3D` 人体工学骨骼与 6 类空间手势识别）。
- **统一 CLI（8 个子命令）**：`doctor`、`capture-all`、`laser-ir-compare`、`pointcloud`、`audio-doa`、`face-liveness`、`body-3d`、`studio`。
- **FastAPI + Three.js WebGL 实时 3D 工作室**：提供 `GET /api/telemetry`、`POST /api/control`、`POST /api/ir-compare`、`POST /api/face-liveness`、`POST /api/body-3d`、`GET /api/audio-doa` 与 `WS /ws/stream` 实时流接口。
- **macOS 跨平台源码补丁集**：在 `drivers/macos/patches/structureio-openni2-astra-pro-macos.patch` 维护针对 `structureio/OpenNI2` 的 13 文件补丁，支持 Apple Silicon `arm64` / Intel `x86_64` / `universal2` 无 kext、免关 SIP、免 `sudo` 编译与签名。
- **Linux 驱动与实测文档**：提供 `drivers/linux/99-orbbec-pro.rules`（`MODE="0666"` + `power/control="on"`）、`install_drivers.sh`、[`drivers/linux/HARDWARE_PROBE.md`](drivers/linux/HARDWARE_PROBE.md)、[`drivers/macos/MACOS_ARCHITECTURE.md`](drivers/macos/MACOS_ARCHITECTURE.md) 与 [`docs/LINUX_PLAYBOOK.md`](docs/LINUX_PLAYBOOK.md)。
